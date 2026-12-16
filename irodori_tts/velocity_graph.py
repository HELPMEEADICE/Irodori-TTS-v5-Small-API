"""Replay the very same velocity kernels, with no padding or change in precision.

The API serializes all calls on one runtime. A replay output is borrowed until the
next invocation of that graph. This is safe only for independent CFG (one velocity
per step). StepGraph also captures CFG, time lookup and the Euler update.
"""
import logging
import time
from collections import OrderedDict
from dataclasses import fields, replace
from weakref import WeakValueDictionary

import torch
from .devices import wait_for_stream

SHORT_FRAMES = 320
LONG_FRAMES = 1024


def _long_graph_headroom(device, *, shorter=False, tiled=False):
    """A completed long decode can leave several GiB idle in PyTorch's pool."""
    # With bounded decoding, the same private buffers serve the next clip.
    # Releasing idle blocks cannot reclaim those live pools.
    minimum = (1 if tiled else 4) * 1024**3
    free, total = torch.cuda.mem_get_info(device)
    if free < minimum:
        idle = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        # A shorter request can reuse large buffers left by the previous
        # decoder. Keep at least 2 GiB of driver space for the private graph
        # pools. Release idle blocks as before on smaller or busy devices.
        if (shorter and total >= 15 * 1024**3 and free >= 2 * 1024**3
                and idle >= 6 * 1024**3):
            return True
        # Reclaim only on a cold long capture, and only if that could help.
        if idle >= max(minimum - free, 2 * 1024**3):
            torch.cuda.empty_cache()
            free, _ = torch.cuda.mem_get_info(device)
    return free >= minimum


def _clone_conditions(cond):
    return replace(cond, **{f.name: getattr(cond, f.name).clone() for f in fields(cond)})


class _Projection:
    """Static inputs and projected KV shared across target lengths on a serial runtime."""
    def __init__(self, stream, model, cond):
        self.cond = _clone_conditions(cond)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            self.graph.capture_begin(pool=model.velocity_graphs.idle_pool(), capture_error_mode="thread_local")
            try:
                self.kv = model.project_context(self.cond)
            finally:
                self.graph.capture_end()
        self.graph.replay()

    def refresh(self, cond):
        for f in fields(cond):
            getattr(self.cond, f.name).copy_(getattr(cond, f.name))
        self.graph.replay()


class VelocityGraph:
    def __init__(self, stream, model, x, tau, cond, mask, kv, *, single_use=False, projection=None,
                 scratch_pool=None):
        self.x = torch.empty_like(x)
        self.t = torch.empty_like(tau)
        self.mask = mask.clone()
        self.projection = projection
        self.cond = projection.cond if projection is not None else _clone_conditions(cond)
        if projection is not None:
            self.kv = projection.kv
        elif single_use:
            # This step graph cannot outlive the request. Keep the original
            # projections alive directly, without allocating a second KV set.
            self.kv = kv
        else:
            self.kv = [tuple(v.clone() for v in layer) for layer in kv]
        # Positions, RoPE factors and the attention bias are constant across
        # steps, but can change even on a shape hit. Keep their storage live
        # and recompute once after updating this request's masks and offsets.
        self.geometry_graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            self.geometry_graph.capture_begin(pool=model.velocity_graphs.idle_pool(),
                                              capture_error_mode="thread_local")
            try:
                self.geometry = model.blocks[0].attention.geometry(
                    self.cond, self.mask, attention_dtype=x.dtype
                )
            finally:
                self.geometry_graph.capture_end()
        self.geometry_graph.replay()
        self.graph = torch.cuda.CUDAGraph()
        # Capture only. Replay happens on the caller's stream, after all copies.
        with torch.cuda.stream(stream):
            self.graph.capture_begin(pool=scratch_pool, capture_error_mode="thread_local")
            try:
                self.out = self.forward(model)
            finally:
                self.graph.capture_end()

    def forward(self, model):
        return model.velocity(self.x, self.t, self.cond, self.mask, context_kv=self.kv,
                              geometry=self.geometry)

    def refresh(self, cond, mask, kv=None):
        self.mask.copy_(mask)
        if self.projection is not None:
            self.projection.refresh(cond)
        else:
            for f in fields(cond):
                getattr(self.cond, f.name).copy_(getattr(cond, f.name))
            for target, source in zip(self.kv, kv, strict=True):
                for dst, src in zip(target, source, strict=True):
                    dst.copy_(src)
        self.geometry_graph.replay()

    def __call__(self, x, tau):
        self.x.copy_(x)
        self.t.copy_(tau)
        self.graph.replay()
        return self.out


def _modulation_table(stream, model, x, schedule, count):
    """Keep the original GEMM batch size so BF16 rounding matches individual steps."""
    t = x.new_empty(count)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        graph.capture_begin(pool=model.velocity_graphs.idle_pool(), capture_error_mode="thread_local")
        try:
            row = model.timestep_modulations(t)
        finally:
            graph.capture_end()
    table = row.new_empty((len(schedule), *row.shape))
    for pair, dest in zip(schedule, table, strict=True):
        t.copy_(pair[:1])
        graph.replay()
        dest.copy_(row)
    return table


class StepGraph(VelocityGraph):
    """One complete Euler step. The step index and latent state stay on the GPU."""
    def __init__(self, stream, model, x, schedule, cond, mask, kv, scales, times, projection_key):
        self.scales = scales
        count = len(scales) + 1
        tables = model.velocity_graphs.tables
        key = (times, count, x.dtype, x.device)
        self.table = tables.get(key)
        if self.table is None and times is not None:
            self.table = _modulation_table(stream, model, x, schedule, count)
            tables[key] = self.table
        self.index = torch.zeros(1, dtype=torch.long, device=x.device)
        projection = None
        if kv is None:
            projections = model.velocity_graphs.projections
            projection = projections.get(projection_key)
            if projection is None:
                projection = _Projection(stream, model, cond)
                projections[projection_key] = projection
            else:
                projection.refresh(cond)
        # Step replays are serialized. Only their scratch storage can overlap:
        # x and index are allocated outside capture, and geometry and KV have
        # separate pools. No tensor allocated during a step escapes its replay.
        pool = model.velocity_graphs.step_pool()
        super().__init__(stream, model, x, schedule, cond, mask, kv,
                         single_use=kv is not None, projection=projection, scratch_pool=pool)

    def forward(self, model):
        pair = self.t.index_select(0, self.index).view(2)
        count = 1 + len(self.scales)
        # The table already contains the embedding for the current index.
        t = pair[:1].expand(count)
        latent = self.x.repeat(count, 1, 1) if count > 1 else self.x
        mods = None
        if self.table is not None:
            mods = self.table.index_select(0, self.index).view(len(model.blocks), 2, 3, count, 1, -1)
        else:
            t = pair[:1].to(self.x.dtype).expand(count).contiguous()
        velocities = model.velocity(latent, t, self.cond, self.mask, context_kv=self.kv,
                                    modulations=mods, geometry=self.geometry)
        full = v = velocities[:1]
        for j, scale in enumerate(self.scales, 1):
            v = v + scale * (full - velocities[j:j+1])
        self.x.add_(v * pair[1])
        self.index.add_(1)
        return self.x

    def run(self, x, schedule, start, end):
        self.x.copy_(x)
        self.t.copy_(schedule)
        self.index.fill_(start)
        # No tensor work or host/device synchronization between graph launches.
        replay = self.graph.replay
        for _ in range(start, end):
            replay()
        return self.out


class GraphCache:
    def __init__(self, device, capacity, *, reuse_pools=False, tiled_decoder=False):
        self.stream = torch.cuda.Stream(device=device)
        self.capacity = capacity
        self.reuse_pools = reuse_pools
        self.tiled_decoder = tiled_decoder
        self.scratch = None
        self.pools = []
        # Long captures retain private scratch buffers through codec decode.
        # Keep the previous memory policy on smaller cards.
        self.step_frame_limit = SHORT_FRAMES
        if capacity >= 2 and torch.cuda.get_device_properties(device).total_memory >= 12 * 1024**3:
            self.step_frame_limit = LONG_FRAMES
        self.entries = OrderedDict()
        # Step graphs own the tables. Evicting the last user also releases its table.
        self.tables = WeakValueDictionary()
        self.projections = WeakValueDictionary()
        self.warmed = False
        self.hits = 0
        self.captures = 0
        self.disabled = False
        self.full_steps = True
        self.gpu_steps = 0
        self.dispatch_ms = 0.0
        self.prepare_ms = 0.0

    def step_pool(self):
        # On smaller cards every long step graph is single-use. Keep the
        # scratch pool even when there is no cached short graph to borrow from.
        if not self.reuse_pools:
            return None
        if self.scratch is None:
            with torch.cuda.device(self.stream.device):
                self.scratch = torch.cuda.MemPool()
        return self.scratch.id

    def idle_pool(self):
        # A live graph holds a reference to its pool. Reuse its blocks only
        # after eviction and completion of the last replay (run_steps waits).
        if not self.reuse_pools:
            return None
        for pool in self.pools:
            if pool.use_count() == 1:
                return pool.id
        if len(self.pools) >= 2 * self.capacity + 4:
            return None
        pool = torch.cuda.MemPool()
        self.pools.append(pool)
        return pool.id

    def run_steps(self, model, x, schedule, phases, times):
        """Launch each segment while preparing the next one on the host.

        StepGraph.run copies x into its own storage before advancing. Even if
        a later capture fails, the caller can restart from the original noise.
        Keep every submitted graph alive until its last queued use has finished.
        """
        preparing = time.perf_counter()
        dispatch = 0.0
        steps = 0
        prepared = {}
        reusable = self.capacity and x.shape[1] <= self.step_frame_limit
        check_memory = reusable and x.shape[1] > SHORT_FRAMES
        # Short schedules rarely amortize building a table. Keep their graph
        # independent of schedule values so linear and sway share the same graph.
        if not (self.capacity and 32 <= len(times) <= 64):
            times = None
        # Single-use graphs above the cache limit also need decoder headroom.
        # Consecutive growing clips can otherwise exhaust WDDM device memory
        # with idle buffers from the previous (smaller) convolution shapes.
        if x.shape[1] > LONG_FRAMES:
            _long_graph_headroom(x.device, tiled=self.tiled_decoder and self.reuse_pools
                                 and x.shape[1] <= 1536)
        prepare = getattr(model, "prepare_long_projections", None)
        if prepare is not None and x.shape[1] >= 750:
            for _, _, _, scales, _, _ in phases:
                prepare(1 + len(scales), x.shape[1])
        for start, end, name, scales, cond, mask in phases:
            # Different packed branches can coexist until the last step, even
            # with identical shapes. Never let them overwrite one another.
            projection_key = (name, x.device, x.dtype,
                              tuple((getattr(cond, f.name).shape, getattr(cond, f.name).dtype)
                                    for f in fields(cond)))
            key = ("step", projection_key, scales, x.shape, schedule.shape, times)
            # A guidance interval may use the same branch before and after
            # the guided segment. Its input conditions are identical here.
            graph = prepared.get(key)
            if graph is None:
                graph = self.entries.get(key)
                if graph is not None:
                    self.entries.move_to_end(key)
                    graph.refresh(cond, mask)
                    self.hits += 1
            if graph is None:
                if check_memory:
                    # Check only on a cold long request, never on a full hit.
                    shorter = any(g.x.shape[1] > x.shape[1] for g in self.entries.values())
                    reusable = _long_graph_headroom(x.device, shorter=shorter)
                    check_memory = False
                count = len(scales) + 1
                kv = None
                if not self.warmed or not reusable:
                    kv = model.project_context(cond)
                if not self.warmed:
                    # Initialize CUDA libraries once per runtime before capture.
                    model.velocity(x.expand(count, -1, -1).contiguous(),
                                   schedule[start, 0].to(x.dtype).expand(count).contiguous(),
                                   cond, mask, context_kv=kv)
                    self.warmed = True
                try:
                    graph = StepGraph(self.stream, model, x, schedule, cond, mask,
                                      None if reusable else kv,
                                      scales, times, projection_key)
                except torch.cuda.OutOfMemoryError:
                    raise
                except RuntimeError as exc:
                    logging.warning("Step capture unavailable, using velocity path: %s", exc)
                    if steps:
                        wait_for_stream(x.device)
                    self.full_steps = False
                    self.clear()
                    return None
                self.captures += 1
                if reusable:
                    self.remember(key, graph, x, graph.kv)
            prepared[key] = graph
            begin = time.perf_counter()
            x = graph.run(x, schedule, start, end)
            steps += end - start
            dispatch += time.perf_counter() - begin
        self.gpu_steps += steps
        self.prepare_ms = (time.perf_counter() - preparing - dispatch) * 1000
        self.dispatch_ms = dispatch * 1000
        # The runtime next synchronizes for sampling statistics. Block on the
        # queued work here instead of spinning on a CPU core until it finishes.
        wait_for_stream(x.device)
        return x

    def remember(self, key, graph, x, kv):
        long_clip = x.shape[1] > SHORT_FRAMES
        if not self.capacity or (long_clip and not isinstance(graph, StepGraph)):
            return
        limit = (128 if long_clip else 48) * 1024**2
        if sum(v.nbytes for layer in kv for v in layer) > limit:
            return
        if long_clip:
            # At most one typical pair of guided/unguided long graphs. They
            # also count against the normal, user-configured LRU capacity.
            long_keys = [k for k, g in self.entries.items() if g.x.shape[1] > SHORT_FRAMES]
            if len(long_keys) >= 2:
                del self.entries[long_keys[0]]
        self.entries[key] = graph
        while len(self.entries) > self.capacity:
            self.entries.popitem(last=False)

    def clear(self):
        self.entries.clear()
        self.scratch = None
        self.pools.clear()

    def evaluate(self, model, name, local, x, tau, cond, mask, kv):
        def eager():
            return model.velocity(x, tau, cond, mask, context_kv=kv)

        if self.disabled:
            return eager()
        if name not in local:
            key = (name, x.shape, x.dtype, x.device, tau.shape, tau.dtype, mask.shape,
                   tuple((getattr(cond, f.name).shape, getattr(cond, f.name).dtype)
                         for f in fields(cond)))
            if key in self.entries:
                graph = self.entries[key]
                self.entries.move_to_end(key)
                graph.refresh(cond, mask, kv)
                self.hits += 1
                local[name] = graph
            else:
                # Warm this exact shape once so CUDA libraries initialize before capture.
                local[name] = key
                return eager()
        graph = local[name]
        if isinstance(graph, tuple):
            key = graph
            try:
                graph = VelocityGraph(self.stream, model, x, tau, cond, mask, kv)
            except torch.cuda.OutOfMemoryError:
                self.clear()
                raise
            except RuntimeError as exc:
                logging.warning("CUDA graph capture failed. Falling back to eager: %s", exc)
                self.disabled = True
                self.clear()
                return eager()
            self.captures += 1
            local[name] = graph
            # Avoid retaining graphs for long clips or large speaker conditions.
            self.remember(key, graph, x, kv)
        return graph(x, tau)
