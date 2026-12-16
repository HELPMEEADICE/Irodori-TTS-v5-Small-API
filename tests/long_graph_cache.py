"""Test long-clip graph admission and eviction without initializing CUDA."""
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from contextlib import nullcontext

import torch
from irodori_tts import velocity_graph as vg


@dataclass
class Context:
    text: torch.Tensor


RealStepGraph = vg.StepGraph


class StubGraph:
    def __init__(self, stream, model, x, schedule, cond, mask, kv, scales, times, projection_key):
        self.x = x
        self.kv = kv if kv is not None else model.project_context(cond)

    def run(self, x, schedule, start, end):
        return x + end - start

    def refresh(self, cond, mask):
        self.kv = [(cond.text,)]


def exercise(cache, length, kv_mib=1):
    x = torch.zeros(1, length, 1)
    cond = Context(x)
    model = SimpleNamespace(project_context=lambda c: [(SimpleNamespace(nbytes=kv_mib << 20),)])
    phases = [(0, 2, "plain", (), cond, None), (2, 10, "guided", (2.,), cond, None),
              (10, 12, "plain", (), cond, None)]
    y = cache.run_steps(model, x, torch.zeros(12, 2), phases, tuple(range(12)))
    assert y.eq(12).all()


def check_late_capture_failure():
    """The first replay may already be queued when the second capture fails."""
    events = []

    class FailingGraph(StubGraph):
        def __init__(self, *args, **kwargs):
            events.append("capture")
            if len(events) > 1:
                raise RuntimeError("simulated capture failure")
            super().__init__(*args, **kwargs)

        def run(self, *args):
            events.append("run")
            return super().run(*args)

    cache = vg.GraphCache("cuda", 4)
    cache.warmed = True
    x = torch.ones(1, 400, 1)
    cond = Context(x)
    model = SimpleNamespace(project_context=lambda c: [(c.text,)])
    phases = [(0, 6, "a", (), cond, None), (6, 12, "b", (), cond, None)]
    with (patch.object(vg, "StepGraph", FailingGraph), patch.object(vg, "wait_for_stream") as wait,
          patch.object(vg.logging, "warning") as warning):
        assert cache.run_steps(model, x, torch.zeros(12, 2), phases, tuple(range(12))) is None
        warning.assert_called_once()
        wait.assert_called_once_with(x.device)
    assert events == ["capture", "run", "capture"]
    assert x.eq(1).all() and not cache.entries and not cache.full_steps and not cache.gpu_steps


def check_projections():
    """Host tensors and fake captures verify ownership and refresh across length changes."""
    cache = vg.GraphCache("cuda", 4)
    cache.warmed = True
    model = SimpleNamespace(velocity_graphs=cache, project_context=lambda c: [(c.text,)],
                            blocks=[MagicMock()])
    def run(frames, tokens, value):
        x = torch.zeros(1, frames, 1)
        mask = torch.ones(1, frames, dtype=torch.bool)
        first = Context(torch.full((1, tokens, 1), value))
        second = Context(first.text + 1)
        phases = [(0, 6, "a", (), first, mask), (6, 12, "b", (), second, mask)]
        cache.run_steps(model, x, torch.zeros(12, 2), phases, tuple(range(12)))
        assert cache.prepare_ms > 0
        return list(cache.entries.values())

    with (patch.object(vg, "StepGraph", RealStepGraph),
          patch.object(torch.cuda, "CUDAGraph", MagicMock), patch.object(torch.cuda, "stream", nullcontext),
          patch.object(vg.StepGraph, "forward", lambda g, m: g.x)):
        a, b = run(400, 8, 1)
        c, d = run(500, 8, 11)
        assert a.projection is c.projection and b.projection is d.projection
        assert c.cond.text.eq(11).all() and d.cond.text.eq(12).all()
        assert c.projection.graph.replay.call_count == 2
        assert c.geometry_graph.replay.call_count == 1
        run(500, 8, 21)
        assert c.geometry_graph.replay.call_count == d.geometry_graph.replay.call_count == 2
        assert cache.hits == 2 and c.cond.text.eq(21).all() and d.cond.text.eq(22).all()
        e, f = run(500, 9, 31)
        assert e.projection is not c.projection and f.projection is not d.projection
        del a, b, c, d, e, f
        cache.clear()
        assert not cache.projections


if __name__ == "__main__":
    with (patch.object(vg, "StepGraph", StubGraph), patch.object(vg, "wait_for_stream"),
          patch.object(torch.cuda, "Stream"), patch.object(torch.cuda, "get_device_properties") as props,
          patch.object(torch.cuda, "mem_get_info") as memory,
          patch.object(torch.cuda, "memory_reserved", return_value=3 << 30) as reserved,
          patch.object(torch.cuda, "memory_allocated", return_value=3 << 30),
          patch.object(torch.cuda, "empty_cache") as reclaim):
        props.return_value.total_memory = 16 << 30
        memory.return_value = (8 << 30, 16 << 30)
        check_projections()
        check_late_capture_failure()
        memory.reset_mock()
        memory.return_value = (8 << 30, 16 << 30)
        cache = vg.GraphCache("cuda", 4)
        cache.warmed = True
        exercise(cache, 320)
        exercise(cache, 400)
        exercise(cache, 400)
        assert cache.captures == 4 and cache.hits == 2
        assert memory.call_count == 1
        exercise(cache, 1024, 128)
        exercise(cache, 1025)
        exercise(cache, 500, 129)
        memory.return_value = (2 << 30, 16 << 30)
        exercise(cache, 650)
        assert [g.x.shape[1] for g in cache.entries.values()] == [320, 320, 1024, 1024]
        reclaim.assert_not_called()
        reserved.return_value = 10 << 30
        memory.return_value = (3 << 30, 16 << 30)
        exercise(cache, 500)
        reclaim.assert_not_called()
        assert [g.x.shape[1] for g in cache.entries.values()] == [320, 320, 500, 500]
        # A longer request must still recover driver headroom.
        memory.side_effect = [(3 << 30, 16 << 30), (9 << 30, 16 << 30)]
        exercise(cache, 650)
        exercise(cache, 650)
        reclaim.assert_called_once()
        assert [g.x.shape[1] for g in cache.entries.values()] == [320, 320, 650, 650]
        # A single-use 48 s request still releases idle decoder buffers.
        reclaim.reset_mock()
        memory.side_effect = [(3 << 30, 16 << 30), (10 << 30, 16 << 30)]
        exercise(cache, 1200)
        reclaim.assert_called_once()
        assert [g.x.shape[1] for g in cache.entries.values()] == [320, 320, 650, 650]
        memory.side_effect = None
        reclaim.reset_mock()
        memory.return_value = (2 << 30, 8 << 30)
        assert vg._long_graph_headroom("cuda", tiled=True)
        reclaim.assert_not_called()
        for free, total in [(1, 16), (3, 12)]:
            reclaim.reset_mock()
            memory.return_value = (free << 30, total << 30)
            assert not vg._long_graph_headroom("cuda", shorter=True)
            reclaim.assert_called_once()
        for capacity, gib in [(0, 16), (1, 16), (4, 8)]:
            props.return_value.total_memory = gib << 30
            memory.return_value = (6 << 30, gib << 30)
            cache = vg.GraphCache("cuda", capacity)
            cache.warmed = True
            exercise(cache, 321)
            assert cache.captures == 2 and not cache.entries
        print("PASS")
