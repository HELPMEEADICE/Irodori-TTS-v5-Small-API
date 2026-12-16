"""Exercise pool limits, retries and CUDA graph ownership without model weights."""
from contextlib import nullcontext
from unittest.mock import MagicMock, patch

import torch

from irodori_tts.codec import DecodePool
from irodori_tts.velocity_graph import GraphCache


def check_decode():
    buffers = DecodePool()
    model = MagicMock()

    def decode(frames, batch=1):
        z = torch.zeros(batch, 32, frames)
        buffers.decode(model, z)
        model.decode.assert_called_with(z)

    with (patch.object(torch.cuda, "MemPool", side_effect=MagicMock),
          patch.object(torch.cuda, "device", nullcontext),
          patch.object(torch.cuda, "use_mem_pool", return_value=nullcontext()),
          patch.object(torch, "empty") as allocate):
        decode(33)
        decode(400, 2)
        decode(1537)
        assert buffers.pool is None
        decode(400)
        first = buffers.pool
        decode(401)
        decode(150)
        assert buffers.pool is first and allocate.call_count == 2
        decode(1500)
        assert buffers.pool is not first and buffers.capacity == 1536
        calls = model.decode.call_count
        model.decode.side_effect = [torch.cuda.OutOfMemoryError(), None]
        decode(500)
        assert model.decode.call_count == calls + 2
        assert buffers.pool is None and buffers.capacity == 0
        model.decode.side_effect = None
        allocate.side_effect = torch.cuda.OutOfMemoryError()
        decode(400)
        assert model.decode.call_count == calls + 3
        assert buffers.pool is None and buffers.capacity == 0
        allocate.reset_mock(side_effect=True)
        buffers = DecodePool(max_frames=384)
        decode(385)
        decode(1500)
        decode(1536)
        assert allocate.call_count == 2 and buffers.capacity == 384


def check_graphs():
    with patch.object(torch.cuda, "Stream"):
        cache = GraphCache("cuda", 1, reuse_pools=True)
        assert GraphCache("cuda", 1).idle_pool() is None
    with patch.object(torch.cuda, "MemPool", side_effect=MagicMock):
        for i in range(6):
            token = cache.idle_pool()
            assert len(cache.pools) == i + 1 and token is cache.pools[i].id
            cache.pools[i].use_count.return_value = 2
        assert cache.idle_pool() is None
        cache.pools[0].use_count.return_value = 1
        assert cache.idle_pool() is cache.pools[0].id
        cache.clear()
        assert not cache.pools


def check_cuda_graph_lifetime():
    """Validate native allocator ownership against the installed PyTorch build."""
    cache = GraphCache("cuda", 2, reuse_pools=True)
    scratch = cache.step_pool()
    assert scratch is not None and cache.step_pool() == scratch
    x = torch.ones(1024, device="cuda")
    cache.stream.wait_stream(torch.cuda.current_stream())

    def capture(value):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(cache.stream):
            graph.capture_begin(pool=cache.idle_pool(), capture_error_mode="thread_local")
            try:
                result = x + value
            finally:
                graph.capture_end()
        return graph, result

    first, a = capture(1)
    second, b = capture(2)
    key = first.pool()
    assert key != second.pool()
    first.replay()
    second.replay()
    assert a.eq(2).all() and b.eq(3).all()
    del first, a
    third, c = capture(3)
    assert third.pool() == key
    third.replay()
    assert c.eq(4).all() and b.eq(3).all()
    assert scratch not in (key, second.pool())
    cache.clear()
    assert cache.scratch is None


if __name__ == "__main__":
    check_decode()
    check_graphs()
    if torch.cuda.is_available() and torch.cuda.get_allocator_backend() == "native":
        check_cuda_graph_lifetime()
    print("PASS")
