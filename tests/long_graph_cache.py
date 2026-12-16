"""Test long-clip graph admission and eviction without initializing CUDA."""
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

import torch
from irodori_tts import velocity_graph as vg


@dataclass
class Context:
    text: torch.Tensor


class StubGraph:
    def __init__(self, stream, model, x, schedule, cond, mask, kv, scales, times):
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


if __name__ == "__main__":
    with (patch.object(vg, "StepGraph", StubGraph), patch.object(vg, "wait_for_stream"),
          patch.object(torch.cuda, "Stream"), patch.object(torch.cuda, "get_device_properties") as props,
          patch.object(torch.cuda, "mem_get_info") as memory,
          patch.object(torch.cuda, "memory_reserved", return_value=3 << 30) as reserved,
          patch.object(torch.cuda, "memory_allocated", return_value=3 << 30),
          patch.object(torch.cuda, "empty_cache") as reclaim):
        props.return_value.total_memory = 16 << 30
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
        memory.side_effect = [(3 << 30, 16 << 30), (9 << 30, 16 << 30)]
        exercise(cache, 650)
        exercise(cache, 650)
        reclaim.assert_called_once()
        assert [g.x.shape[1] for g in cache.entries.values()] == [320, 320, 650, 650]
        memory.side_effect = None
        for capacity, gib in [(0, 16), (1, 16), (4, 8)]:
            props.return_value.total_memory = gib << 30
            memory.return_value = (6 << 30, gib << 30)
            cache = vg.GraphCache("cuda", capacity)
            cache.warmed = True
            exercise(cache, 321)
            assert cache.captures == 2 and not cache.entries
        print("PASS")
