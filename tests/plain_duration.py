"""Compare the untagged single-row duration path against the full layout on CPU."""
import torch

from irodori_tts.duration_predictor import DurationPredictor
from irodori_tts.duration_units import bracket_code


@torch.inference_mode()
def verify():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    predictor = DurationPredictor(
        text_dim=16, hidden_dim=32, layers=2, dropout=0, speaker_dim=8,
        caption_dim=8, norm_eps=1e-6, token_init_frames=2, scope_pairs=[(8, 9), (10, 11)],
        bracket_vocab_size=12, bracket_init_frames=3,
    ).eval()
    assert not predictor.markup_ids()
    codes = torch.zeros(12, dtype=torch.int8)
    codes[5:8] = torch.tensor([bracket_code(t) for t in ("[a", "b]", "[c]")])
    predictor.set_bracket_codes(codes)
    markup = predictor.markup_ids()
    assert markup == set(range(5, 12))
    # Exercise nonconstant frame counts, unlike the initialized predictor.
    predictor.token_out_proj.weight.normal_()
    for dtype in (torch.float32, torch.bfloat16):
        predictor.to(dtype=dtype)
        for length in (1, 7, 64, 127, 513):
            ids = torch.randint(0, 5, (1, length))
            assert markup.isdisjoint(ids[0].tolist())
            inputs = dict(
                text_state=torch.randn(1, length, 16, dtype=dtype),
                text_ids=ids, text_mask=torch.ones_like(ids, dtype=torch.bool),
                speaker_state=torch.randn(1, 3, 8, dtype=dtype),
                has_speaker=torch.tensor([length > 1]),
                voice_vec=torch.randn(1, 8, dtype=dtype),
                style_vec=torch.randn(1, 8, dtype=dtype),
            )
            expected = predictor._frames(**inputs)
            actual = predictor._frames(**inputs, plain_row=True)
            for a, b in zip(actual, expected, strict=True):
                assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), (dtype, length)
    print("PASS: plain duration, 10 exact comparisons and markup detection")


if __name__ == "__main__":
    verify()
