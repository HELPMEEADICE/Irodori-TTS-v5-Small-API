"""Fuse FP32 DACVAE residual block pointwise operations, preserving cuDNN shapes."""
import logging
import torch

_SOURCE = r"""
extern "C" __global__ void bias_snake(float *y, const float *bias, const float *alpha,
                                     int length) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= length) return;
    int i = (blockIdx.z * gridDim.y + blockIdx.y) * length + t;
    float x = __fadd_rn(y[i], bias[blockIdx.y]);
    float a = alpha[blockIdx.y];
    float s = sinf(__fmul_rn(a, x));
    // The warmed TorchScript Snake uses a single rounding for the last multiply-add.
    y[i] = __fmaf_rn(__frcp_rn(__fadd_rn(a, 1e-9f)), __fmul_rn(s, s), x);
}
"""

_SKIP = r"""
extern "C" __global__ void bias_skip(float *y, const float *bias, const float *skip,
                                    int length) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= length) return;
    int i = (blockIdx.z * gridDim.y + blockIdx.y) * length + t;
    y[i] = __fadd_rn(__fadd_rn(y[i], bias[blockIdx.y]), skip[i]);
}
"""


def _activate(kernel, conv, branch, snake):
    y = torch.nn.functional.conv1d(branch, conv.weight, padding=conv.padding,
                                   dilation=conv.dilation)
    n, c, length = y.shape
    if not y.is_contiguous():
        return snake(y + conv.bias[None, :, None])
    kernel(grid=((length + 255)//256, c, n), block=(256, 1, 1),
           args=[y, conv.bias, snake.alpha, length], stream=torch.cuda.current_stream(y.device))
    return y


def _finish(kernel, conv, branch, x):
    y = torch.nn.functional.conv1d(branch, conv.weight)
    n, c, length = x.shape
    if not y.is_contiguous():
        return (y + conv.bias[None, :, None]) + x
    kernel(grid=((length + 255)//256, c, n), block=(256, 1, 1),
           args=[y, conv.bias, x, length], stream=torch.cuda.current_stream(x.device))
    return y


def _residual(activate, skip, unit):
    original = unit.forward
    first, middle, last, conv = unit.block
    def forward(x):
        if (not torch.is_inference_mode_enabled() or x.ndim != 3 or not x.is_contiguous()
                or x.dtype != torch.float32 or x.device != conv.weight.device
                or x.shape[0] != 1 or x.shape[1] != conv.out_channels
                or x.shape[-1] < 4096 or x.numel() >= 2**31
                or torch.is_autocast_enabled("cuda")):
            return original(x)
        branch = _activate(activate, middle, first(x), last)
        return _finish(skip, conv, branch, x)
    return forward


@torch.inference_mode()
def enable_fused_decoder(decoder):
    if not torch.version.cuda or not hasattr(torch.cuda, "_compile_kernel"):
        return False
    try:
        from dacvae.model.dacvae import ResidualUnit
        from dacvae.nn.layers import NormConv1d, Snake1d
        targets = []
        for m in decoder.model.modules():
            if type(m) is not ResidualUnit or len(m.block) != 4:
                continue
            first, middle, last, conv = m.block
            if (type(first) is Snake1d and type(last) is Snake1d
                    and type(conv) is type(middle) is NormConv1d
                    and middle.pad_mode == conv.pad_mode == "none"
                    and middle.padding[0]*2 == (middle.kernel_size[0]-1)*middle.dilation[0]
                    and middle.stride == conv.stride == conv.kernel_size == conv.dilation == (1,)
                    and conv.groups == middle.groups == 1 and conv.padding == (0,)
                    and conv.out_channels == middle.in_channels == middle.out_channels == conv.in_channels
                    and conv.out_channels in (96, 192, 384, 768)
                    and last.alpha.shape == (1, conv.in_channels, 1)
                    and conv.weight.is_cuda
                    and all(t is not None and t.is_contiguous() and t.device == conv.weight.device
                            and t.dtype == torch.float32 for t in
                            (conv.weight, middle.weight, conv.bias, middle.bias, last.alpha))):
                targets.append(m)
        if not targets:
            return False
        device = targets[0].block[-1].weight.device
        with torch.cuda.device(device):
            activate = torch.cuda._compile_kernel(_SOURCE, "bias_snake")
            skip = torch.cuda._compile_kernel(_SKIP, "bias_skip")
            rng = torch.Generator(device=device).manual_seed(132)
            for unit in targets:
                _, middle, snake, conv = unit.block
                x = torch.randn((1, conv.out_channels, 1025), generator=rng,
                                device=device, dtype=torch.float32)
                expected = snake(middle(x))
                actual = _activate(activate, middle, x, snake)
                if not torch.equal(expected.view(torch.int32), actual.view(torch.int32)):
                    raise ValueError("FP32 Snake mismatch")
                expected = conv(x) + x
                actual = _finish(skip, conv, x, x)
                if not torch.equal(expected.view(torch.int32), actual.view(torch.int32)):
                    raise ValueError("FP32 bias/skip mismatch")
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        logging.warning("Optional CUDA decoder fusion unavailable: %s", exc)
        return False
    for unit in targets:
        unit.forward = _residual(activate, skip, unit)
    return True
