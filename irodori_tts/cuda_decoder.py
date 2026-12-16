"""FP32 DACVAE residual fusion and overlap-save decoding for long clips."""
import logging
import torch

TILE_THRESHOLD = 384
MAX_TILE_FRAMES = 224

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


def _supported_tail(decoder):
    from dacvae.model.dacvae import Decoder, ResidualUnit
    from dacvae.nn.layers import NormConv1d, NormConvTranspose1d, Snake1d

    layers = decoder.model
    if (type(decoder) is not Decoder or decoder.training or len(layers) != 25
            or decoder.alpha != 0.0):
        return False
    for index, stride in ((2, 12), (8, 10), (14, 8), (20, 2)):
        up = layers[index]
        if (type(up) is not NormConvTranspose1d or up.stride != (stride,)
                or up.kernel_size != (2 * stride,) or up.padding != (stride // 2,)
                or up.dilation != (1,) or up.output_padding != (0,) or up.pad_mode != "none"):
            return False
        if index < 14:
            continue
        if type(layers[index-1]) is not Snake1d or type(layers[index+4]) is not torch.nn.Identity:
            return False
        for offset, dilation in enumerate((1, 3, 9), 1):
            unit = layers[index+offset]
            if type(unit) is not ResidualUnit or len(unit.block) != 4:
                return False
            first, middle, last, final = unit.block
            if (type(first) is not Snake1d or type(last) is not Snake1d
                    or type(middle) is not NormConv1d or type(final) is not NormConv1d
                    or middle.kernel_size != (7,) or middle.dilation != (dilation,)
                    or middle.padding != (3 * dilation,) or final.kernel_size != (1,)
                    or middle.stride != final.stride or final.stride != (1,)
                    or final.padding != (0,) or middle.pad_mode != "none" or final.pad_mode != "none"):
                return False
    head = decoder.wm_model.encoder_block.pre
    return (len(head) == 4 and type(head[0]) is Snake1d and type(head[1]) is NormConv1d
            and head[1].kernel_size == (7,) and head[1].dilation == head[1].stride == (1,)
            and head[1].padding == (3,) and head[1].out_channels == 1 and type(head[2]) is torch.nn.Tanh
            and layers[14].weight.is_cuda and layers[14].in_channels == 384
            and layers[20].out_channels == 96)


def _decode_tiles(decoder, tail, x, frames):
    # The first two stages produce 120 positions/frame. Backpropagating the
    # final radius 39+3 through stride 2 gives 22 positions. Add 39 for the
    # preceding residuals and invert stride 8: ceil((22+39+4)/8) = 9.
    # Keep 16 on each side, shifting edge windows inward at real boundaries.
    length = x.shape[-1]
    count = (frames + MAX_TILE_FRAMES - 1) // MAX_TILE_FRAMES
    step = ((length + count * 16 - 1) // (count * 16)) * 16
    width = step + 32
    pieces = []
    for start in range(0, length, step):
        left = min(max(0, start - 16), length - width)
        # Contiguity matters for TorchScript Snake's FP32 rounding.
        y = x[..., left:left+width].contiguous()
        for layer in tail:
            y = layer(y)
        mono = decoder.watermark(y)
        del y
        end = min(length, start + step)
        pieces.append(mono[..., (start-left)*16:(end-left)*16])
    return torch.cat(pieces, dim=-1)


@torch.inference_mode()
def enable_tiled_decoder(decoder):
    """Specialize the compact, fixed mono decoder only after a local bit check."""
    try:
        if not _supported_tail(decoder):
            return False
    except (ImportError, AttributeError, TypeError, IndexError) as exc:
        logging.warning("Unsupported DACVAE layout, using full decoder: %s", exc)
        return False
    layers = tuple(decoder.model)
    prefix, tail = layers[:13], layers[13:]
    original = decoder.forward
    device = layers[14].weight.device

    def forward(x, message=None):
        frames = x.shape[-1]
        if (not TILE_THRESHOLD < frames <= 1536 or x.shape[0] != 1 or message is not None
                or not torch.is_inference_mode_enabled() or decoder.training
                or x.dtype != torch.float32 or x.device != device or torch.is_autocast_enabled("cuda")):
            return original(x, message)
        for layer in prefix:
            x = layer(x)
        return _decode_tiles(decoder, tail, x, frames)

    # cuDNN can choose different algorithms at different lengths. Exercise both
    # an interior and an edge window without advancing the caller's RNG.
    try:
        with torch.cuda.device(device), torch.cuda.use_mem_pool(torch.cuda.MemPool()):
            rng = torch.Generator(device=device).manual_seed(531)
            x = torch.randn((1, layers[0].in_channels, 449), device=device, generator=rng,
                            dtype=torch.float32)
            if not torch.equal(original(x).view(torch.int32), forward(x).view(torch.int32)):
                raise ValueError("FP32 tile mismatch")
            del x
    except (RuntimeError, ValueError) as exc:
        logging.warning("Using full DACVAE decoder: %s", exc)
        return False
    decoder.forward = forward
    return True
