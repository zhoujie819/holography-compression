"""CUDA inference for the released CDHNet net2. Pack after checkpoint loading."""
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from fast_net2 import FastNet2


class PackedConv(nn.Module):
    """Real block matrix [Wr, -Wi; Wi, Wr] for one or more complex layers."""
    def __init__(self, *layers, transpose=False):
        super().__init__()
        if transpose:
            pairs = [(m.conv_tran_r, m.conv_tran_i) for m in layers]
        else:
            pairs = [(m.conv_r, m.conv_i) for m in layers]
        axis = 1 if transpose else 0
        wr = torch.cat([r.weight for r, _ in pairs], dim=axis)
        wi = torch.cat([i.weight for _, i in pairs], dim=axis)
        real = torch.cat([wr, -wi], dim=1-axis)
        imag = torch.cat([wi, wr], dim=1-axis)
        br = torch.cat([r.bias for r, _ in pairs])
        bi = torch.cat([i.bias for _, i in pairs])
        weight = torch.cat([real, imag], dim=axis).contiguous()
        self.register_buffer('weight', weight, persistent=False)
        self.register_buffer('bias', torch.cat([br-bi, br+bi]), persistent=False)


def launch(kernel, stream, pixels, tensors, *dims):
    # RawKernel consumes device addresses on the same CUDA stream as PyTorch.
    pointers = tuple(np.uint64(t.data_ptr()) for t in tensors)
    args = pointers + tuple(np.int32(d) for d in dims)
    kernel(((pixels + 127) // 128,), (128,), args, stream=stream)


class FusedDown(nn.Module):
    def __init__(self, block):
        super().__init__()
        dcn = block.conv2
        self.conv = PackedConv(block.conv1[0])
        self.predict = PackedConv(dcn.offset, dcn.modulator)
        real, imag = dcn.regular_conv.conv_r, dcn.regular_conv.conv_i
        if real.bias is not None or imag.bias is not None:
            raise ValueError("Expected the bias-free CDHNet deformable convolution")
        weights = torch.cat([real.weight, imag.weight]).contiguous()
        self.register_buffer('weights', weights, persistent=False)

    def forward(self, features, kernel, stream):
        # Channel order: real offset (18), real mask (9), imag offset (18), imag mask (9).
        params = F.conv2d(features, self.predict.weight, self.predict.bias, padding=1).contiguous()
        _, channels, h, w = features.shape
        out = torch.empty_like(features)
        launch(kernel, stream, h*w, (features, self.weights, params, out), h, w, channels//2)
        return out


class FusedNet2(FastNet2):
    """Frozen inference snapshot. Rebuild after changing the encoder weights."""
    @torch.no_grad()
    def __init__(self, encoder):
        super().__init__(encoder)
        import cupy as cp
        self.cp = cp
        self.first = FusedDown(encoder.down1)
        self.second = FusedDown(encoder.down2)
        self.up2 = PackedConv(encoder.up2.conv1, transpose=True)
        self.up1 = PackedConv(encoder.up1.conv2, transpose=True)
        if (self.first.conv.weight.shape != (16, 2, 3, 3)
                or self.second.conv.weight.shape != (2, 16, 3, 3)
                or self.up2.weight.shape != (2, 16, 4, 4)
                or self.up1.weight.shape != (16, 2, 4, 4)):
            raise ValueError("Expected the released 1-8-1 CDHNet net2")
        self.module = cp.RawModule(code=Path(__file__).with_name('net2_fused.cu').read_text())

    def forward(self, field):
        if (self.training or torch.is_grad_enabled() or field.dtype != torch.complex64
                or not field.is_cuda or field.ndim != 4 or field.shape[:2] != (1, 1)
                or field.shape[-2] % 4 or field.shape[-1] % 4
                or self.up1.weight.dtype != torch.float32 or torch.is_autocast_enabled()):
            return super().forward(field)
        with self.cp.cuda.Device(field.get_device()):
            stream = self.cp.cuda.ExternalStream(torch.cuda.current_stream(field.device).cuda_stream)
            field = field.resolve_conj().resolve_neg().contiguous()
            h, w = field.shape[-2]//2, field.shape[-1]//2
            x = field.real.new_empty((1, 16, h, w))
            conv = self.first.conv
            launch(self.module.get_function('first_down'), stream, h*w,
                   (field, conv.weight, conv.bias, x), h, w)
            dcn = self.module.get_function('fused_dcn')
            skip = self.first(x, dcn, stream)
            conv = self.second.conv
            x = F.conv2d(skip, conv.weight, conv.bias, stride=2, padding=1).relu_().contiguous()
            low = self.second(x, dcn, stream)
            phase = torch.empty(field.shape, device=field.device, dtype=torch.float32)
            launch(self.module.get_function('up_skip'), stream, h*w,
                   (low, self.up2.weight, self.up2.bias, skip), h//2, w//2)
            launch(self.module.get_function('up_phase'), stream, 4*h*w,
                   (skip, self.up1.weight, self.up1.bias, phase), h, w)
            return phase
