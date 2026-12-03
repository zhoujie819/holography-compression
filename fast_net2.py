"""Planar FP32 inference for the released CDHNet phase encoder."""
import torch
from torch import nn
from torchvision.ops import deform_conv2d


def complex_conv(layer, pair, transpose=False):
    real, imag = pair
    if transpose:
        wr, wi = layer.conv_tran_r, layer.conv_tran_i
    else:
        wr, wi = layer.conv_r, layer.conv_i
    # complexPyTorch applies both biases before combining the results.
    return wr(real) - wi(imag), wr(imag) + wi(real)


def down(block, pair):
    real, imag = complex_conv(block.conv1[0], pair)
    features = (real.relu_(), imag.relu_())
    dcn = block.conv2
    offsets = complex_conv(dcn.offset, features)
    # The sigmoid is complex, so its real and imaginary parts are coupled.
    mask = 2.0 * torch.sigmoid(torch.complex(*complex_conv(dcn.modulator, features)))
    weights = (dcn.regular_conv.conv_r, dcn.regular_conv.conv_i)
    return tuple(
        deform_conv2d(x, offset, conv.weight, conv.bias, stride=dcn.stride,
                      padding=dcn.padding, mask=m.contiguous()).relu_()
        for x, offset, conv, m in zip(features, offsets, weights, (mask.real, mask.imag))
    )


class FastNet2(nn.Module):
    """Use a loaded net2 directly, without copying or updating its parameters."""
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, field):
        net = self.encoder
        if self.training or torch.is_grad_enabled() or field.dtype != torch.complex64:
            return net(field)
        skip = down(net.down1, (field.real.contiguous(), field.imag.contiguous()))
        low = down(net.down2, skip)
        up = complex_conv(net.up2.conv1, low, transpose=True)
        merged = tuple(u.relu_().add_(s) for u, s in zip(up, skip))
        real, imag = complex_conv(net.up1.conv2, merged, transpose=True)
        return torch.atan2(imag, real)
