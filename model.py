# Extracted from the original model.py; architecture and active stage-1 path unchanged.
# See THIRD_PARTY_NOTICES.md for attribution and redistribution limitations.
# Removed only the unused legacy JPEG entropy module; loader filters jpeg.* keys.
import math
import torch
from torch import nn
import torch.nn.functional as F
import torchvision
from complexPyTorch.complexLayers import ComplexConv2d, ComplexConvTranspose2d, ComplexReLU
from complexPyTorch.complexFunctions import complex_relu
from pytorch_prototyping import Unet

class CDeformableConv2d(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, padding_mode='reflect', bias=False):
        super(CDeformableConv2d, self).__init__()
        self.stride = stride if type(stride) == tuple else (stride, stride)
        self.padding = padding
        self.out_ch = 2 * kernel_size * kernel_size
        self.offset = ComplexConv2d(in_channels, out_channels=self.out_ch, kernel_size=kernel_size, stride=stride, padding=self.padding)
        self.out_chal = kernel_size * kernel_size
        self.modulator = ComplexConv2d(in_channels, out_channels=self.out_chal, kernel_size=kernel_size, stride=stride, padding=self.padding)
        self.regular_conv = ComplexConv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=stride, padding=self.padding, bias=bias)

    def forward(self, x):
        offset = self.offset(x)
        modulator = 2.0 * torch.sigmoid(self.modulator(x))
        x_real = torchvision.ops.deform_conv2d(input=x.real, offset=offset.real, weight=self.regular_conv.conv_r.weight, bias=self.regular_conv.conv_r.bias, padding=self.padding, mask=modulator.real, stride=self.stride)
        x_imag = torchvision.ops.deform_conv2d(input=x.imag, offset=offset.imag, weight=self.regular_conv.conv_i.weight, bias=self.regular_conv.conv_i.bias, padding=self.padding, mask=modulator.imag, stride=self.stride)
        x = torch.complex(x_real, x_imag)
        return x

class Down(nn.Module):

    def __init__(self, in_channels, out_channels):
        super(Down, self).__init__()
        self.conv1 = nn.Sequential(ComplexConv2d(in_channels, out_channels, 3, 2, 1), ComplexReLU())
        self.conv2 = CDeformableConv2d(out_channels, out_channels, 3, 1, 1)

    def forward(self, image):
        features = self.conv1(image)
        features = self.conv2(features)
        return complex_relu(features)

class Up(nn.Module):

    def __init__(self, in_channels, out_channels):
        super(Up, self).__init__()
        self.conv1 = ComplexConvTranspose2d(in_channels, out_channels, 4, 2, 1)

    def forward(self, image):
        features = complex_relu(self.conv1(image))
        return features

class Up1(nn.Module):

    def __init__(self, in_channels, out_channels):
        super(Up1, self).__init__()
        self.conv2 = ComplexConvTranspose2d(in_channels, out_channels, 4, 2, 1)

    def forward(self, image):
        features = self.conv2(image)
        return features

class net2(nn.Module):

    def __init__(self, in_channels=1, out_channels=1):
        super(net2, self).__init__()
        self.down1 = Down(in_channels, 8)
        self.down2 = Down(8, 1)
        self.up2 = Up(1, 8)
        self.up1 = Up1(8, out_channels)

    def forward(self, image):
        skip1 = self.down1(image)
        skip2 = self.down2(skip1)
        up2 = self.up2(skip2)
        up1 = self.up1(skip1 + up2)
        holophase = torch.atan2(up1.imag, up1.real)
        return holophase

class InitialPhaseUnet(nn.Module):
    """computes the initial input phase given a target amplitude"""

    def __init__(self, num_down=8, num_features_init=32, max_features=256, norm=nn.BatchNorm2d, num_in=1, num_out=1):
        super(InitialPhaseUnet, self).__init__()
        net = [Unet(num_in, num_out, num_features_init, num_down, max_features, use_dropout=False, upsampling_mode='transpose', norm=norm, outermost_linear=True), nn.Hardtanh(-math.pi, math.pi)]
        self.net = nn.Sequential(*net)

    def forward(self, amp):
        out_phase = self.net(amp)
        return out_phase


class JPEGCompress2Stage_CDHNET(nn.Module):

    def __init__(self, image_res=(1072, 1920), quality=50):
        super().__init__()
        self.initial_phase = InitialPhaseUnet(4, 16)
        self.final_phase_only = net2()
        self.max_phs = 2 * torch.pi

    def forward(self, target_amp, prop_for, stage=1, training=True):
        predict_phase = self.initial_phase(target_amp)
        predict_complex = torch.complex(target_amp * torch.cos(predict_phase), target_amp * torch.sin(predict_phase))
        slmfield = prop_for.propagate(predict_complex)
        holophase_pre = self.final_phase_only(slmfield)
        return holophase_pre

