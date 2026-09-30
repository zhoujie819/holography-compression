"""
Author: Jie Zhou
Affiliation: Sichuan University
Date: August 7, 2024
Description: “Quality improvement of unfiltered holography by optimizing high diffraction orders with fill factor” published in OL.
"""
import skimage
import torch
import torch.nn as nn
import torch.optim as optim
import math
import numpy as np
# from skimage.metrics import peak_signal_noise_ratio as psnr
# from skimage.metrics import structural_similarity as ssim
from PIL import Image
from scipy.fftpack import *
import cv2
import matplotlib.pyplot as plt
import random
from torch.nn import functional as F
import time
# from model import phynet
import utils


def round_up_to_even(value):
    """
    Rounds up to the nearest even integer.

    Args:
    value (float): The value to be rounded up.

    Returns:
    int: The nearest even integer rounded up from the input.
    """
    rounded_value = np.ceil(value)
    if rounded_value % 2 != 0:
        rounded_value += 1
    return int(rounded_value)

def pading(U):
    """
    Pad the input image U to a shape of (1080, 1920).
    """
    m, n = U.shape
    pad = np.zeros((1080, 1920))

    pad[1080 // 2 - m // 2:1080 // 2 + m // 2, 1920 // 2 - n // 2:1920 // 2 + n // 2] = U
    return pad



class ASM:
    def __init__(self, H, padding = 0):
        self.H = H
        self.padding = padding
        self.pad = torch.nn.ZeroPad2d((int(self.padding // 2), int(self.padding // 2),
                                       int(self.padding // 2), int(self.padding // 2)))

    def propagate(self, u_in):
        # 对输入进行填充

        if self.padding > 0:
            u_in_pad = self.pad(u_in)
        else:
            u_in_pad = u_in
  
        # 执行传播计算
        U1 = utils.fftshift(torch.fft.fftn(utils.fftshift(u_in_pad), dim=(-2, -1), norm='ortho'))

        # fre = U1.abs().squeeze().cpu().detach().numpy()
        # # fre = cv2.resize(fre,(1080,1080))
        # plt.imsave('fre.png', np.log(1 + fre), cmap='gray')

        U2 = self.H * U1

        u_out_pad = utils.ifftshift(torch.fft.ifftn(utils.ifftshift(U2), dim=(-2, -1), norm='ortho'))

        # 裁剪 u_out_pad，使其与 u_in 一致
        if self.padding > 0:
            pad_size = int(self.padding)
            u_out = u_out_pad[..., pad_size//2:-pad_size//2, pad_size//2:-pad_size//2]
        else:
            u_out = u_out_pad

        return u_out

def compute_transfer_function(
    u_in,
    feature_size,
    prop_dist,
    wavelength,
    padding=0,
    dtype=torch.float32,
    retained_accuracy=True,
):
    # print(111)
    if padding > 0:
        pad = torch.nn.ZeroPad2d((int(padding // 2), int(padding // 2),
                                       int(padding // 2), int(padding // 2)))
        u_in_pad = pad(u_in)
    else:
        u_in_pad = u_in
    field_resolution = u_in_pad.size()
    num_y, num_x = field_resolution[2], field_resolution[3]
    dy, dx = feature_size
    y, x = (dy * float(num_y), dx * float(num_x))

    fy = np.linspace(-1 / (dy * 2), 1 / (dy * 2), num_y)
    fx = np.linspace(-1 / (dx * 2), 1 / (dx * 2), num_x)

    FX, FY = np.meshgrid(fx, fy)

    HH = 2 * prop_dist * np.pi * np.sqrt(1 / (wavelength ** 2) - (FX ** 2 + FY ** 2))

    # Retain the phase accuracy before reducing the transfer function to the
    # requested precision.  Casting the large, unwrapped phase to float32 first
    # loses significant digits (for example, z / wavelength is about 3e5 for
    # the default CDHNET setup).  Wrapping while HH is still NumPy float64 keeps
    # the equivalent phase in a compact range before torch.sin/torch.cos.
    # See: Liu and Peng, Photonics Research 14(5), 1762-1774 (2026).
    if retained_accuracy:
        HH = np.remainder(HH, 2 * np.pi)

    H_exp = torch.as_tensor(HH, dtype=dtype, device=u_in.device)
    H_exp = torch.reshape(H_exp, (1, 1, *H_exp.size()))

    fy_max = 1 / np.sqrt((2 * prop_dist * (1 / y)) ** 2 + 1) / wavelength
    fx_max = 1 / np.sqrt((2 * prop_dist * (1 / x)) ** 2 + 1) / wavelength

    H_filter = torch.as_tensor(
        ((np.abs(FX) < fx_max) & (np.abs(FY) < fy_max)).astype(np.uint8),
        dtype=dtype,
        device=u_in.device,
    )
    H_real, H_imag = utils.polar_to_rect(H_filter, H_exp)
    # H_real, H_imag = utils.polar_to_rect(torch.ones_like(H_exp), H_exp)
    
    H = torch.stack((H_real, H_imag), 4)
    H = torch.view_as_complex(H)
    return H



if __name__ == "__main__":
    raise SystemExit('Use evaluate.py for the supported, non-normalized reconstruction pipeline.')
    # Model Parameter
    cm, mm, um, nm = 1e-2, 1e-3, 1e-6, 1e-9
    prop_dist = 0.20
    wavelength = [450 * nm, 532 * nm, 671 * nm]#, 532 * nm, 450 * nm
    feature_size = (8 * um, 8 * um)
    slm_pitch = 8 * um
    image_res = (1080, 1920)
    # padding = round_up_to_even(abs(prop_dist) / slm_pitch * np.tan(np.arcsin(wavelength / (2 * slm_pitch))))
    padding = 0
    # Training Parameter
    dtype = torch.float32
    device = torch.device('cuda')
    # Hbackward, Hforward = [], []
    # for d in range(len(wavelength)):
    #     Hbackward1 = compute_transfer_function(torch.empty(1, 1, 1080, 1920), feature_size, -prop_dist, wavelength[d], padding=padding, dtype=torch.float32).to(device)
    #     Hforward1 = compute_transfer_function(torch.empty(1, 1, 1080, 1920), feature_size, prop_dist, wavelength[d], padding=padding, dtype=torch.float32).to(device)
    #     Hbackward.append(Hbackward1)
    #     Hforward.append(Hforward1)
    # Hbackward = torch.cat(Hbackward, dim=1)
    # Hforward = torch.cat(Hforward, dim=1)
    Hbackward = compute_transfer_function(torch.empty(1, 1, 1080, 1920), feature_size, -prop_dist, wavelength[2], padding=padding, dtype=torch.float32).to(device)
    Hforward = compute_transfer_function(torch.empty(1, 1, 1080, 1920), feature_size, prop_dist, wavelength[1], padding=padding, dtype=torch.float32).to(device)
    eyepiece = 100 * mm

    # eyebox = 2*np.arcsin(wavelength/(2*slm_pitch))*eyepiece
    # rel_fre_length = wavelength*eyepiece/slm_pitch
    # print(eyebox/2,rel_fre_length)

    ### eyebox和rel_fre_length一致，说明频谱大小与眼盒大小一致
    # # Image Processing
    target = cv2.imread('examples/0882.png')
    target = cv2.resize(target, (1920, 1080))
    target_amp = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)
    plt.imsave('./amp/39.png', target_amp, cmap = 'gray')
    # target_amp = np.ones((880,1600))
    # target_amp = pading(target_amp)
    target_amp = np.array(target_amp)
    target_amp = target_amp.reshape(1, 1, target_amp.shape[0], target_amp.shape[1])
    target_amp = torch.from_numpy(target_amp).float()
    target_amp = target_amp.to(device)

    # print(phase)
    # holo = plt.imread('holo.png')[:, :, :3] 

    # holo = cv2.imread('./fig/holo.png', cv2.IMREAD_GRAYSCALE)
    holo = cv2.imread('./fig/holo.png') #/ 255.
    # holo = cv2.cvtColor(holo, cv2.COLOR_BGR2RGB) / 255.
    # print(holo.shape)
    holo = cv2.split(holo)[2] / 255.
    # print(holo)
    # holo = utils.srgb_to_lin(holo)

    holo = torch.tensor(holo * 2 * np.pi - np.pi, dtype=dtype).view(1, 1, 1080, 1920).to(device)

    
    real, imag = utils.polar_to_rect(torch.ones_like(holo), holo)
 
    slm_field = torch.complex(real, imag)

    # print(holo.shape)
    prop_back = ASM(Hbackward, padding=padding)
    slm_field = prop_back.propagate(slm_field)
    slm_field = utils.crop_image(slm_field, [880,1600], stacked_complex=False)
    recon = slm_field.abs()
    # imag = slm_field.imag.squeeze().cpu().detach().numpy()
    # plt.imsave("imag.png", imag, cmap='gray')
    # real = slm_field.real.abs().squeeze().cpu().detach().numpy()
    # plt.imsave("real.png", real, cmap='gray')
    
    print(recon.shape)
    recon_amp1 = torch.squeeze(recon)#.permute(1, 2, 0)
    recon_amp1 = recon_amp1.cpu().data.numpy()
    recon = recon_amp1 * recon_amp1
    # recon = utils.lin_to_srgb(recon)
    recon = recon / recon.max()
    recon = np.uint8(recon * 255)
    # plt.imsave("./fig/recon.png", recon, cmap='gray')


    # img = cv2.imread('target.png')
    # plt.imsave("1.png", img)


