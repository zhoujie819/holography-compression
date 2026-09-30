"""Inference-only affine conversion between phase and 8-bit grayscale."""
import torch


def phase_to_gray(phase):
    """Map [-pi, pi] to rounded grayscale values in [0, 255]."""
    normalized = (phase + torch.pi) / (2 * torch.pi)
    return torch.round(torch.clamp(normalized * 255, min=0, max=255))


def gray_to_phase(gray):
    """Map decoded grayscale values back to phase in radians."""
    normalized = gray / 255
    return normalized * (2 * torch.pi) - torch.pi
