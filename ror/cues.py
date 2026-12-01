"""Compression cues: three fixed numbers that say how damaged a crop is. Nothing here is learned."""
import torch
from torch import nn
from torch.nn import functional as F

from ror.noise import SRM

EPS = 1e-3


def _luminance(crops):
    r, g, b = crops.float().unbind(1)
    return 0.299 * r + 0.587 * g + 0.114 * b


def _best_offset(diff, axis):
    """Mean |difference| on an 8-pixel grid divided by the rest, for the best of the 8 grid offsets."""
    profile = diff.mean(dim=axis)  # one value per pair of neighbouring columns (or rows)
    ratios = []
    for offset in range(8):
        on_grid = torch.zeros(profile.shape[1], dtype=torch.bool, device=profile.device)
        on_grid[offset::8] = True
        ratios.append((profile[:, on_grid].mean(1) + EPS) / (profile[:, ~on_grid].mean(1) + EPS))
    return torch.stack(ratios).amax(0)


def blockiness(crops):
    """uint8 crops [n, 3, h, w] -> how much stronger edges are on an 8x8 JPEG grid than elsewhere, [n].

    The grid position in the crop is unknown, so the strongest offset is used. The horizontal and vertical
    offsets are independent, so the best pair is the best of each.
    """
    y = _luminance(crops)
    horizontal = _best_offset((y[:, :, 1:] - y[:, :, :-1]).abs(), 1)
    vertical = _best_offset((y[:, 1:] - y[:, :-1]).abs(), 2)
    return (horizontal + vertical) / 2


class CompressionCues(nn.Module):
    """log blockiness, log standard deviation of the SRM residuals, log Laplacian energy.

    Standardised with constants measured once on training crops (fit) and stored with the model.
    """

    def __init__(self):
        super().__init__()
        self.srm = SRM()
        self.register_buffer("laplacian", torch.tensor([[0.0, 1, 0], [1, -4, 1], [0, 1, 0]]).view(1, 1, 3, 3))
        self.register_buffer("mean", torch.zeros(3))
        self.register_buffer("std", torch.ones(3))

    @torch.no_grad()
    def raw(self, crops):
        with torch.autocast(crops.device.type, enabled=False):  # energies overflow half precision
            x = crops.float()
            energy = F.conv2d(_luminance(x).unsqueeze(1), self.laplacian).pow(2).mean(dim=(1, 2, 3))
            residual_std = self.srm(x).std(dim=(1, 2, 3))
            return torch.stack([blockiness(x), residual_std, energy], 1).add(EPS).log()

    def fit(self, batches):
        values = torch.cat([self.raw(b) for b in batches])
        self.mean.copy_(values.mean(0))
        self.std.copy_(values.std(0).clamp_min(1e-6))

    def forward(self, crops):
        return (self.raw(crops) - self.mean) / self.std
