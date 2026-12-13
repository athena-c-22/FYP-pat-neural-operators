"""Learned forward operator ``F_theta: x -> y``, the mirror image of :class:`LearnedAdjoint`.

``F_theta`` maps an image ``(Nx x Ny)`` (64x64) to sensor data ``(Ny x Nt)`` (64x91). The image
is bilinearly resized to the data grid (the same resize the forward surrogate of Mao uses),
z-score normalised, passed through :class:`TinyFNO2d` and de-normalised. Normalisation
statistics are buffers, so they travel with checkpoints.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from pat_fno.models.fno import TinyFNO2d

__all__ = ["LearnedForward"]


class LearnedForward(nn.Module):
    """FNO-based learned forward operator with built-in resizing and normalisation.

    Args:
        modes, width, layers: :class:`TinyFNO2d` hyper-parameters.
        data_size: Output data shape ``(Ny, Nt)``.
    """

    def __init__(
        self,
        modes: int = 8,
        width: int = 16,
        layers: int = 3,
        data_size: tuple[int, int] = (64, 91),
    ) -> None:
        """Build the FNO and the (identity-initialised) normalisation buffers."""
        super().__init__()
        self.data_size = tuple(data_size)
        self.fno = TinyFNO2d(modes, modes, width, layers)
        for name in ("x_mean", "x_std", "y_mean", "y_std"):
            self.register_buffer(name, torch.tensor(0.0 if name.endswith("mean") else 1.0))

    def set_stats(self, x_mean: float, x_std: float, y_mean: float, y_std: float) -> None:
        """Set the image/data z-score statistics (computed on the training split only)."""
        for name, value in (
            ("x_mean", x_mean),
            ("x_std", x_std),
            ("y_mean", y_mean),
            ("y_std", y_std),
        ):
            getattr(self, name).fill_(float(value))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map images ``(B, Nx, Ny)`` to data ``(B, Ny, Nt)`` in physical units."""
        if x.ndim != 3:
            raise ValueError("LearnedForward expects images of shape (batch, Nx, Ny).")
        s = F.interpolate(x[:, None], size=self.data_size, mode="bilinear", align_corners=False)
        s = (s - self.x_mean) / self.x_std
        return self.fno(s)[:, 0] * self.y_std + self.y_mean
