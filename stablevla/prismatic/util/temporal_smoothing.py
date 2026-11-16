"""Inference-time temporal smoothing at three places: input pixels, projector features, IB gate (Steps 6-7)."""

from collections import defaultdict, deque

import numpy as np
import torch
from scipy.ndimage import gaussian_filter, median_filter


class TemporalEMA:
    """EMA of a tensor over model calls within an episode; span k maps to alpha = 1 - 2/(k+1)."""

    def __init__(self, k: int):
        self.alpha = 1 - 2 / (k + 1)
        self.reset()

    def reset(self) -> None:
        self.state = None

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        # float32 state: bf16 rounding (~4e-3 per entry) is comparable to the flicker being averaged.
        x32 = x.float()
        self.state = x32 if self.state is None else self.alpha * self.state + (1 - self.alpha) * x32
        return self.state.to(x.dtype)


class FrameWindow:
    """Per-camera mean or median of the last k frames taken `stride` env steps apart; fewer frames at episode start."""

    def __init__(self, k: int, stride: int = 1, mode: str = "mean"):
        self.k, self.stride = k, stride
        # Median suits impulse noise: the mean of salt-and-pepper frames is biased toward gray.
        self.reduce = {"mean": np.mean, "median": np.median}[mode]
        self.frames = defaultdict(lambda: deque(maxlen=(k - 1) * stride + 1))

    def __call__(self, camera: str, img: np.ndarray) -> np.ndarray:
        buf = self.frames[camera]
        buf.append(img)
        picked = list(buf)[::-self.stride]
        return np.rint(self.reduce(picked, axis=0)).astype(np.uint8)


class SpatialMedian:
    """Per-frame k x k median per channel: the no-lag control for FrameWindow's temporal median."""

    def __init__(self, k: int):
        self.size = (k, k, 1)

    def __call__(self, camera: str, img: np.ndarray) -> np.ndarray:
        return median_filter(img, size=self.size)


class GaussianBlur:
    """Per-frame Gaussian blur per channel: the spatial denoiser for gaussian_noise, as SpatialMedian is for impulse."""

    def __init__(self, sigma: float):
        self.sigma = (sigma, sigma, 0)

    def __call__(self, camera: str, img: np.ndarray) -> np.ndarray:
        return np.rint(gaussian_filter(img.astype(np.float32), self.sigma)).astype(np.uint8)
