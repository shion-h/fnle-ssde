"""Observation-interval time rescaling utilities for single- and multi-series SDEs."""

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Literal

import torch


@dataclass(frozen=True)
class TimeRescaler:
    """Rescale physical time ``t = scale * s`` based on pooled observation intervals.

    Under ``t = c * s``, an SDE ``dx = f(x, theta) dt + g(x, theta) dW_t``
    transforms identically to
    ``dx = (c * f(x, theta)) ds + (sqrt(c) * g(x, theta)) dW_s``.

    Normalizing the median (or geometric mean) observation interval across all
    series to ``target_interval`` (e.g. 0.5 or 1.0) keeps rescaled rate
    parameters in a consistent O(1) range regardless of physical time units or
    total observation duration.
    """

    scale: float
    target_interval: float
    method: Literal["median", "geomean"]
    n_intervals: int
    raw_min_interval: float
    raw_median_interval: float
    raw_geomean_interval: float
    raw_max_interval: float

    @property
    def rescaled_max_interval(self) -> float:
        return self.raw_max_interval / self.scale

    @classmethod
    def from_observation_times(
        cls,
        obs_times: torch.Tensor | Sequence[torch.Tensor],
        *,
        target_interval: float = 0.5,
        method: Literal["median", "geomean"] = "median",
    ) -> "TimeRescaler":
        """Compute one shared time scale from one or more observation-time series.

        Only within-series adjacent differences ``t[1:] - t[:-1]`` are pooled so
        boundaries between separate trajectories are never mixed.
        """
        if target_interval <= 0:
            raise ValueError("target_interval must be positive.")
        if method not in {"median", "geomean"}:
            raise ValueError("method must be 'median' or 'geomean'.")

        if isinstance(obs_times, torch.Tensor):
            series_list = [obs_times]
        else:
            series_list = [torch.as_tensor(t) for t in obs_times]
        if not series_list:
            raise ValueError("At least one observation-time series is required.")

        diffs = []
        for idx, t in enumerate(series_list):
            if t.ndim != 1 or t.numel() < 2:
                raise ValueError(
                    f"Series {idx} must be a 1D tensor with at least two timestamps."
                )
            d = (t[1:] - t[:-1]).to(dtype=torch.float64)
            if not torch.all(d > 0):
                raise ValueError(f"Series {idx} timestamps must be strictly increasing.")
            diffs.append(d)

        pooled = torch.cat(diffs)
        raw_median = float(pooled.median().item())
        raw_geomean = float(pooled.log().mean().exp().item())
        stat = raw_median if method == "median" else raw_geomean
        scale = stat / float(target_interval)
        return cls(
            scale=scale,
            target_interval=float(target_interval),
            method=method,
            n_intervals=int(pooled.numel()),
            raw_min_interval=float(pooled.min().item()),
            raw_median_interval=raw_median,
            raw_geomean_interval=raw_geomean,
            raw_max_interval=float(pooled.max().item()),
        )

    def rescale_times(self, times: torch.Tensor) -> torch.Tensor:
        """Map physical timestamps ``t`` to rescaled timestamps ``s = t / scale``."""
        return times / self.scale

    def unscale_times(self, rescaled_times: torch.Tensor) -> torch.Tensor:
        """Map rescaled timestamps ``s`` back to physical timestamps ``t = s * scale``."""
        return rescaled_times * self.scale

    def recommended_max_n_steps(self, dt: float, *, margin: float = 1.0) -> int:
        """Return an integer ``max_n_steps`` covering ``rescaled_max_interval * margin``."""
        if dt <= 0 or margin < 1.0:
            raise ValueError("dt must be positive and margin must be >= 1.0.")
        return max(1, math.ceil(self.rescaled_max_interval * margin / dt))

    def physical_to_rescaled_theta(
        self,
        physical_theta: torch.Tensor,
        *,
        drift_indices: Sequence[int] = (),
        diffusion_indices: Sequence[int] = (),
    ) -> torch.Tensor:
        """Transform physical-time rate parameters to rescaled time (f'=c*f, g'=sqrt(c)*g)."""
        out = physical_theta.clone()
        if drift_indices:
            out[..., list(drift_indices)] = out[..., list(drift_indices)] * self.scale
        if diffusion_indices:
            out[..., list(diffusion_indices)] = (
                out[..., list(diffusion_indices)] * math.sqrt(self.scale)
            )
        return out

    def rescaled_to_physical_theta(
        self,
        rescaled_theta: torch.Tensor,
        *,
        drift_indices: Sequence[int] = (),
        diffusion_indices: Sequence[int] = (),
    ) -> torch.Tensor:
        """Transform rescaled-time parameters back to physical time (f=f'/c, g=g'/sqrt(c))."""
        out = rescaled_theta.clone()
        if drift_indices:
            out[..., list(drift_indices)] = out[..., list(drift_indices)] / self.scale
        if diffusion_indices:
            out[..., list(diffusion_indices)] = (
                out[..., list(diffusion_indices)] / math.sqrt(self.scale)
            )
        return out
