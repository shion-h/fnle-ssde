"""Fixed-shape rational quadratic spline for nflows without dynamic masking."""

from contextlib import contextmanager
import math

import torch
from nflows.transforms import splines
from torch.nn import functional as F


ORIGINAL_SPLINE = splines.unconstrained_rational_quadratic_spline


def fixed_shape_rational_quadratic_spline(
    inputs,
    unnormalized_widths,
    unnormalized_heights,
    unnormalized_derivatives,
    inverse=False,
    tails="linear",
    tail_bound=1.0,
    min_bin_width=1e-3,
    min_bin_height=1e-3,
    min_derivative=1e-3,
):
    """Evaluate nflows' unconstrained rational quadratic spline with static tensor shapes.

    Mathematically identical to ``nflows.transforms.splines.unconstrained_rational_quadratic_spline``
    for ``inverse=False`` and ``tails='linear'``, but avoids boolean compaction of in-bounds
    entries so XLA/TPU compilation stays static and CPU indexing overhead is reduced.
    """
    if inverse or tails != "linear":
        return ORIGINAL_SPLINE(
            inputs,
            unnormalized_widths,
            unnormalized_heights,
            unnormalized_derivatives,
            inverse,
            tails,
            tail_bound,
            min_bin_width,
            min_bin_height,
            min_derivative,
        )
    count = unnormalized_widths.shape[-1]

    def knots(logits, minimum):
        bins = minimum + (1.0 - minimum * count) * logits.softmax(dim=-1)
        inner = (2.0 * tail_bound) * bins.cumsum(dim=-1)[..., :-1] - tail_bound
        return torch.cat(
            (
                torch.full_like(logits[..., :1], -tail_bound),
                inner,
                torch.full_like(logits[..., :1], tail_bound),
            ),
            dim=-1,
        )

    inside = (inputs >= -tail_bound) & (inputs <= tail_bound)
    x = torch.where(inside, inputs, 0.0)
    widths = knots(unnormalized_widths, min_bin_width)
    heights = knots(unnormalized_heights, min_bin_height)
    derivatives = min_derivative + F.softplus(
        F.pad(
            unnormalized_derivatives,
            (1, 1),
            value=math.log(math.expm1(1.0 - min_derivative)),
        )
    )
    index = (x[..., None] >= widths[..., :-1]).sum(dim=-1, keepdim=True) - 1

    def at_bin(values):
        return values.gather(-1, index).squeeze(-1)

    x0, y0 = at_bin(widths), at_bin(heights)
    w = at_bin(widths[..., 1:]) - x0
    h = at_bin(heights[..., 1:]) - y0
    d0, d1 = at_bin(derivatives), at_bin(derivatives[..., 1:])
    slope = h / w
    u = (x - x0) / w
    cross = u * (1.0 - u)
    denominator = slope + (d0 + d1 - 2.0 * slope) * cross
    output = y0 + h * (slope * u.square() + d0 * cross) / denominator
    jacobian = slope.square() * (
        d1 * u.square() + 2.0 * slope * cross + d0 * (1.0 - u).square()
    )
    logabsdet = jacobian.log() - 2.0 * denominator.log()
    return torch.where(inside, output, inputs), torch.where(inside, logabsdet, 0.0)


@contextmanager
def use_fixed_shape_spline_context(enabled: bool = True):
    """Temporarily replace nflows' forward spline with the fixed-shape variant."""
    if not enabled:
        yield
        return
    previous = splines.unconstrained_rational_quadratic_spline
    splines.unconstrained_rational_quadratic_spline = fixed_shape_rational_quadratic_spline
    try:
        yield
    finally:
        splines.unconstrained_rational_quadratic_spline = previous
