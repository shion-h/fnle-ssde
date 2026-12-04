"""Unit tests for modular FNLE improvements."""

import unittest

import torch
from sbi.inference import SNLE
from sbi.neural_nets.factory import likelihood_nn

from fnle_ssde.dynamics import OUDynamics
from fnle_ssde.nle import NLEEstimator
from fnle_ssde.spline import ORIGINAL_SPLINE, fixed_shape_rational_quadratic_spline


class TestFNLEImprovements(unittest.TestCase):
    def test_fixed_shape_spline_matches_nflows_values_and_gradients(self):
        rng = torch.Generator().manual_seed(19)
        args = [
            torch.randn((64, 5, *shape), dtype=torch.float64, generator=rng).requires_grad_()
            for shape in ((), (5,), (5,), (4,))
        ]
        expected = ORIGINAL_SPLINE(*args, tail_bound=3.0)
        actual = fixed_shape_rational_quadratic_spline(*args, tail_bound=3.0)
        for a, e in zip(actual, expected, strict=True):
            torch.testing.assert_close(a, e, rtol=1e-10, atol=1e-10)
        grads_expected = torch.autograd.grad(sum(t.sum() for t in expected), args)
        grads_actual = torch.autograd.grad(sum(t.sum() for t in actual), args)
        for ga, ge in zip(grads_actual, grads_expected, strict=True):
            torch.testing.assert_close(ga, ge, rtol=1e-9, atol=1e-9)

    def test_nle_fixed_shape_spline_matches_stock_log_prob(self):
        torch.manual_seed(0)
        dyn = OUDynamics(dt=0.01, device="cpu")
        nle = NLEEstimator(
            dyn, device="cpu", target_type="scaled_dx",
            hidden_features=16, num_transforms=2, num_bins=5,
            use_fixed_shape_spline=False,
        )
        nle.conditions_on_n_steps = True
        ctx = torch.randn(32, dyn.theta_dim + dyn.x_dim + 1)
        xt = torch.randn(32, dyn.x_dim)
        inf = SNLE(
            density_estimator=likelihood_nn(
                model="nsf", hidden_features=16, num_transforms=2, num_bins=5
            ),
            device="cpu",
            show_progress_bars=False,
        )
        nle.estimator = inf._build_neural_net(ctx, xt).eval()

        x_prev = torch.randn(8, dyn.x_dim)
        x_next = x_prev + 0.1 * torch.randn(8, dyn.x_dim)
        theta = torch.randn(8, dyn.theta_dim)
        n_steps = torch.ones(8) * 5.0

        with torch.no_grad():
            lp_stock = nle.transition_log_prob(x_next, theta=theta, x_prev=x_prev, n_steps=n_steps)
            nle.use_fixed_shape_spline = True
            lp_fixed = nle.transition_log_prob(x_next, theta=theta, x_prev=x_prev, n_steps=n_steps)
        torch.testing.assert_close(lp_fixed, lp_stock, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
