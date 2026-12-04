"""Unit tests for modular FNLE improvements."""

import unittest

import torch
from sbi.inference import SNLE
from sbi.neural_nets.factory import likelihood_nn

from fnle_ssde.dynamics import LotkaVolterraDynamics, OUDynamics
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

    def test_vectorized_log_continuous_generation_shapes_and_bounds(self):
        torch.manual_seed(0)
        dyn = LotkaVolterraDynamics(dt=0.01, device="cpu", state_upper_bound=1e4)
        prior = torch.distributions.Independent(
            torch.distributions.Uniform(
                torch.tensor([0.4, 0.3, 0.4, 0.2, 0.05, 0.05]).log(),
                torch.tensor([1.1, 1.0, 0.9, 0.8, 0.2, 0.2]).log(),
            ),
            1,
        )
        nle = NLEEstimator(dyn, sampling_dist=prior, device="cpu", target_type="scaled_dx")
        nle.conditions_on_n_steps = True
        x_ref = torch.linspace(0.9, 1.5, 20).unsqueeze(-1).repeat(1, 2)
        xt, ctx = nle.generate_training_data(
            n_params=256,
            x_ref=x_ref,
            ref_noize=0.05,
            max_n_steps=100,
            samples_per_theta=1,
            step_sampling="log_continuous",
            vectorized=True,
            vectorized_batch_size=128,
        )
        self.assertEqual(xt.shape, (256, 2))
        self.assertEqual(ctx.shape, (256, 6 + 2 + 1))
        self.assertTrue(torch.isfinite(xt).all())
        self.assertTrue(torch.isfinite(ctx).all())
        steps = ctx[:, -1]
        self.assertGreaterEqual(float(steps.min()), 1.0)
        self.assertLessEqual(float(steps.max()), 100.0)
        # Log-continuous must produce non-integer fractional step counts
        self.assertTrue(torch.any((steps - steps.floor()) > 1e-3))


if __name__ == "__main__":
    unittest.main()
