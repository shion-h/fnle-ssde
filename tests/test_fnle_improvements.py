"""Unit tests for modular FNLE improvements."""

import tempfile
import unittest
from pathlib import Path

import torch
from sbi.inference import SNLE
from sbi.neural_nets.factory import likelihood_nn

from fnle_ssde.dynamics import LotkaVolterraDynamics, OUDynamics
from fnle_ssde.nle import NLEEstimator
from fnle_ssde.rescaling import TimeRescaler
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
            generation_batch_size=128,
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

        # Every transition draws an independent theta even when samples_per_theta > 1
        # and generation_batch_size does not divide samples_per_theta.
        xt_m, ctx_m = nle.generate_training_data(
            n_params=11,
            x_ref=x_ref,
            ref_noize=0.05,
            max_n_steps=20,
            samples_per_theta=3,
            step_sampling="log_continuous",
            generation_batch_size=10,
        )
        self.assertEqual(xt_m.shape, (33, 2))
        thetas = ctx_m[:, :6]
        self.assertEqual(torch.unique(thetas, dim=0).shape[0], 33)

    def test_exact_transition_ou_uses_analytic_batch_transition(self):
        from fnle_ssde.dynamics import ExactTransitionOUDynamics

        torch.manual_seed(0)
        dyn = ExactTransitionOUDynamics(dt=0.01, device="cpu")
        called = {"count": 0}
        orig_sample = dyn.sample_transition

        def wrapped_sample(theta, y_prev, delta, *, generator=None):
            called["count"] += 1
            return orig_sample(theta, y_prev, delta, generator=generator)

        dyn.sample_transition = wrapped_sample
        nle = NLEEstimator(dyn, device="cpu", target_type="scaled_dx")
        nle.conditions_on_n_steps = True
        x_ref = torch.linspace(-0.5, 0.5, 10).unsqueeze(-1)
        xt, ctx = nle.generate_training_data(
            n_params=100,
            x_ref=x_ref,
            ref_noize=0.1,
            max_n_steps=50,
            samples_per_theta=1,
            step_sampling="log_continuous",
            generation_batch_size=64,
        )
        self.assertEqual(xt.shape, (100, 1))
        self.assertEqual(ctx.shape, (100, 3 + 1 + 1))
        self.assertEqual(called["count"], 2)  # 64 + 36 -> 2 chunks
        self.assertTrue(torch.isfinite(xt).all())

    def test_asinh_target_transform_jacobian_and_save_load(self):
        torch.manual_seed(0)
        dyn = LotkaVolterraDynamics(dt=0.01, device="cpu", state_upper_bound=1e4)
        nle = NLEEstimator(
            dyn, device="cpu", target_type="scaled_dx",
            hidden_features=16, num_transforms=2, num_bins=5,
            target_transform="asinh",
        )
        nle.target_transform_center = torch.tensor([0.2, -0.4], dtype=torch.float64)
        nle.target_transform_scale = torch.tensor([1.3, 0.7], dtype=torch.float64)
        r = torch.tensor([[3.5, -6.2], [0.1, 0.2]], dtype=torch.float64, requires_grad=True)
        u = nle._apply_target_transform(r)
        torch.testing.assert_close(nle._invert_target_transform(u), r, rtol=1e-10, atol=1e-10)
        exact_jac = nle._target_transform_log_abs_det_jacobian(r)
        grads = torch.stack(
            [torch.autograd.grad(u[:, i].sum(), r, retain_graph=True)[0][:, i] for i in range(2)],
            dim=-1,
        )
        torch.testing.assert_close(exact_jac, grads.abs().log().sum(dim=-1), rtol=1e-10, atol=1e-10)

        # End-to-end tiny train + save/load roundtrip
        prior = torch.distributions.Independent(
            torch.distributions.Uniform(
                torch.tensor([0.4, 0.3, 0.4, 0.2, 0.05, 0.05]).log(),
                torch.tensor([1.1, 1.0, 0.9, 0.8, 0.2, 0.2]).log(),
            ),
            1,
        )
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "asinh_model.pt"
            nle_tr = NLEEstimator(
                dyn, sampling_dist=prior, device="cpu", model_cache_path=ckpt,
                target_type="scaled_dx", hidden_features=16, num_transforms=2, num_bins=5,
                target_transform="asinh",
            )
            x_ref = torch.linspace(0.9, 1.5, 10).unsqueeze(-1).repeat(1, 2)
            nle_tr.train(
                x_ref=x_ref, n_params=64, ref_noize=0.05, max_n_steps=20,
                samples_per_theta=1, batch_size=32, lr=1e-3, epochs=2,
                step_sampling="log_continuous",
            )
            reloaded = NLEEstimator(dyn, device="cpu", model_cache_path=ckpt)
            self.assertEqual(reloaded.target_transform, "asinh")
            x_prev = torch.ones(4, 2)
            x_next = torch.ones(4, 2) * 1.1
            theta = prior.sample((4,))
            n_steps = torch.ones(4) * 5.0
            with torch.no_grad():
                lp1 = nle_tr.transition_log_prob(x_next, theta=theta, x_prev=x_prev, n_steps=n_steps)
                lp2 = reloaded.transition_log_prob(x_next, theta=theta, x_prev=x_prev, n_steps=n_steps)
                samp = reloaded.sample_transition(theta=theta, x_prev=x_prev, n_steps=n_steps)
            torch.testing.assert_close(lp1, lp2, rtol=1e-6, atol=1e-6)
            self.assertTrue(torch.isfinite(samp).all())

    def test_lr_halving_and_trailing_weight_averaging(self):
        torch.manual_seed(0)
        dyn = OUDynamics(dt=0.01, device="cpu")
        nle = NLEEstimator(
            dyn, device="cpu", target_type="scaled_dx",
            hidden_features=16, num_transforms=2, num_bins=5,
        )
        x_ref = torch.linspace(-0.5, 0.5, 10).unsqueeze(-1)
        nle.train(
            x_ref=x_ref, n_params=64, ref_noize=0.1, max_n_steps=20,
            samples_per_theta=1, batch_size=32, lr=1e-3, epochs=4,
            stop_after_epochs=10, step_sampling="log_continuous",
            halve_lr_every=2,
            checkpoint_selection="average_last", average_last_k=2,
        )
        # Epochs 2 and 4 halve the LR -> 1e-3 * 0.25 = 2.5e-4
        self.assertAlmostEqual(nle.last_learning_rate, 2.5e-4, places=7)
        x_prev = torch.zeros(4, 1)
        x_next = torch.ones(4, 1) * 0.1
        theta = torch.zeros(4, 3)
        n_steps = torch.ones(4) * 5.0
        with torch.no_grad():
            lp = nle.transition_log_prob(x_next, theta=theta, x_prev=x_prev, n_steps=n_steps)
        self.assertTrue(torch.isfinite(lp).all())

    def test_time_rescaler_multi_series_and_scale_invariance(self):
        rng = torch.Generator().manual_seed(7)
        base_series = []
        for _ in range(3):
            dts = 0.2 + 0.6 * torch.rand(20, generator=rng)
            base_series.append(torch.cat((torch.zeros(1), dts.cumsum(0))))

        rescaler_1x = TimeRescaler.from_observation_times(base_series, target_interval=0.5)
        rescaled_1x = [rescaler_1x.rescale_times(t) for t in base_series]

        # Test physical time scaled by 0.01x and 100x
        for factor in (0.01, 100.0):
            scaled_series = [t * factor for t in base_series]
            rescaler = TimeRescaler.from_observation_times(scaled_series, target_interval=0.5)
            self.assertAlmostEqual(rescaler.scale / rescaler_1x.scale, factor, places=5)
            for t_s, t_ref in zip(scaled_series, rescaled_1x, strict=True):
                torch.testing.assert_close(rescaler.rescale_times(t_s), t_ref, rtol=1e-5, atol=1e-5)

        # Roundtrip parameter conversion (LV: 4 drift, 2 diffusion)
        phys = torch.tensor([[0.8, 0.5, 0.7, 0.4, 0.1, 0.15]])
        rescaled_th = rescaler_1x.physical_to_rescaled_theta(
            phys, drift_indices=(0, 1, 2, 3), diffusion_indices=(4, 5)
        )
        recovered = rescaler_1x.rescaled_to_physical_theta(
            rescaled_th, drift_indices=(0, 1, 2, 3), diffusion_indices=(4, 5)
        )
        torch.testing.assert_close(recovered, phys, rtol=1e-6, atol=1e-6)
        self.assertGreaterEqual(rescaler_1x.recommended_max_n_steps(0.01), 1)

    def test_ref_noise_per_dim_and_std_scaling(self):
        from fnle_ssde.dynamics import ReparametrizedGeneExpressionCLEDynamics

        dyn = ReparametrizedGeneExpressionCLEDynamics(dt=0.01, device="cpu", state_upper_bound=1e4)
        low = torch.tensor([50.0, 0.5, 0.001, 0.5, 0.01]).log()
        high = torch.tensor([400.0, 1.5, 0.010, 1.5, 0.10]).log()
        prior = torch.distributions.Independent(torch.distributions.Uniform(low, high), 1)
        nle = NLEEstimator(dyn, sampling_dist=prior, device="cpu", target_type="scaled_dx")

        # Synthetic 2D CLE-scale trajectory: M ~ [100, 260], Y ~ [0.5, 1.3]
        t_obs = torch.linspace(0.0, 1.0, 21)
        x_obs = torch.stack(
            [
                180.0 + 60.0 * torch.sin(2.0 * torch.pi * t_obs),
                0.9 + 0.3 * torch.cos(2.0 * torch.pi * t_obs),
            ],
            dim=-1,
        )
        expected = 0.32 * x_obs.std(dim=0, unbiased=True)
        resolved = nle._resolve_ref_noise(
            0.32,
            reference_states=x_obs,
            ref_noise_scale="std",
            dtype=x_obs.dtype,
            device=x_obs.device,
        )
        torch.testing.assert_close(resolved, expected, rtol=1e-6, atol=1e-6)

        # Direct per-dim vector and validation checks
        vec = nle._resolve_ref_noise(
            [10.0, 0.05],
            reference_states=x_obs,
            ref_noise_scale="absolute",
            dtype=x_obs.dtype,
            device=x_obs.device,
        )
        torch.testing.assert_close(vec, torch.tensor([10.0, 0.05]))
        with self.assertRaises(ValueError):
            nle._resolve_ref_noise(
                [1.0, 2.0, 3.0],
                reference_states=x_obs,
                ref_noise_scale="absolute",
                dtype=x_obs.dtype,
                device=x_obs.device,
            )
        with self.assertRaises(ValueError):
            nle._resolve_ref_noise(
                -0.1,
                reference_states=x_obs,
                ref_noise_scale="std",
                dtype=x_obs.dtype,
                device=x_obs.device,
            )

        # Batch generation works with ref_noise_scale='std'
        torch.manual_seed(0)
        xt_v, ctx_v = nle.generate_training_data(
            n_params=128,
            x_ref=x_obs,
            ref_noize=0.32,
            max_n_steps=5,
            samples_per_theta=1,
            step_sampling="log_continuous",
            ref_noise_scale="std",
        )
        self.assertEqual(xt_v.shape, (128, 2))
        self.assertTrue(torch.isfinite(xt_v).all())
        self.assertTrue(torch.isfinite(ctx_v).all())

        # train() with x_obs + ref_noise_scale='std' saves resolved vector in metadata
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "cle_nle.pt"
            nle_tr = NLEEstimator(
                dyn,
                sampling_dist=prior,
                device="cpu",
                model_cache_path=cache_path,
                target_type="scaled_dx",
                target_transform="asinh",
                num_transforms=2,
                num_bins=5,
                hidden_features=16,
                use_fixed_shape_spline=True,
            )
            ref_times = torch.linspace(0.0, 1.0, 41)
            nle_tr.train(
                obs_times=t_obs,
                x_obs=x_obs,
                reference_times=ref_times,
                n_params=64,
                ref_noize=0.32,
                ref_noise_scale="std",
                max_n_steps=5,
                samples_per_theta=1,
                batch_size=32,
                lr=1e-3,
                epochs=2,
                stop_after_epochs=5,
                step_sampling="log_continuous",
            )
            saved = torch.load(cache_path, map_location="cpu", weights_only=False)
            self.assertEqual(saved["metadata"]["ref_noise_scale"], "std")
            torch.testing.assert_close(
                torch.tensor(saved["metadata"]["ref_noize"]),
                expected,
                rtol=1e-5,
                atol=1e-5,
            )


if __name__ == "__main__":
    unittest.main()
