"""Tests for burn-in adaptation lifecycle and MCMC improvements on SSDESampler / ExactOUSSDESampler."""

import unittest

import numpy as np
import torch

from fnle_ssde.dynamics import ExactTransitionOUDynamics
from fnle_ssde.ou_sampler import ExactOUSSDESampler
from fnle_ssde.sampler import SSDESampler, _WelfordDiagonal, _robbins_monro_log_step_update


def _make_small_ou_sampler(**kwargs):
    torch.manual_seed(0)
    t_obs = torch.linspace(0.0, 10.0, 11, dtype=torch.float64)
    x_obs = torch.randn(11, 2, dtype=torch.float32) * 0.1
    q = torch.tensor([[-0.1, 0.1], [0.1, -0.1]], dtype=torch.float32)
    dyn = ExactTransitionOUDynamics(dt=0.01)
    dyn.x_dim = 2
    defaults = dict(
        dynamics=dyn,
        dtype=torch.float32,
        time_dtype=torch.float64,
        switching_parameter_mask=torch.tensor([False, True, False]),
        seed=0,
        omega_scale=3.0,
        y_mh_config=dict(method="nuts", max_tree_depth=2, step_size=0.01),
        theta_mh_config=dict(method="nuts", max_tree_depth=2, step_size=0.01),
    )
    defaults.update(kwargs)
    sampler = ExactOUSSDESampler(q, x_obs, t_obs, float(t_obs[-1]), **defaults)
    init_theta = torch.tensor([[np.log(0.15), -1.0, np.log(0.05)],
                               [np.log(0.15), 1.0, np.log(0.05)]], dtype=torch.float32)
    sampler.initialize(initial_theta=init_theta, initial_regime_probs=torch.tensor([0.5, 0.5]))
    return sampler


class TestMCMCImprovements(unittest.TestCase):
    def test_welford_diagonal_and_robbins_monro(self):
        w = _WelfordDiagonal(3, init_scale=0.05)
        self.assertTrue(np.allclose(w.scale(), 0.05))
        rng = np.random.default_rng(0)
        for _ in range(200):
            w.update(rng.normal(scale=[0.1, 0.5, 2.0]))
        s = w.scale()
        self.assertTrue(s[0] < s[1] < s[2])

        lp = np.log(0.3)
        lp_up = _robbins_monro_log_step_update(lp, 0.9, 0.574, 0)
        lp_dn = _robbins_monro_log_step_update(lp, 0.1, 0.574, 0)
        self.assertTrue(lp_up > lp > lp_dn)

    def test_warmup_lifecycle_freezes_after_burn_in(self):
        sampler = _make_small_ou_sampler(warmup_sweeps=3)
        self.assertTrue(sampler.is_adapting)
        infos = [sampler.one_sweep() for _ in range(5)]
        # Sweep indices 0, 1, 2 adapt; at end of sweep 2 adaptation freezes permanently.
        self.assertEqual([info["adaptation_frozen"] for info in infos], [False, False, False, True, True])
        self.assertFalse(sampler.is_adapting)

        # Default warmup_sweeps=0 keeps adaptation frozen immediately (legacy compatible)
        legacy = _make_small_ou_sampler()
        self.assertFalse(legacy.is_adapting)
        info = legacy.one_sweep()
        self.assertTrue(info["adaptation_frozen"])

    def test_theta_preconditioned_mala_adapts_then_freezes(self):
        sampler = _make_small_ou_sampler(
            warmup_sweeps=5,
            theta_mh_config=dict(
                method="mala",
                precondition="diagonal",
                adapt_step_size=True,
                target_accept=0.574,
                scale_warmup_start=1,
            ),
        )
        steps = []
        for _ in range(8):
            info = sampler.one_sweep()
            steps.append(info["theta_mh"]["step_size"])
        self.assertEqual(info["theta_mh"]["method"], "mala")
        self.assertEqual(info["theta_mh"]["precondition"], "diagonal")
        # Step size must be strictly frozen after warmup_sweeps=5
        self.assertEqual(steps[5], steps[6])
        self.assertEqual(steps[6], steps[7])
        self.assertIsNotNone(sampler._theta_mala_frozen_scale)
        self.assertIsNotNone(sampler._theta_mala_frozen_eps)

    def test_theta_nuts_default_external_rm_adapts_then_freezes(self):
        # Default theta_mh_config uses NUTS with burn-in external Robbins-Monro adaptation
        sampler = _make_small_ou_sampler(
            warmup_sweeps=5,
            theta_mh_config=dict(method="nuts", max_tree_depth=2, step_size=0.05),
        )
        self.assertTrue(sampler.theta_mh_config["adapt_step_size"])
        self.assertAlmostEqual(sampler.theta_mh_config["target_accept"], 0.8)
        steps = []
        adapt_flags = []
        for _ in range(8):
            info = sampler.one_sweep()
            steps.append(info["theta_mh"]["step_size"])
            adapt_flags.append(info["theta_mh"]["adapt_step_size"])
        self.assertEqual(adapt_flags, [True, True, True, True, True, False, False, False])
        # Step size must evolve during burn-in and be strictly frozen after warmup_sweeps=5
        self.assertNotEqual(steps[0], steps[4])
        self.assertEqual(steps[5], steps[6])
        self.assertEqual(steps[6], steps[7])

        # With warmup_sweeps=0, default theta NUTS stays fixed (legacy compatible)
        legacy = _make_small_ou_sampler(
            warmup_sweeps=0,
            theta_mh_config=dict(method="nuts", max_tree_depth=2, step_size=0.05),
        )
        legacy_steps = [legacy.one_sweep()["theta_mh"]["step_size"] for _ in range(3)]
        self.assertEqual(legacy_steps, [0.05, 0.05, 0.05])

    def test_jump_time_shift_mh_moves_jumps_and_freezes(self):
        sampler = _make_small_ou_sampler(
            warmup_sweeps=4,
            jump_shift_config=dict(enabled=True, num_steps=3, adapt_step_size=True),
        )
        # Seed a true jump near t=5.0
        sampler.T_true_list[0] = torch.tensor([4.85], dtype=torch.float64)
        sampler.z_true_list[0] = torch.tensor([0, 1], dtype=torch.long)
        sds = []
        attempted_total = 0
        for _ in range(7):
            info = sampler.one_sweep()
            js = info["jump_shift"][0]
            self.assertTrue(js["enabled"])
            sds.append(js["step_size"])
            attempted_total += js["attempted"]
        self.assertGreater(attempted_total, 0)
        self.assertEqual(sds[4], sds[5])
        self.assertEqual(sds[5], sds[6])
        self.assertIsNotNone(sampler._jump_shift_frozen_sd[0])

    def test_y_local_curvature_mala_adapts_then_freezes(self):
        sampler = _make_small_ou_sampler(
            warmup_sweeps=4,
            y_mh_config=dict(
                method="mala",
                precondition="local_curvature",
                num_steps=5,
                adapt_step_size=True,
                target_accept=0.574,
            ),
        )
        steps = []
        for _ in range(7):
            info = sampler.one_sweep()
            ym = info["y_mh"][0]
            self.assertEqual(ym["method"], "mala")
            self.assertEqual(ym["precondition"], "local_curvature")
            self.assertEqual(ym["num_steps"], 5)
            steps.append(ym["step_size"])
        self.assertEqual(steps[4], steps[5])
        self.assertEqual(steps[5], steps[6])
        self.assertIsNotNone(sampler._y_mala_frozen_eps[0])

    def test_guided_sir_and_full_combined_extensions_on_ssde_sampler(self):
        torch.manual_seed(1)
        d = 6
        t_obs = torch.linspace(0.0, 10.0, 11, dtype=torch.float64)
        x_obs = torch.randn(11, d, dtype=torch.float32) * 0.1
        q = torch.tensor([[-0.2, 0.2], [0.2, -0.2]], dtype=torch.float32)
        dyn = ExactTransitionOUDynamics(dt=0.01)
        dyn.x_dim = d
        sampler = SSDESampler(
            q, x_obs, t_obs, float(t_obs[-1]),
            dynamics=dyn,
            transition_log_prob_fn=dyn.transition_log_prob,
            transition_sample_fn=dyn.sample_transition,
            dtype=torch.float32,
            time_dtype=torch.float64,
            switching_parameter_mask=torch.tensor([False, True, False]),
            seed=1,
            omega_scale=3.0,
            warmup_sweeps=5,
            y_mh_config=dict(method="mala", precondition="local_curvature", num_steps=5, adapt_step_size=True),
            theta_mh_config=dict(method="mala", precondition="diagonal", adapt_step_size=True, scale_warmup_start=1),
            jump_shift_config=dict(enabled=True, num_steps=2, adapt_step_size=True),
            sir_config=dict(num_particles=20, use_t_pseudo_in_sir=False, proposal="guided_bridge"),
        )
        init_theta = torch.tensor([[np.log(0.15), -1.0, np.log(0.05)],
                                   [np.log(0.15), 1.0, np.log(0.05)]], dtype=torch.float32)
        sampler.initialize(initial_theta=init_theta, initial_regime_probs=torch.tensor([0.5, 0.5]))
        sampler.T_true_list[0] = torch.tensor([5.2], dtype=torch.float64)
        sampler.z_true_list[0] = torch.tensor([0, 1], dtype=torch.long)

        ess_vals = []
        for _ in range(8):
            info = sampler.one_sweep()
            if not np.isnan(info["sir_mean_ess"]):
                ess_vals.append(info["sir_mean_ess"])
        self.assertTrue(info["adaptation_frozen"])
        self.assertGreater(len(ess_vals), 0)
        # Guided SIR with 20 particles on D=6 should retain high ESS (no degeneracy to 1)
        self.assertGreater(float(np.mean(ess_vals)), 10.0)


if __name__ == "__main__":
    unittest.main()
