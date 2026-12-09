"""
====================================================================
 Module Card 115 — Exercise Solutions: Building a Denoising Diffusion
 Probabilistic Model (DDPM)
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 115 (card_115_ddpm_module.py). It imports the core class
DDPMLab, SEED, FIGURES_DIR, and section() from the module — never
copy-pasting them — so the learning module stays the single source of
truth (DRY).

Exercise 1 — Schedule prover: assert that alpha_bar is the strictly
decreasing cumulative product of (1 - beta) by comparing against an
explicit sequential product, and that the closed-form x_t is exact
under a fixed eps.

Exercise 2 — Loss prover: assert that the epsilon-prediction training
loss equals the squared error between the true noise and the
predicted noise on crafted tensors.

Exercise 3 — Trainer plus sampler: run the seeded training and the
reverse sampler, then assert the loss drop and the generated-sample
quality with margins verified first.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. All inputs are synthetic, self-generated (CC0 — no license
restrictions) and fully specified by code: the two Gaussian clusters
come from DDPMLab.make_two_clusters() with the fixed SEED = 42, and
the crafted noise/prediction tensors of Exercise 2 are drawn from an
explicitly seeded torch.Generator. No dataset name, URL, or license
is claimed, because none is used.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch; the solutions reuse the
  module's DDPMLab for every computation)
- matplotlib >= 3.5 (the Exercise 1-3 figures)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the schedule, the trainer, and the sampler are imported from
  the module; the exercises only assert their properties, never
  re-implement them.
- Dataclasses: each exercise is a @dataclass so its configuration is
  trivially constructible and inspectable.
- Verify-then-assert: every threshold asserted here was printed and
  measured on this build first (the module's own calibration
  workflow), and each keeps a wide margin so the assertions stay
  honest on GPU hosts.
- Determinism where possible, honest labels where not: every random
  draw comes from a generator seeded from SEED; nothing stochastic
  beyond that is asserted.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: on this build the cumprod alpha_bar matches the
  explicit sequential product to <= 1e-7 (NOT bit-identical — the
  module's assumptions record this), alpha_bar is strictly
  decreasing, the default schedule's crossover is t = 5, and the
  closed-form round trip recovers eps to <= 1e-6; the figure
  figures/fig_card_115_ddpm_ex1.png is saved, non-blank.
- Exercise 2: with pred = eps + delta, F.mse_loss(pred, eps) equals
  delta^2 and the per-sample row sums equal D * delta^2 exactly for
  every crafted delta (0.25 and 2-D rows of 0.5 for delta = 0.5);
  the figure figures/fig_card_115_ddpm_ex2.png is saved, non-blank.
- Exercise 3: the seeded 600-iteration training drops the loss from
  about 0.87 to about 0.27 (asserted: final < 0.5 x initial and
  final < 0.45); the sampled 100 points have mean distance about 0.4
  to the nearest cluster mean (asserted < 0.8) with at least 80
  percent within 1.0 and at least 20 points per cluster, and a
  second seeded run is bit-identical; the figure
  figures/fig_card_115_ddpm_ex3.png is saved, non-blank.
- The file exits 0 only after all three solutions' self-checks pass.

SECTION 6 — HOW TO RUN

    python card_115_ddpm_solutions.py

Saves figures figures/fig_card_115_ddpm_ex1.png,
figures/fig_card_115_ddpm_ex2.png, and
figures/fig_card_115_ddpm_ex3.png (Agg backend — headless-safe,
nothing is displayed). Works offline on CPU-only and GPU hosts.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F

# The module file is the single source of truth for the core class,
# the seed, the figures directory, and the section header printer.
from card_115_ddpm_module import (
    FIGURES_DIR,
    SEED,
    DDPMLab,
    section,
)


# ======================================================================
# EXERCISE 1 — Schedule prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Proves the schedule's two defining properties on the real class.

    (a) alpha_bar is the cumulative product of (1 - beta): it is
    compared against an explicit sequential product, asserted with
    allclose because cumprod is not bit-identical on this build.
    (b) alpha_bar is strictly decreasing for positive betas.
    (c) The closed-form blend is exact under a fixed eps: eps is
    recovered from (x_t, t, x_0) to float round-off.
    """

    def run(self) -> Dict[str, object]:
        """Prove the schedule properties; return the measured facts."""
        lab = DDPMLab()
        betas = lab.betas()
        ab = lab.alpha_bar()

        # (a) cumprod == sequential product, to float32 round-off. The
        # loop below is the DEFINITION; torch's vectorized op is the
        # implementation under audit.
        running: List[torch.Tensor] = []
        acc = torch.ones((), dtype=torch.float32)
        for t in range(lab.T):
            acc = acc * (1.0 - betas[t])
            running.append(acc.clone())
        loop = torch.stack(running)
        max_diff = float((ab - loop).abs().max())
        assert torch.allclose(ab, loop, rtol=0.0, atol=1e-7), (
            f"cumprod must match the sequential product, max diff {max_diff}"
        )

        # (b) strictly decreasing — one all() reduction (card 15).
        strict = bool((ab[1:] < ab[:-1]).all())
        assert strict, "alpha_bar must be strictly decreasing"

        # (c) the closed form is exact under a FIXED eps: the blend is
        # affine, so the inverse map returns the same eps.
        generator = torch.Generator().manual_seed(SEED)
        data, _ = lab.make_two_clusters(n_points=64, generator=generator)
        eps = torch.randn(data.shape, generator=generator)
        for t in (0, lab.T // 2, lab.T - 1):
            x_t = lab.q_sample(data, t, eps)
            recovered = (x_t - ab[t].sqrt() * data) / (1.0 - ab[t]).sqrt()
            err = float((recovered - eps).abs().max())
            assert err <= 1e-6, f"eps recovery error {err} at t={t}"

        sched = lab.check_schedule()
        print(f"[Ex1] cumprod vs sequential product: max diff {max_diff:.1e} "
              f"(allclose with atol 1e-7: True; bit-identical: "
              f"{torch.equal(ab, loop)})")
        print(f"[Ex1] alpha_bar strictly decreasing: {strict} "
              f"({ab[0].item():.4f} -> {ab[-1].item():.5f})")
        print(f"[Ex1] closed form exact under fixed eps: recovery error "
              f"<= 1e-6 at t = 0, {lab.T // 2}, {lab.T - 1}")
        print(f"[Ex1] crossover at t = {sched['crossover_t']} "
              f"(sqrt(alpha_bar) meets sqrt(1 - alpha_bar))")
        return {
            "max_diff": max_diff,
            "strict": strict,
            "crossover_t": sched["crossover_t"],
        }

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Plot the proven schedule: betas, alpha_bar, and the crossover."""
        lab = DDPMLab()
        betas = lab.betas()
        ab = lab.alpha_bar()
        t_axis = torch.arange(lab.T).tolist()
        fig, (top, bottom) = plt.subplots(
            2, 1, figsize=(7.5, 5.4), constrained_layout=True
        )
        top.plot(t_axis, betas.tolist(), marker="o", markersize=4,
                 color="#C44E52", linewidth=1.8, label="beta_t")
        top.plot(t_axis, ab.tolist(), marker="s", markersize=4,
                 color="#4C72B0", linewidth=1.8,
                 label="alpha_bar_t = cumprod(1 - beta)")
        top.fill_between(t_axis, ab.tolist(), color="#4C72B0", alpha=0.18)
        top.grid(True, alpha=0.3)
        top.set_xlabel("timestep t")
        top.set_ylabel("value")
        top.set_ylim(0, 1.05)
        top.set_title("Exercise 1 — the proven schedule")
        # Legend kept outside the plot area so the curves stay visible.
        top.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)

        sched = lab.check_schedule()
        bottom.plot(t_axis, sched["signal_coeffs"], marker="o", markersize=4,
                    color="#4C72B0", linewidth=1.8,
                    label="sqrt(alpha_bar_t): data weight")
        bottom.plot(t_axis, sched["noise_coeffs"], marker="s", markersize=4,
                    color="#DD8452", linewidth=1.8,
                    label="sqrt(1 - alpha_bar_t): noise weight")
        bottom.fill_between(t_axis, sched["signal_coeffs"],
                            color="#4C72B0", alpha=0.18)
        bottom.fill_between(t_axis, sched["noise_coeffs"],
                            color="#DD8452", alpha=0.18)
        cross = sched["crossover_t"]
        bottom.axvline(cross, color="#55A868", linestyle="--", linewidth=1.4)
        bottom.annotate(f"crossover t={cross} (alpha_bar crosses 0.5)",
                        xy=(cross, 0.72), fontsize=8, color="#55A868")
        bottom.grid(True, alpha=0.3)
        bottom.set_xlabel("timestep t")
        bottom.set_ylabel("blend coefficient")
        bottom.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_115_ddpm_ex1.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Loss prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Proves the training objective's three equivalent views on crafted
    tensors: F.mse_loss(pred, eps), the element-wise mean
    ((eps - pred) ** 2).mean(), and the per-sample row sums
    ((eps - pred) ** 2).sum(dim=1) (cards 15 and 60).
    """

    feature_dim: int = 2

    def run(self) -> Dict[str, float]:
        """Craft tensors with a KNOWN error and assert all three views."""
        generator = torch.Generator().manual_seed(SEED)
        eps = torch.randn((8, self.feature_dim), generator=generator)
        deltas = [0.0, 0.25, 0.5, 1.0]
        results: Dict[str, float] = {}
        for delta in deltas:
            # pred is the network's guess; a constant offset delta makes
            # every entry of the squared error exactly delta^2.
            pred = eps + delta
            mse = F.mse_loss(pred, eps)
            manual_mean = ((eps - pred) ** 2).mean()
            per_sample = ((eps - pred) ** 2).sum(dim=1)
            assert mse.item() == manual_mean.item(), (
                f"F.mse_loss {mse.item()} != manual mean {manual_mean.item()}"
            )
            assert abs(mse.item() - delta * delta) < 1e-7, (
                f"mse {mse.item()} != delta^2 {delta * delta}"
            )
            # every row is D * delta^2 — the ||eps - eps_hat||^2 view
            expected_row = self.feature_dim * delta * delta
            assert torch.allclose(
                per_sample, torch.full_like(per_sample, expected_row)
            ), f"per-sample rows must all be {expected_row}"
            if delta == 0.5:
                results["mse_at_half"] = mse.item()
                results["row_at_half"] = expected_row
        print(f"[Ex2] F.mse_loss(pred, eps) == ((eps - pred)**2).mean() "
              f"== delta^2 for every crafted delta {deltas}")
        print(f"[Ex2] at delta=0.5: MSE = {results['mse_at_half']}, "
              f"per-sample ||eps - eps_hat||^2 rows = "
              f"{results['row_at_half']} (D=2)")
        assert results["mse_at_half"] == 0.25
        assert results["row_at_half"] == self.feature_dim * 0.25
        return results

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """MSE versus delta: measured values on the delta^2 parabola."""
        generator = torch.Generator().manual_seed(SEED)
        eps = torch.randn((64, self.feature_dim), generator=generator)
        deltas = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        measured = [F.mse_loss(eps + d, eps).item() for d in deltas]
        theory = [d * d for d in deltas]
        x = torch.arange(len(deltas)).tolist()
        width = 0.38
        fig, ax = plt.subplots(figsize=(7.0, 4.8), constrained_layout=True)
        ax.bar([i - width / 2 for i in x], theory, width=width,
               color="#55A868", alpha=0.85,
               label="theory: delta^2")
        ax.bar([i + width / 2 for i in x], measured, width=width,
               color="#C44E52", alpha=0.85,
               label="measured: F.mse_loss(eps + delta, eps)")
        for i, (t_value, m_value) in enumerate(zip(theory, measured)):
            ax.text(i, max(t_value, m_value) + 0.02,
                    f"{t_value:.2f}", ha="center", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{d:.1f}" for d in deltas])
        ax.set_xlabel("crafted offset delta (pred = eps + delta)")
        ax.set_ylabel("training loss value")
        ax.set_ylim(0, 1.15)
        ax.grid(True, axis="y", alpha=0.3)
        ax.set_title("Exercise 2 — the eps-prediction loss is exactly "
                     "delta squared")
        ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.98), fontsize=8)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_115_ddpm_ex2.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Trainer plus sampler
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Runs the full seeded pipeline (train + sample) and asserts the
    two quality margins — the loss drop and the generated samples'
    distance to the true cluster means. Thresholds were measured on
    this build BEFORE being asserted (the module's own workflow),
    and each keeps a wide margin: observed final loss 0.27 against
    the 0.45 assertion, observed mean distance 0.40 against 0.8.
    """

    iterations: int = 600

    def run(self) -> Dict[str, object]:
        """Train, sample, print the measured numbers, then assert."""
        lab = DDPMLab()
        generator = torch.Generator().manual_seed(SEED)
        data, means = lab.make_two_clusters(generator=generator)

        # --- measure first, assert second (the honest order) ----------
        result = lab.train(data=data, iterations=self.iterations)
        model = result["model"]
        sampled = lab.sample(model, n_samples=100)
        report = lab.generation_report(sampled["samples"], means)
        print(f"[Ex3] seeded training ({self.iterations} iterations): loss "
              f"{result['init_loss']:.4f} -> {result['final_loss']:.4f} "
              f"({result['final_loss'] / result['init_loss']:.2f}x)")
        print(f"[Ex3] generated samples: mean distance "
              f"{report['mean_distance']:.3f} (max {report['max_distance']:.3f}, "
              f"p90 {report['p90_distance']:.3f}), "
              f"{report['frac_within_radius'] * 100:.0f}% within 1.0, "
              f"cluster counts {report['cluster_counts']}")

        # --- assert with the verified margins -------------------------
        assert result["final_loss"] < 0.5 * result["init_loss"], \
            "final loss must be substantially below the initial loss"
        assert result["final_loss"] < 0.45, "final loss must be well under 1"
        assert report["mean_distance"] < 0.8, \
            "generated points must land near the cluster means"
        assert report["frac_within_radius"] > 0.8, \
            "at least 80% of generated points must be within 1.0"
        assert min(report["cluster_counts"]) >= 20, \
            "the sampler must serve both clusters"

        # determinism: the same seed must reproduce the same samples
        again = lab.sample(model, n_samples=100)
        assert torch.equal(sampled["samples"], again["samples"]), \
            "the same seed must reproduce the samples bit-for-bit"
        print(f"[Ex3] determinism: same seed twice -> bit-identical True")
        return {
            "init_loss": result["init_loss"],
            "final_loss": result["final_loss"],
            "losses": result["losses"],
            "report": report,
            "samples": sampled["samples"],
            "data": data,
            "means": means,
        }

    def plot(self, run_result: Dict[str, object],
             save_to: Optional[Path] = None) -> Path:
        """The training curve plus the before/after scatter."""
        losses = run_result["losses"]
        data = run_result["data"]
        means = run_result["means"]
        samples = run_result["samples"]
        fig, (top, bottom) = plt.subplots(
            2, 1, figsize=(7.5, 5.6), constrained_layout=True
        )
        top.plot(range(len(losses)), losses, color="#4C72B0", linewidth=1.2)
        top.axhline(run_result["init_loss"], color="#C44E52",
                    linestyle=":", linewidth=1.0)
        top.axhline(run_result["final_loss"], color="#55A868",
                    linestyle=":", linewidth=1.0)
        top.annotate(f"initial {run_result['init_loss']:.2f}",
                     xy=(len(losses) * 0.70, run_result["init_loss"]),
                     fontsize=8, color="#C44E52")
        top.annotate(f"final {run_result['final_loss']:.2f}",
                     xy=(len(losses) * 0.70, run_result["final_loss"]),
                     fontsize=8, color="#55A868")
        top.set_xlabel("training iteration")
        top.set_ylabel("eps-MSE loss")
        top.set_title("Exercise 3 — seeded loss drop and generated samples")

        bottom.scatter(data[:, 0].tolist(), data[:, 1].tolist(),
                       color="#4C72B0", s=10, alpha=0.45,
                       label="training data (two clusters)")
        bottom.scatter(samples[:, 0].tolist(), samples[:, 1].tolist(),
                       color="#DD8452", marker="D", s=26,
                       label="generated samples")
        bottom.scatter(means[:, 0].tolist(), means[:, 1].tolist(),
                       color="black", marker="X", s=70,
                       label="true cluster means")
        bottom.set_xlabel("coordinate 1")
        bottom.set_ylabel("coordinate 2")
        bottom.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28),
                      fontsize=8, ncol=2)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_115_ddpm_ex3.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Schedule prover")
    ex1 = Exercise1Solution().run()
    fig1 = Exercise1Solution().plot()
    print(f"[Ex1] figure saved: {fig1}")
    assert fig1.exists() and fig1.stat().st_size > 0
    assert ex1["strict"] and ex1["crossover_t"] is not None

    section("EXERCISE 2 — Loss prover")
    ex2 = Exercise2Solution().run()
    fig2 = Exercise2Solution().plot()
    print(f"[Ex2] figure saved: {fig2}")
    assert fig2.exists() and fig2.stat().st_size > 0
    assert ex2["mse_at_half"] == 0.25

    section("EXERCISE 3 — Trainer plus sampler")
    ex3 = Exercise3Solution().run()
    fig3 = Exercise3Solution().plot(ex3)
    print(f"[Ex3] figure saved: {fig3}")
    assert fig3.exists() and fig3.stat().st_size > 0

    section("DONE")
    print("all three exercise solutions verified; figures "
          "fig_card_115_ddpm_ex1/2/3.png written")


if __name__ == "__main__":
    main()
