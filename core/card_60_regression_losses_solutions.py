"""
====================================================================
 Module Card 60 — Exercise Solutions: Regression losses
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

Complete, tested solutions to the three exercises of card 60
(card_60_regression_losses_module.py). The core class
RegressionLossLab, SEED, FIGURES_DIR and section() are imported from
the module — the learning module stays the single source of truth
(DRY).

Exercise 1 — Piecewise prover: build residuals in each regime of a
chosen delta and assert torch's HuberLoss equals the manual formula
0.5*e^2 for |e| <= delta and delta*(|e| - 0.5*delta) beyond, in both
regimes separately.

Exercise 2 — Limit prover: verify first, then assert — Huber with
delta -> 0 does NOT approach L1 on this build (it collapses toward
0, and Huber(delta)/delta -> L1 within tolerance), while a large
delta equals 0.5*MSE within tolerance; contrast SmoothL1Loss whose
beta -> 0 limit IS L1.

Exercise 3 — Gradient auditor: autograd all three losses at the
residuals [-3*delta, -delta, 0, +delta, +3*delta] and assert L1's
+/-1 pattern at the non-zeros (0 exactly at 0), Huber's continuity at
the boundary and |gradient| <= delta everywhere, and MSE = 2e.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. Every input is synthetic and self-generated (CC0): the toy
battery comes from torch.Generator seeded with the fixed SEED = 42
imported from the module, and the regime/limit/gradient batteries
are hard-coded residual vectors identical on every run and host. No
dataset name, URL, or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch)
- matplotlib >= 3.5 (the three exercise figures; Agg backend)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the lab, the seed and the section header come from the
  module via import; each manual reference formula is written once.
- Dataclasses: every exercise is a @dataclass holding its own
  configuration (delta, tolerance, probe grid).
- Verify-then-assert: every claimed limit was verified on this
  build first (see the module's SECTION 3), and the asserted
  tolerances are stated in the code, not hidden.
- Fail fast: each run() asserts its deterministic outcomes so a
  change in torch semantics fails loudly at the right exercise.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: for delta = 1.5 and a battery with residuals inside,
  exactly at, and beyond delta, torch's HuberLoss equals the
  piecewise manual formula elementwise (allclose, atol=1e-7) and
  regime-wise (both the quadratic and the linear mean, atol=1e-7).
  Figure figures/fig_card_60_regression_losses_ex1.png saved,
  non-blank.
- Exercise 2: HuberLoss(delta=1e-6) collapses below 1e-5 while
  Huber(delta)/delta matches L1 within 1e-4; HuberLoss at a large
  delta equals 0.5*MSE within 1e-6; SmoothL1Loss(beta=1e-6) equals
  L1 within 1e-4 (the documented convention contrast). Figure
  figures/fig_card_60_regression_losses_ex2.png saved, non-blank.
- Exercise 3: at [-3d, -d, 0, +d, +3d] with d = 0.7, L1 grads are
  [-1, -1, 0, +1, +1], Huber grads are [-d, -d, 0, +d, +d] with
  |grad| <= d, and MSE grads are 2e — all asserted; Huber's
  continuity at exactly |e| = d is asserted from both sides.
  Figure figures/fig_card_60_regression_losses_ex3.png saved,
  non-blank.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_60_regression_losses_solutions.py

Saves figures/fig_card_60_regression_losses_ex1.png, _ex2.png and
_ex3.png (Agg backend — headless-safe, nothing is displayed).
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

matplotlib.use("Agg")  # headless rendering: figures go to files, not screens
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

# The module file is the single source of truth for the core class,
# the seed and the figures directory — importing beats duplicating.
from card_60_regression_losses_module import (
    FIGURES_DIR,
    SEED,
    RegressionLossLab,
    section,
)


# ======================================================================
# EXERCISE 1 — Piecewise prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """Proves Huber's piecewise formula in BOTH regimes on this build."""

    delta: float = 1.5
    atol: float = 1e-7

    def run(self) -> Dict[str, float]:
        """Assert elementwise and regime-wise equality with the formula."""
        # Residuals: strictly inside, exactly at, and beyond delta, so
        # every branch of the piecewise formula is exercised.
        residuals = torch.tensor(
            [0.0, 0.25, 1.0, 1.5, 1.5000001, 2.0, 5.0, -0.5, -1.5, -4.0]
        )
        pred = residuals.double()          # float64: exactness to 1e-7
        targ = torch.zeros_like(pred)
        delta = self.delta
        abs_e = pred.abs()
        manual = torch.where(
            abs_e <= delta,
            0.5 * pred * pred,                      # quadratic regime
            delta * (abs_e - 0.5 * delta),          # linear regime
        )
        torch_elem = nn.HuberLoss(delta=delta, reduction="none")(
            pred, targ
        )
        assert torch.allclose(torch_elem, manual, atol=self.atol), (
            "HuberLoss must equal the piecewise manual formula elementwise"
        )
        quad_mask = abs_e <= delta
        lin_mask = ~quad_mask
        mse_quad = torch_elem[quad_mask].mean().item()
        man_quad = manual[quad_mask].mean().item()
        mse_lin = torch_elem[lin_mask].mean().item()
        man_lin = manual[lin_mask].mean().item()
        assert abs(mse_quad - man_quad) < self.atol, "quadratic regime mismatch"
        assert abs(mse_lin - man_lin) < self.atol, "linear regime mismatch"
        print(f"[Ex1] delta = {delta}: {int(quad_mask.sum())} residuals in "
              f"the quadratic regime, {int(lin_mask.sum())} in the linear")
        print(f"[Ex1] quadratic regime: torch {mse_quad:.8f} vs manual "
              f"{man_quad:.8f} (atol {self.atol})")
        print(f"[Ex1] linear regime   : torch {mse_lin:.8f} vs manual "
              f"{man_lin:.8f} (atol {self.atol})")
        return {"quad": mse_quad, "quad_manual": man_quad,
                "lin": mse_lin, "lin_manual": man_lin}

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Per-element torch vs manual values across both regimes."""
        residuals = torch.linspace(-4.0, 4.0, 33)
        delta = self.delta
        manual = torch.where(
            residuals.abs() <= delta,
            0.5 * residuals ** 2,
            delta * (residuals.abs() - 0.5 * delta),
        )
        torch_elem = nn.HuberLoss(delta=delta, reduction="none")(
            residuals, torch.zeros_like(residuals)
        )
        fig, ax = plt.subplots(figsize=(7.5, 4.6), constrained_layout=True)
        x = residuals.tolist()
        ax.plot(x, manual.tolist(), "o", color="#2e7d32", ms=7,
                label="manual piecewise formula", zorder=3)
        ax.plot(x, torch_elem.tolist(), "x", color="#1565c0", ms=8,
                label="torch HuberLoss", zorder=4)
        ax.axvspan(-delta, delta, color="#2e7d32", alpha=0.12,
                   label="quadratic zone |e| <= delta")
        ax.set_xlabel("residual e")
        ax.set_ylabel("elementwise loss")
        ax.set_title(f"Exercise 1 — piecewise prover (delta = {delta})")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                  fontsize=8)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_60_regression_losses_ex1.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Limit prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """Proves the delta dial's REAL limits on this build (verified first)."""

    tiny: float = 1e-6
    l1_tol: float = 1e-4
    mse_tol: float = 1e-6

    def run(self) -> Dict[str, float]:
        """Assert the three limit statements with stated tolerances."""
        gen = torch.Generator().manual_seed(SEED)
        targ = 10.0 + torch.rand(16, generator=gen) * 5.0
        pred = targ + 2.0 * torch.randn(16, generator=gen)
        pred[0] = targ[0] + 14.0                    # one heavy outlier
        e_abs_max = (pred - targ).abs().max().item()
        large = e_abs_max * 10.0   # puts EVERY residual in the quadratic zone

        l1 = nn.L1Loss()(pred, targ).item()
        half_mse = 0.5 * nn.MSELoss()(pred, targ).item()
        huber_tiny = nn.HuberLoss(delta=self.tiny)(pred, targ).item()
        huber_tiny_over_delta = huber_tiny / self.tiny
        huber_large = nn.HuberLoss(delta=large)(pred, targ).item()
        smooth_tiny = nn.SmoothL1Loss(beta=self.tiny)(pred, targ).item()

        # 1) delta -> 0 does NOT give L1 on this build: the loss -> 0.
        assert huber_tiny < 1e-5, (
            "HuberLoss(delta->0) must collapse toward 0, not toward L1 "
            "(verified real behavior on this build)"
        )
        # 2) The honest small-delta limit: Huber(delta)/delta -> L1.
        assert abs(huber_tiny_over_delta - l1) < self.l1_tol, (
            "Huber(delta)/delta must converge to L1 within tolerance"
        )
        # 3) delta -> large equals 0.5*MSE exactly (all residuals inside).
        assert abs(huber_large - half_mse) < self.mse_tol, (
            "a large delta must equal 0.5*MSE within tolerance"
        )
        # 4) SmoothL1Loss's different convention: beta -> 0 IS L1.
        assert abs(smooth_tiny - l1) < self.l1_tol, (
            "SmoothL1Loss(beta->0) must equal L1 (the 0.5e^2/beta convention)"
        )
        print(f"[Ex2] delta = {self.tiny:g}: Huber = {huber_tiny:.3e} "
              f"(collapses to 0, NOT L1 = {l1:.6f})")
        print(f"[Ex2] Huber/delta = {huber_tiny_over_delta:.8f} -> L1 "
              f"= {l1:.8f} (tol {self.l1_tol})")
        print(f"[Ex2] delta = {large:.1f}: Huber = {huber_large:.8f} = "
              f"0.5*MSE = {half_mse:.8f} (tol {self.mse_tol})")
        print(f"[Ex2] SmoothL1(beta = {self.tiny:g}) = {smooth_tiny:.8f} "
              f"-> L1 = {l1:.8f} (the other convention DOES reach L1)")
        return {"l1": l1, "huber_tiny": huber_tiny,
                "huber_tiny_over_delta": huber_tiny_over_delta,
                "huber_large": huber_large, "half_mse": half_mse,
                "smooth_l1_tiny": smooth_tiny}

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """The two convergence stories: Huber/delta -> L1, delta -> 0.5*MSE."""
        gen = torch.Generator().manual_seed(SEED)
        targ = 10.0 + torch.rand(16, generator=gen) * 5.0
        pred = targ + 2.0 * torch.randn(16, generator=gen)
        l1 = nn.L1Loss()(pred, targ).item()
        half_mse = 0.5 * nn.MSELoss()(pred, targ).item()
        deltas = [10.0, 3.0, 1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001]
        scaled, plain = [], []
        for d in deltas:
            h = nn.HuberLoss(delta=d)(pred, targ).item()
            scaled.append(h / d)
            plain.append(h)
        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(11.0, 4.4), constrained_layout=True
        )
        ax1.plot(deltas, scaled, "o-", color="#1565c0", lw=2.0,
                 label="Huber(delta)/delta")
        ax1.axhline(l1, color="#c62828", ls="--", lw=1.6,
                    label=f"L1 = {l1:.3f}")
        ax1.axhline(0.0, color="#455a64", ls=":", lw=1.2)
        ax1.text(3.4, l1 * 0.5, "Huber itself -> 0", fontsize=8,
                 color="#455a64")
        ax1.set_xscale("log")
        ax1.set_xlabel("delta (log scale)")
        ax1.set_ylabel("scaled loss")
        ax1.set_title("delta -> 0: Huber collapses to 0,\n"
                      "but Huber/delta -> L1 (the honest limit)")
        ax1.grid(True, alpha=0.3, which="both")
        ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20),
                   fontsize=8)

        big_deltas = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
        big = [nn.HuberLoss(delta=d)(pred, targ).item() for d in big_deltas]
        ax2.plot(big_deltas, big, "s-", color="#2e7d32", lw=2.0,
                  label="Huber(delta)")
        ax2.axhline(half_mse, color="#c62828", ls="--", lw=1.6,
                    label=f"0.5*MSE = {half_mse:.3f}")
        ax2.set_xscale("log")
        ax2.set_xlabel("delta (log scale)")
        ax2.set_ylabel("mean loss")
        ax2.set_title("delta -> large: every residual enters the\n"
                      "quadratic zone, Huber -> 0.5*MSE")
        ax2.grid(True, alpha=0.3, which="both")
        ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20),
                   fontsize=8)
        fig.suptitle("Exercise 2 — the delta dial's real limits "
                     "(verified on this build)")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_60_regression_losses_ex2.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Gradient auditor
# ======================================================================

@dataclass
class Exercise3Solution:
    """Auditors of the three gradient shapes via autograd (card 30)."""

    delta: float = 0.7

    def _grads(self, residuals: torch.Tensor,
               criterion: nn.Module) -> torch.Tensor:
        """d(sum loss)/d(e) at the given residuals — the raw derivative."""
        e = residuals.detach().clone().requires_grad_(True)
        criterion(e, torch.zeros_like(e)).backward()
        return e.grad.detach().clone()

    def run(self) -> Dict[str, List[float]]:
        """Assert L1's pattern, Huber's clamp, and MSE's 2e."""
        d = self.delta
        probe = torch.tensor([-3 * d, -d, 0.0, d, 3 * d])
        l1 = self._grads(probe, nn.L1Loss(reduction="sum")).tolist()
        hub = self._grads(
            probe, nn.HuberLoss(delta=d, reduction="sum")
        ).tolist()
        mse = self._grads(probe, nn.MSELoss(reduction="sum")).tolist()
        expected_l1 = [-1.0, -1.0, 0.0, 1.0, 1.0]
        assert l1 == expected_l1, (
            f"L1 grads must be {expected_l1}, got {l1} (0 exactly at 0)"
        )
        assert all(abs(g) <= d + 1e-6 for g in hub), (
            f"Huber grads must be bounded by delta = {d}, got {hub}"
        )
        assert all(
            abs(g - 2.0 * e) < 1e-6 for g, e in zip(mse, probe.tolist())
        ), "MSE grads must equal 2e"
        # Huber's continuity exactly at the boundary, from both sides.
        edge = self._grads(
            torch.tensor([d - 1e-6, d, d + 1e-6]),
            nn.HuberLoss(delta=d, reduction="sum"),
        ).tolist()
        assert abs(edge[1] - d) < 1e-6 and abs(edge[0] - edge[2]) < 1e-5, (
            f"Huber's derivative must be continuous at |e| = delta, got {edge}"
        )
        print(f"[Ex3] probe residuals: {[round(v, 4) for v in probe.tolist()]}")
        print(f"[Ex3] L1 grads   = {l1} (+/-1 pattern, 0 at exactly 0)")
        print(f"[Ex3] Huber grads = {[round(g, 6) for g in hub]} "
              f"(= clamp(e, -{d}, {d}), |grad| <= {d})")
        print(f"[Ex3] MSE grads  = {[round(g, 4) for g in mse]} (= 2e)")
        print(f"[Ex3] Huber at [d-1e-6, d, d+1e-6]: "
              f"{[round(g, 6) for g in edge]} (continuous, no jump)")
        return {"l1": l1, "huber": hub, "mse": mse, "huber_edge": edge}

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """The three gradient curves with the audit points marked."""
        d = self.delta
        e = torch.linspace(-3.5 * d, 3.5 * d, 400)
        l1 = torch.sign(e)
        hub = e.clamp(-d, d)
        mse = 2.0 * e
        fig, ax = plt.subplots(figsize=(7.5, 4.6), constrained_layout=True)
        ax.plot(e.tolist(), mse.tolist(), color="#c62828", lw=2.0,
                label="MSE grad = 2e (unbounded)")
        ax.plot(e.tolist(), l1.tolist(), color="#1565c0", lw=2.0,
                label="L1 grad = -1 / 0 / +1")
        ax.plot(e.tolist(), hub.tolist(), color="#2e7d32", lw=2.4,
                label=f"Huber grad = clamp(e, -{d}, {d})")
        ax.plot([0.0, 0.0], [-1.0, 1.0], color="#1565c0", ls=":", lw=1.6)
        probe_x = [-3 * d, -d, 0.0, d, 3 * d]
        probe_h = self._grads(
            torch.tensor(probe_x), nn.HuberLoss(delta=d, reduction="sum")
        )
        ax.plot(probe_x, probe_h.tolist(), "k*", ms=10, zorder=5,
                label="audit points [-3d, -d, 0, +d, +3d]")
        ax.axhline(d, color="#2e7d32", ls="--", lw=1.0)
        ax.axhline(-d, color="#2e7d32", ls="--", lw=1.0)
        ax.annotate("L1 jump at 0", xy=(0.05, 0.5), xytext=(0.6 * d, 2.2),
                    fontsize=8, color="#1565c0",
                    arrowprops=dict(arrowstyle="->", color="#1565c0"))
        ax.set_xlabel("residual e")
        ax.set_ylabel("d(loss element)/d(e)")
        ax.set_title("Exercise 3 — gradient auditor (autograd, delta = "
                     f"{d})")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                  fontsize=8)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_60_regression_losses_ex3.png"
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
    section("EXERCISE 1 — Piecewise prover")
    ex1 = Exercise1Solution()
    ex1.run()
    ex1_path = ex1.plot()
    print(f"[Ex1] figure saved: {ex1_path}")

    section("EXERCISE 2 — Limit prover")
    ex2 = Exercise2Solution()
    ex2.run()
    ex2_path = ex2.plot()
    print(f"[Ex2] figure saved: {ex2_path}")

    section("EXERCISE 3 — Gradient auditor")
    ex3 = Exercise3Solution()
    ex3.run()
    ex3_path = ex3.plot()
    print(f"[Ex3] figure saved: {ex3_path}")

    for path in (ex1_path, ex2_path, ex3_path):
        assert path.exists() and path.stat().st_size > 0, f"figure missing: {path}"
    section("DONE")
    print("figures/fig_card_60_regression_losses_ex1/_ex2/_ex3.png written")


if __name__ == "__main__":
    main()
