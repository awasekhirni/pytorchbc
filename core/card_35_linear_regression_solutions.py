"""
====================================================================
 Module Card 35 — Exercise Solutions: Linear regression from scratch
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises of
card 35 (card_35_linear_regression_module.py). It imports the core class
LinearRegressor, the seeded data factory, SEED, FIGURES_DIR, and
section() from the module — never copy-pasting them — so the learning
module stays the single source of truth (DRY).

Exercise 1 — Closed-form solver: implement the normal equations
w = solve(X^T X, X^T y) via torch.linalg.solve and assert that its
predictions are allclose to the GD-trained model's predictions
(documented tolerance).

Exercise 2 — GD trainer: run the full loop — leaf w with requires_grad,
forward, mse, loss.backward(), the no_grad update, grad zeroing — and
assert monotone loss decrease (within tolerance), recovery of w_true,
and a final loss near the known noise floor.

Exercise 3 — Learning-rate survey: run GD at lr in {0.001, 0.01, 0.1,
0.5, 1.0} on the same seeded data, record the final losses, assert the
best beats the worst converging rate by a factor of at least 10, and
document the observed divergence honestly.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is needed.
Every input is synthetic and self-generated (CC0) by the module's
make_regression_data() with the fixed SEED = 42 — n = 100 samples,
design matrix [ones, x], true line w_true = [1.0, 2.0], gaussian noise
of standard deviation 0.1 — so the exact noise floor is known and every
number below is reproducible. The learning-rate survey reuses the same
seeded data so the comparison across rates is apples-to-apples.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10 (dataclasses, math, pathlib, typing).
- torch >= 2.0 — the card mandates raw-tensor math and autograd; the
  exercise solutions additionally exercise torch.optim.SGD, the card's
  optional optimizer, to verify it matches the manual loop.
- matplotlib >= 3.5 — one figure per exercise (Agg backend, headless).

SECTION 4 — DESIGN PRINCIPLES

- DRY: the regressor, the data factory, SEED, and section() come from
  the module via import; each exercise only adds its own verification
  and plotting logic.
- Dataclasses: every exercise is a @dataclass with its own documented
  run() (asserting its deterministic outcomes) and plot().
- Determinism where possible, honest labels where not: SEED = 42 fixes
  every value asserted here; wall-clock timings are stochastic and are
  printed as indicative only, never asserted.
- Fail fast: the exercises assert their outcomes instead of printing
  them and trusting the reader, so a regression in the module fails the
  solutions run loudly.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: the closed-form weights (about [1.0036, 2.0012]) and the
  GD weights agree within 1e-4, and their predictions agree within the
  documented 1e-3 (measured max gap about 2.6e-6 on this build, so the
  tolerance has roughly 400x margin). Saves
  figures/fig_card_35_linear_regression_ex1.png with both prediction
  sets on the identity line — non-blank.
- Exercise 2: the loss decreases monotonically within the 1e-6
  tolerance, never increases beyond it; the recovered weights match
  w_true within 0.05 (measured 0.0036); the final loss lands within 15
  percent of the known noise floor (measured 0.19 percent); a
  torch.optim.SGD loop at the same lr reproduces the manual weights
  (allclose 1e-5). Saves
  figures/fig_card_35_linear_regression_ex2.png with the loss curve on a
  log axis, the noise floor, and the convergence iteration.
- Exercise 3: final losses for the seeded data are about {0.001: 1.51,
  0.01: 0.0078, 0.1: 0.0078, 0.5: 0.0078, 1.0: 1.6e+23} on this build;
  the best rate (0.5) beats the worst stable rate (0.001, still far from
  the floor after 300 iterations) by a factor of about 190 (asserted
  >= 10), and lr = 1.0 — just above the measured stability bound 0.957 —
  diverges: its loss grows past the initial value to a large but still
  finite number after 300 iterations (asserted > 100, reported
  honestly). Saves figures/fig_card_35_linear_regression_ex3.png
  (log-scale bar chart, diverging rate annotated in red).
- The file exits 0 only after every exercise assertion passes.

SECTION 6 — HOW TO RUN

    python card_35_linear_regression_solutions.py

Saves figures/fig_card_35_linear_regression_ex1.png, ..._ex2.png and
..._ex3.png (Agg backend — headless-safe, nothing is displayed). Works
offline on CPU-only and GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt

import torch

# The module file is the single source of truth for the core class, the
# seeded data, the seed, and the figures directory (DRY).
from card_35_linear_regression_module import (
    FIGURES_DIR,
    SEED,
    LinearRegressor,
    check_legends_inside,
    make_regression_data,
    section,
)


# ======================================================================
# EXERCISE 1 — Closed-form solver vs the GD-trained model
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Solve the normal equations and cross-verify against gradient descent.

    The closed-form path IS the module's fit_closed_form (a single
    torch.linalg.solve call on the normal equations); this exercise
    supplies the verification the card asks for: predictions from both
    roads must agree within the documented tolerance.
    """

    atol_predictions: float = 1e-3  # documented tolerance (measured gap ~2.6e-6)
    atol_weights: float = 1e-4      # weights agree to ~1.2e-6 on this build

    def run(self) -> Dict[str, float]:
        """
        Fit both roads on the seeded data and assert they agree.

        Returns
        -------
        dict
            The measured agreement gaps, so callers can print or test
            them without re-running the fits.
        """
        X, y, w_true, _ = make_regression_data()
        model = LinearRegressor(lr=0.5, iterations=200)
        w_ne = model.fit_closed_form(X, y)
        w_gd, _, _ = model.fit_gradient_descent(X, y)
        pred_ne = model.predict(X, w_ne)
        pred_gd = model.predict(X, w_gd)
        gaps = {
            "max_weight_gap": (w_ne - w_gd).abs().max().item(),
            "max_prediction_gap": (pred_ne - pred_gd).abs().max().item(),
            "final_mse": model.mse(X, y, w_gd).item(),
        }
        print(f"[Ex1] closed-form w = [{w_ne[0]:.6f}, {w_ne[1]:.6f}]")
        print(f"[Ex1] GD w          = [{w_gd[0]:.6f}, {w_gd[1]:.6f}]")
        print(f"[Ex1] max |pred_ne - pred_gd| = {gaps['max_prediction_gap']:.2e} "
              f"(tolerance {self.atol_predictions})")
        print(f"[Ex1] max |w_ne - w_gd|       = {gaps['max_weight_gap']:.2e} "
              f"(tolerance {self.atol_weights})")
        assert torch.allclose(pred_ne, pred_gd, atol=self.atol_predictions), (
            "closed-form and GD predictions must agree within the documented tolerance"
        )
        assert torch.allclose(w_ne, w_gd, atol=self.atol_weights), (
            "closed-form and GD weights must agree"
        )
        assert gaps["max_prediction_gap"] > 0.0, "float32 rounding leaves a tiny real gap"
        return gaps

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Plot both prediction sets against the identity line."""
        X, y, _, _ = make_regression_data()
        model = LinearRegressor(lr=0.5, iterations=200)
        w_ne = model.fit_closed_form(X, y)
        w_gd, _, _ = model.fit_gradient_descent(X, y)
        pred_ne = model.predict(X, w_ne)
        pred_gd = model.predict(X, w_gd)

        fig, ax = plt.subplots(figsize=(7.2, 4.6), constrained_layout=True)
        lo = float(min(pred_ne.min(), pred_gd.min()))
        hi = float(max(pred_ne.max(), pred_gd.max()))
        ax.grid(True, linestyle=":", alpha=0.5, linewidth=1.2)
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=2.2, label="identity (perfect agreement)")
        ax.fill_between([lo, hi], [lo, hi], [hi, hi], color="#f2f7ff", zorder=0)
        ax.scatter(pred_ne.tolist(), pred_gd.tolist(), s=40, color="#1f77b4",
                   alpha=0.85, label="closed-form vs GD predictions")
        ax.text(0.03, 0.94,
                f"n = 100 predictions\nmax gap = "
                f"{(pred_ne - pred_gd).abs().max().item():.2e}\n(1e-3 tolerance asserted)",
                transform=ax.transAxes, va="top", fontsize=9, family="monospace",
                bbox=dict(facecolor="white", alpha=0.85, edgecolor="#999999"))
        ax.set_xlabel("closed-form predictions (solve)")
        ax.set_ylabel("GD-trained predictions")
        ax.set_title("Exercise 1 — normal equations vs gradient descent")
        check_legends_inside(fig)
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_35_linear_regression_ex1.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — The full GD trainer, verified line by line
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Drive the card's training loop and assert every invariant it promises.

    As an extra cross-check the same loop is re-run through
    torch.optim.SGD (the card's optional optimizer): it performs the
    same arithmetic and must land on the same weights.
    """

    lr: float = 0.5
    iterations: int = 200
    monotone_tolerance: float = 1e-6  # float32 rounding headroom (measured 2.3e-9)
    recovery_atol: float = 0.05        # measured 0.0036 -> ~14x margin
    floor_gap_tolerance: float = 0.15  # measured 0.19% -> huge margin

    def run(self) -> Dict[str, object]:
        """Train, assert every invariant, and return the measured facts."""
        X, y, w_true, noise = make_regression_data()
        floor = (noise ** 2).mean().item()
        model = LinearRegressor(lr=self.lr, iterations=self.iterations)
        w_gd, losses, _ = model.fit_gradient_descent(X, y)

        # Invariant 1: monotone decrease within the float32 tolerance.
        assert bool((losses.diff() <= self.monotone_tolerance).all()), (
            "the loss must never increase beyond the tolerance"
        )
        # Invariant 2: the true line is recovered within noise.
        assert torch.allclose(w_gd, w_true, atol=self.recovery_atol), (
            "GD must recover w_true within the documented tolerance"
        )
        # Invariant 3: the final loss sits near the known noise floor.
        gap = abs(losses[-1].item() - floor) / floor
        assert gap < self.floor_gap_tolerance, (
            "the final loss must land near the noise floor"
        )
        # Convergence iteration to tolerance (the card's third benchmark
        # metric): the first iteration whose loss passes floor * 1.05.
        converged_at = next(
            i for i, v in enumerate(losses.tolist()) if v <= floor * 1.05
        )

        # Cross-check: torch.optim.SGD must reproduce the manual loop.
        w_opt = torch.zeros(2, requires_grad=True)
        optimizer = torch.optim.SGD([w_opt], lr=self.lr)
        for _ in range(self.iterations):
            optimizer.zero_grad()           # card 32: zero before backward
            loss_o = ((X @ w_opt - y) ** 2).mean()
            loss_o.backward()                # card 30
            optimizer.step()                 # the no_grad update, packaged
        assert torch.allclose(w_opt.detach(), w_gd, atol=1e-5), (
            "torch.optim.SGD must reproduce the manual loop"
        )

        facts: Dict[str, object] = {
            "final_loss": losses[-1].item(),
            "noise_floor": floor,
            "floor_gap": gap,
            "converged_at": converged_at,
            "w_gd": w_gd.tolist(),
        }
        print(f"[Ex2] loss {losses[0].item():.4f} -> {losses[-1].item():.6f} "
              f"(floor {floor:.6f}, gap {gap:.2%})")
        print(f"[Ex2] reached floor*1.05 at iteration {converged_at}")
        print(f"[Ex2] w_gd = [{w_gd[0]:.6f}, {w_gd[1]:.6f}] "
              f"(torch.optim.SGD agrees within 1e-5)")
        return facts

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Loss curve on a log axis with the noise floor and convergence mark."""
        X, y, _, noise = make_regression_data()
        floor = (noise ** 2).mean().item()
        model = LinearRegressor(lr=self.lr, iterations=self.iterations)
        _, losses, _ = model.fit_gradient_descent(X, y)
        converged_at = next(
            i for i, v in enumerate(losses.tolist()) if v <= floor * 1.05
        )

        fig, ax = plt.subplots(figsize=(7.2, 4.6), constrained_layout=True)
        its = torch.arange(losses.shape[0])
        ax.grid(True, which="both", linestyle=":", alpha=0.5, linewidth=1.2)
        ax.semilogy(its.tolist(), losses.tolist(), color="#d62728", linewidth=2.4,
                    label="training MSE (log scale)")
        ax.fill_between(its.tolist(), losses.tolist(),
                        [floor * 0.98] * losses.shape[0], color="#ffe0e0", alpha=0.8)
        ax.axhline(floor, color="#2e7d32", linestyle=":", linewidth=2.2,
                   label="noise floor (known by construction)")
        ax.axvline(converged_at, color="#1f77b4", linestyle="--", linewidth=1.8,
                   label=f"converged at iteration {converged_at}")
        ax.set_xlabel("iteration")
        ax.set_ylabel("training MSE")
        ax.set_title("Exercise 2 — the training loop, verified")
        check_legends_inside(fig)
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_35_linear_regression_ex2.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Learning-rate survey
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Survey several learning rates on the same seeded data.

    The card's hyperparameter list puts the learning rate first; this
    survey measures what each choice actually does, including the
    divergence just above the measured stability bound.
    """

    learning_rates: List[float] = field(
        default_factory=lambda: [0.001, 0.01, 0.1, 0.5, 1.0]
    )
    iterations: int = 300
    factor_assert: float = 10.0  # best must beat worst converging rate by >= 10x

    def run(self) -> Dict[str, float]:
        """Train at every rate, assert the survey invariants, return the losses."""
        X, y, _, _ = make_regression_data()
        final_losses: Dict[str, float] = {}
        initial_losses: Dict[str, float] = {}
        for lr in self.learning_rates:
            _, losses, _ = LinearRegressor(lr=lr, iterations=self.iterations).fit_gradient_descent(X, y)
            final_losses[str(lr)] = losses[-1].item()
            initial_losses[str(lr)] = losses[0].item()
        # A rate DIVERGED when the loss failed to decrease below its own
        # starting value — that is the definition of a failing minimizer,
        # and it catches the finite-but-astronomical blow-up of lr = 1.0
        # (about 1.6e+23 on this build) that a bare isfinite check misses.
        stable = {lr: v for lr, v in final_losses.items()
                 if v < initial_losses[lr]}
        diverged = {lr: v for lr, v in final_losses.items()
                    if v >= initial_losses[lr]}
        best_lr = min(stable, key=stable.get)
        worst_lr = max(stable, key=stable.get)
        factor = stable[worst_lr] / stable[best_lr]

        print("[Ex3] learning-rate survey (300 iterations, seeded data):")
        for lr in self.learning_rates:
            print(f"      lr={lr:<6} final loss={final_losses[str(lr)]:.6g}")
        print(f"[Ex3] best lr={best_lr} beats worst stable lr={worst_lr} "
              f"by a factor of {factor:.0f} (asserted >= {self.factor_assert:.0f})")
        for lr in diverged:
            print(f"[Ex3] lr={lr} diverged: loss grew past the initial value to "
                  f"{diverged[lr]:.3g} after {self.iterations} iterations "
                  "(geometric growth — inf with a few dozen more)")

        # Best must beat the worst STABLE rate by the stated factor
        # (measured ~190x on this build, so the margin is ~19x).
        assert factor >= self.factor_assert, (
            "the best learning rate must beat the worst stable one by the stated factor"
        )
        # The divergence above the stability bound must be detected and
        # reported: lr = 1.0 sits above the measured bound (about 0.957)
        # and must blow up well past any stable value.
        assert "1.0" in diverged and diverged["1.0"] > 100.0, (
            "lr above the stability bound must diverge measurably"
        )
        return final_losses

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Log-scale bar chart of the final loss per learning rate."""
        X, y, _, _ = make_regression_data()
        losses: Dict[float, float] = {}
        losses_0 = float("inf")  # same seeded data and init for every rate
        for lr in self.learning_rates:
            _, history, _ = LinearRegressor(lr=lr, iterations=self.iterations).fit_gradient_descent(X, y)
            losses[lr] = history[-1].item()
            losses_0 = history[0].item()

        fig, ax = plt.subplots(figsize=(7.2, 4.6), constrained_layout=True)
        labels = [f"{lr:g}" for lr in self.learning_rates]
        values = [max(losses[lr], 1e-7) for lr in self.learning_rates]  # log axis floor
        # Same criterion as run(): blue = near the floor, orange = stable but
        # far from it, red = diverged (loss failed to decrease at all).
        colors = ["#1f77b4" if losses[lr] < 0.1 else
                  ("#ff7f0e" if losses[lr] < losses_0 else "#d62728")
                  for lr in self.learning_rates]
        bars = ax.bar(labels, values, color=colors)
        ax.set_yscale("log")
        ax.set_xlabel("learning rate")
        ax.set_ylabel("final training MSE after 300 iterations (log scale)")
        ax.set_title("Exercise 3 — learning-rate survey on the seeded data")
        for bar, lr in zip(bars, self.learning_rates):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{losses[lr]:.2g}", ha="center", va="bottom", fontsize=9)
        ax.text(0.02, 0.95, "red bar: diverged (lr above the 0.957 stability bound)",
                transform=ax.transAxes, va="top", fontsize=9)
        check_legends_inside(fig)
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_35_linear_regression_ex3.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Closed-form solver")
    ex1 = Exercise1Solution()
    ex1.run()
    fig1 = ex1.plot()
    print(f"[Ex1] figure saved: {fig1}")

    section("EXERCISE 2 — GD trainer")
    ex2 = Exercise2Solution()
    ex2.run()
    fig2 = ex2.plot()
    print(f"[Ex2] figure saved: {fig2}")

    section("EXERCISE 3 — Learning-rate survey")
    ex3 = Exercise3Solution()
    ex3.run()
    fig3 = ex3.plot()
    print(f"[Ex3] figure saved: {fig3}")

    section("DONE")
    print("figures/fig_card_35_linear_regression_ex1.png + _ex2.png + _ex3.png written")


if __name__ == "__main__":
    main()
