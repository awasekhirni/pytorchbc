"""
====================================================================
 Module Card 57 — Exercise Solutions: Comparing activation functions
 (GELU, SiLU, Mish)
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 57 (card_57_activations_module.py). It imports
ActivationComparer, its activation registry, SEED, FIGURES_DIR and
section() from the module — never copy-pasting them — so the learning
module stays the single source of truth (DRY).

Exercise 1 — Property prover: assert for all three smooth functions
that f(0) == 0 exactly, that the measured minima fall within 0.01 of
-0.17 (GELU), -0.278 (SiLU) and -0.308 (Mish), and that f(20) equals
20 within 1e-4.

Exercise 2 — Derivative plotter: compute each function's derivative
curve with x.requires_grad and torch.autograd.grad, assert SiLU'(0)
is 0.5 (within 1e-12) and that the smooth three's max consecutive
derivative step stays below 0.005 on the grid.

Exercise 3 — Saturation auditor: for x >= 20 assert output ~ x within
1e-4, and for x <= -20 assert the output hugs 0 within 1e-6 — the
verified one-sided identity.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. The "data" is a deterministic torch.linspace grid plus exact
probe points (0, 20, -20, 100, -100), all self-generated (CC0 — no
license restrictions) and fully specified by the code below; nothing
is stochastic, so no seed is consumed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch)
- matplotlib >= 3.5 (one figure per exercise)
- Standard library otherwise: dataclasses, math, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: every measurement goes through ActivationComparer from the
  module; the exercises add only assertions and figures.
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own settings.
- Measured, not copied: every asserted number was measured on this
  torch build first; tolerances (0.01 for minima, 1e-12 for SiLU'(0),
  1e-4 / 1e-6 for saturation) are stated where they are used.
- One-sided honesty: Exercise 3 asserts the VERIFIED behavior —
  identity for x >= 20, fade-to-zero for x <= -20 — and never the
  unverified "output ~= x for all |x| >= 20".

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: all three functions pass 0 through exactly 0; measured
  minima within 0.01 of the documented -0.17 / -0.278 / -0.308; f(20)
  equals 20 within 1e-4; saves
  figures/fig_card_57_activations_ex1.png.
- Exercise 2: SiLU'(0) measures exactly 0.5 (asserted within 1e-12);
  max consecutive derivative steps below 0.005 for the smooth three
  versus 1.0 for ReLU (the kink); saves
  figures/fig_card_57_activations_ex2.png.
- Exercise 3: for x in {20, 100} the outputs match x within 1e-4, and
  for x in {-20, -100} the outputs are within 1e-6 of zero; saves
  figures/fig_card_57_activations_ex3.png.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_57_activations_solutions.py

Saves figures/fig_card_57_activations_ex1.png, _ex2.png and _ex3.png
(Agg backend — headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt

import torch

# The module file is the single source of truth (DRY).
from card_57_activations_module import (
    _ACTIVATION_FNS,
    _EXPECTED_MINIMA,
    FIGURES_DIR,
    ActivationComparer,
    section,
)

_COLORS = {"gelu": "#1f77b4", "silu": "#2e7d32", "mish": "#d62728",
           "relu": "#7f7f7f"}


# ======================================================================
# EXERCISE 1 — Property prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """Prove the value-curve properties with measured assertions."""

    def run(self) -> Dict[str, List[float]]:
        """Assert f(0)==0, minima tolerance, and identity at +20."""
        grid = torch.linspace(-6.0, 6.0, 12001)
        report: Dict[str, List[float]] = {}
        for name in ("gelu", "silu", "mish"):
            fn = _ACTIVATION_FNS[name]
            at_zero = fn(torch.tensor([0.0])).item()
            min_val = fn(grid).min().item()
            at_20 = fn(torch.tensor([20.0])).item()
            report[name] = [at_zero, min_val, at_20]
            print(f"[Ex1] {name:>4}: f(0)={at_zero:+.1f}, "
                  f"min={min_val:+.6f}, f(20)={at_20:+.4f}")
            assert at_zero == 0.0, f"{name}(0) must be exactly 0"
            assert abs(min_val - _EXPECTED_MINIMA[name]) < 0.01
            assert abs(at_20 - 20.0) < 1e-4, f"{name}(20) must be ~20"
        return report

    def plot(self, report: Dict[str, List[float]],
             save_to: Path | None = None) -> Path:
        """Value curves with each measured minimum marked."""
        grid = torch.linspace(-6.0, 6.0, 12001)
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        for name in ("gelu", "silu", "mish", "relu"):
            ax.plot(grid, _ACTIVATION_FNS[name](grid), color=_COLORS[name],
                    linewidth=2.6, label=name.upper())
        for name in ("gelu", "silu", "mish"):
            y = _ACTIVATION_FNS[name](grid)
            xm = grid[y.argmin()].item()
            ax.plot([xm], [y.min().item()], "o", color=_COLORS[name],
                    markersize=6)
            ax.annotate(f"{name} min {y.min().item():.3f}",
                         (xm, y.min().item()), textcoords="offset points",
                         xytext=(12, -4), fontsize=8, color=_COLORS[name])
        ax.axhline(0.0, color="#bbbbbb", linewidth=0.8)
        ax.grid(True, alpha=0.35)  # reference lines make the curves readable
        ax.set_xlabel("input x")
        ax.set_ylabel("f(x)")
        ax.set_title("Exercise 1 — property prover (zeros, minima, identity)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4,
                  fontsize=8)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_57_activations_ex1.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Derivative plotter
# ======================================================================

@dataclass
class Exercise2Solution:
    """Compute derivative curves with autograd and assert smoothness."""

    def run(self) -> Dict[str, float]:
        """Assert SiLU'(0) == 0.5 and the smoothness of the smooth trio."""
        comparer = ActivationComparer()
        report: Dict[str, float] = {"silu_deriv_at_0":
                                     comparer.derivative_at(0.0, "silu")}
        print(f"[Ex2] SiLU'(0) = {report['silu_deriv_at_0']} "
              "(exactly 0.5 on this build)")
        assert abs(report["silu_deriv_at_0"] - 0.5) <= 1e-12
        for name in ("gelu", "silu", "mish"):
            step = comparer.smoothness_metric(name)
            report[f"{name}_max_step"] = step
            print(f"[Ex2] {name:>4}: max consecutive derivative step "
                  f"{step:.6f} (< 0.005 asserted)")
            assert step < 0.005, f"{name} derivative not smooth: {step}"
        relu_step = comparer.smoothness_metric("relu")
        report["relu_max_step"] = relu_step
        print(f"[Ex2] relu: max step {relu_step:.3f} — the kink at 0")
        assert relu_step >= 0.9
        return report

    def plot(self, report: Dict[str, float],
             save_to: Path | None = None) -> Path:
        """The four derivative curves from one autograd pass each."""
        comparer = ActivationComparer()
        grid = comparer.grid()
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        for name in ("gelu", "silu", "mish", "relu"):
            _, grad = comparer.derivative(grid, name)
            ax.plot(grid, grad, color=_COLORS[name], linewidth=2.6,
                    label=f"{name.upper()}'")
        ax.axvline(0.0, color="#bbbbbb", linewidth=0.8)
        ax.grid(True, alpha=0.35)  # reference lines make the slopes readable
        ax.set_xlabel("input x")
        ax.set_ylabel("f'(x) via autograd")
        ax.set_title(f"Exercise 2 — derivative plotter "
                     f"(SiLU'(0)={report['silu_deriv_at_0']})")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4,
                  fontsize=8)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_57_activations_ex2.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Saturation auditor
# ======================================================================

@dataclass
class Exercise3Solution:
    """Audit the verified one-sided identity far from the origin."""

    def run(self) -> Dict[str, List[float]]:
        """Assert identity for x >= 20 and fade-to-zero for x <= -20."""
        pos = torch.tensor([20.0, 100.0])
        neg = torch.tensor([-20.0, -100.0])
        report: Dict[str, List[float]] = {}
        for name in ("gelu", "silu", "mish"):
            fn = _ACTIVATION_FNS[name]
            out_pos = fn(pos)
            out_neg = fn(neg)
            report[name] = out_pos.tolist() + out_neg.tolist()
            print(f"[Ex3] {name:>4}: f(+20)={out_pos[0]:+.4f}, "
                  f"f(+100)={out_pos[1]:+.4f}, f(-20)={out_neg[0]:+.2e}, "
                  f"f(-100)={out_neg[1]:+.2e}")
            assert torch.allclose(out_pos, pos, atol=1e-4), (
                f"{name} should be identity for x >= 20"
            )
            # The VERIFIED behavior: the negative side fades to ~0
            # (silu(-20) = -20 * sigmoid(-20) = -4.1e-08 — a fade, not
            # a tracking of x) — see the module's Section 3.
            assert torch.allclose(out_neg, torch.zeros_like(neg), atol=1e-6), (
                f"{name} should fade to 0 for x <= -20"
            )
        return report

    def plot(self, report: Dict[str, List[float]],
             save_to: Path | None = None) -> Path:
        """|f(x) - x| (log scale) for large positive x: the approach to
        identity, and |f(x)| for large negative x on the same idea."""
        xs = torch.linspace(0.0, 40.0, 401)
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        for name in ("gelu", "silu", "mish"):
            gap = (_ACTIVATION_FNS[name](xs) - xs).abs() + 1e-30
            ax.semilogy(xs, gap, color=_COLORS[name], linewidth=2.6,
                        label=f"|{name.upper()}(x) - x|")
        ax.axvline(20.0, color="#7f7f7f", linewidth=1.0, linestyle="--")
        ax.grid(True, alpha=0.35, which="both")  # decades read better gridded
        ax.annotate("x = 20: gap < 1e-4 (asserted)", (20.0, 1e-3),
                    fontsize=8, textcoords="offset points", xytext=(8, 6))
        ax.set_xlabel("input x (positive side)")
        ax.set_ylabel("|f(x) - x| (log scale)")
        ax.set_title("Exercise 3 — saturation auditor (one-sided identity)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3,
                  fontsize=8)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_57_activations_ex3.png"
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
    section("EXERCISE 1 — Property prover")
    ex1 = Exercise1Solution()
    rep1 = ex1.run()
    fig1 = ex1.plot(rep1)
    assert fig1.exists() and fig1.stat().st_size > 0
    print(f"[Ex1] figure saved: {fig1}")

    section("EXERCISE 2 — Derivative plotter")
    ex2 = Exercise2Solution()
    rep2 = ex2.run()
    fig2 = ex2.plot(rep2)
    assert fig2.exists() and fig2.stat().st_size > 0
    print(f"[Ex2] figure saved: {fig2}")

    section("EXERCISE 3 — Saturation auditor")
    ex3 = Exercise3Solution()
    rep3 = ex3.run()
    fig3 = ex3.plot(rep3)
    assert fig3.exists() and fig3.stat().st_size > 0
    print(f"[Ex3] figure saved: {fig3}")

    section("DONE")
    print("figures/fig_card_57_activations_ex1.png, _ex2.png, _ex3.png written")


if __name__ == "__main__":
    main()
