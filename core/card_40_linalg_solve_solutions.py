"""
====================================================================
 Module Card 40 — Exercise Solutions: Solving linear systems
 (Ax = b)
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 40 (card_40_linalg_solve_module.py). It imports
LinearSystemSolver, SEED, FIGURES_DIR, and section() from the
module — never copy-pasting it — so the learning module stays the
single source of truth (DRY).

Exercise 1 — Residual prover: for a battery of 5 seeded systems,
assert the relative residual ||Ax - b|| / ||b|| is below 1e-5.

Exercise 2 — Inverse-vs-solve comparison: assert allclose between
x_solve and inv(A) @ b within tolerance, and time both paths with a
repeat loop (timings are stochastic — printed, never asserted).

Exercise 3 — Batched solver: a seeded batch of (4, 3, 3) float64
systems; assert the output shape is (4, 3) and every system's
relative residual is below 1e-10.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. Every system is synthetic and self-generated (CC0 — no
license restrictions), fully specified by SEED = 42 and the code in
this file: the five seeded well-conditioned 3x3 systems of Exercise
1 (random plus three times the identity), the seeded 100x100
float64 system of Exercise 2, and the seeded (4, 3, 3) batch of
Exercise 3. No dataset name, URL, or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch)
- matplotlib >= 3.5 (one figure per exercise)
- Standard library otherwise: time, dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: LinearSystemSolver, SEED, and section() come from the module
  via import; the timing helper is the module's own, reused rather
  than re-implemented.
- Dataclasses: every exercise runner is a @dataclass, trivially
  configurable with its own system size and tolerance.
- Determinism where possible, honest labels where not: every
  residual and shape is asserted; wall-clock timings are stochastic
  and are printed with the indicative label and never asserted.
- Verification as a principle: every solve is followed by its
  residual (card 39), asserted against a stated tolerance.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: all five seeded systems solve with relative residual
  below 1e-5 (asserted; typical values are near float32 machine
  epsilon); the figure shows the five residuals on a log scale with
  the 1e-5 threshold line.
- Exercise 2: x_solve and inv(A) @ b agree within 1e-10 (asserted,
  allclose); the median timings of both paths are printed labeled
  "stochastic — indicative" and never asserted; the figure shows
  the timing bars with the allclose verdict stamped on top.
- Exercise 3: the seeded (4, 3, 3) batch solves to shape (4, 3)
  (asserted) with every system's relative residual below 1e-10
  (asserted, float64); the figure shows the four per-system
  residuals on a log scale with the 1e-10 threshold line.
- Each plot saves figures/fig_card_40_linalg_solve_exK.png,
  non-blank; the file exits 0 only after all three solution
  self-checks pass.

SECTION 6 — HOW TO RUN

    python card_40_linalg_solve_solutions.py

Saves figures/fig_card_40_linalg_solve_ex1.png, _ex2.png, _ex3.png
(Agg backend — headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt

import torch

# The module file is the single source of truth for the core class, the
# seed, and the figures directory — importing beats duplicating (DRY).
from card_40_linalg_solve_module import (
    FIGURES_DIR,
    SEED,
    LinearSystemSolver,
    _indicative_median_ms,
    section,
)


# ======================================================================
# EXERCISE 1 — Residual prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Solves a battery of seeded systems and asserts each relative
    residual is below the tolerance.

    Attributes
    ----------
    n : int
        Side length of each square system.
    tolerance : float
        The asserted upper bound on the relative residual.
    """

    n: int = 3
    tolerance: float = 1e-5

    def systems(self) -> List[LinearSystemSolver]:
        """Five seeded, well-conditioned systems (random + 3*I)."""
        built: List[LinearSystemSolver] = []
        for index in range(5):
            torch.manual_seed(SEED + index)  # distinct but replayable
            A = torch.randn(self.n, self.n) + 3.0 * torch.eye(self.n)
            b = torch.randn(self.n)
            built.append(LinearSystemSolver(A, b))
        return built

    def run(self) -> List[float]:
        """Assert every relative residual is below the tolerance."""
        residuals: List[float] = []
        for index, system in enumerate(self.systems()):
            value = system.relative_residual().item()
            print(f"[Ex1] system {index}: relative residual {value:.3e}")
            assert value < self.tolerance, (
                f"system {index}: residual {value:.3e} >= {self.tolerance}"
            )
            residuals.append(value)
        return residuals

    def plot(self, residuals: List[float], save_to: Optional[Path] = None) -> Path:
        """The five residuals on a log scale with the threshold line."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        positions = range(len(residuals))
        bars = ax.bar(list(positions), residuals, color="#1f77b4",
                      label="relative residual")
        for bar, value in zip(bars, residuals):
            ax.text(bar.get_x() + bar.get_width() / 2, value * 1.6,
                    f"{value:.1e}", ha="center", va="bottom", fontsize=8)
        ax.axhline(self.tolerance, color="#c62828", linestyle="--",
                   linewidth=1.4, label=f"tolerance {self.tolerance:g}")
        ax.set_yscale("log")
        ax.set_ylim(min(residuals) / 10, self.tolerance * 100)
        ax.set_xticks(list(positions))
        ax.set_xticklabels([f"system {i}" for i in positions], fontsize=8)
        ax.set_ylabel("relative residual (log scale)")
        ax.grid(True, alpha=0.3, axis="y")
        ax.set_title("Exercise 1 — every seeded system solves below tolerance")
        # Legend outside the plot area so bars are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8)
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_40_linalg_solve_ex1.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Inverse-vs-solve comparison
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Compares the direct solve against the explicit-inverse path:
    agreement asserted, timings labeled indicative and never asserted.
    """

    n: int = 100
    repeats: int = 5
    atol: float = 1e-10

    def system(self) -> LinearSystemSolver:
        """One seeded float64 system of size n."""
        torch.manual_seed(SEED)
        return LinearSystemSolver(
            torch.randn(self.n, self.n, dtype=torch.float64)
            + self.n * torch.eye(self.n, dtype=torch.float64),
            torch.randn(self.n, dtype=torch.float64),
        )

    def run(self) -> Dict[str, object]:
        """Assert allclose, then time both paths (indicative only)."""
        system = self.system()
        x_solve = system.solve()
        x_inverse = system.solve_via_inverse()
        agree = bool(torch.allclose(x_solve, x_inverse, atol=self.atol))
        print(f"[Ex2] allclose(solve, inv(A) @ b, atol={self.atol:g}) = {agree}")
        assert agree, "solve and the inverse path disagree beyond tolerance"
        # Timings are stochastic: reported, labeled, never asserted.
        ms_solve = _indicative_median_ms(system.solve, repeats=self.repeats)
        ms_inverse = _indicative_median_ms(
            system.solve_via_inverse, repeats=self.repeats
        )
        print(f"[Ex2] solve:      {ms_solve:.2f} ms median (stochastic — indicative)")
        print(f"[Ex2] inv(A) @ b: {ms_inverse:.2f} ms median (stochastic — indicative)")
        return {"agree": agree, "ms_solve": ms_solve, "ms_inverse": ms_inverse}

    def plot(self, result: Dict[str, object], save_to: Optional[Path] = None) -> Path:
        """The timing bars with the allclose verdict stamped on top."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        labels = ["torch.linalg.solve", "inv(A) @ b"]
        values = [float(result["ms_solve"]), float(result["ms_inverse"])]
        bars = ax.bar(labels, values, color=["#2e7d32", "#c62828"])
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value,
                    f"{value:.2f} ms", ha="center", va="bottom", fontsize=9)
        ax.set_ylabel("median wall-clock time (ms)")
        ax.grid(True, alpha=0.3, axis="y")
        ax.set_title(
            f"Exercise 2 — both paths agree (allclose = {result['agree']}); "
            "same answers, different cost"
        )
        # The honesty label, right on the figure: timings are indicative.
        ax.legend(
            [bars[0]], ["timings are stochastic — indicative only"],
            loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8,
        )
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_40_linalg_solve_ex2.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Batched solver
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Solves a seeded batch of (4, 3, 3) float64 systems and asserts
    the shape and every per-system relative residual.
    """

    batch: int = 4
    m: int = 3
    tolerance: float = 1e-10

    def system(self) -> LinearSystemSolver:
        """The card's snippet shape: A (4, 3, 3), b (4, 3), float64."""
        torch.manual_seed(SEED)
        return LinearSystemSolver(
            torch.randn(self.batch, self.m, self.m, dtype=torch.float64),
            torch.randn(self.batch, self.m, dtype=torch.float64),
        )

    def run(self) -> Tuple[torch.Tensor, List[float]]:
        """Assert the output shape and every element's residual."""
        system = self.system()
        x = system.solve()
        assert x.shape == (self.batch, self.m), \
            f"batched shape {tuple(x.shape)} != ({self.batch}, {self.m})"
        residuals: List[float] = []
        for i in range(self.batch):
            # Per batch element: A[i] @ x[i] - b[i], the card 39 norm.
            value = (
                torch.linalg.norm(system.A[i] @ x[i] - system.b[i])
                / torch.linalg.norm(system.b[i])
            ).item()
            print(f"[Ex3] system {i}: relative residual {value:.3e}")
            assert value < self.tolerance, (
                f"system {i}: residual {value:.3e} >= {self.tolerance}"
            )
            residuals.append(value)
        return x, residuals

    def plot(self, x: torch.Tensor, residuals: List[float],
             save_to: Optional[Path] = None) -> Path:
        """Per-system residuals on a log scale with the threshold line."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        positions = range(len(residuals))
        bars = ax.bar(list(positions), residuals, color="#1f77b4")
        for bar, value in zip(bars, residuals):
            ax.text(bar.get_x() + bar.get_width() / 2, value * 1.8,
                    f"{value:.1e}", ha="center", va="bottom", fontsize=8)
        ax.axhline(self.tolerance, color="#c62828", linestyle="--",
                   linewidth=1.4, label=f"tolerance {self.tolerance:g}")
        ax.set_yscale("log")
        ax.set_ylim(min(residuals) / 10, self.tolerance * 1000)
        ax.set_xticks(list(positions))
        ax.set_xticklabels([f"system {i}" for i in positions], fontsize=8)
        ax.set_ylabel("relative residual (log scale)")
        ax.grid(True, alpha=0.3, axis="y")
        ax.set_title(f"Exercise 3 — batched x shape {tuple(x.shape)}, "
                     "every system below tolerance")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8)
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_40_linalg_solve_ex3.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Residual prover")
    ex1 = Exercise1Solution()
    residuals1 = ex1.run()
    path1 = ex1.plot(residuals1)
    print(f"[Ex1] figure saved: {path1}")

    section("EXERCISE 2 — Inverse-vs-solve comparison")
    ex2 = Exercise2Solution()
    result2 = ex2.run()
    path2 = ex2.plot(result2)
    print(f"[Ex2] figure saved: {path2}")

    section("EXERCISE 3 — Batched solver")
    ex3 = Exercise3Solution()
    x3, residuals3 = ex3.run()
    path3 = ex3.plot(x3, residuals3)
    print(f"[Ex3] figure saved: {path3}")

    section("DONE")
    for path in (path1, path2, path3):
        assert path.exists() and path.stat().st_size > 0, f"figure missing: {path}"
    print("figures/fig_card_40_linalg_solve_ex1.png, _ex2.png, _ex3.png written")


if __name__ == "__main__":
    main()
