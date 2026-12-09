"""
====================================================================
 Module Card 34 — Exercise Solutions: Higher-order derivatives
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 34 (card_34_hessian_module.py). It imports the core class
HessianCalculator, SEED, FIGURES_DIR and section() from the module —
never copy-pasting them — so the learning module stays the single
source of truth (DRY).

Exercise 1 — Quadratic Hessian prover: build a seeded random
symmetric A in float64, define f(x) = 0.5 x^T A x, and assert the
computed Hessian equals A.

Exercise 2 — Diagonal-Hessian prover: define f(x) = sum(x^4) and
assert the computed Hessian equals diag(12 x^2) elementwise.

Exercise 3 — Hessian-vector product: implement hvp(f, x, v) via
double backward and assert it equals the explicit H @ v for three
different v vectors.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. All inputs are self-generated synthetic values (CC0) built
with the fixed SEED = 42 imported from the module: one random 4x4
matrix symmetrized into A, one random float64 point for the quartic,
and three random direction vectors for the HVP battery. No dataset
name, URL, or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12).
- torch >= 2.0 — the card mandates PyTorch.
- matplotlib >= 3.5 — the Exercise 1 and Exercise 2 figures.
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the Hessian loop, the functional cross-check and the HVP all
  come from the module via import (HessianCalculator); the exercises
  build only the probes the statements ask for.
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own configuration (matrix size, direction
  vectors).
- Float64 everywhere: second-order stacking amplifies rounding
  (measured on this build), so every asserted comparison runs in
  torch.float64 with the tolerance stated in the assertion call.
- Determinism: SEED = 42 fixes every random input; nothing
  stochastic is asserted anywhere in this file.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: for the seeded symmetric A, the computed Hessian
  equals A with rtol=atol=1e-12 (asserted allclose in float64), the
  manual loop equals functional.hessian, and
  figures/fig_card_34_hessian_ex1.png is saved (computed vs analytic
  heatmaps), non-blank.
- Exercise 2: for f = sum(x^4) at the seeded point, the computed
  Hessian equals diag(12 x^2) elementwise (asserted allclose,
  rtol=1e-12), the off-diagonal entries are exactly zero, and
  figures/fig_card_34_hessian_ex2.png is saved (diagonal bars vs the
  analytic curve), non-blank.
- Exercise 3: hvp(f, x, v) via double backward equals the explicit
  H @ v for all three seeded direction vectors (asserted allclose,
  rtol=1e-12), with no matrix ever materialized inside hvp.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_34_hessian_solutions.py

Saves figures/fig_card_34_hessian_ex1.png and
fig_card_34_hessian_ex2.png (Agg backend — headless-safe, nothing is
displayed). Works offline on CPU-only and GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files
import matplotlib.pyplot as plt

import torch

# The module file is the single source of truth for the core class,
# the seed, and the figures directory (DRY).
from card_34_hessian_module import (
    FIGURES_DIR,
    SEED,
    HessianCalculator,
    section,
)


# ======================================================================
# EXERCISE 1 — Quadratic Hessian prover
# ======================================================================

@dataclass
class QuadraticHessianProver:
    """
    Proves H == A for f(x) = 0.5 x^T A x with a seeded symmetric A.

    Attributes
    ----------
    n : int
        Side length of the random symmetric matrix A.
    """

    n: int = 4

    def build_A(self) -> torch.Tensor:
        """A seeded random symmetric matrix: 0.5 * (M + M.T), float64."""
        generator = torch.Generator().manual_seed(SEED)
        M = torch.rand(self.n, self.n, generator=generator,
                       dtype=torch.float64)
        return 0.5 * (M + M.T)

    def run(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute H, assert H == A (tight float64), return both."""
        A = self.build_A()
        point = torch.tensor([1.0, 2.0, 3.0, 4.0][: self.n],
                             dtype=torch.float64)

        def f(t: torch.Tensor) -> torch.Tensor:
            return 0.5 * t @ A @ t

        calc = HessianCalculator(f, point)
        H = calc.hessian()
        # The exercise's assertion: the Hessian of 0.5 x^T A x is A.
        assert torch.allclose(H, A, rtol=1e-12, atol=1e-12)
        # Cross-check the manual recipe against the functional form.
        H_func = calc.zeros_hessian()
        assert torch.allclose(H, H_func, rtol=1e-12, atol=1e-12)
        print(f"[Ex1] seeded symmetric A (n={self.n})")
        for row in A.tolist():
            print(f"       {['%6.3f' % v for v in row]}")
        print(f"[Ex1] computed H allclose to A (rtol=atol=1e-12): True")
        print(f"[Ex1] manual loop == functional.hessian: True")
        return H, A

    def plot(self, H: torch.Tensor, A: torch.Tensor,
             save_to: Optional[Path] = None) -> Path:
        """Side-by-side heatmaps: the computed H and the analytic A."""
        fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.2),
                                  constrained_layout=True)
        for ax, (matrix, title) in zip(axes, (
                (H, "computed Hessian H (live)"),
                (A, "analytic A (= 0.5*(M + M.T))"))):
            im = ax.imshow(matrix.numpy(), cmap="coolwarm")
            for i in range(matrix.shape[0]):
                for j in range(matrix.shape[1]):
                    ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center",
                            va="center", fontsize=7.5, color="black")
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("column j")
            ax.set_ylabel("row i")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.suptitle("Exercise 1 — the Hessian of 0.5 x^T A x is A",
                     fontsize=11)
        target = (Path(save_to) if save_to else
                  FIGURES_DIR / "fig_card_34_hessian_ex1.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


@dataclass
class Exercise1Solution:
    """Runner for Exercise 1: prove and plot the quadratic Hessian."""

    def run(self) -> Path:
        """Run the prover and save its figure."""
        prover = QuadraticHessianProver(n=4)
        H, A = prover.run()
        fig_path = prover.plot(H, A)
        print(f"[Ex1] figure saved: {fig_path}")
        assert fig_path.exists() and fig_path.stat().st_size > 0
        return fig_path


# ======================================================================
# EXERCISE 2 — Diagonal-Hessian prover
# ======================================================================

@dataclass
class DiagonalHessianProver:
    """
    Proves H == diag(12 x^2) elementwise for f(x) = sum(x^4) at a
    seeded float64 point.
    """

    n: int = 5

    def run(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute H, assert the diagonal closed form, return both."""
        generator = torch.Generator().manual_seed(SEED)
        point = torch.rand(self.n, generator=generator,
                           dtype=torch.float64) * 2 - 1

        def f(t: torch.Tensor) -> torch.Tensor:
            return (t ** 4).sum()

        calc = HessianCalculator(f, point)
        H = calc.hessian()
        reference = torch.diag(12 * point ** 2)
        assert torch.allclose(H, reference, rtol=1e-12, atol=1e-12)
        # The structural bonus: off-diagonal entries are exactly zero.
        off = H - torch.diag(H.diagonal())
        assert float(off.abs().max()) == 0.0
        print(f"[Ex2] point x = {['%.3f' % v for v in point.tolist()]}")
        print(f"[Ex2] H diagonal = "
              f"{['%.2f' % v for v in H.diagonal().tolist()]}")
        print(f"[Ex2] allclose to diag(12 x^2) (rtol=1e-12): True; "
              f"max off-diagonal = {float(off.abs().max()):.1f}")
        return H, point

    def plot(self, H: torch.Tensor, point: torch.Tensor,
             save_to: Optional[Path] = None) -> Path:
        """Bars of H's diagonal vs the analytic 12 x^2 curve."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        positions = list(range(self.n))
        width = 0.38
        bars_computed = ax.bar([p - width / 2 for p in positions],
                               H.diagonal().tolist(), width=width,
                               color="#1565c0",
                               label="computed H diagonal (live)")
        ref = (12 * point ** 2).tolist()
        bars_analytic = ax.bar([p + width / 2 for p in positions], ref,
                               width=width, color="#2e7d32",
                               label="analytic 12 x_i^2")
        for bars in (bars_computed, bars_analytic):
            for bar in bars:
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height(), f"{bar.get_height():.2f}",
                        ha="center", va="bottom", fontsize=7)
        ax.set_xticks(positions)
        ax.set_xticklabels([f"x[{i}]" for i in positions])
        ax.set_ylabel("second derivative")
        ax.set_title("Exercise 2 — f = sum(x^4): H == diag(12 x^2)")
        # Legend outside the axes so no bar is ever covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12),
                  fontsize=8)
        target = (Path(save_to) if save_to else
                  FIGURES_DIR / "fig_card_34_hessian_ex2.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


@dataclass
class Exercise2Solution:
    """Runner for Exercise 2: prove and plot the diagonal Hessian."""

    def run(self) -> Path:
        """Run the prover and save its figure."""
        prover = DiagonalHessianProver(n=5)
        H, point = prover.run()
        fig_path = prover.plot(H, point)
        print(f"[Ex2] figure saved: {fig_path}")
        assert fig_path.exists() and fig_path.stat().st_size > 0
        return fig_path


# ======================================================================
# EXERCISE 3 — Hessian-vector product
# ======================================================================

def hvp(f: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor,
        v: torch.Tensor) -> torch.Tensor:
    """
    The matrix-free Hessian-vector product, via double backward.

    Level 1: gradient with create_graph=True (a recorded function of
    x). Level 2: differentiate the scalar sum(v * g) — the chain rule
    threads v through the second backward, returning H @ v with no
    matrix ever materialized.
    """
    point = x.detach().clone().requires_grad_(True)
    g = torch.autograd.grad(f(point), point, create_graph=True)[0]
    return torch.autograd.grad((v * g).sum(), point)[0]


@dataclass
class HessianVectorProductLab:
    """
    Checks hvp(f, x, v) against the explicit H @ v for three seeded
    direction vectors on the quadratic hill.
    """

    n_vectors: int = 3

    def run(self) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """Compute the HVP battery and assert every equality."""
        # A fresh seeded symmetric hill (independent of Exercise 1's).
        generator = torch.Generator().manual_seed(SEED)
        M = torch.rand(4, 4, generator=generator, dtype=torch.float64)
        A = 0.5 * (M + M.T)
        point = torch.tensor([0.5, -1.0, 1.5, -0.5], dtype=torch.float64)

        def f(t: torch.Tensor) -> torch.Tensor:
            return 0.5 * t @ A @ t

        # The explicit reference: the full matrix, then the product.
        calc = HessianCalculator(f, point)
        H = calc.hessian()
        results: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for k in range(self.n_vectors):
            v = torch.rand(4, generator=generator, dtype=torch.float64)
            product = hvp(f, point, v)
            explicit = H @ v
            assert torch.allclose(product, explicit, rtol=1e-12,
                                  atol=1e-12)
            print(f"[Ex3] v_{k + 1} = {['%.3f' % t for t in v.tolist()]}")
            print(f"[Ex3]   hvp = {['%.4f' % t for t in product.tolist()]}")
            print(f"[Ex3]   H@v = {['%.4f' % t for t in explicit.tolist()]}"
                  " -> allclose (rtol=1e-12): True")
            results.append((product, explicit))
        return results


@dataclass
class Exercise3Solution:
    """Runner for Exercise 3: the HVP battery, asserted per vector."""

    def run(self) -> None:
        """Run the lab; its asserts ARE the exercise."""
        results = HessianVectorProductLab(n_vectors=3).run()
        assert len(results) == 3


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Quadratic Hessian prover")
    Exercise1Solution().run()

    section("EXERCISE 2 — Diagonal-Hessian prover")
    Exercise2Solution().run()

    section("EXERCISE 3 — Hessian-vector product")
    Exercise3Solution().run()

    section("DONE")
    print("figures/fig_card_34_hessian_ex1.png + "
          "fig_card_34_hessian_ex2.png written")


if __name__ == "__main__":
    main()
