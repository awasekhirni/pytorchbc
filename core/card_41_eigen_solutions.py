"""
====================================================================
 Module Card 41 — Exercise Solutions: Eigenvalues and eigenvectors
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 41 (card_41_eigen_module.py). It imports the core class
EigenDecomposer, the SEED, FIGURES_DIR, and section() from the module
— never copy-pasting them — so the learning module stays the single
source of truth (DRY).

Exercise 1 — Eigenpair prover: build a seeded symmetric float64
matrix A = B + B.T, decompose it with torch.linalg.eigh, and assert
the defining property A @ v_i ≈ w_i * v_i for EVERY eigenpair i with a
stated tolerance.

Exercise 2 — Reconstruction prover: for the same seeded matrix, assert
V @ torch.diag(w) @ V.T ≈ A and V.T @ V ≈ I with documented
tolerances, and print both residual norms.

Exercise 3 — Matrix power via eigen: assert
V @ torch.diag(w ** 5) @ V.T ≈ A @ A @ A @ A @ A, then show where the
trick breaks for a NON-symmetric matrix.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. Every matrix here is synthetic and self-generated (CC0): a
seeded symmetric 6x6 float64 matrix built from
torch.Generator().manual_seed(SEED) with the fixed SEED = 42 imported
from the module, the hand-checkable constants [[2, 1], [1, 2]] and
[[1, 2], [0.5, 1]], and the rotation matrix [[0, 1], [-1, 0]] whose
genuinely complex eigenvalues (verified on this build) document the
non-symmetric boundary honestly. Generation code lives in this file;
no dataset name, URL, or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates torch.linalg.eig / eigh)
- matplotlib >= 3.5 (one figure per exercise)
- Standard library otherwise: dataclasses, math, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the core class, SEED, FIGURES_DIR, and section() are imported
  from the module; no verification helper is written twice.
- Dataclasses: each exercise is a @dataclass with a documented run()
  (asserting its deterministic outcomes) and a plot() where a figure
  is meaningful.
- Determinism where possible, honest labels where not: every seeded
  input is identical on every run; every assertion states its
  tolerance; nothing stochastic is asserted anywhere in this file.
- Empirical honesty over folklore: the non-symmetric breakage is
  reported with measured errors (the wrong route and the correct
  route), not with a vague warning.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: six per-eigenpair lines print, one per eigenpair of the
  seeded 6x6 symmetric matrix; every residual ||A v_i - w_i v_i||_2
  lands around 1e-15 (stated tolerance: below 1e-10, asserted).
  Saves figures/fig_card_41_eigen_ex1.png, a log-scale bar chart of
  the per-eigenpair residuals against the tolerance line, non-blank.
- Exercise 2: prints the reconstruction residual ||A - V diag(w) V.T||_F
  (around 1e-15, asserted below 1e-10) and the orthonormality residual
  ||V.T V - I||_F (around 1e-15, asserted below 1e-12). Saves
  figures/fig_card_41_eigen_ex2.png: A as a heatmap beside its error
  matrix, non-blank.
- Exercise 3: the symmetric route asserts
  V diag(w^5) V.T ≈ A^5 with w^5 = [1, 243] (hand-checkable) and the
  residual around 1e-14. The non-symmetric matrix [[1, 2], [0.5, 1]]
  then demonstrates the verified boundary: torch.linalg.eig returns a
  complex-dtype eigenvalue tensor (imaginary parts 0.0), and the V.T
  shortcut misses A^5 by more than 1 unit (observed around 24.0,
  asserted > 1.0) while the honest general route through
  torch.linalg.inv(V) reconstructs to around 1e-14 (asserted below
  1e-10). Saves figures/fig_card_41_eigen_ex3.png: both error curves
  against the exponent, non-blank.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_41_eigen_solutions.py

Saves figures/fig_card_41_eigen_ex1.png, ..._ex2.png, ..._ex3.png
(Agg backend — headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt

import torch

# The module file is the single source of truth for the core class, the
# seed, and the figures directory — importing beats duplicating (DRY).
from card_41_eigen_module import (
    FIGURES_DIR,
    SEED,
    EigenDecomposer,
    section,
)


def _seeded_symmetric(n: int = 6) -> torch.Tensor:
    """The exercise matrix: seeded (SEED = 42), symmetric, float64."""
    generator = torch.Generator().manual_seed(SEED)
    B = torch.randn(n, n, generator=generator, dtype=torch.float64)
    return B + B.T


# ======================================================================
# EXERCISE 1 — Eigenpair prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Prove the defining property A @ v_i = w_i * v_i for EVERY eigenpair
    of a seeded symmetric matrix — the card's first benchmark metric,
    checked column by column, never in bulk only.
    """

    n: int = 6
    tol: float = 1e-10  # stated tolerance: float64 residuals land near 1e-15

    def run(self) -> torch.Tensor:
        """Assert every per-eigenpair residual below tol; return them."""
        A = _seeded_symmetric(self.n)
        dec = EigenDecomposer(matrix=A)
        w, V = dec.eigenpairs()
        residuals = dec.eigenpair_residuals(w, V)
        for i in range(self.n):
            print(
                f"[Ex1] i={i}: lambda = {w[i].item():+.6f}, "
                f"||A v - lambda v||_2 = {residuals[i].item():.1e}"
            )
        print(
            f"[Ex1] max residual {residuals.max().item():.1e} "
            f"vs stated tolerance {self.tol:.0e}"
        )
        assert residuals.max().item() < self.tol, \
            "every eigenpair must satisfy A v = lambda v"
        return residuals

    def plot(self, residuals: torch.Tensor, save_to: Optional[Path] = None) -> Path:
        """Log-scale bar chart of the residuals plus the tolerance line."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        indices = range(residuals.shape[0])
        bars = ax.bar(indices, [max(r, 1e-20) for r in residuals.tolist()],
                      color="#1f77b4", label="||A v_i - w_i v_i||_2")
        ax.axhline(self.tol, color="#c62828", ls="--", lw=1.4,
                   label=f"stated tolerance {self.tol:.0e}")
        ax.set_yscale("log")
        ax.set_ylim(1e-17, 1e-8)
        ax.grid(True, which="both", axis="y", alpha=0.35, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_xlabel("eigenpair index i")
        ax.set_ylabel("residual norm (log scale)")
        ax.set_title("Exercise 1 — per-eigenpair residuals (float64)")
        for bar, value in zip(bars, residuals.tolist()):
            ax.text(bar.get_x() + bar.get_width() / 2, max(value, 1e-20) * 2.5,
                    f"{value:.0e}", ha="center", va="bottom", fontsize=8)
        # legend outside the plot area so bars are never covered
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=9)
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_41_eigen_ex1.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Reconstruction prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Prove the two factorization identities on the seeded matrix:
    A ≈ V diag(w) V.T (reconstruction) and V.T V ≈ I (orthonormality).
    """

    n: int = 6
    recon_tol: float = 1e-10  # stated: observed around 1e-15
    orth_tol: float = 1e-12    # stated: observed around 1e-15

    def run(self) -> Tuple[float, float]:
        """Assert both identities with the stated tolerances; print both."""
        A = _seeded_symmetric(self.n)
        dec = EigenDecomposer(matrix=A)
        w, V = dec.eigenpairs()
        A_hat = EigenDecomposer.reconstruct(w, V)
        recon_err = float(torch.linalg.norm(A - A_hat))
        orth_err = EigenDecomposer.orthonormality_residual(V)
        print(f"[Ex2] ||A - V diag(w) V^T||_F = {recon_err:.3e} "
              f"(tolerance {self.recon_tol:.0e})")
        print(f"[Ex2] ||V^T V - I||_F        = {orth_err:.3e} "
              f"(tolerance {self.orth_tol:.0e})")
        assert torch.allclose(A_hat, A, rtol=0.0, atol=self.recon_tol), \
            "V diag(w) V.T must reconstruct A"
        assert torch.allclose(
            V.T @ V, torch.eye(self.n, dtype=torch.float64), rtol=0.0, atol=self.orth_tol
        ), "V's columns must be orthonormal"
        return recon_err, orth_err

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Heatmaps of A and of the reconstruction error A - A_hat."""
        A = _seeded_symmetric(self.n)
        dec = EigenDecomposer(matrix=A)
        w, V = dec.eigenpairs()
        error = (A - EigenDecomposer.reconstruct(w, V)).abs()
        fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.2), constrained_layout=True)
        first = axes[0].imshow(A.numpy(), cmap="RdBu_r",
                               vmin=-A.abs().max().item(), vmax=A.abs().max().item())
        axes[0].set_title("A (seeded symmetric, float64)")
        fig.colorbar(first, ax=axes[0], shrink=0.85)
        second = axes[1].imshow(error.numpy(), cmap="viridis")
        axes[1].set_title(f"|A - V diag(w) V^T|  (max {error.max().item():.1e})")
        fig.colorbar(second, ax=axes[1], shrink=0.85)
        for ax in axes:
            ax.set_xlabel("column")
            ax.set_ylabel("row")
        fig.suptitle("Exercise 2 — reconstruction at machine precision")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_41_eigen_ex2.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Matrix power via eigen
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    The symmetric power trick A^k = V diag(w^k) V.T, asserted against
    explicit matmuls — then the honest boundary: on a NON-symmetric
    matrix the shortcut breaks, and the measured errors say by how much.
    """

    power_tol: float = 1e-10  # stated: symmetric route lands near 1e-14

    def run(self) -> Tuple[float, float]:
        """
        Assert the symmetric route; measure the non-symmetric breakage.

        Returns
        -------
        (symmetric_err, nonsym_wrong_err) :
            The power-5 error of the eigen route on the symmetric
            matrix and of the V.T shortcut on the non-symmetric one —
            the pair of numbers that carries the whole lesson.
        """
        # -- the symmetric route: hand-checkable -----------------------
        A = torch.tensor([[2.0, 1.0], [1.0, 2.0]], dtype=torch.float64)
        dec = EigenDecomposer(matrix=A)
        w, V = dec.eigenpairs()
        print(f"[Ex3] symmetric [[2,1],[1,2]]: w^5 = {(w ** 5).tolist()} "
              "(hand: 1^5 = 1, 3^5 = 243)")
        eigen_route = dec.matrix_power(5, w, V)
        direct = A @ A @ A @ A @ A
        symmetric_err = float(torch.linalg.norm(eigen_route - direct))
        print(f"[Ex3] ||V diag(w^5) V.T - A^5||_F = {symmetric_err:.1e} "
              f"(tolerance {self.power_tol:.0e})")
        assert torch.allclose(eigen_route, direct, rtol=0.0, atol=self.power_tol), \
            "the symmetric eigen route must match the explicit matmuls"

        # -- the honest boundary: a NON-symmetric matrix ---------------
        G = torch.tensor([[1.0, 2.0], [0.5, 1.0]], dtype=torch.float64)
        w_g, V_g = torch.linalg.eig(G)
        print(f"[Ex3] non-symmetric [[1,2],[0.5,1]]: torch.linalg.eig returns "
              f"dtype {w_g.dtype} (imaginary parts {w_g.imag.abs().max().item():.1e})")
        wrong = V_g @ torch.diag(w_g ** 5) @ V_g.T  # the symmetric shortcut — NOT valid here
        right = V_g @ torch.diag(w_g ** 5) @ torch.linalg.inv(V_g)  # the honest general route
        direct_g = G @ G @ G @ G @ G
        wrong_err = float(torch.linalg.norm(direct_g - wrong))
        right_err = float(torch.linalg.norm(direct_g - right))
        orth_gap = float(torch.linalg.norm(V_g.T @ V_g - torch.eye(2, dtype=torch.complex128)))
        print(f"[Ex3] ||V_g^T V_g - I||_F = {orth_gap:.2f}  (V_g is NOT orthogonal)")
        print(f"[Ex3] power-5 error via V.T shortcut : {wrong_err:.2f}  (WRONG route)")
        print(f"[Ex3] power-5 error via inv(V) route : {right_err:.1e}  (correct route)")
        rotation = torch.tensor([[0.0, 1.0], [-1.0, 0.0]], dtype=torch.float64)
        rotation_eigs = torch.linalg.eigvals(rotation)
        print(f"[Ex3] and with genuinely complex eigenvalues: "
              f"eigvals([[0,1],[-1,0]]) = {rotation_eigs.tolist()}")
        assert w_g.is_complex(), \
            "eig must return complex dtype for real non-symmetric input (verified)"
        assert right_err < 1e-10, "the inv(V) route must reconstruct the power"
        assert wrong_err > 1.0, "the V.T shortcut must measurably FAIL here"
        return symmetric_err, wrong_err

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Power errors vs exponent: flat machine noise vs a growing failure."""
        A = torch.tensor([[2.0, 1.0], [1.0, 2.0]], dtype=torch.float64)
        dec = EigenDecomposer(matrix=A)
        w, V = dec.eigenpairs()
        G = torch.tensor([[1.0, 2.0], [0.5, 1.0]], dtype=torch.float64)
        w_g, V_g = torch.linalg.eig(G)

        exponents: List[int] = list(range(1, 9))
        symmetric_errors: List[float] = []
        wrong_route_errors: List[float] = []
        for k in exponents:
            direct = torch.linalg.matrix_power(A, k)
            symmetric_errors.append(
                float(torch.linalg.norm(dec.matrix_power(k, w, V) - direct))
            )
            direct_g = torch.linalg.matrix_power(G, k)
            wrong_route_errors.append(
                float(torch.linalg.norm(
                    V_g @ torch.diag(w_g ** k) @ V_g.T - direct_g
                ))
            )

        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        symmetric_floor = [max(e, 1e-16) for e in symmetric_errors]
        wrong_floor = [max(e, 1e-16) for e in wrong_route_errors]
        ax.plot(exponents, symmetric_floor,
                "o-", color="#2e7d32", lw=1.8, ms=5,
                label="symmetric A: eigen route")
        ax.plot(exponents, wrong_floor,
                "s-", color="#c62828", lw=1.8, ms=5,
                label="non-symmetric A: V.T shortcut")
        ax.fill_between(exponents, 1e-16, wrong_floor, color="#c62828", alpha=0.12)
        ax.fill_between(exponents, 1e-16, symmetric_floor, color="#2e7d32", alpha=0.12)
        ax.set_yscale("log")
        ax.set_ylim(1e-16, max(wrong_floor) * 20.0)
        ax.grid(True, which="both", alpha=0.35, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_xlabel("exponent k")
        ax.set_ylabel("||eigen route - A^k||_F (log scale)")
        ax.set_title("Exercise 3 — where the matrix-power trick works and breaks")
        ax.set_xticks(exponents)
        # legend outside the plot area so the curves are never covered
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=9)
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_41_eigen_ex3.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers, then report DONE."""
    section("EXERCISE 1 — Eigenpair prover")
    ex1 = Exercise1Solution()
    residuals = ex1.run()
    fig1 = ex1.plot(residuals)
    print(f"[Ex1] figure saved: {fig1}")

    section("EXERCISE 2 — Reconstruction prover")
    ex2 = Exercise2Solution()
    ex2.run()
    fig2 = ex2.plot()
    print(f"[Ex2] figure saved: {fig2}")

    section("EXERCISE 3 — Matrix power via eigen")
    ex3 = Exercise3Solution()
    ex3.run()
    fig3 = ex3.plot()
    print(f"[Ex3] figure saved: {fig3}")

    section("DONE")
    print("figures/fig_card_41_eigen_ex1.png + ..._ex2.png + ..._ex3.png written")


if __name__ == "__main__":
    main()
