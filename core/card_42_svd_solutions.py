"""
====================================================================
 Module Card 42 — Exercise Solutions: Singular Value Decomposition
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 42 (card_42_svd_module.py). It imports the core class
SVDecomposer, the SEED, FIGURES_DIR, and section() from the module
— never copy-pasting them — so the learning module stays the single
source of truth (DRY).

Exercise 1 — Reconstruction prover: for seeded square, tall, and wide
float64 matrices, assert U @ torch.diag(S) @ Vh ≈ A for the economy
form, and the sliced rule U[:, :k] @ torch.diag(S) @ Vh[:k, :] ≈ A
with k = len(S) for full_matrices=True.

Exercise 2 — Rank detector: construct matrices of known rank r = 1,
2, 3 as sums of r seeded outer products, and assert
count(S > tol) == r for each, with the tolerance choice documented.

Exercise 3 — Low-rank compressor: for a seeded matrix, truncate to
rank k = 1, 2, 3 and assert ||A - A_k||_F ≈ sqrt(sum(S[k:]^2)) (the
Eckart-Young theorem) and that the error decreases with k.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. Every matrix here is synthetic and self-generated (CC0):
seeded random matrices from torch.Generator().manual_seed(SEED) with
the fixed SEED = 42 imported from the module, and matrices of known
rank r built as sums of r seeded outer products (the ground-truth
construction the rank assertions rest on). Generation code lives in
this file; no dataset name, URL, or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates torch.linalg.svd / svdvals)
- matplotlib >= 3.5 (one figure per exercise)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the core class, SEED, FIGURES_DIR, and section() are imported
  from the module; no verification helper is written twice.
- Dataclasses: each exercise is a @dataclass with a documented run()
  (asserting its deterministic outcomes) and a plot() where a figure
  is meaningful.
- Determinism where possible, honest labels where not: every seeded
  input is identical on every run; every assertion states its
  tolerance; nothing stochastic is asserted anywhere in this file.
- Ground truth by construction: the rank exercises never test the SVD
  against itself — they build matrices whose rank is known by
  construction, so a wrong tolerance fails loudly.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: for the seeded square (4x4), tall (6x2), and wide (2x6)
  matrices, every economy reconstruction
  ||U diag(S) Vh - A||_F lands around 1e-15 and every full-form
  reconstruction holds equally (stated tolerance: below 1e-10,
  asserted); the shape lines print each factor's shape. Saves
  figures/fig_card_42_svd_ex1.png: reconstruction errors per shape
  and form on a log scale, non-blank.
- Exercise 2: for the seeded rank-1, rank-2, and rank-3 matrices
  (6x4, built as summed outer products), the detected rank equals the
  constructed rank exactly (asserted) with the documented dtype-aware
  tolerance rule max(m, n) * S.max() * eps; a fixed 1e-8 is also
  printed for comparison. Saves figures/fig_card_42_svd_ex2.png: the
  three singular-value spectra on a log scale with the tolerance
  lines overlaid, non-blank.
- Exercise 3: for the seeded 5x4 matrix, the measured error
  ||A - A_k||_F equals the Eckart-Young prediction
  sqrt(sum(S[k:]^2)) for k = 1, 2, 3 to around 1e-16 (stated
  tolerance: 1e-10, asserted) and decreases strictly with k
  (asserted). Saves figures/fig_card_42_svd_ex3.png: the measured
  errors and the predicted curve overlaid, non-blank.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_42_svd_solutions.py

Saves figures/fig_card_42_svd_ex1.png, ..._ex2.png, ..._ex3.png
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
from card_42_svd_module import (
    FIGURES_DIR,
    SEED,
    SVDecomposer,
    section,
)


def _seeded_matrix(rows: int, cols: int) -> torch.Tensor:
    """A seeded float64 matrix — the module's own generation pattern."""
    generator = torch.Generator().manual_seed(SEED)
    return torch.randn(rows, cols, generator=generator, dtype=torch.float64)


def _seeded_rank_r(rows: int, cols: int, r: int) -> torch.Tensor:
    """A seeded matrix of KNOWN rank r, built as a sum of r outer products."""
    generator = torch.Generator().manual_seed(SEED)
    total = torch.zeros(rows, cols, dtype=torch.float64)
    for _ in range(r):
        left = torch.randn(rows, 1, generator=generator, dtype=torch.float64)
        right = torch.randn(1, cols, generator=generator, dtype=torch.float64)
        total += left @ right
    return total


# ======================================================================
# EXERCISE 1 — Reconstruction prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Prove A ≈ U @ diag(S) @ Vh on square, tall, and wide matrices,
    for BOTH the economy form and the sliced full form.
    """

    shapes: Tuple[Tuple[int, int], ...] = ((4, 4), (6, 2), (2, 6))
    tol: float = 1e-10  # stated tolerance: observed errors land around 1e-15

    def run(self) -> Dict[str, float]:
        """Assert every reconstruction below tol; return the error map."""
        results: Dict[str, float] = {}
        for rows, cols in self.shapes:
            A = _seeded_matrix(rows, cols)
            for full in (False, True):
                dec = SVDecomposer(matrix=A, full_matrices=full)
                U, S, Vh = dec.decompose()
                error = float(torch.linalg.norm(A - SVDecomposer.reconstruct(U, S, Vh)))
                label = f"{rows}x{cols} full={full}"
                print(
                    f"[Ex1] {label:<16} U{tuple(U.shape)} S{tuple(S.shape)} "
                    f"Vh{tuple(Vh.shape)} -> recon err {error:.1e}"
                )
                assert error < self.tol, f"reconstruction must hold for {label}"
                results[label] = error
        return results

    def plot(self, results: Dict[str, float], save_to: Optional[Path] = None) -> Path:
        """Log-scale bar chart of the reconstruction error per shape and form."""
        fig, ax = plt.subplots(figsize=(9.0, 4.2), constrained_layout=True)
        labels = list(results)
        errors = [max(results[k], 1e-20) for k in labels]
        bars = ax.bar(range(len(labels)), errors, color="#1f77b4",
                      label="||A - U diag(S) Vh||_F")
        ax.axhline(self.tol, color="#c62828", ls="--", lw=1.4,
                   label=f"stated tolerance {self.tol:.0e}")
        ax.set_yscale("log")
        ax.set_ylim(1e-17, 1e-8)
        ax.grid(True, which="both", axis="y", alpha=0.35, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=20, fontsize=8)
        ax.set_xlabel("matrix shape and svd form")
        ax.set_ylabel("reconstruction error (log scale)")
        ax.set_title("Exercise 1 — reconstruction holds for every shape and form")
        for bar, error in zip(bars, errors):
            ax.text(bar.get_x() + bar.get_width() / 2, error * 2.0,
                    f"{error:.0e}", ha="center", va="bottom", fontsize=7.5)
        # legend outside the plot area so bars are never covered
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=9)
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_42_svd_ex1.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Rank detector
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Detect the constructed rank of seeded matrices by counting the
    singular values above a documented, dtype-aware tolerance.
    """

    rows: int = 6
    cols: int = 4
    ranks: Tuple[int, ...] = (1, 2, 3)

    def tolerance(self, S: torch.Tensor) -> float:
        """
        The documented dtype-aware rule: max(m, n) * S.max() * eps.

        It adapts to dtype (float32 vs float64) and to the matrix's
        scale, so one rule serves both — the property a fixed cutoff
        like 1e-8 lacks (1e-8 is also printed for comparison only).
        """
        eps = torch.finfo(S.dtype).eps
        return float(max(self.rows, self.cols) * S.max().item() * eps)

    def run(self) -> Dict[int, List[float]]:
        """Assert count(S > tol) == r for every constructed rank r."""
        spectra: Dict[int, List[float]] = {}
        for r in self.ranks:
            A = _seeded_rank_r(self.rows, self.cols, r)
            dec = SVDecomposer(matrix=A)
            S = dec.singular_values()
            tol = self.tolerance(S)
            detected = dec.rank(tol=tol, S=S)
            spectra[r] = S.tolist()
            print(
                f"[Ex2] constructed rank {r}: detected {detected} with "
                f"tol {tol:.2e} (rule max(m,n)*S.max()*eps); "
                f"fixed 1e-8 would also give {int((S > 1e-8).sum())}"
            )
            assert detected == r, f"rank {r} must be detected, got {detected}"
        return spectra

    def plot(self, spectra: Dict[int, List[float]], save_to: Optional[Path] = None) -> Path:
        """The three singular-value spectra on a log scale with tolerance lines."""
        fig, ax = plt.subplots(figsize=(8.2, 4.2), constrained_layout=True)
        colors = {1: "#c62828", 2: "#ef6c00", 3: "#2e7d32"}
        for r, values in spectra.items():
            S = torch.tensor(values, dtype=torch.float64)
            tol = self.tolerance(S)
            indices = range(1, len(values) + 1)
            ax.plot(indices, [max(v, 1e-20) for v in values], "o-", ms=6,
                    color=colors[r], label=f"constructed rank {r}")
            ax.axhline(tol, ls="--", lw=1.0, color=colors[r], alpha=0.55,
                       label=f"tol for rank {r} ({tol:.1e})")
        ax.set_yscale("log")
        ax.set_ylim(1e-18, 1e2)
        ax.grid(True, which="both", alpha=0.35, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_xlabel("singular value index (1 = largest)")
        ax.set_ylabel("singular value (log scale)")
        ax.set_title("Exercise 2 — the spectrum reveals the constructed rank")
        # legend outside the plot area so the curves are never covered
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=7.5, ncol=3)
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_42_svd_ex2.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Low-rank compressor
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Compress a seeded matrix to rank k and prove the Eckart-Young
    theorem on the way: the truncation error IS the tail of the
    spectrum, and it strictly decreases as k grows.
    """

    rows: int = 5
    cols: int = 4
    ks: Tuple[int, ...] = (1, 2, 3)
    tol: float = 1e-10  # stated tolerance: observed agreement around 1e-16

    def run(self) -> Dict[int, Tuple[float, float]]:
        """Assert the theorem for every k; return (measured, predicted)."""
        A = _seeded_matrix(self.rows, self.cols)
        dec = SVDecomposer(matrix=A)
        U, S, Vh = dec.decompose()
        results: Dict[int, Tuple[float, float]] = {}
        for k in self.ks:
            actual, predicted = dec.low_rank_error(k, U, S, Vh)
            results[k] = (actual, predicted)
            print(
                f"[Ex3] k={k}: measured ||A - A_k||_F = {actual:.12e}, "
                f"predicted sqrt(sum(S[k:]^2)) = {predicted:.12e}"
            )
            assert abs(actual - predicted) < self.tol, \
                f"Eckart-Young must hold at k={k}"
        measured = [results[k][0] for k in self.ks]
        assert all(later < earlier for earlier, later in zip(measured, measured[1:])), \
            "the compression error must strictly decrease with k"
        return results

    def plot(self, results: Dict[int, Tuple[float, float]], save_to: Optional[Path] = None) -> Path:
        """Measured errors vs the Eckart-Young prediction, overlaid."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        ks = list(results)
        predicted = [results[k][1] for k in ks]
        measured = [results[k][0] for k in ks]
        ax.plot(ks, predicted, "--", lw=1.8, color="#c62828",
                label="Eckart-Young prediction sqrt(sum(S[k:]^2))")
        ax.plot(ks, measured, "o", ms=8, color="#1f77b4",
                label="measured ||A - A_k||_F")
        for k in ks:
            ax.annotate(f"k={k}", (k, results[k][0]), textcoords="offset points",
                        xytext=(6, 6), fontsize=9)
        ax.set_xlabel("kept rank k")
        ax.set_ylabel("reconstruction error (Frobenius)")
        ax.set_title("Exercise 3 — truncation error = the discarded spectrum")
        ax.set_xticks(ks)
        ax.set_ylim(0.0, max(predicted) * 1.2)
        ax.grid(True, alpha=0.35, lw=0.6)
        ax.set_axisbelow(True)
        # legend outside the plot area so the curve is never covered
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8.5)
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_42_svd_ex3.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers, then report DONE."""
    section("EXERCISE 1 — Reconstruction prover")
    ex1 = Exercise1Solution()
    results1 = ex1.run()
    fig1 = ex1.plot(results1)
    print(f"[Ex1] figure saved: {fig1}")

    section("EXERCISE 2 — Rank detector")
    ex2 = Exercise2Solution()
    spectra = ex2.run()
    fig2 = ex2.plot(spectra)
    print(f"[Ex2] figure saved: {fig2}")

    section("EXERCISE 3 — Low-rank compressor")
    ex3 = Exercise3Solution()
    results3 = ex3.run()
    fig3 = ex3.plot(results3)
    print(f"[Ex3] figure saved: {fig3}")

    section("DONE")
    print("figures/fig_card_42_svd_ex1.png + ..._ex2.png + ..._ex3.png written")


if __name__ == "__main__":
    main()
