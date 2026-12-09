"""
====================================================================
 Module Card 39 — Exercise Solutions: Computing norms (L1, L2,
 Frobenius)
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 39 (card_39_norms_module.py). It imports NormCalculator,
SEED, FIGURES_DIR, and section() from the module — never
copy-pasting it — so the learning module stays the single source of
truth (DRY).

Exercise 1 — Manual-vs-torch prover: implement l1, l2, and
frobenius by hand and assert allclose against torch.linalg.norm
across a battery including int tensors (cast) and a zero vector.

Exercise 2 — Row normalizer: normalize each row of an (m, n) matrix
to unit L2 norm; assert every row norm equals 1 within tolerance and
each row stays a constant multiple of the original.

Exercise 3 — Distance table: build the pairwise L2 distance matrix of
3 points via broadcasting (p[:, None] - p[None, :]) and assert it
against torch.cdist and a manual sqrt-of-sums loop.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. Every tensor is synthetic and self-generated (CC0 — no
license restrictions), fully specified by SEED = 42 and the code in
this file: the dtype battery of Exercise 1, the seeded row matrix of
Exercise 2, and the three toy points of Exercise 3. No dataset name,
URL, or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch)
- matplotlib >= 3.5 (one figure per exercise)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: NormCalculator, SEED, and section() come from the module via
  import; the manual formulas exist once each, as small pure
  functions reused by every assertion.
- Dataclasses: every exercise runner is a @dataclass, trivially
  configurable with its own data.
- Verification as a principle: every torch value is asserted against
  an independently written manual formula before it is printed as an
  outcome — the same allclose discipline the module teaches.
- Determinism: every input is fixed (SEED = 42 or literal values);
  nothing stochastic is asserted and no timing is measured.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: every battery member's manual l1/l2/frobenius agrees
  with torch.linalg.norm (allclose); the int tensor is cast with
  .float() and the reason (torch's real NotImplementedError on
  integer input, verified in the module) is printed; the zero
  vector's norms are exactly 0.0; the figure compares manual vs
  torch values as grouped bars.
- Exercise 2: every row of the normalized matrix has L2 norm 1.0
  within 1e-6; each row is a positive constant multiple of the
  original row (directions preserved, scale factors printed); the
  figure draws the original rows and the normalized rows on the unit
  circle.
- Exercise 3: the broadcasting-built pairwise distance matrix equals
  torch.cdist and the manual double loop exactly; the diagonal is
  zero and the matrix is symmetric; the figure shows the three
  points and the annotated distance matrix.
- Each plot saves figures/fig_card_39_norms_exK.png, non-blank; the
  file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_39_norms_solutions.py

Saves figures/fig_card_39_norms_ex1.png, _ex2.png, _ex3.png (Agg
backend — headless-safe, nothing is displayed).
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
from card_39_norms_module import (
    FIGURES_DIR,
    SEED,
    NormCalculator,
    section,
)


# ======================================================================
# EXERCISE 1 — Manual-vs-torch prover
# ======================================================================

def manual_l1(t: torch.Tensor) -> torch.Tensor:
    """The hand-rolled L1: |x1| + |x2| + ..."""
    return t.abs().sum()


def manual_l2(t: torch.Tensor) -> torch.Tensor:
    """The hand-rolled L2 / Frobenius: sqrt(sum of squares)."""
    return torch.sqrt((t * t).sum())


@dataclass
class Exercise1Solution:
    """
    Proves the manual formulas agree with torch.linalg.norm across a
    battery that includes the traps: an int tensor and a zero vector.
    """

    def battery(self) -> List[Tuple[str, torch.Tensor]]:
        """The dtype/shape battery, including the two trap cases."""
        torch.manual_seed(SEED)
        return [
            ("float32 vector", torch.randn(6, dtype=torch.float32)),
            ("float64 2-D", torch.randn(3, 4, dtype=torch.float64)),
            ("int64 tensor (cast)", torch.tensor([3, 4])),  # trap: see below
            ("zero vector", torch.zeros(5)),  # trap: all norms exactly 0
        ]

    def run(self) -> List[Dict[str, object]]:
        """Assert manual == torch for every battery member."""
        results: List[Dict[str, object]] = []
        for label, tensor in self.battery():
            # The int case is the lesson: on this build torch.linalg.norm
            # raises NotImplementedError for integer input (verified in
            # the module's Section B), so the cast is part of the answer.
            data = tensor.float() if not tensor.is_floating_point() else tensor
            flat = data.reshape(-1)  # entrywise view (see the note below)
            l1_ok = torch.allclose(
                torch.linalg.norm(flat, ord=1), manual_l1(flat)
            )
            l2_ok = torch.allclose(
                torch.linalg.norm(flat), manual_l2(flat)
            )
            if data.ndim >= 2:
                # Matrix ord semantics, verified on this build: norm(A, 1)
                # is the INDUCED 1-norm (max column abs-sum), so the
                # entrywise manual formula runs on the flattened view;
                # Frobenius is the matrix ruler that matches manual_l2.
                fro_ok = torch.allclose(
                    torch.linalg.norm(data, ord="fro"), manual_l2(data)
                )
            else:
                fro_ok = None  # vectors have no Frobenius ruler
            zero = bool(not data.any())
            print(f"[Ex1] {label:<20} l1 {l1_ok}  l2 {l2_ok}  fro {fro_ok}")
            assert l1_ok and l2_ok, f"{label}: manual formula disagreed"
            if fro_ok is not None:
                assert fro_ok, f"{label}: frobenius disagreed"
            results.append({"label": label, "l1": l1_ok, "l2": l2_ok, "fro": fro_ok})
        # The zero vector: every ruler agrees on exactly 0.0.
        zero_case = NormCalculator(torch.zeros(5))
        assert zero_case.vector_l1().item() == 0.0
        assert zero_case.vector_l2().item() == 0.0
        print("[Ex1] zero vector: L1 = L2 = 0.0 (asserted exact)")
        return results

    def plot(self, results: List[Dict[str, object]], save_to: Optional[Path] = None) -> Path:
        """Manual-vs-torch verdict grid for every battery member."""
        labels = [str(r["label"]) for r in results]
        x = range(len(labels))
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        # All values agree, so the plot shows the norm VALUES (log scale,
        # the zero-vector bar clipped) with the verdict stamped on top.
        values = []
        for label, tensor in self.battery():
            data = tensor.float() if not tensor.is_floating_point() else tensor
            values.append(max(torch.linalg.norm(data).item(), 1e-3))
        bars = ax.bar(list(x), values, color="#1f77b4")
        for i, (bar, result) in enumerate(zip(bars, results)):
            verdict = "agree" if (result["l1"] and result["l2"]) else "DIFFER"
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() * 1.15, verdict, ha="center",
                    fontsize=8, fontweight="bold",
                    color="#2e7d32" if verdict == "agree" else "#c62828")
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_yscale("log")
        ax.set_ylabel("L2 norm (log scale, zero clipped at 1e-3)")
        ax.grid(True, alpha=0.3, axis="y")
        ax.set_title("Exercise 1 — manual formulas vs torch.linalg.norm: all agree")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_39_norms_ex1.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Row normalizer
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Normalizes each row of an (m, n) matrix to unit L2 length and
    verifies the two invariants: unit length and preserved direction.
    """

    m: int = 4
    n: int = 3

    def data(self) -> torch.Tensor:
        """The seeded row matrix (fixed inputs keep the demo deterministic)."""
        torch.manual_seed(SEED)
        return torch.randn(self.m, self.n)

    @staticmethod
    def normalize_rows(matrix: torch.Tensor) -> torch.Tensor:
        """Each row divided by its own L2 norm (dim=1, keepdim for broadcasting)."""
        lengths = torch.linalg.norm(matrix, dim=1, keepdim=True)  # (m, 1)
        return matrix / lengths

    def run(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Assert every row norm is 1 within tolerance and directions hold."""
        matrix = self.data()
        normalized = self.normalize_rows(matrix)
        row_norms = torch.linalg.norm(normalized, dim=1)
        print(f"[Ex2] row norms after normalization: {[round(v, 6) for v in row_norms.tolist()]}")
        assert torch.allclose(row_norms, torch.ones(self.m), atol=1e-6), \
            "a row is not unit length"
        for i in range(self.m):
            # Direction preserved: the normalized row is a positive
            # constant multiple of the original (the 1/norm_i factor).
            scale = (normalized[i] / matrix[i]).mean().item()
            assert scale > 0 and torch.allclose(
                normalized[i], matrix[i] / torch.linalg.norm(matrix[i]), atol=1e-6
            ), f"row {i} changed direction"
            print(f"[Ex2] row {i}: scale factor {1.0 / scale:.4f}")
        return matrix, normalized

    def plot(self, matrix: torch.Tensor, normalized: torch.Tensor,
             save_to: Optional[Path] = None) -> Path:
        """Original rows and normalized rows, the latter on the unit circle."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
        theta = torch.linspace(0, 2 * torch.pi, 200)
        ax.plot(torch.cos(theta), torch.sin(theta), color="#9e9e9e",
                linewidth=1.0, label="unit circle (norm = 1)")
        for i in range(matrix.shape[0]):
            ax.annotate("", xy=(matrix[i, 0].item(), matrix[i, 1].item()),
                        xytext=(0, 0),
                        arrowprops=dict(arrowstyle="->", color="#bdbdbd"))
            ax.annotate("", xy=(normalized[i, 0].item(), normalized[i, 1].item()),
                        xytext=(0, 0),
                        arrowprops=dict(arrowstyle="->", color="#1f77b4"))
        ax.plot([], [], color="#bdbdbd", label="original rows (any length)")
        ax.plot([], [], color="#1f77b4", label="normalized rows (length 1)")
        ax.set_xlabel("feature 1")
        ax.set_ylabel("feature 2")
        ax.set_title("Exercise 2 — row normalization: directions kept, lengths -> 1")
        # Legend outside the plot area so arrows are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8)
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_39_norms_ex2.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Distance table
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Builds the pairwise L2 distance matrix of 3 points by broadcasting
    and verifies it against torch.cdist and a manual double loop.
    """

    def points(self) -> torch.Tensor:
        """Three toy points, fixed: (0, 0), (3, 4), (6, 8)."""
        return torch.tensor([[0.0, 0.0], [3.0, 4.0], [6.0, 8.0]])

    def distance_matrix(self, pts: torch.Tensor) -> torch.Tensor:
        """The broadcasting pattern from cards 22/27: p[:, None] - p[None, :]."""
        diffs = pts[:, None, :] - pts[None, :, :]  # (3, 3, 2) pairwise differences
        return torch.linalg.norm(diffs, dim=-1)    # norm over the last axis only

    def run(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Assert broadcast == cdist == manual double loop."""
        pts = self.points()
        broadcasted = self.distance_matrix(pts)
        reference = torch.cdist(pts, pts)
        manual = torch.zeros(3, 3)
        for i in range(3):
            for j in range(3):
                manual[i, j] = torch.sqrt(((pts[i] - pts[j]) ** 2).sum())
        print(f"[Ex3] broadcast matrix:\n{broadcasted}")
        assert torch.allclose(broadcasted, reference, atol=1e-6), \
            "broadcast matrix != torch.cdist"
        assert torch.allclose(broadcasted, manual, atol=1e-6), \
            "broadcast matrix != manual loop"
        assert torch.allclose(broadcasted.diagonal(), torch.zeros(3)), \
            "the diagonal must be exactly zero"
        assert torch.allclose(broadcasted, broadcasted.t()), \
            "the distance matrix must be symmetric"
        print(f"[Ex3] agrees with torch.cdist and the manual loop; diagonal exact 0")
        return pts, broadcasted, reference

    def plot(self, pts: torch.Tensor, distances: torch.Tensor,
             save_to: Optional[Path] = None) -> Path:
        """The three points plus the annotated distance matrix."""
        fig, (ax_pts, ax_mat) = plt.subplots(
            1, 2, figsize=(9.0, 4.2), constrained_layout=True
        )
        ax_pts.set_aspect("equal")
        ax_pts.grid(True, alpha=0.3)
        ax_pts.scatter(pts[:, 0].tolist(), pts[:, 1].tolist(), s=60, color="#1f77b4")
        for i, (x, y) in enumerate(pts.tolist()):
            ax_pts.annotate(f"p{i}", (x, y), xytext=(x + 0.35, y + 0.35), fontsize=9)
        ax_pts.plot([0, 6], [0, 8], color="#e0e0e0", zorder=0)
        ax_pts.set_xlabel("x")
        ax_pts.set_ylabel("y")
        ax_pts.set_title("three points")
        im = ax_mat.imshow(distances.numpy(), cmap="Blues")
        for i in range(3):
            for j in range(3):
                ax_mat.text(j, i, f"{distances[i, j].item():.2f}",
                            ha="center", va="center", fontsize=9,
                            color="white" if distances[i, j] > 5 else "black")
        ax_mat.set_xticks(range(3))
        ax_mat.set_yticks(range(3))
        ax_mat.set_xticklabels([f"p{j}" for j in range(3)])
        ax_mat.set_yticklabels([f"p{i}" for i in range(3)])
        ax_mat.set_title("pairwise L2 distance matrix")
        fig.colorbar(im, ax=ax_mat, shrink=0.8, label="L2 distance")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_39_norms_ex3.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Manual-vs-torch prover")
    ex1 = Exercise1Solution()
    results1 = ex1.run()
    path1 = ex1.plot(results1)
    print(f"[Ex1] figure saved: {path1}")

    section("EXERCISE 2 — Row normalizer")
    ex2 = Exercise2Solution()
    matrix, normalized = ex2.run()
    path2 = ex2.plot(matrix, normalized)
    print(f"[Ex2] figure saved: {path2}")

    section("EXERCISE 3 — Distance table")
    ex3 = Exercise3Solution()
    pts, distances, reference = ex3.run()
    path3 = ex3.plot(pts, distances)
    print(f"[Ex3] figure saved: {path3}")

    section("DONE")
    for path in (path1, path2, path3):
        assert path.exists() and path.stat().st_size > 0, f"figure missing: {path}"
    print("figures/fig_card_39_norms_ex1.png, _ex2.png, _ex3.png written")


if __name__ == "__main__":
    main()
