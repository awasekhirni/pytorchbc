"""
====================================================================
 Module Card 06 — Exercise Solutions: Create identity matrices and
 diagonal tensors
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 06 (card_06_eye_diag_module.py). It imports
DiagonalTensorFactory, SEED, FIGURES_DIR, and section() from the
module — never copy-pasting the core implementation — so the learning
module stays the single source of truth (DRY).

Exercise 1 — Tridiagonal band matrix: build the 5x5 Laplacian-style
band (-1, 2, -1) from three vectors using torch.diag and offsets.

Exercise 2 — Covariance diagonal and symmetry: build a seeded random
A, form C = A @ A.T, extract the main diagonal of C, and verify that
diag(C) equals diag(C.T).

Exercise 3 — Adjacency from an edge list: scatter ones at (i, j)
pairs, remove the planted self-loops with a diag-based mask, and
verify degrees.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. All inputs are self-generated synthetic values (CC0): constant
band vectors for Exercise 1, a random source matrix for Exercise 2
built from torch.Generator().manual_seed(SEED) with SEED = 42
imported from the module (identical on every run), and a fixed
six-node toy edge list with two planted self-loops for Exercise 3.
No dataset name, URL, or license is claimed, because none is used.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch)
- matplotlib >= 3.5 (Exercise 1, 2 and 3 figures)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: DiagonalTensorFactory, SEED, FIGURES_DIR, and section() come
  from the module via import; the band assembly, the covariance check,
  and the adjacency cleanup each live in exactly one place.
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own configuration and inspectable at a glance.
- Single responsibility: each exercise owns exactly one computing
  method (run) and one plotting method (plot); neither calls another
  exercise.
- Determinism where possible, honest labels where not: every expected
  value in the assertions is a literal; there is no stochastic output
  anywhere in this file, so nothing needs an indicative label.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: the band matrix has shape (5, 5); its main diagonal is
  exactly [2, 2, 2, 2, 2]; its k=1 and k=-1 diagonals are exactly
  [-1, -1, -1, -1]; it is symmetric; the corners are zero; saves
  figures/fig_card_06_eye_diag_ex1.png, non-blank.
- Exercise 2: C = A @ A.T is symmetric; diag(C) equals diag(C.T)
  exactly (torch.equal); diag(C) equals the row-wise sum of squares of
  A to within 1e-5; saves figures/fig_card_06_eye_diag_ex2.png,
  non-blank.
- Exercise 3: before cleanup the adjacency has ones at (2, 2) and
  (5, 5); after the diag-based mask the diagonal is all zeros; degrees
  drop by exactly one at nodes 2 and 5 and are unchanged elsewhere
  (before [1, 1, 2, 1, 1, 1], after [1, 1, 1, 1, 1, 0]); saves
  figures/fig_card_06_eye_diag_ex3.png, non-blank.
- The file exits 0 only after every assertion above has passed.

SECTION 6 — HOW TO RUN

    python card_06_eye_diag_solutions.py

Saves figures/fig_card_06_eye_diag_ex1.png, _ex2.png and _ex3.png
(Agg backend — headless-safe, nothing is displayed). Works offline on
CPU-only and GPU hosts alike.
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

# The module file is the single source of truth for the core class,
# the seed, the figures directory, and the section printer.
from card_06_eye_diag_module import (
    FIGURES_DIR,
    SEED,
    DiagonalTensorFactory,
    section,
)


def _save(fig: "plt.Figure", target: Path) -> Path:
    """Save a figure to `target` and close it (headless hygiene)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return target


# ======================================================================
# EXERCISE 1 — Tridiagonal band matrix
# ======================================================================

@dataclass
class TridiagonalBand:
    """
    A tridiagonal band matrix assembled from three vectors with diag.

    Attributes
    ----------
    size : int
        Side length n of the n-by-n band matrix.
    main_value : float
        Value on the main diagonal (the Laplacian convention: 2).
    side_value : float
        Value on both flanking diagonals (the Laplacian convention:
        -1, one above and one below the main diagonal).
    """

    size: int = 5
    main_value: float = 2.0
    side_value: float = -1.0

    def build(self) -> torch.Tensor:
        """
        Assemble the band: diag(main) + diag(side, 1) + diag(side, -1).

        The length rule from the card's offset metric is respected by
        construction: the main strip has n entries, the flanking
        strips n-1 each, so the diagonal() builders never receive a
        vector of the wrong length.
        """
        n = self.size
        main = torch.full((n,), self.main_value)
        sides = torch.full((n - 1,), self.side_value)
        return (
            torch.diag(main)
            + torch.diag(sides, diagonal=1)
            + torch.diag(sides, diagonal=-1)
        )


@dataclass
class Exercise1Solution:
    """Runner for Exercise 1: build, assert, and plot the band matrix."""

    def run(self) -> torch.Tensor:
        """Assemble the 5x5 band and assert its contract."""
        band = TridiagonalBand().build()

        # Shape and band values, asserted against literals.
        assert tuple(band.shape) == (5, 5), "band must be 5x5"
        assert torch.equal(
            band.diagonal(), torch.full((5,), 2.0)
        ), "main diagonal must be [2, 2, 2, 2, 2]"
        assert torch.equal(
            band.diagonal(offset=1), torch.full((4,), -1.0)
        ), "the k=1 strip must hold four -1 entries (n - |k| = 4)"
        assert torch.equal(
            band.diagonal(offset=-1), torch.full((4,), -1.0)
        ), "the k=-1 strip must hold four -1 entries"
        assert torch.equal(band, band.t()), "the Laplacian band is symmetric"
        assert band[0, 4].item() == 0.0 and band[4, 0].item() == 0.0, \
            "the far corners stay zero"

        print(f"[Ex1] band shape {tuple(band.shape)}, "
              f"main diag {band.diagonal().tolist()}")
        print(f"[Ex1] k=+1 strip {band.diagonal(offset=1).tolist()} "
              f"(length {band.diagonal(offset=1).numel()} = n - |k|)")
        print(f"[Ex1] symmetric: {torch.equal(band, band.t())}; "
              f"corners zero: {band[0, 4].item() == 0.0}")

        fig_path = self.plot(band)
        assert fig_path.exists() and fig_path.stat().st_size > 0
        return band

    def plot(self, band: torch.Tensor, save_to: Optional[Path] = None) -> Path:
        """Draw the band pattern with annotated values."""
        fig, ax = plt.subplots(figsize=(6.4, 4.6), constrained_layout=True)
        data = band.numpy()
        ax.imshow(data, cmap="Blues", vmin=0.0, vmax=abs(data).max())
        for r in range(data.shape[0]):
            for c in range(data.shape[1]):
                ax.text(
                    c, r, f"{data[r, c]:g}", ha="center", va="center",
                    fontsize=9, color="white" if abs(data[r, c]) > 1.0 else "#263238",
                )
        ax.set_xticks(range(5))
        ax.set_yticks(range(5))
        ax.set_xlabel("column")
        ax.set_ylabel("row")
        ax.set_title(
            "Exercise 1 — tridiagonal band: diag(2) + diag(-1, k=1) + diag(-1, k=-1)"
        )
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_06_eye_diag_ex1.png"
        )
        return _save(fig, target)


# ======================================================================
# EXERCISE 2 — Covariance diagonal and symmetry
# ======================================================================

@dataclass
class CovarianceDiagonal:
    """
    A covariance-like matrix C = A @ A.T from a seeded random source.

    The seed fixes A, so every printed and asserted value below is a
    literal fact about this exact matrix, identical on every run.
    """

    size: int = 4

    def source(self) -> torch.Tensor:
        """The seeded random source matrix A (identical every run)."""
        generator = torch.Generator().manual_seed(SEED)
        return torch.randn((self.size, self.size), generator=generator)

    def covariance(self) -> torch.Tensor:
        """C = A @ A.T — symmetric by construction; the exercise proves it."""
        a = self.source()
        return a @ a.t()


@dataclass
class Exercise2Solution:
    """Runner for Exercise 2: extract, verify, and plot the diagonal."""

    def run(self) -> torch.Tensor:
        """Extract diag(C) and verify the symmetry claims."""
        maker = CovarianceDiagonal()
        cov = maker.covariance()
        d = torch.diagonal(cov)

        # Symmetry via the diagonal: the strip of C equals the strip of C.T.
        assert torch.equal(d, torch.diagonal(cov.t())), \
            "diag(C) must equal diag(C.T)"
        assert torch.allclose(cov, cov.t()), "C must be symmetric"
        # Interpretation: diag(A @ A.T) is the row-wise sum of squares of A.
        assert torch.allclose(d, (maker.source() ** 2).sum(dim=1), rtol=1e-5), \
            "diag(C) must equal the row-wise sum of squares of A"

        print(f"[Ex2] source A seeded with SEED = {SEED}")
        print(f"[Ex2] diag(C) = {[round(v, 4) for v in d.tolist()]}")
        print(f"[Ex2] diag(C) equals diag(C.T): {torch.equal(d, torch.diagonal(cov.t()))}")
        print(f"[Ex2] diag(C) equals row-wise sum of squares of A: True (rtol 1e-5)")

        fig_path = self.plot(cov)
        assert fig_path.exists() and fig_path.stat().st_size > 0
        return d

    def plot(self, cov: torch.Tensor, save_to: Optional[Path] = None) -> Path:
        """Draw the covariance heatmap with the diagonal outlined."""
        fig, ax = plt.subplots(figsize=(6.0, 4.6), constrained_layout=True)
        data = cov.numpy()
        im = ax.imshow(data, cmap="Blues")
        fig.colorbar(im, ax=ax, label="covariance value")
        for r in range(data.shape[0]):
            for c in range(data.shape[1]):
                ax.text(
                    c, r, f"{data[r, c]:.2f}", ha="center", va="center",
                    fontsize=8,
                    color="white" if data[r, c] > 0.55 * data.max() else "#263238",
                    fontweight="bold" if r == c else "normal",
                )
        # Outline the main diagonal cells — the extracted strip.
        for i in range(data.shape[0]):
            ax.add_patch(
                plt.Rectangle(
                    (i - 0.5, i - 0.5), 1.0, 1.0, fill=False,
                    edgecolor="#c62828", linewidth=2.4,
                )
            )
        ax.set_xticks(range(data.shape[0]))
        ax.set_yticks(range(data.shape[0]))
        ax.set_xlabel("feature")
        ax.set_ylabel("feature")
        ax.set_title("Exercise 2 — C = A @ A.T; red cells = extracted diagonal")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_06_eye_diag_ex2.png"
        )
        return _save(fig, target)


# ======================================================================
# EXERCISE 3 — Adjacency from an edge list
# ======================================================================

@dataclass
class AdjacencyBuilder:
    """
    Scatter an edge list into an adjacency grid, then remove
    self-loops with a diag-based mask.

    Attributes
    ----------
    num_nodes : int
        Number of nodes n; the grid is n-by-n.
    edges : tuple of (int, int)
        Directed edges, including two planted self-loops (2, 2) and
        (5, 5) that the cleanup step is supposed to remove.
    """

    num_nodes: int = 6
    edges: Tuple[Tuple[int, int], ...] = (
        (0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (2, 2), (5, 5),
    )

    def adjacency(self, drop_self_loops: bool) -> torch.Tensor:
        """
        Build the adjacency grid; optionally zero the self-loops.

        The mask is diag-based exactly as the exercise asks:
        ones(n, n) - diag(ones(n)) keeps every position except the
        diagonal, so multiplying by it removes exactly the self-loops.
        """
        grid = torch.zeros(
            (self.num_nodes, self.num_nodes), dtype=torch.long
        )
        src = torch.tensor([e[0] for e in self.edges], dtype=torch.long)
        dst = torch.tensor([e[1] for e in self.edges], dtype=torch.long)
        grid[src, dst] = 1  # one vectorized scatter, no Python loop
        if drop_self_loops:
            keep = torch.ones(
                (self.num_nodes, self.num_nodes), dtype=torch.long
            ) - torch.diag(
                torch.ones(self.num_nodes, dtype=torch.long)
            )
            grid = grid * keep
        return grid

    def degrees(self, grid: torch.Tensor) -> List[int]:
        """Out-degrees: the row sums of the adjacency grid."""
        return grid.sum(dim=1).tolist()


@dataclass
class Exercise3Solution:
    """Runner for Exercise 3: build, clean, verify degrees, plot both."""

    def run(self) -> Dict[str, object]:
        """Run the pipeline and assert every degree change."""
        maker = AdjacencyBuilder()
        before = maker.adjacency(drop_self_loops=False)
        after = maker.adjacency(drop_self_loops=True)

        # The planted self-loops exist before the cleanup.
        assert before[2, 2].item() == 1 and before[5, 5].item() == 1, \
            "the toy graph must contain the two planted self-loops"
        # After the diag-based mask: the diagonal is all zeros.
        assert torch.equal(
            torch.diagonal(after), torch.zeros(maker.num_nodes, dtype=torch.long)
        ), "the cleaned adjacency must have a zero diagonal"
        # And every true edge survives.
        for src, dst in maker.edges:
            if src != dst:
                assert after[src, dst].item() == 1, "a true edge was lost"
        # Degrees: exactly the planted loop nodes drop by one.
        deg_before = maker.degrees(before)
        deg_after = maker.degrees(after)
        assert deg_before == [1, 1, 2, 1, 1, 1], "degrees before cleanup"
        assert deg_after == [1, 1, 1, 1, 1, 0], "degrees after cleanup"
        delta = [b - a for b, a in zip(deg_before, deg_after)]
        assert delta == [0, 0, 1, 0, 0, 1], "only the loop nodes may drop"

        print(f"[Ex3] self-loops before cleanup: (2,2) and (5,5) present -> "
              f"diagonal {torch.diagonal(before).tolist()}")
        print(f"[Ex3] diagonal after the diag-based mask: "
              f"{torch.diagonal(after).tolist()} (all zeros)")
        print(f"[Ex3] degrees before: {deg_before}")
        print(f"[Ex3] degrees after : {deg_after} (drops only at nodes 2 and 5)")

        fig_path = self.plot(before, after)
        assert fig_path.exists() and fig_path.stat().st_size > 0
        return {
            "degrees_before": deg_before,
            "degrees_after": deg_after,
            "figure": str(fig_path),
        }

    def plot(
        self,
        before: torch.Tensor,
        after: torch.Tensor,
        save_to: Optional[Path] = None,
    ) -> Path:
        """Show the adjacency before and after the self-loop cleanup."""
        fig, axes = plt.subplots(
            1, 2, figsize=(9.0, 4.4), constrained_layout=True
        )
        for ax, grid, title in (
            (axes[0], before, "before: self-loops at (2,2) and (5,5)"),
            (axes[1], after, "after: diag(ones) mask zeroed the diagonal"),
        ):
            ax.imshow(grid.numpy(), cmap="Blues", vmin=0.0, vmax=1.0)
            for r in range(grid.shape[0]):
                for c in range(grid.shape[1]):
                    if grid[r, c].item() == 1:
                        ax.text(c, r, "1", ha="center", va="center",
                                fontsize=9, color="white")
            # Outline the diagonal so the vanishing is visible.
            for i in range(grid.shape[0]):
                ax.add_patch(
                    plt.Rectangle(
                        (i - 0.5, i - 0.5), 1.0, 1.0, fill=False,
                        edgecolor="#c62828", linewidth=1.8,
                    )
                )
            ax.set_xticks(range(grid.shape[0]))
            ax.set_yticks(range(grid.shape[0]))
            ax.set_xlabel("destination node")
            ax.set_ylabel("source node")
            ax.set_title(title, fontsize=9)
        fig.suptitle("Exercise 3 — adjacency cleanup with a diag-based mask")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_06_eye_diag_ex3.png"
        )
        return _save(fig, target)


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Tridiagonal band matrix")
    Exercise1Solution().run()

    section("EXERCISE 2 — Covariance diagonal and symmetry")
    Exercise2Solution().run()

    section("EXERCISE 3 — Adjacency from an edge list")
    Exercise3Solution().run()

    section("DONE")
    print("figures/fig_card_06_eye_diag_ex1.png, _ex2.png and _ex3.png written")


if __name__ == "__main__":
    main()
