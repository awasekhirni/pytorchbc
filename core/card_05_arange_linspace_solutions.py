"""
====================================================================
 Module Card 05 — Exercise Solutions: Create sequences with arange
 and linspace
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 05 (card_05_arange_linspace_module.py). It imports
SequenceFactory, SEED, FIGURES_DIR, and section() from the module —
never copy-pasting the core implementation — so the learning module
stays the single source of truth (DRY).

Exercise 1 — Sampled sine versus an aliased axis: build a fine time
axis with linspace, sample a 5 hertz cosine on it, then sample the
same signal on a coarse 8-per-second arange axis and plot both next
to the alias the coarse grid secretly measures.

Exercise 2 — Learning-rate grid: produce exactly seven log-spaced
learning rates from 1e-4 to 1e-0 and assert the count, both
endpoints, and strict monotonicity.

Exercise 3 — Index factory and gather: build torch.arange(N,
dtype=torch.long), use it to index and gather rows from a seeded
random embedding table, and document what happens when the index
tensor is float.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. The signals are self-generated synthetic constants (a pure
cosine on synthetic axes), and the single random object — a small
embedding table — is built from torch.Generator().manual_seed(SEED)
with SEED = 42 imported from the module, so every value printed here
is identical on every run. No dataset name, URL, or license is
claimed, because none is used.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch)
- matplotlib >= 3.5 (Exercise 1 and Exercise 2 figures)
- Standard library otherwise: math, dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: SequenceFactory, SEED, FIGURES_DIR, and section() come from
  the module via import; the dtype rule and the count guards are
  written once, in the module, and only consulted here.
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own configuration and inspectable at a glance.
- Single responsibility: each exercise owns exactly one method for
  computing (run) and at most one for plotting (plot); neither calls
  another exercise.
- Determinism where possible, honest labels where not: every expected
  value in the assertions is a literal; there is no stochastic output
  anywhere in this file, so nothing needs an indicative label.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: the fine axis is linspace(0.0, 1.0, 500) — exactly 500
  points, endpoints 0.0 and 1.0 included; the coarse axis is
  arange(0.0, 1.0, 0.125) — exactly 8 points (0.125 is exactly
  representable in binary, so the count is safe); the coarse samples
  match a 3 hertz cosine to within 1e-6 (|8 - 5| = 3, the alias);
  saves figures/fig_card_05_arange_linspace_ex1.png, non-blank.
- Exercise 2: the grid is torch.logspace(-4, 0, 7,
  dtype=torch.float64) — exactly 7 points, first within 1e-12 relative
  of 1e-4, last within 1e-12 relative of 1.0, strictly increasing,
  and consecutive ratios equal to within 1e-9; saves
  figures/fig_card_05_arange_linspace_ex2.png, non-blank.
- Exercise 3: the index tensor is int64; gather and plain indexing
  return identical rows from the seeded table; a float32 index makes
  torch.gather raise RuntimeError ("Expected dtype int32/int64 for
  index") and direct indexing raise IndexError — both caught and
  printed, never crashed on.
- The file exits 0 only after every assertion above has passed.

SECTION 6 — HOW TO RUN

    python card_05_arange_linspace_solutions.py

Saves figures/fig_card_05_arange_linspace_ex1.png and
figures/fig_card_05_arange_linspace_ex2.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import math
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
from card_05_arange_linspace_module import (
    FIGURES_DIR,
    SEED,
    SequenceFactory,
    section,
)


# ======================================================================
# EXERCISE 1 — Sampled sine versus an aliased axis
# ======================================================================

@dataclass
class SampledSignal:
    """
    A pure cosine sampled on two axes: one fine, one deliberately coarse.

    Attributes
    ----------
    frequency_hz : float
        True signal frequency in hertz over a one-second window.
    sample_rate_hz : float
        Coarse-axis sample rate in samples per second. It sits below
        twice the signal frequency, so aliasing is guaranteed and the
        alias is exactly |sample_rate - frequency| hertz.
    fine_points : int
        Element count of the linspace axis (the "correct" picture).
    """

    frequency_hz: float = 5.0
    sample_rate_hz: float = 8.0
    fine_points: int = 500

    def signal(self, t: torch.Tensor) -> torch.Tensor:
        """The pure cosine under test, evaluated on any time axis."""
        return torch.cos(2.0 * math.pi * self.frequency_hz * t)

    def fine_axis(self) -> torch.Tensor:
        """Fine time axis: linspace — exact count, endpoints included."""
        return torch.linspace(0.0, 1.0, self.fine_points)

    def coarse_axis(self) -> torch.Tensor:
        """
        Coarse time axis: arange with an exactly representable step.

        1/8 = 0.125 is a power of two, so binary stores it exactly and
        the count is exactly 8 with no float-step surprises — the same
        cannot be said of a naive 1/7 step, which is why this axis uses
        a rate that binary represents cleanly.
        """
        return torch.arange(0.0, 1.0, 1.0 / self.sample_rate_hz)

    def alias_frequency_hz(self) -> float:
        """The frequency the coarse samples secretly trace: fs - f."""
        return abs(self.sample_rate_hz - self.frequency_hz)

    def alias_curve(self, t: torch.Tensor) -> torch.Tensor:
        """The aliasing cosine that passes through the coarse samples."""
        return torch.cos(2.0 * math.pi * self.alias_frequency_hz() * t)


@dataclass
class Exercise1Solution:
    """Runner for Exercise 1: build, assert, and plot the two axes."""

    def run(self) -> Dict[str, object]:
        """Sample on both axes, prove the alias, and save the figure."""
        demo = SampledSignal()
        t_fine = demo.fine_axis()
        t_coarse = demo.coarse_axis()
        y_fine = demo.signal(t_fine)
        y_coarse = demo.signal(t_coarse)

        # Exact-count contract of the two constructors, asserted first.
        assert t_fine.numel() == 500, "linspace must return the exact count"
        assert t_fine[0].item() == 0.0 and t_fine[-1].item() == 1.0, \
            "linspace must include both endpoints"
        assert t_coarse.numel() == 8, \
            "0.125 is exactly representable, so arange must return exactly 8"

        # The aliasing proof: the coarse samples of the 5 Hz cosine lie
        # on a 3 Hz cosine to within float tolerance.
        alias_hz = demo.alias_frequency_hz()
        assert torch.allclose(
            y_coarse, demo.alias_curve(t_coarse), atol=1e-6
        ), f"coarse samples must trace the {alias_hz:g} Hz alias"
        assert alias_hz == 3.0, "5 Hz sampled at 8 Hz aliases to 3 Hz"

        print(f"[Ex1] fine axis  : linspace(0.0, 1.0, 500) -> {t_fine.numel()} points, endpoints included")
        print(f"[Ex1] coarse axis: arange(0.0, 1.0, 0.125)  -> {t_coarse.numel()} points (exactly representable step)")
        print(f"[Ex1] coarse samples of the {demo.frequency_hz:g} Hz cosine match a {alias_hz:g} Hz cosine (aliasing)")
        print(f"[Ex1] max |coarse sample - alias| = {(y_coarse - demo.alias_curve(t_coarse)).abs().max().item():.2e}")

        fig_path = self.plot(demo, t_fine, y_fine, t_coarse, y_coarse, alias_hz)
        assert fig_path.exists() and fig_path.stat().st_size > 0
        return {
            "fine_points": t_fine.numel(),
            "coarse_points": t_coarse.numel(),
            "alias_hz": alias_hz,
            "figure": str(fig_path),
        }

    def plot(
        self,
        demo: SampledSignal,
        t_fine: torch.Tensor,
        y_fine: torch.Tensor,
        t_coarse: torch.Tensor,
        y_coarse: torch.Tensor,
        alias_hz: float,
        save_to: Optional[Path] = None,
    ) -> Path:
        """Draw the true signal, the coarse samples, and the alias."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        alias_t = torch.linspace(0.0, 1.0, 240)
        ax.plot(
            t_fine, y_fine, color="#90a4ae", linewidth=1.2,
            label=f"true {demo.frequency_hz:g} Hz signal (500-pt linspace axis)",
        )
        ax.plot(
            alias_t, demo.alias_curve(alias_t), "--", color="#c62828",
            linewidth=1.2,
            label=f"alias the samples measure: {alias_hz:g} Hz",
        )
        ax.plot(
            t_coarse, y_coarse, "o", color="#1f77b4", markersize=7,
            label="samples on coarse arange axis (8 per second)",
        )
        ax.set_xlabel("time (seconds)")
        ax.set_ylabel("amplitude")
        ax.set_title("Exercise 1 — a too-coarse arange axis aliases the signal")
        ax.axhline(0.0, color="#cfd8dc", linewidth=0.8)
        # Legend outside the plot area so curves are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_05_arange_linspace_ex1.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Learning-rate grid
# ======================================================================

@dataclass
class LearningRateGrid:
    """
    Exactly `count` log-spaced learning rates from 10**min_exp to
    10**max_exp, in float64 so endpoint assertions can be tight.

    Attributes
    ----------
    min_exp, max_exp : float
        Exponents of the first and last grid points (base 10).
    count : int
        Exact number of grid points — the sweep budget.
    """

    min_exp: float = -4.0
    max_exp: float = 0.0
    count: int = 7
    dtype: torch.dtype = torch.float64

    def grid(self) -> torch.Tensor:
        """The grid itself: torch.logspace(min_exp, max_exp, count)."""
        return torch.logspace(
            self.min_exp, self.max_exp, self.count, dtype=self.dtype
        )


@dataclass
class Exercise2Solution:
    """Runner for Exercise 2: build the grid, assert its contract, plot."""

    def run(self) -> torch.Tensor:
        """Build the 7-point grid and assert count, endpoints, spacing."""
        maker = LearningRateGrid()
        grid = maker.grid()

        # The budget: the count is contractual.
        assert grid.numel() == 7, "the learning-rate grid must have exactly 7 points"
        # Endpoints: 1e-4 at the front, 1e-0 at the back, tightly.
        assert math.isclose(grid[0].item(), 1e-4, rel_tol=1e-12), \
            "first grid point must be 1e-4"
        assert math.isclose(grid[-1].item(), 1.0, rel_tol=1e-12), \
            "last grid point must be 1e-0"
        # Monotonicity and constant log spacing.
        assert bool((grid[1:] > grid[:-1]).all()), "grid must strictly increase"
        ratios = grid[1:] / grid[:-1]
        assert torch.allclose(ratios, ratios[0].expand_as(ratios), rtol=1e-9), \
            "log-spaced points must have a constant ratio"

        print("[Ex2] learning-rate grid (7 points, 1e-4 to 1e-0):")
        for value in grid.tolist():
            print(f"        {value:.6e}")
        print(f"[Ex2] constant ratio between neighbours: {ratios[0].item():.6f}")
        print("[Ex2] endpoints included and count exact: contract verified")

        fig_path = self.plot(grid)
        assert fig_path.exists() and fig_path.stat().st_size > 0
        return grid

    def plot(self, grid: torch.Tensor, save_to: Optional[Path] = None) -> Path:
        """Draw the grid on a log-scaled axis (its natural home)."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        positions = torch.arange(grid.numel(), dtype=torch.float64)
        ax.plot(
            positions, grid, "o-", color="#1f77b4", markersize=9,
            linewidth=2.0,
            label="torch.logspace(-4, 0, 7, dtype=float64)",
        )
        ax.fill_between(
            positions.tolist(), [1e-5] * grid.numel(), grid.tolist(),
            color="#aec7e8", alpha=0.45, label="sweep budget: 7 runs",
        )
        ax.set_yscale("log")
        ax.grid(True, which="major", color="#cfd8dc", linewidth=0.9)
        ax.grid(True, which="minor", color="#eceff1", linewidth=0.6)
        for x, y in zip(positions.tolist(), grid.tolist()):
            ax.annotate(
                f"{y:.2e}", (x, y), textcoords="offset points",
                xytext=(6, 6), fontsize=7.5,
            )
        ax.set_xlabel("grid index")
        ax.set_ylabel("learning rate (log scale)")
        ax.set_title("Exercise 2 — exactly 7 log-spaced points, endpoints included")
        ax.set_ylim(5e-5, 5e0)
        ax.set_xticks(positions.tolist())
        ax.set_xticklabels([str(i) for i in range(grid.numel())])
        # Legend outside the plot area so points are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_05_arange_linspace_ex2.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Index factory and gather
# ======================================================================

@dataclass
class IndexFactory:
    """
    The card's implementation note, made concrete: long indices work
    everywhere, float indices fail everywhere that matters.

    Attributes
    ----------
    table_rows : int
        Rows in the seeded embedding table.
    embedding_dim : int
        Columns in the seeded embedding table.
    """

    table_rows: int = 6
    embedding_dim: int = 4

    def indices(self) -> torch.Tensor:
        """Long index ladder [0, 1, ..., N-1] built by the module factory."""
        return SequenceFactory().index_range(self.table_rows)

    def table(self) -> torch.Tensor:
        """Seeded random embedding table — identical on every run."""
        generator = torch.Generator().manual_seed(SEED)
        return torch.randn(
            (self.table_rows, self.embedding_dim), generator=generator
        )


@dataclass
class Exercise3Solution:
    """Runner for Exercise 3: gather with long, fail gracefully with float."""

    def run(self) -> Dict[str, object]:
        """Gather rows with long indices, then let a float index fail safely."""
        maker = IndexFactory()
        indices = maker.indices()
        table = maker.table()

        # Long indices: plain indexing and gather agree, row for row.
        rows_via_index = table[indices]
        gather_index = indices.unsqueeze(1).expand(-1, maker.embedding_dim)
        rows_via_gather = torch.gather(table, 0, gather_index)
        assert torch.equal(rows_via_index, rows_via_gather), \
            "long indices must drive gather and indexing identically"
        assert indices.dtype == torch.long, "index ladder must be int64"

        # Float indices: both failure modes are caught and printed, so
        # the demo documents the errors without ever becoming them.
        float_indices = torch.arange(maker.table_rows, dtype=torch.float32)
        try:
            torch.gather(table, 0, float_indices.unsqueeze(1).expand(-1, maker.embedding_dim))
            gather_outcome = "no error (unexpected)"  # pragma: no cover
        except RuntimeError as exc:
            gather_outcome = f"caught RuntimeError: {str(exc).splitlines()[0]}"
        try:
            table[float_indices]  # type: ignore[index]
            bracket_outcome = "no error (unexpected)"  # pragma: no cover
        except IndexError as exc:
            bracket_outcome = f"caught IndexError: {exc}"

        print(f"[Ex3] long index tensor dtype: {indices.dtype} -> gather and indexing both work")
        print(f"[Ex3] gathered row 2 equals indexed row 2: {torch.equal(rows_via_gather[2], table[2])}")
        print(f"[Ex3] float32 index tensor -> {gather_outcome}")
        print(f"[Ex3] float32 index in brackets -> {bracket_outcome}")
        assert "caught RuntimeError" in gather_outcome, \
            "gather must reject float indices"
        assert "caught IndexError" in bracket_outcome, \
            "direct indexing must reject float indices"
        return {
            "index_dtype": str(indices.dtype),
            "gather_rows_match": True,
            "gather_error": gather_outcome,
            "bracket_error": bracket_outcome,
        }


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Sampled sine versus an aliased axis")
    Exercise1Solution().run()

    section("EXERCISE 2 — Learning-rate grid")
    Exercise2Solution().run()

    section("EXERCISE 3 — Index factory and gather")
    Exercise3Solution().run()

    section("DONE")
    print("figures/fig_card_05_arange_linspace_ex1.png and "
          "figures/fig_card_05_arange_linspace_ex2.png written")


if __name__ == "__main__":
    main()
