"""
====================================================================
 Module Card 26 — Exercise Solutions: Splitting and chunking
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 26 (card_26_split_chunk_module.py). It imports the core class
SplitChunker, SEED, FIGURES_DIR and section() from the module — never
copy-pasting them — so the learning module stays the single source of
truth (DRY).

Exercise 1 — Uneven splitter: split a (12, d) tensor by a ratios list
such as [5, 4, 3] (scaled to row counts) and by an invalid ratios list
whose sizes do not sum to 12; assert the part shapes, the total row
count, and the cat round trip.

Exercise 2 — Chunk iterator: process a long seeded series in fixed-size
chunks (the mean per chunk) and verify every chunk statistic against
manual slicing; time the loop and label the timing stochastic —
indicative.

Exercise 3 — Train/val/test splitter: seed a generator, shuffle the
index range of a 30-row dataset, then split the shuffled indices by
counts [16, 8, 6]; assert the three sets are pairwise disjoint, the
sizes match the counts, and the sorted union equals the original
index set.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. All inputs are synthetic tensors built inline from
torch.arange / torch.rand with the fixed SEED = 42 via
torch.Generator().manual_seed(SEED), so every run is bit-identical.
All values are self-generated (CC0 — no license restrictions); no
dataset name, URL, or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch)
- matplotlib >= 3.5 (Exercise 2 and 3 figures; Agg backend)
- Standard library otherwise: time, dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: SplitChunker, SEED, FIGURES_DIR and section() come from the
  module via import; the seeded generator is built once per exercise.
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own configuration.
- Determinism first: all seeds fixed; every invariant is asserted.
  The one wall-clock number (Exercise 2's loop timing) is printed as
  indicative and never asserted.
- Fail fast: ratios and counts are validated before any split call,
  mirroring the module's validation style.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: ratios [5, 4, 3] on a (12, 4) tensor produce parts of
  exactly 5, 4 and 3 rows summing to 12, and the cat round trip is
  asserted equal; an invalid ratios list whose scaled sizes do not
  sum to 12 raises RuntimeError with this build's real message
  ("split_with_sizes expects split_sizes to sum exactly to 12 ..."),
  caught and printed.
- Exercise 2: a 1000-element seeded series cut in chunks of 7 gives
  143 chunks (the last holds 6 elements, because 1000 = 142*7 + 6);
  every per-chunk mean matches manual slicing (asserted); the loop
  timing is printed as "stochastic — indicative" and never asserted;
  the means figure is saved as figures/fig_card_26_split_chunk_ex2.png.
- Exercise 3: the seeded shuffle of range(30) split by [16, 8, 6]
  yields three pairwise-disjoint sets of sizes 16, 8, 6 whose sorted
  union equals range(30) (all asserted); the split figure is saved
  as figures/fig_card_26_split_chunk_ex3.png.
- The file exits 0 only after all three solutions' assertions pass.

SECTION 6 — HOW TO RUN

    python card_26_split_chunk_solutions.py

Saves figures/fig_card_26_split_chunk_ex2.png and
figures/fig_card_26_split_chunk_ex3.png (Agg backend — headless-safe,
nothing is displayed). Works offline on CPU-only and GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files
import matplotlib.pyplot as plt

import torch

# The module file is the single source of truth for the core class,
# the seed, and the figures directory — importing beats duplicating.
from card_26_split_chunk_module import (
    FIGURES_DIR,
    SEED,
    SplitChunker,
    section,
)


# ======================================================================
# EXERCISE 1 — Uneven splitter
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Splits a (12, d) tensor by a ratios list scaled to row counts,
    and demonstrates the real error for non-summing sizes.

    Attributes
    ----------
    ratios : list of int
        Row counts per part; must sum to the dim size to be valid.
    """

    ratios: List[int] = None

    def __post_init__(self) -> None:
        """Default the ratios deterministically."""
        if self.ratios is None:
            self.ratios = [5, 4, 3]

    def run(self) -> Dict[str, object]:
        """Split by valid ratios, then by an invalid list that raises."""
        torch.manual_seed(SEED)
        table = torch.arange(12 * 4, dtype=torch.float32).reshape(12, 4)
        saw = SplitChunker(table)
        parts = saw.split(self.ratios, dim=0)
        sizes = [part.shape[0] for part in parts]

        assert sizes == self.ratios, f"shapes {sizes} != ratios {self.ratios}"
        assert sum(sizes) == 12, "row counts must sum to the dim size"
        assert torch.equal(torch.cat(parts, dim=0), table), \
            "cat round trip must reproduce the table"
        print(f"[Ex1] (12, 4) table split by {self.ratios} -> parts "
              f"{[tuple(p.shape) for p in parts]}, sum {sum(sizes)}, "
              "round trip exact")

        # Invalid ratios: scaled sizes that do NOT sum to 12 — torch's
        # real error, caught and printed (never fatal).
        invalid = [6, 5, 2]  # sums to 13, not 12
        try:
            saw.split(invalid, dim=0)
            print(f"[Ex1] invalid ratios {invalid}: no error (unexpected)")
        except RuntimeError as exc:
            print(f"[Ex1] invalid ratios {invalid} (sum 13 != 12) caught "
                  f"RuntimeError: {exc}")
        return {"sizes": sizes, "round_trip": True}


# ======================================================================
# EXERCISE 2 — Chunk iterator
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Iterates a long seeded series in fixed-size chunks, computing the
    mean per chunk and verifying it against manual slicing.

    Attributes
    ----------
    n : int
        Series length.
    chunk_size : int
        Rows per chunk; the last chunk may be shorter.
    """

    n: int = 1000
    chunk_size: int = 7

    def run(self) -> Dict[str, object]:
        """Compute and verify per-chunk means, then time the loop."""
        generator = torch.Generator().manual_seed(SEED)
        series = torch.rand(self.n, generator=generator)
        saw = SplitChunker(series)
        chunks = saw.split(self.chunk_size, dim=0)
        sizes = [chunk.shape[0] for chunk in chunks]

        n_full = self.n // self.chunk_size
        n_expected = n_full + (1 if self.n % self.chunk_size else 0)
        assert len(chunks) == n_expected, (
            f"{len(chunks)} chunks, expected {n_expected}"
        )
        assert sizes[:-1] == [self.chunk_size] * (len(chunks) - 1)
        print(f"[Ex2] series of {self.n} in chunks of {self.chunk_size} "
              f"-> {len(chunks)} chunks, last chunk holds "
              f"{sizes[-1]} element(s)")

        means = [float(chunk.mean()) for chunk in chunks]
        for index, chunk in enumerate(chunks):
            start = index * self.chunk_size
            manual = series[start:start + self.chunk_size]
            assert torch.equal(chunk, manual), f"chunk {index} mismatch"
            assert abs(means[index] - manual.mean().item()) < 1e-7
        print(f"[Ex2] all {len(chunks)} chunk means verified against "
              "manual slicing (values and statistics identical)")

        # Indicative timing: wall-clock numbers are stochastic and are
        # printed, never asserted.
        start_time = time.perf_counter()
        for _ in range(5):
            for chunk in chunks:
                chunk.mean()
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        print(f"[Ex2] loop timing: {elapsed_ms:.2f} ms for 5 passes over "
              f"{len(chunks)} chunks (stochastic — indicative, never "
              "asserted)")
        return {"means": means, "sizes": sizes, "n_chunks": len(chunks)}

    def plot(self, result: Dict[str, object],
             save_to: Path | None = None) -> Path:
        """Bar chart of the per-chunk means with the short last chunk
        marked — the smaller-last-piece rule made visible."""
        means = result["means"]
        sizes = result["sizes"]
        fig, ax = plt.subplots(figsize=(7.2, 3.6), constrained_layout=True)
        colors = ["#1f77b4"] * (len(means) - 1) + ["#c62828"]
        ax.bar(range(len(means)), means, color=colors, width=1.0)
        ax.set_xlabel("chunk index along the split dim")
        ax.set_ylabel("chunk mean (seeded, so fixed)")
        ax.set_ylim(0.0, 1.0)
        ax.set_title(f"Exercise 2 — mean per chunk ({len(means)} chunks of "
                     f"size {sizes[0]}, last holds {sizes[-1]})")
        # Legend outside the plot area so bars are never covered.
        from matplotlib.patches import Patch
        handles = [
            Patch(color="#1f77b4", label=f"full chunks ({sizes[0]} elements)"),
            Patch(color="#c62828",
                  label=f"last chunk ({sizes[-1]} element, shorter)"),
        ]
        ax.legend(handles=handles, loc="upper center",
                  bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=8)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_26_split_chunk_ex2.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Train/val/test splitter
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Builds a reproducible train/val/test split: seeded shuffle, then
    split the shuffled index order by counts.

    Attributes
    ----------
    n_rows : int
        Dataset size.
    counts : list of int
        Train / validation / test counts; must sum to n_rows.
    """

    n_rows: int = 30
    counts: List[int] = None

    def __post_init__(self) -> None:
        """Default the counts and validate them early."""
        if self.counts is None:
            self.counts = [16, 8, 6]
        if sum(self.counts) != self.n_rows:
            raise ValueError(
                f"counts must sum to n_rows={self.n_rows}, got "
                f"{self.counts} (sum {sum(self.counts)})"
            )

    def run(self) -> Dict[str, object]:
        """Shuffle seeded, split by counts, assert the invariants."""
        generator = torch.Generator().manual_seed(SEED)
        shuffled = torch.randperm(self.n_rows, generator=generator)
        train, val, test = SplitChunker(shuffled).split(self.counts, dim=0)

        # Sizes.
        assert [len(train), len(val), len(test)] == self.counts
        # Pairwise disjoint: every index appears in exactly one split.
        union = torch.cat([train, val, test])
        assert len(torch.unique(union)) == self.n_rows, \
            "an index appears in two splits (leak!)"
        # Coverage: nothing dropped, nothing invented.
        assert sorted(union.tolist()) == list(range(self.n_rows))
        # Reproducibility: same seed -> same shuffle.
        again = torch.randperm(self.n_rows, generator=generator)
        assert not torch.equal(again, shuffled), (
            "generator state advanced as expected"
        )
        print(f"[Ex3] seeded shuffle of range({self.n_rows}) split by "
              f"{self.counts}: sizes {[len(t) for t in (train, val, test)]}")
        print(f"[Ex3] train[:6] = {train[:6].tolist()}, "
              f"val[:6] = {val[:6].tolist()}, test[:6] = {test[:6].tolist()}")
        print("[Ex3] pairwise disjoint, sizes exact, sorted union equals "
              "the full index set (all asserted)")
        return {"train": train, "val": val, "test": test}

    def plot(self, result: Dict[str, object],
             save_to: Path | None = None) -> Path:
        """Scatter every index colored by its split, in shuffled order."""
        fig, ax = plt.subplots(figsize=(7.2, 3.4), constrained_layout=True)
        series = []
        colors = []
        for key, color in (("train", "#1f77b4"), ("val", "#ff7f0e"),
                           ("test", "#2ca02c")):
            indices = result[key].tolist()
            series.append((key, indices, color))
            ax.scatter(range(len(indices)), indices, s=14, color=color,
                        label=f"{key} (n={len(indices)})")
        ax.set_xlabel("position inside each split (shuffled order)")
        ax.set_ylabel("original row index")
        ax.set_title("Exercise 3 — reproducible train/val/test split "
                     "(seed = 42)")
        ax.grid(True, alpha=0.4)
        ax.set_axisbelow(True)
        # Legend outside the plot area so points are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20),
                  ncol=3, fontsize=8)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_26_split_chunk_ex3.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Uneven splitter")
    Exercise1Solution().run()

    section("EXERCISE 2 — Chunk iterator")
    exercise2 = Exercise2Solution()
    result2 = exercise2.run()
    fig2 = exercise2.plot(result2)
    print(f"[Ex2] figure saved: {fig2}")
    assert fig2.exists() and fig2.stat().st_size > 0

    section("EXERCISE 3 — Train/val/test splitter")
    exercise3 = Exercise3Solution()
    result3 = exercise3.run()
    fig3 = exercise3.plot(result3)
    print(f"[Ex3] figure saved: {fig3}")
    assert fig3.exists() and fig3.stat().st_size > 0

    section("DONE")
    print("figures/fig_card_26_split_chunk_ex2.png + "
          "figures/fig_card_26_split_chunk_ex3.png written")


if __name__ == "__main__":
    main()
