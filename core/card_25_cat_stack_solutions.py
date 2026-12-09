"""
====================================================================
 Module Card 25 — Exercise Solutions: Concatenating and stacking
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 25 (card_25_cat_stack_module.py). It imports the core class
ConcatStacker, SEED, FIGURES_DIR and section() from the module —
never copy-pasting them — so the learning module stays the single
source of truth (DRY).

Exercise 1 — Batch assembler: given a list of per-sample feature
tensors of shapes (n_i, d), concatenate them into one (N, d) batch
with a lengths vector, and verify that rows [offset_i, offset_i + n_i)
of the batch equal sample i.

Exercise 2 — Window stacker: turn a 1-D series into a stack of
sliding windows using a slicing loop plus torch.stack, and compare
against tensor.unfold(0, w, step) (card 17 cross-ref).

Exercise 3 — Grad-split prover: make three requires_grad leaves, cat
them, backward a known pattern, and assert each .grad equals its
slice of the pattern; repeat with stack and assert each .grad equals
its plane along the new dim.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. All inputs are tiny synthetic tensors built inline from
torch.arange / torch.rand with the fixed SEED = 42 via
torch.manual_seed(SEED), so every run is bit-identical. All values
are self-generated (CC0 — no license restrictions); no dataset name,
URL, or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch)
- matplotlib >= 3.5 (Exercise 1 and 2 figures; Agg backend)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: ConcatStacker, SEED, FIGURES_DIR and section() come from the
  module via import; the offset arithmetic of Exercise 1 exists once.
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own configuration.
- Determinism first: seeded inputs only; every outcome is asserted,
  and the only non-deterministic number (the timing comparison in
  Exercise 1's report) is printed as indicative, never asserted.
- Fail fast: window parameters are validated before any tensor is
  touched, mirroring the module's validation style.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: the concatenated batch has shape (sum(n_i), d); every
  sample's row range [offset_i, offset_i + n_i) is verified equal to
  the sample tensor (asserted); a row-range chart is saved as
  figures/fig_card_25_cat_stack_ex1.png; the indicative message about
  loop-vs-append timing references the module's use case 2.4.
- Exercise 2: the slicing loop and torch.unfold(0, w, step) produce
  identical window matrices (asserted with torch.equal, (T - w) //
  step + 1 windows); the window matrix is drawn and saved as
  figures/fig_card_25_cat_stack_ex2.png.
- Exercise 3: after cat, each leaf's .grad equals its slice of the
  arange pattern (asserted); after stack, each leaf's .grad equals
  its plane along the new dim (asserted); both demonstrations print
  the exact slices.
- The file exits 0 only after all three solutions' assertions pass.

SECTION 6 — HOW TO RUN

    python card_25_cat_stack_solutions.py

Saves figures/fig_card_25_cat_stack_ex1.png and
figures/fig_card_25_cat_stack_ex2.png (Agg backend — headless-safe,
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
from card_25_cat_stack_module import (
    FIGURES_DIR,
    SEED,
    ConcatStacker,
    section,
)


# ======================================================================
# EXERCISE 1 — Batch assembler
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Assembles per-sample (n_i, d) features into one (N, d) batch and
    verifies every sample's row range with a lengths vector.

    Attributes
    ----------
    n_list : list of int
        Rows per sample (n_i).
    d : int
        Feature dimension shared by every sample.
    """

    n_list: List[int] = None  # replaced by default_factory below
    d: int = 4

    def __post_init__(self) -> None:
        """Default the per-sample sizes deterministically."""
        if self.n_list is None:
            self.n_list = [3, 5, 2, 6]

    def run(self) -> Dict[str, object]:
        """Build the batch and verify each sample's row range."""
        torch.manual_seed(SEED)
        samples = [
            torch.arange(n * self.d,
                         dtype=torch.float32).reshape(n, self.d) + 100 * i
            for i, n in enumerate(self.n_list)
        ]
        batch = ConcatStacker(samples).cat(dim=0)
        lengths = torch.tensor(self.n_list)
        offsets = torch.cumsum(lengths, dim=0) - lengths

        for i, sample in enumerate(samples):
            start = int(offsets[i])
            stop = start + int(lengths[i])
            assert torch.equal(batch[start:stop], sample), (
                f"sample {i}: rows [{start}, {stop}) do not match"
            )
        assert tuple(batch.shape) == (int(lengths.sum()), self.d)
        print(f"[Ex1] batch shape {tuple(batch.shape)} from lengths "
              f"{self.n_list} (sum = {int(lengths.sum())})")
        print(f"[Ex1] offsets (cumsum - n_i): {offsets.tolist()}; every "
              "row range verified equal to its sample")

        # Indicative timing note: append-to-list + one cat is the
        # linear pattern; cat-inside-a-loop is the quadratic anti-
        # pattern (module use case 2.4). Wall-clock numbers vary run
        # to run, so they are printed but never asserted.
        start = time.perf_counter()
        buffer = torch.empty(0, self.d)
        for sample in samples:
            buffer = torch.cat([buffer, sample])
        loop_ms = (time.perf_counter() - start) * 1000.0
        print(f"[Ex1] indicative only (stochastic): cat-in-a-loop cost "
              f"{loop_ms:.3f} ms for {len(samples)} pieces — grows "
              "quadratically as the list grows (see use case 2.4)")
        return {"batch": batch, "lengths": lengths, "offsets": offsets}

    def plot(self, result: Dict[str, object],
             save_to: Path | None = None) -> Path:
        """Draw the batch as a stacked row-range chart."""
        lengths = [int(n) for n in result["lengths"]]
        offsets = [int(o) for o in result["offsets"]]
        fig, ax = plt.subplots(figsize=(6.4, 3.4), constrained_layout=True)
        colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b"]
        for i, (start, size) in enumerate(zip(offsets, lengths)):
            ax.barh(i, size, left=start, height=0.6,
                    color=colors[i % len(colors)],
                    edgecolor="#37474f", linewidth=0.8,
                    label=f"sample {i} ({size} rows)")
            ax.text(start + size / 2, i, f"rows {start}..{start + size - 1}",
                    ha="center", va="center", fontsize=8)
        ax.set_yticks(range(len(lengths)))
        ax.set_yticklabels([f"sample {i}" for i in range(len(lengths))])
        ax.set_xlabel("row index in the (N, d) batch")
        ax.invert_yaxis()
        ax.grid(True, axis="x", alpha=0.4)
        ax.set_axisbelow(True)
        ax.set_title("Exercise 1 — batch assembly: cat seam per sample")
        # Legend outside the plot area so bars are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28),
                  ncol=2, fontsize=8)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_25_cat_stack_ex1.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Window stacker
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Builds sliding windows with a slicing loop + torch.stack, and
    proves them equal to tensor.unfold(0, w, step) (card 17).

    Attributes
    ----------
    t : int
        Series length.
    w : int
        Window size.
    step : int
        Stride between window starts.
    """

    t: int = 12
    w: int = 4
    step: int = 2

    def __post_init__(self) -> None:
        """Fail fast on impossible window parameters."""
        if self.w <= 0 or self.step <= 0:
            raise ValueError(
                f"w and step must be positive, got w={self.w}, "
                f"step={self.step}"
            )
        if self.w > self.t:
            raise ValueError(
                f"window size {self.w} exceeds series length {self.t}"
            )

    def run(self) -> Dict[str, object]:
        """Stack the windows by slicing, then compare with unfold."""
        torch.manual_seed(SEED)
        series = torch.arange(self.t, dtype=torch.float32)
        n_windows = (self.t - self.w) // self.step + 1

        windows = torch.stack(
            [series[i:i + self.w] for i in
             range(0, n_windows * self.step, self.step)]
        )
        unfolded = series.unfold(0, self.w, self.step)

        assert tuple(windows.shape) == (n_windows, self.w)
        assert torch.equal(windows, unfolded), (
            "slicing loop + stack must equal unfold(0, w, step)"
        )
        print(f"[Ex2] series (T={self.t}) -> windows "
              f"{tuple(windows.shape)} via stack of slices")
        print(f"[Ex2] first window {windows[0].tolist()}, last window "
              f"{windows[-1].tolist()}")
        print("[Ex2] equal to tensor.unfold(0, w, step): "
              f"{torch.equal(windows, unfolded)} (unfold is a view; "
              "stack materializes a copy — values still identical)")
        return {"windows": windows, "unfolded": unfolded}

    def plot(self, result: Dict[str, object],
             save_to: Path | None = None) -> Path:
        """Draw the window matrix (one row per stacked window)."""
        windows = result["windows"]
        fig, ax = plt.subplots(figsize=(5.6, 3.8), constrained_layout=True)
        image = ax.imshow(windows, cmap="Blues", aspect="auto")
        for row in range(windows.shape[0]):
            for col in range(windows.shape[1]):
                ax.text(col, row, f"{int(windows[row, col])}",
                        ha="center", va="center", fontsize=7)
        ax.set_xlabel("position inside the window")
        ax.set_ylabel("window index (the NEW stack axis)")
        ax.set_title("Exercise 2 — sliding windows stacked, "
                     f"{windows.shape[0]} x {windows.shape[1]}")
        ax.figure.colorbar(image, ax=ax, shrink=0.85)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_25_cat_stack_ex2.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Grad-split prover
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Proves the gradient seam: cat splits the upstream gradient along
    the cat dim; stack slices it along the new dim.
    """

    def run(self) -> Dict[str, List[list]]:
        """Backward a known pattern through cat and through stack."""
        torch.manual_seed(SEED)
        leaves = [
            torch.full((2, 2), float(value), requires_grad=True)
            for value in (1.0, 2.0, 3.0)
        ]

        # --- through cat along dim 0 ----------------------------------
        glued = torch.cat(leaves, dim=0)
        pattern = torch.arange(
            glued.numel(), dtype=glued.dtype
        ).reshape(glued.shape)
        glued.backward(pattern)
        cat_grads = [leaf.grad.tolist() for leaf in leaves]
        for index, leaf in enumerate(leaves):
            assert torch.equal(leaf.grad, pattern[2 * index:2 * index + 2]), (
                f"cat: leaf {index} did not receive its slice"
            )
        print("[Ex3] cat dim 0 — leaf .grad slices: "
              + "; ".join(str(g) for g in cat_grads))

        # --- through stack along the new dim 0 -------------------------
        leaves2 = [
            torch.full((2, 2), float(value), requires_grad=True)
            for value in (4.0, 5.0, 6.0)
        ]
        piled = torch.stack(leaves2, dim=0)
        pattern2 = torch.arange(
            piled.numel(), dtype=piled.dtype
        ).reshape(piled.shape)
        piled.backward(pattern2)
        stack_grads = [leaf.grad.tolist() for leaf in leaves2]
        for index, leaf in enumerate(leaves2):
            assert torch.equal(leaf.grad, pattern2[index]), (
                f"stack: leaf {index} did not receive its plane"
            )
        print("[Ex3] stack dim 0 — leaf .grad planes: "
              + "; ".join(str(g) for g in stack_grads))
        print("[Ex3] both seams asserted: cat splits along the cat dim; "
              "stack slices along the NEW dim")
        return {"cat_grads": cat_grads, "stack_grads": stack_grads}


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Batch assembler")
    exercise1 = Exercise1Solution()
    result1 = exercise1.run()
    fig1 = exercise1.plot(result1)
    print(f"[Ex1] figure saved: {fig1}")
    assert fig1.exists() and fig1.stat().st_size > 0

    section("EXERCISE 2 — Window stacker")
    exercise2 = Exercise2Solution()
    result2 = exercise2.run()
    fig2 = exercise2.plot(result2)
    print(f"[Ex2] figure saved: {fig2}")
    assert fig2.exists() and fig2.stat().st_size > 0

    section("EXERCISE 3 — Grad-split prover")
    Exercise3Solution().run()

    section("DONE")
    print("figures/fig_card_25_cat_stack_ex1.png + "
          "figures/fig_card_25_cat_stack_ex2.png written")


if __name__ == "__main__":
    main()
