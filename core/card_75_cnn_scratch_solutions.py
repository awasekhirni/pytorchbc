"""
====================================================================
 Module Card 75 — Exercise Solutions: Building a Convolutional Neural
 Network (CNN) from scratch
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises of
card 75 (card_75_cnn_scratch_module.py). It imports the core class
CNNBuilder, SEED, FIGURES_DIR, and section() from the module — never
copy-pasting them — so the learning module stays the single source of
truth (DRY).

Exercise 1 — Shape prover: implement the conv output-size formula
L_out = floor((L + 2p - k)/s) + 1 and assert it equals the real
nn.Conv2d output over a battery of at least ten (L, k, p, s)
combinations.

Exercise 2 — CNN trainer: build and train the seeded CNN on
make_pattern_dataset() and assert the final train accuracy is at
least 0.95 and the loss fell by a wide margin.

Exercise 3 — Kernel/padding survey: for k in {1, 2, 3, 4, 5, 7} find
the integer padding p that preserves a 16x16 input, assert each
preserving case with a real conv, and print the survey table.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: all data is synthetic, self-generated
(CC0 — no license restrictions), and produced by seeded torch
arithmetic inside the module file (CNNBuilder.make_pattern_dataset,
SEED = 42). The exercises add no new data source; every random draw
they touch (dataset noise, weight init) is fixed by the same seed, so
every assert here is stable on every run and host. No external
dataset name, URL, or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch: Conv2d, MaxPool2d, Adam,
  cross-entropy)
- matplotlib >= 3.5 (figures for Exercises 1-3; Agg backend)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: CNNBuilder, SEED, FIGURES_DIR, and section() are imported from
  the module; the formula prover reuses the builder's own
  conv_out_size() for the by-hand side, so the exercise can only pass
  if the module's formula is right.
- Dataclasses: every exercise is a @dataclass with its own documented
  configuration, trivially instantiable and inspectable.
- Determinism where possible, honest labels where not: every number in
  these exercises is bit-stable under SEED = 42; nothing stochastic
  (no timings) is printed or asserted.
- Fail fast: each run() asserts its deterministic outcomes before
  printing DONE-style lines, so a silent regression cannot pass.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: all 10 battery cases match — the formula and the real
  Conv2d agree exactly, including the floor case (L=15, k=3, p=1, s=2
  -> 8) and a same-output case with s=2 on L=16 (-> 7); the figure
  figures/fig_card_75_cnn_scratch_ex1.png shows every (formula, torch)
  pair on the identity diagonal.
- Exercise 2: training is deterministic under SEED = 42 (observed
  loss 1.387 -> 0.000, accuracy 1.000); asserted final accuracy >=
  0.95 (wide margin below the observed 1.000) and final loss < 0.05;
  the figure fig_card_75_cnn_scratch_ex2.png shows the loss curve.
- Exercise 3: the survey finds preserving paddings p = 0, 1, 2, 3 for
  k = 1, 3, 5, 7 (asserted with real convs) and NO integer p for k =
  2, 4 (asserted: no candidate in 0..k works), because preserving
  needs p = (k - 1)/2; the table figure is saved as
  fig_card_75_cnn_scratch_ex3.png.
- The file exits 0 only after all three solutions' asserts pass.

SECTION 6 — HOW TO RUN

    python card_75_cnn_scratch_solutions.py

Saves figures/fig_card_75_cnn_scratch_ex1.png, _ex2.png, _ex3.png
(Agg backend — headless-safe, nothing is displayed).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

# The module file is the single source of truth for the core class,
# the seed, the figures directory, and the section printer.
from card_75_cnn_scratch_module import (
    FIGURES_DIR,
    SEED,
    CNNBuilder,
    section,
)


# ======================================================================
# EXERCISE 1 — Shape prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Proves the conv output-size formula against real nn.Conv2d calls.

    The battery deliberately includes floor-behavior cases (where the
    naive mental division gives the wrong answer) and both padding
    regimes, so the formula is tested on what actually breaks it.
    """

    battery: Tuple[Tuple[int, int, int, int], ...] = (
        (16, 3, 0, 1), (16, 3, 1, 1), (16, 5, 2, 1), (16, 3, 0, 2),
        (15, 3, 1, 2), (8, 3, 1, 1), (16, 7, 3, 2), (10, 2, 0, 2),
        (9, 3, 1, 1), (14, 5, 0, 3), (16, 1, 0, 1), (12, 4, 2, 2),
    )

    def run(self) -> List[Tuple[int, int, int, int, int, int]]:
        """Assert formula == torch for every case; return the evidence rows."""
        rows: List[Tuple[int, int, int, int, int, int]] = []
        for L, k, p, s in self.battery:
            conv = nn.Conv2d(1, 1, kernel_size=k, padding=p, stride=s)
            observed = conv(torch.zeros(1, 1, L, L)).shape[-1]
            formula = CNNBuilder.conv_out_size(L, k, p, s)
            assert observed == formula, (L, k, p, s, observed, formula)
            rows.append((L, k, p, s, observed, formula))
        for row in rows:
            print(f"[Ex1] L={row[0]:>2} k={row[1]} p={row[2]} s={row[3]} "
                  f"-> torch {row[4]:>2} == formula {row[5]:>2}")
        # The floor case is where mental math fails — pin it explicitly.
        assert CNNBuilder.conv_out_size(15, 3, 1, 2) == 8, "floor case broke"
        print(f"[Ex1] all {len(rows)} cases match (incl. the floor case)")
        return rows

    def plot(self, rows: List[Tuple[int, int, int, int, int, int]],
             save_to: Optional[Path] = None) -> Path:
        """Scatter formula-vs-torch sizes on the identity diagonal."""
        fig, ax = plt.subplots(figsize=(6.5, 4.2), constrained_layout=True)
        formula = [r[5] for r in rows]
        observed = [r[4] for r in rows]
        top = max(formula) + 1
        ax.fill_between([0, top], [-0.5, top - 0.5], [0.5, top + 0.5],
                        color="#e3f2fd", alpha=0.6,
                        label="agreement band (+/- 0.5)")
        ax.plot([0, top], [0, top], color="#9e9e9e", linewidth=1.4,
                label="identity (y = x)")
        ax.scatter(formula, observed, s=110, color="#1f77b4", zorder=3,
                   edgecolors="white", linewidths=0.8,
                   label="battery cases (L, k, p, s)")
        ax.grid(True, alpha=0.35)
        ax.set_axisbelow(True)
        ax.set_xlabel("formula: floor((L + 2p - k)/s) + 1")
        ax.set_ylabel("torch Conv2d output size")
        ax.set_title("Exercise 1 — formula vs real Conv2d (all cases match)")
        # Legend outside the axes so points are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_75_cnn_scratch_ex1.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — CNN trainer
# ======================================================================

@dataclass
class Exercise2Solution:
    """Trains the seeded CNN and asserts it learned, with margin."""

    epochs: int = 120
    lr: float = 0.01
    accuracy_threshold: float = 0.95  # observed 1.000 — margin is deliberate

    def run(self) -> Dict[str, object]:
        """Build, train, assert; return the training summary."""
        X, y = CNNBuilder.make_pattern_dataset()
        model = CNNBuilder().build()
        result = CNNBuilder.train_classifier(
            model, X, y, epochs=self.epochs, lr=self.lr)
        print(f"[Ex2] loss {result['first_loss']:.4f} -> "
              f"{result['final_loss']:.4f} over {self.epochs} epochs "
              "(deterministic under SEED = 42)")
        print(f"[Ex2] final train accuracy {result['accuracy']:.4f} "
              f"(threshold {self.accuracy_threshold})")
        assert result["accuracy"] >= self.accuracy_threshold, (
            f"accuracy {result['accuracy']} below threshold")
        assert result["final_loss"] < 0.05, "loss did not fall far enough"
        assert result["first_loss"] - result["final_loss"] > 1.0, (
            "loss must fall by a wide margin")
        return result

    def plot(self, result: Dict[str, object],
             save_to: Optional[Path] = None) -> Path:
        """Plot the training loss curve of the asserted run."""
        fig, ax = plt.subplots(figsize=(6.5, 4.2), constrained_layout=True)
        history = result["loss_history"]  # type: ignore[index]
        epochs = range(len(history))
        ax.fill_between(epochs, history, color="#1f77b4", alpha=0.18,
                        label="area under the loss curve")
        ax.plot(epochs, history, color="#1f77b4", linewidth=1.5,
                label="CE loss per epoch")
        ax.grid(True, alpha=0.35)
        ax.set_axisbelow(True)
        ax.set_xlabel("epoch (full-batch Adam, lr 0.01)")
        ax.set_ylabel("cross-entropy loss")
        ax.set_title("Exercise 2 — CNN training on the seeded pattern set "
                     f"(acc {result['accuracy']:.3f})")
        ax.set_ylim(bottom=0.0)
        # Legend outside the axes so the curve is never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_75_cnn_scratch_ex2.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Kernel/padding survey
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Surveys which (k, p) pairs preserve a 16x16 input.

    Preserving needs p = (k - 1) / 2, an integer only for odd k — the
    survey verifies this with real convolutions instead of algebra
    alone: every candidate p in 0..k is actually run for every k.
    """

    image_size: int = 16
    kernels: Tuple[int, ...] = (1, 2, 3, 4, 5, 7)

    def survey(self) -> List[Tuple[int, Optional[int], bool]]:
        """Return [(k, preserving p or None, verified)] rows."""
        rows: List[Tuple[int, Optional[int], bool]] = []
        for k in self.kernels:
            found: Optional[int] = None
            for p in range(k + 1):  # a preserving p, if any, is < k
                out = nn.Conv2d(1, 1, kernel_size=k, padding=p)(
                    torch.zeros(1, 1, self.image_size, self.image_size))
                if out.shape[-1] == self.image_size:
                    found = p
                    break
            rows.append((k, found, found is not None))
        return rows

    def run(self) -> List[Tuple[int, Optional[int], bool]]:
        """Run the survey, assert its algebra, and print the table."""
        rows = self.survey()
        print("[Ex3] kernel vs padding survey (input 16x16):")
        print("      k   preserving p   note")
        for k, p, ok in rows:
            note = "odd k: p = (k-1)/2" if ok else "even k: no integer p"
            print(f"      {k}   {p!s:>13}   {note}")
            if ok:
                # Assert the finding with a real conv, not the search's word.
                out = nn.Conv2d(1, 1, kernel_size=k, padding=p)(
                    torch.zeros(1, 1, self.image_size, self.image_size))
                assert out.shape[-1] == self.image_size, (k, p)
                assert p == (k - 1) // 2, "algebra disagrees with the search"
            else:
                # No integer p in 0..k preserved the size — the honest
                # negative result, asserted by exhausting the candidates.
                assert (k % 2) == 0, f"k={k} is odd, a p should exist"
        return rows

    def plot(self, rows: List[Tuple[int, Optional[int], bool]],
             save_to: Optional[Path] = None) -> Path:
        """Stem chart of the preserving padding per kernel size."""
        fig, ax = plt.subplots(figsize=(6.5, 4.2), constrained_layout=True)
        ks = [r[0] for r in rows]
        ps = [r[1] if r[1] is not None else 0 for r in rows]
        colors = ["#2e7d32" if r[2] else "#c62828" for r in rows]
        ax.bar([str(k) for k in ks], ps, color=colors, width=0.6)
        for x, (k, p, ok) in zip(range(len(rows)), rows):
            label = str(p) if ok else "none"
            ax.text(x, (p or 0) + 0.05, label, ha="center", va="bottom",
                    fontsize=9)
        ax.set_xlabel("kernel size k")
        ax.set_ylabel("padding p that preserves 16x16")
        ax.set_title("Exercise 3 — same-padding survey "
                     "(green = preserves, red = no integer p)")
        from matplotlib.patches import Patch

        handles = [Patch(color="#2e7d32", label="size preserved"),
                   Patch(color="#c62828", label="no integer p exists")]
        # Legend outside the axes so bars are never covered.
        ax.legend(handles=handles, loc="upper center",
                  bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_75_cnn_scratch_ex3.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Shape prover")
    ex1 = Exercise1Solution()
    rows1 = ex1.run()
    fig1 = ex1.plot(rows1)
    print(f"[Ex1] figure saved: {fig1}")

    section("EXERCISE 2 — CNN trainer")
    ex2 = Exercise2Solution()
    result2 = ex2.run()
    fig2 = ex2.plot(result2)
    print(f"[Ex2] figure saved: {fig2}")

    section("EXERCISE 3 — Kernel/padding survey")
    ex3 = Exercise3Solution()
    rows3 = ex3.run()
    fig3 = ex3.plot(rows3)
    print(f"[Ex3] figure saved: {fig3}")

    section("DONE")
    print("figures/fig_card_75_cnn_scratch_ex1.png, _ex2.png, _ex3.png written")


if __name__ == "__main__":
    main()
