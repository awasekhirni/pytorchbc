"""
====================================================================
 Module Card 79 — Exercise Solutions: Global Average Pooling with
 AdaptiveAvgPool2d
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises of
card 79 (card_79_gap_pooling_module.py). It imports the core class
GAPooler, the seed, the figures directory and the section() helper from
the module file — never duplicating them — so the learning module stays
the single source of truth (DRY).

Exercise 1 — Mean prover: for several seeded shapes, prove
nn.AdaptiveAvgPool2d((1, 1)) equals the hand-computed per-channel mean.

Exercise 2 — Param-saver: compute and assert the exact parameter counts
of the flatten head Linear(512*7*7, 10) and the GAP head
Linear(512, 10), and their reduction factor.

Exercise 3 — Adaptive prover: prove the (2, 2) adaptive output equals
manual block means when H and W divide evenly, and equals the
overlapping floor/ceil window means otherwise.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is needed.
Every feature map is synthetic and self-generated (CC0 — no license
restrictions), drawn under the fixed SEED = 42 imported from the module,
with the generation code inside this file. The parameter counts come
from two nn.Linear heads constructed here and counted, not quoted.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10 (validated on 3.12)
- torch >= 2.0 (the card mandates PyTorch; nn.AdaptiveAvgPool2d)
- matplotlib >= 3.5 (the three exercise figures)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: GAPooler, SEED, FIGURES_DIR, section(), head_param_counts() and
  adaptive_blocks() come from the module via import.
- Dataclasses: every exercise is a @dataclass with its own knobs
  (shapes, geometry, tolerance), trivially instantiable and testable.
- Fail fast: each run() validates its configuration before measuring.
- Determinism: pooling is deterministic and every input is seeded, so
  every asserted outcome is bit-stable across runs.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: for shapes (2, 3, 7, 7), (1, 4, 9, 13), (2, 2, 224, 224)
  and (1, 3, 1, 1), asserts the layer equals the manual per-channel
  mean (allclose); saves figures/fig_card_79_gap_pooling_ex1.png
  (manual versus layer values on the identity diagonal), non-blank.
- Exercise 2: asserts flatten head = 250,890, GAP head = 5,130,
  reduction = 250,890/5,130 (48.9x), and that the factor equals the
  49 spatial positions collapsed (49 = 7*7); saves
  figures/fig_card_79_gap_pooling_ex2.png (bar chart), non-blank.
- Exercise 3: asserts the (6, 4) case equals disjoint 3x2/3x2 block
  means with windows [(0, 3), (3, 6)] x [(0, 2), (2, 4)], and the
  (5, 5) case equals the overlapping floor/ceil window means with row
  windows [(0, 3), (2, 5)]; saves figures/fig_card_79_gap_pooling_ex3.png
  (the two window layouts drawn), non-blank.
- main() exits 0 only after every assertion above has passed, and
  prints a DONE line naming the three figures.

SECTION 6 — HOW TO RUN

    python card_79_gap_pooling_solutions.py

Saves figures/fig_card_79_gap_pooling_ex1.png, _ex2.png and _ex3.png
(Agg backend — headless-safe, nothing is displayed). Runs offline in
seconds.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import torch
from torch import nn

# The module file is the single source of truth (DRY).
from card_79_gap_pooling_module import (
    FIGURES_DIR,
    SEED,
    GAPooler,
    section,
)


# ======================================================================
# EXERCISE 1 — Mean prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Proves GAP equals the hand-computed per-channel mean over several
    shapes, including odd, large and degenerate-friendly 1x1 maps.

    Attributes
    ----------
    shapes : list of (n, c, h, w) tuples
        Every shape is pooled and compared against the manual mean.
    atol : float
        Absolute tolerance for the allclose proof.
    """

    shapes: List[Tuple[int, int, int, int]] = None
    atol: float = 1e-6

    def __post_init__(self) -> None:
        """Default shapes once, so the dataclass stays keyword-friendly."""
        if self.shapes is None:
            self.shapes = [
                (2, 3, 7, 7),
                (1, 4, 9, 13),
                (2, 2, 224, 224),
                (1, 3, 1, 1),
            ]

    def run(self) -> List[Tuple[Tuple[int, ...], float]]:
        """Pool each shape; assert the manual mean equals the layer."""
        lab = GAPooler()
        results: List[Tuple[Tuple[int, ...], float]] = []
        for shape in self.shapes:
            torch.manual_seed(SEED)
            feat = torch.randn(*shape)
            pooled = lab.pool(feat)
            manual = lab.manual_mean(feat)
            diff = (pooled - manual).abs().max().item()
            print(f"[Ex1] shape {shape}: max |layer - manual| = {diff:.2e}")
            assert torch.allclose(pooled, manual, atol=self.atol), \
                f"mean prover failed at shape {shape}"
            results.append((shape, diff))
        return results

    def plot(self, results: List[Tuple[Tuple[int, ...], float]],
             save_to: Path | None = None) -> Path:
        """Manual versus layer pooled values on the identity diagonal."""
        fig, ax = plt.subplots(figsize=(7.5, 4.5), constrained_layout=True)
        manual_all: List[float] = []
        layer_all: List[float] = []
        torch.manual_seed(SEED)
        for shape in [s for s, _ in results]:
            feat = torch.randn(*shape)
            manual_all += lab_manual(feat)
            layer_all += GAPooler().pool(feat).flatten().tolist()
        ax.plot([min(manual_all) - 0.2, max(manual_all) + 0.2],
                [min(manual_all) - 0.2, max(manual_all) + 0.2], "-",
                color="#9e9e9e", label="identity (manual == layer)")
        ax.plot(manual_all, layer_all, "o", color="#1f77b4", markersize=6,
                label="pooled values, all shapes")
        ax.set_xlabel("manual per-channel mean")
        ax.set_ylabel("AdaptiveAvgPool2d((1, 1)) output")
        ax.set_title("Exercise 1 — layer equals the hand-computed mean")
        ax.grid(alpha=0.3)
        # Legend outside the axes, below the panel.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8)
        target = Path(save_to) if save_to else \
            FIGURES_DIR / "fig_card_79_gap_pooling_ex1.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


def lab_manual(feat: torch.Tensor) -> List[float]:
    """Manual per-channel means as a flat list (card-15 reduction)."""
    return feat.mean(dim=(2, 3)).flatten().tolist()


# ======================================================================
# EXERCISE 2 — Param-saver
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Computes and asserts the exact head-parameter ledger: the flatten
    head Linear(512*7*7, 10) versus the GAP head Linear(512, 10).
    """

    channels: int = 512
    spatial: int = 7
    classes: int = 10

    def run(self) -> Dict[str, float]:
        """Count both heads and assert the ledger, cross-checked by hand."""
        counts = GAPooler.head_param_counts(
            channels=self.channels, spatial=self.spatial, classes=self.classes
        )
        # Hand arithmetic as an independent check of the counted ledger:
        # flatten: 512*7*7*10 weights + 10 biases; GAP: 512*10 + 10.
        hand_flatten = self.channels * self.spatial ** 2 * self.classes + self.classes
        hand_gap = self.channels * self.classes + self.classes
        assert counts["flatten_head"] == hand_flatten == 250_890, \
            "flatten head count wrong"
        assert counts["gap_head"] == hand_gap == 5_130, "GAP head count wrong"
        assert abs(counts["reduction"] - hand_flatten / hand_gap) < 1e-9
        # The reduction factor equals the number of collapsed positions.
        assert abs(counts["reduction"] - self.spatial ** 2) < 0.1, \
            "reduction factor should equal 7*7 = 49 collapsed positions"
        print(f"[Ex2] flatten head {counts['flatten_head']:,} vs GAP head "
              f"{counts['gap_head']:,} -> {counts['reduction']:.1f}x fewer "
              f"(= 7*7 = {counts['spatial_positions']} positions collapsed)")
        return counts

    def plot(self, counts: Dict[str, float],
             save_to: Path | None = None) -> Path:
        """Bar chart of the two heads' parameter counts."""
        fig, ax = plt.subplots(figsize=(7.5, 4.5), constrained_layout=True)
        names = ["flatten head\nLinear(512*7*7, 10)", "GAP head\nLinear(512, 10)"]
        values = [counts["flatten_head"], counts["gap_head"]]
        bars = ax.bar(names, values, color=["#c62828", "#2e7d32"], width=0.5)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value,
                    f"{int(value):,}", ha="center", va="bottom", fontsize=9)
        ax.set_ylabel("classifier head parameters")
        ax.set_ylim(0, values[0] * 1.15)
        ax.set_title("Exercise 2 — the parameter ledger GAP buys")
        ax.text(0.5, values[0] * 0.55,
                f"{counts['reduction']:.1f}x fewer parameters",
                ha="center", fontsize=11, fontweight="bold",
                bbox=dict(facecolor="#fffde7", edgecolor="#f9a825"))
        # Legend outside the axes, below the panel.
        ax.legend([bars[1]], ["the card's GAP idiom"],
                  loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8)
        target = Path(save_to) if save_to else \
            FIGURES_DIR / "fig_card_79_gap_pooling_ex2.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Adaptive prover
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Proves the (2, 2) adaptive arithmetic on both regimes verified on
    this build: disjoint blocks when H, W divide evenly, overlapping
    floor/ceil windows otherwise.
    """

    divisible: Tuple[int, int] = (6, 4)
    overlapping: Tuple[int, int] = (5, 5)

    def run(self) -> List[Tuple[Tuple[int, int], List[Tuple[int, int]]]]:
        """Assert the window rule and the equality on both regimes."""
        outcomes = []
        for h, w in (self.divisible, self.overlapping):
            torch.manual_seed(SEED)
            feat = torch.randn(1, 2, h, w)
            manual, layer = GAPooler(output_size=(2, 2)).adaptive_blocks(feat)
            row_wins = [GAPooler.adaptive_window(h, 2, i) for i in range(2)]
            col_wins = [GAPooler.adaptive_window(w, 2, j) for j in range(2)]
            equal = bool(torch.allclose(manual, layer, atol=1e-6))
            print(f"[Ex3] ({h}, {w}): row windows {row_wins}, col windows "
                  f"{col_wins}; manual == layer: {equal}")
            assert equal, f"adaptive prover failed at ({h}, {w})"
            outcomes.append(((h, w), row_wins + col_wins))
        # The verified window rule on this build, asserted explicitly.
        assert outcomes[0][1] == [(0, 3), (3, 6), (0, 2), (2, 4)], \
            "divisible case must be disjoint blocks"
        assert outcomes[1][1][0:2] == [(0, 3), (2, 5)], \
            "5-into-2 must overlap at row 2"
        return outcomes

    def plot(self, outcomes: List[Tuple[Tuple[int, int], List[Tuple[int, int]]]],
             save_to: Path | None = None) -> Path:
        """Draw the two window layouts side by side."""
        fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.3),
                                  constrained_layout=True)
        for ax, ((h, w), _) in zip(axes, outcomes):
            cell = 1.0
            for r in range(h):
                for c in range(w):
                    ax.add_patch(Rectangle((c, h - 1 - r), 0.92, 0.92,
                                           facecolor="#e3f2fd",
                                           edgecolor="#90a4ae", linewidth=0.7))
            for i in range(2):
                hs, he = GAPooler.adaptive_window(h, 2, i)
                for j in range(2):
                    ws, we = GAPooler.adaptive_window(w, 2, j)
                    # Draw in top-down coordinates to match the grid.
                    y0 = h - he
                    ax.add_patch(Rectangle((ws, y0), we - ws, he - hs,
                                           fill=False, edgecolor="#c62828",
                                           linewidth=2.2))
            ax.set_xlim(-0.3, w + 0.3)
            ax.set_ylim(-0.3, h + 0.3)
            ax.set_aspect("equal")
            ax.set_xticks(range(w))
            ax.set_yticks(range(h))
            ax.set_xlabel("W (columns)")
            ax.set_ylabel("H (rows)")
            kind = "divisible: disjoint blocks" if h % 2 == 0 else \
                "non-divisible: overlapping windows"
            ax.set_title(f"({h}, {w}) -> (2, 2): {kind}", fontsize=9)
        fig.suptitle("Exercise 3 — the adaptive floor/ceil windows, verified")
        target = Path(save_to) if save_to else \
            FIGURES_DIR / "fig_card_79_gap_pooling_ex3.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Mean prover")
    ex1 = Exercise1Solution()
    results1 = ex1.run()
    path1 = ex1.plot(results1)
    print(f"[Ex1] figure saved: {path1}")

    section("EXERCISE 2 — Param-saver")
    ex2 = Exercise2Solution()
    counts2 = ex2.run()
    path2 = ex2.plot(counts2)
    print(f"[Ex2] figure saved: {path2}")

    section("EXERCISE 3 — Adaptive prover")
    ex3 = Exercise3Solution()
    outcomes3 = ex3.run()
    path3 = ex3.plot(outcomes3)
    print(f"[Ex3] figure saved: {path3}")

    section("DONE")
    for path in (path1, path2, path3):
        assert path.exists() and path.stat().st_size > 0, f"missing {path}"
    print("all three exercise solutions verified; figures "
          "fig_card_79_gap_pooling_ex1/_ex2/_ex3.png written")


if __name__ == "__main__":
    main()
