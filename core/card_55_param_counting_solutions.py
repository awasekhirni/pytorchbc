"""
====================================================================
 Module Card 55 — Exercise Solutions: Counting total and trainable
 model parameters
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 55 (card_55_param_counting_module.py). It imports the core
class ParameterCounter plus SEED, FIGURES_DIR and section() from the
module — never copy-pasting them — so the learning module stays the
single source of truth (DRY).

Exercise 1 — Hand-count prover: build Linear(6, 4), Linear(5, 2) and
an MLP 3 -> 5 -> 2, hand-compute each count from the in*out + out
rule, and assert the hand values equal count_params.

Exercise 2 — Trainable auditor: build the 4 -> 8 -> 8 -> 3 MLP, freeze
the first two Linear layers, hand-compute the trainable count, and
assert the total stays unchanged while trainable drops exactly to it.

Exercise 3 — Tie counter: make two modules share one nn.Parameter,
assert the default parameters() count reports the tied tensor once
and named_parameters(remove_duplicate=False) reports it twice.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed (the card's input is an nn.Module instance). All models are
self-generated synthetic nn.Linear stacks (CC0 — no license
restrictions), fully specified by the code below. SEED = 42 (imported
from the module) fixes the only randomness — weight initialization —
which never affects any count.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch)
- matplotlib >= 3.5 (one figure per exercise)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: every count in this file goes through ParameterCounter from
  the module; the hand-count tables are plain data, checked but never
  re-derived twice.
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own configuration.
- Fail fast: each run() asserts its deterministic outcome BEFORE the
  figure is trusted, so a broken count can never produce a pretty
  chart.
- Honesty about the build: Exercise 3 asserts the verified torch 2.15
  fact that parameters() has no remove_duplicate keyword — the
  no-dedup view must go through named_parameters().

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: prints hand counts 28, 12, 32 next to the walked
  counts; all three asserted equal; saves
  figures/fig_card_55_param_counting_ex1.png (non-blank).
- Exercise 2: total = 139 both before and after freezing; trainable
  drops from 139 to exactly 27 (the hand-checked final-layer count);
  saves figures/fig_card_55_param_counting_ex2.png.
- Exercise 3: dedup count = 16, no-dedup count = 32; the raw call
  parameters(remove_duplicate=False) is asserted to raise TypeError
  on this build (the discrepancy documented in the module);
  saves figures/fig_card_55_param_counting_ex3.png.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_55_param_counting_solutions.py

Saves figures/fig_card_55_param_counting_ex1.png, _ex2.png and
_ex3.png (Agg backend — headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

# The module file is the single source of truth for the core class, the
# seed, and the figures directory — importing beats duplicating (DRY).
from card_55_param_counting_module import (
    FIGURES_DIR,
    SEED,
    ParameterCounter,
    section,
)


# ======================================================================
# EXERCISE 1 — Hand-count prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Proves the counting walk against hand arithmetic on three models.

    The hand table is written out as data (the receipt), and the walk
    must reproduce it exactly — a mismatch fails the run before any
    figure is saved.
    """

    # (model name, model, hand-computed count) — the receipt.
    hand_table: List[Tuple[str, nn.Module, int]] = field(default_factory=list)

    def build(self) -> "Exercise1Solution":
        """Build the three exercise models with deterministic init."""
        torch.manual_seed(SEED)
        mlp = nn.Sequential(nn.Linear(3, 5), nn.ReLU(), nn.Linear(5, 2))
        # Hand arithmetic (in*out weights + out bias):
        #   Linear(6, 4): 6*4 + 4 = 28
        #   Linear(5, 2): 5*2 + 2 = 12
        #   MLP 3->5->2 : (3*5 + 5) + (5*2 + 2) = 20 + 12 = 32
        self.hand_table = [
            ("Linear(6, 4)", nn.Linear(6, 4), 28),
            ("Linear(5, 2)", nn.Linear(5, 2), 12),
            ("MLP 3->5->2", mlp, 32),
        ]
        return self

    def run(self) -> List[Tuple[str, int, int]]:
        """Assert hand counts == walked counts; return the table."""
        if not self.hand_table:
            self.build()
        results: List[Tuple[str, int, int]] = []
        for name, model, hand in self.hand_table:
            walked = ParameterCounter.count_params(model)
            results.append((name, hand, walked))
            print(f"[Ex1] {name:<14} hand={hand:>4,}  walked={walked:>4,}")
            assert walked == hand, f"{name}: hand {hand} != walked {walked}"
        return results

    def plot(self, results: List[Tuple[str, int, int]],
             save_to: Path | None = None) -> Path:
        """Grouped bars: hand count vs walked count per model."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        names = [r[0] for r in results]
        hand = [r[1] for r in results]
        walked = [r[2] for r in results]
        xs = range(len(results))
        width = 0.38
        ax.bar([x - width / 2 for x in xs], hand, width, label="hand count",
               color="#1f77b4")
        ax.bar([x + width / 2 for x in xs], walked, width, label="walked count",
               color="#2e7d32")
        for x, h, w in zip(xs, hand, walked):
            ax.text(x - width / 2, h + 0.6, f"{h}", ha="center", fontsize=9)
            ax.text(x + width / 2, w + 0.6, f"{w}", ha="center", fontsize=9)
        ax.set_xticks(list(xs))
        ax.set_xticklabels(names)
        ax.set_ylabel("parameters (scalars)")
        ax.set_title("Exercise 1 — hand-count prover (all bars must match)")
        # Legend outside the axes so bars are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2,
                  fontsize=9)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_55_param_counting_ex1.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Trainable auditor
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Freezes the first two layers of a 4 -> 8 -> 8 -> 3 MLP and audits
    the total/trainable split against hand-checked numbers.
    """

    def run(self) -> Dict[str, int]:
        """Freeze layers, hand-check, and assert the audit numbers."""
        torch.manual_seed(SEED)
        mlp = nn.Sequential(
            nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 3)
        )
        counter = ParameterCounter(mlp)
        # Hand arithmetic per Linear (in*out + out):
        #   Linear(4, 8) = 40   Linear(8, 8) = 72   Linear(8, 3) = 27
        hand_total = 40 + 72 + 27
        assert counter.count_params(mlp) == hand_total == 139

        # Freeze the first two Linear layers (indexes 0 and 2).
        ParameterCounter.set_trainable(mlp[0], False)
        ParameterCounter.set_trainable(mlp[2], False)
        trainable = counter.count_trainable_params(mlp)
        total = counter.count_params(mlp)
        # Only the final layer stays trainable: 8*3 + 3 = 27.
        assert trainable == 27, f"trainable {trainable} != hand-checked 27"
        assert total == 139, "freezing must not change the total"
        print(f"[Ex2] total={total:,} (unchanged by freezing), "
              f"trainable={trainable} (final layer 8*3+3 only), "
              f"frozen={total - trainable}")
        return {"total": total, "trainable": trainable, "frozen": total - trainable}

    def plot(self, stats: Dict[str, int], save_to: Path | None = None) -> Path:
        """Stacked bars: trainable vs frozen per layer after the freeze."""
        torch.manual_seed(SEED)
        mlp = nn.Sequential(
            nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 3)
        )
        ParameterCounter.set_trainable(mlp[0], False)
        ParameterCounter.set_trainable(mlp[2], False)
        rows = ParameterCounter(mlp).per_layer()
        labels = [str(r["name"]) for r in rows]
        trainable = [int(r["numel"]) if r["trainable"] else 0 for r in rows]
        frozen = [0 if r["trainable"] else int(r["numel"]) for r in rows]
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        xs = range(len(rows))
        ax.bar(xs, trainable, color="#2e7d32", label="trainable")
        ax.bar(xs, frozen, bottom=trainable, color="#c62828", label="frozen")
        for x, t, f in zip(xs, trainable, frozen):
            ax.text(x, t + f + 1.5, f"{t + f}", ha="center", fontsize=9)
        ax.set_xticks(list(xs))
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.set_ylabel("parameters (scalars)")
        ax.set_title(
            f"Exercise 2 — trainable auditor "
            f"(total {stats['total']}, trainable {stats['trainable']})"
        )
        # Legend outside the axes so bars are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2,
                  fontsize=9)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_55_param_counting_ex2.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Tie counter
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Counts a tied (shared) nn.Parameter both ways and proves the
    verified torch 2.15 API fact: parameters() has no remove_duplicate
    keyword; the switch lives on named_parameters().
    """

    def build(self) -> nn.Module:
        """Build a tied pair: two modules sharing one weight tensor."""
        torch.manual_seed(SEED)
        a = nn.Linear(4, 4, bias=False)
        b = nn.Linear(4, 4, bias=False)
        b.weight = a.weight  # the tie: one Parameter object, two names
        return nn.Sequential(a, b)

    def run(self) -> Dict[str, int]:
        """Assert both counts plus the verified API discrepancy."""
        tied = self.build()
        dedup = ParameterCounter.count_tied_params(tied, dedup=True)
        no_dedup = ParameterCounter.count_tied_params(tied, dedup=False)
        assert dedup == 16, f"dedup count {dedup} != 16"
        assert no_dedup == 32, f"no-dedup count {no_dedup} != 32"
        # VERIFIED on torch 2.15.0+cpu: parameters() lacks the keyword.
        try:
            list(tied.parameters(remove_duplicate=False))  # type: ignore[call-arg]
            raise AssertionError("parameters() accepted remove_duplicate?!")
        except TypeError:
            pass
        print(f"[Ex3] tied weight: dedup count={dedup} (true memory), "
              f"no-dedup count={no_dedup} (naive double count)")
        print("[Ex3] parameters(remove_duplicate=False) raises TypeError "
              "on this build — use named_parameters(remove_duplicate=False)")
        return {"dedup": dedup, "no_dedup": no_dedup}

    def plot(self, stats: Dict[str, int], save_to: Path | None = None) -> Path:
        """Two bars: what parameters() reports vs the no-dedup view."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        labels = ["parameters()\ndedup (default)", "named_parameters()\n"
                  "remove_duplicate=False"]
        values = [stats["dedup"], stats["no_dedup"]]
        bars = ax.bar(labels, values, color=["#2e7d32", "#c62828"])
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.5, f"{v}",
                    ha="center", fontsize=11, fontweight="bold")
        ax.set_ylabel("counted scalars (one 4x4 tied weight)")
        ax.set_title("Exercise 3 — tie counter: one tensor, two names")
        ax.text(0.5, 0.95,
                "the tied Parameter object is counted once by default",
                transform=ax.transAxes, ha="center", va="top", fontsize=10,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#fffde7",
                          edgecolor="#9e9d24"))
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_55_param_counting_ex3.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Hand-count prover")
    ex1 = Exercise1Solution().build()
    results = ex1.run()
    fig1 = ex1.plot(results)
    assert fig1.exists() and fig1.stat().st_size > 0
    print(f"[Ex1] figure saved: {fig1}")

    section("EXERCISE 2 — Trainable auditor")
    ex2 = Exercise2Solution()
    stats = ex2.run()
    fig2 = ex2.plot(stats)
    assert fig2.exists() and fig2.stat().st_size > 0
    print(f"[Ex2] figure saved: {fig2}")

    section("EXERCISE 3 — Tie counter")
    ex3 = Exercise3Solution()
    tie_stats = ex3.run()
    fig3 = ex3.plot(tie_stats)
    assert fig3.exists() and fig3.stat().st_size > 0
    print(f"[Ex3] figure saved: {fig3}")

    section("DONE")
    print("figures/fig_card_55_param_counting_ex1.png, _ex2.png, _ex3.png written")


if __name__ == "__main__":
    main()
