"""
====================================================================
 Module Card 96 — Exercise Solutions: Computing classification
 metrics (Confusion Matrix, F1)
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 96 (card_96_classification_metrics_module.py). It imports the
core class ClassificationMetricsLab from the module — never
copy-pasting it — so the learning module stays the single source of
truth (DRY).

Exercise 1 — Matrix prover: build the confusion matrix with the
flat-index bincount recipe and assert it equals a nested-loop
reference on at least three fixed examples.

Exercise 2 — F1 prover: compute per-class precision, recall, F1
plus macro, micro, and weighted F1 from the matrix on the card's
fixed example, and assert micro-F1 equals accuracy.

Exercise 3 — Imbalance prover: craft the 99%-majority dataset, score
the all-majority classifier, and assert accuracy >= 0.99 while the
minority F1 is exactly 0.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: all data is synthetic,
self-generated (CC0 — no license restrictions) and fixed by SEED =
42. The fixed examples are integer label lists written literally in
this file (including the card's own five-sample example, predictions
[0, 1, 2, 0, 1] vs targets [0, 1, 1, 0, 2]); the imbalance exercise
crafts its 1000-sample 99%-majority set by torch.arange arithmetic.
No external dataset name, URL, or license is claimed, because none
is used.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch; tensor metric arithmetic
  is the card's subject). torchmetrics is deliberately NOT required
  — it is absent from this offline sandbox (see the module's
  Section 3).
- matplotlib >= 3.5 (Exercise 3 figure; Agg backend — headless-safe)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the confusion matrix, per-class metrics, averages, and the
  imbalance story all come from the module via import; each exercise
  is a thin, assert-heavy driver around one of them.
- Dataclasses: every exercise is a @dataclass, trivially
  instantiable with its own configuration.
- Reference independence: Exercise 1's nested-loop reference shares
  no code with the fast bincount path, so agreement means
  something.
- Assert, do not print: every deterministic branch ends in an
  assertion; printed values are decoration, the asserted values are
  the contract.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: three fixed examples (including the card's own) all
  match between the bincount matrix and the nested-loop reference,
  asserted with torch.equal; the flat-index arithmetic is printed
  for one example.
- Exercise 2: on the card's fixed example, per-class precision,
  recall, and F1 are (1.0, 0.5, 0.0); macro 0.5, weighted 0.6,
  micro 0.6; micro-F1 equals accuracy exactly (asserted); the
  binary 2TP / (2TP + FP + FN) form matches the harmonic-mean form
  (asserted).
- Exercise 3: the crafted 99%-majority set scores accuracy >= 0.99
  with minority precision 0/0 -> 0.0, recall 0/10 -> 0.0, and F1
  exactly 0.0 (all asserted); figure figures/fig_card_96_
  classification_metrics_ex3.png is saved, non-blank.
- The file exits 0 only after all three solutions' self-checks pass.

SECTION 6 — HOW TO RUN

    python card_96_classification_metrics_solutions.py

Saves figures/fig_card_96_classification_metrics_ex3.png (Agg
backend — headless-safe, nothing is displayed). Works offline on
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
# the seed, and the figures directory — importing beats duplicating (DRY).
from card_96_classification_metrics_module import (
    FIXED_PREDS,
    FIXED_TARGETS,
    FIGURES_DIR,
    SEED,
    ClassificationMetricsLab,
    section,
)


# ======================================================================
# EXERCISE 1 — Matrix prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Proves the bincount confusion matrix equals a nested-loop
    reference on fixed examples.

    The examples deliberately include an empty row (a class never
    predicted), an empty column (a class absent from the truth), and
    the card's own five-sample snippet — the shapes where indexing
    mistakes hide.
    """

    examples: Tuple[Tuple[Tuple[int, ...], Tuple[int, ...]], ...] = (
        ((0, 1, 1, 0, 2), (0, 1, 2, 0, 1)),  # the card's snippet
        ((0, 0, 1, 1, 1, 2, 2), (0, 1, 1, 0, 1, 2, 0)),  # three classes
        ((0, 0, 0, 0), (0, 0, 0, 1)),  # a class absent from the truth
    )
    num_classes: int = 3

    def run(self) -> List[torch.Tensor]:
        """Assert every example matches the naive reference."""
        lab = ClassificationMetricsLab(num_classes=self.num_classes)
        matrices: List[torch.Tensor] = []
        for targets, preds in self.examples:
            y_true = torch.tensor(targets)
            y_pred = torch.tensor(preds)
            fast = lab.confusion_matrix(y_true, y_pred)
            reference = lab.confusion_matrix_reference(y_true, y_pred)
            assert torch.equal(fast, reference), (targets, preds)
            matrices.append(fast)
        # Show the flat-index arithmetic once, on the card's example.
        flat = (torch.tensor(FIXED_TARGETS) * self.num_classes
                + torch.tensor(FIXED_PREDS)).tolist()
        print(f"[Ex1] flat index = true * {self.num_classes} + pred = {flat}")
        print(f"[Ex1] {len(self.examples)} fixed examples match between the "
              "bincount matrix and the nested-loop reference")
        for (targets, _), matrix in zip(self.examples, matrices):
            print(f"      targets {list(targets)} ->\n{matrix}")
        return matrices


# ======================================================================
# EXERCISE 2 — F1 prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """Proves every F1 formula from the matrix on the card's example."""

    def run(self) -> Dict[str, object]:
        """Compute per-class + averages by hand and assert each value."""
        lab = ClassificationMetricsLab(num_classes=3)
        y_true = torch.tensor(FIXED_TARGETS)
        y_pred = torch.tensor(FIXED_PREDS)
        matrix = lab.confusion_matrix(y_true, y_pred)
        per_class = lab.per_class_metrics(matrix)
        averages = lab.averages(matrix)
        accuracy = lab.accuracy_from_matrix(matrix)

        # By-hand values, computed from the matrix entries directly:
        # [[2, 0, 0], [0, 1, 1], [0, 1, 0]] — hand arithmetic in code,
        # never copied from a library.
        assert per_class["precision"] == [1.0, 0.5, 0.0]
        assert per_class["recall"] == [1.0, 0.5, 0.0]
        assert per_class["f1"] == [1.0, 0.5, 0.0]
        assert accuracy == 0.6
        assert abs(averages["macro"] - (1.0 + 0.5 + 0.0) / 3) < 1e-12
        assert abs(averages["weighted"] - (2 * 1.0 + 2 * 0.5 + 1 * 0.0) / 5) < 1e-12
        # The multiclass identity: micro-F1 == accuracy, exactly.
        assert averages["micro"] == accuracy, (averages["micro"], accuracy)
        # Binary form: 2TP/(2TP+FP+FN) == harmonic mean of P and R.
        tp, fp, fn = 1, 1, 1
        p, r = tp / (tp + fp), tp / (tp + fn)
        assert lab.binary_f1(tp, fp, fn) == 2 * p * r / (p + r) == 0.5

        print(f"[Ex2] per-class F1 {per_class['f1']} (asserted by hand)")
        print(f"[Ex2] macro {averages['macro']:.2f} | weighted "
              f"{averages['weighted']:.2f} | micro {averages['micro']:.2f}")
        print(f"[Ex2] micro-F1 == accuracy == {accuracy:.2f} (asserted)")
        print(f"[Ex2] binary F1: 2TP/(2TP+FP+FN) == harmonic form == "
              f"{lab.binary_f1(tp, fp, fn):.2f} (asserted)")
        return {"per_class": per_class, "averages": averages,
                "accuracy": accuracy}


# ======================================================================
# EXERCISE 3 — Imbalance prover
# ======================================================================

@dataclass
class Exercise3Solution:
    """Proves the 99%-majority contrast: high accuracy, zero F1."""

    n_total: int = 1000
    n_minority: int = 10

    def run(self) -> Dict[str, float]:
        """Craft the imbalanced set, score the lazy classifier, assert."""
        story = ClassificationMetricsLab.imbalance_story(
            n_total=self.n_total, n_minority=self.n_minority
        )
        # The contrast is the whole lesson, asserted together.
        assert story["accuracy"] >= 0.99, story["accuracy"]
        assert story["minority_precision"] == 0.0  # 0/0 -> policy 0.0
        assert story["minority_recall"] == 0.0  # 0 positives caught
        assert story["minority_f1"] == 0.0
        # The macro story: per-class F1s (1.0 for the majority, 0.0
        # for the minority) average to half the accuracy.
        macro_expected = (1.0 + 0.0) / 2
        assert story["accuracy"] > macro_expected
        print(f"[Ex3] {self.n_total} samples, {self.n_minority} minority, "
              "all-majority predictions:")
        print(f"      accuracy {story['accuracy']:.4f} (asserted >= 0.99)")
        print(f"      minority precision 0/0 -> {story['minority_precision']:.1f} "
              "by policy (never predicted)")
        print(f"      minority recall 0/{int(story['tp'] + story['fn'])} -> "
              f"{story['minority_recall']:.1f}")
        print(f"      minority F1 exactly {story['minority_f1']:.1f} "
              "(asserted) — accuracy lied, F1 told the truth")
        return story

    def plot(self, story: Dict[str, float],
             save_to: Optional[Path] = None) -> Path:
        """Bar chart of the contrast: one tall accuracy bar, one zero F1."""
        fig, ax = plt.subplots(figsize=(7.5, 4.6), constrained_layout=True)
        values = [story["accuracy"], story["minority_precision"],
                  story["minority_recall"], story["minority_f1"]]
        labels = ["accuracy", "minority\nprecision\n(0/0 policy)",
                  "minority\nrecall\n(0/10)", "minority\nF1"]
        colors = ["#2e7d32", "#c62828", "#c62828", "#c62828"]
        bars = ax.bar(labels, values, color=colors, width=0.6,
                      edgecolor="#263238", linewidth=0.8)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02,
                    f"{value:.3f}", ha="center", va="bottom", fontsize=10,
                    fontweight="bold")
        ax.set_ylim(0.0, 1.12)
        ax.set_ylabel("score")
        ax.set_title(
            "Exercise 3 — the 99%%-majority trap: accuracy %.3f vs "
            "minority F1 %.1f" % (story["accuracy"], story["minority_f1"])
        )
        ax.grid(True, axis="y", alpha=0.3)
        ax.text(0.5, 0.6,
                "the all-majority classifier:\naccuracy 0.990 (asserted >= 0.99)\n"
                "minority F1 0.000 (asserted == 0)",
                ha="center", va="center", fontsize=10,
                bbox=dict(boxstyle="round,pad=0.4", facecolor="#fffde7",
                          edgecolor="#9e9d24"))
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_96_classification_metrics_ex3.png"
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
    section("EXERCISE 1 — Matrix prover")
    Exercise1Solution().run()

    section("EXERCISE 2 — F1 prover")
    Exercise2Solution().run()

    section("EXERCISE 3 — Imbalance prover")
    ex3 = Exercise3Solution()
    story = ex3.run()
    fig_path = ex3.plot(story)
    print(f"[Ex3] figure saved: {fig_path}")

    section("DONE")
    assert fig_path.exists() and fig_path.stat().st_size > 0
    print("ALL EXERCISE SOLUTIONS COMPLETED — card 96 exercises verified")


if __name__ == "__main__":
    main()
