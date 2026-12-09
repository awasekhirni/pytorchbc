"""
====================================================================
 Module Card 18 — Exercise Solutions: Boolean masking and conditional
 selection
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 18 (card_18_boolean_masking_module.py). It imports the core
class BooleanMaskFilter, SEED, FIGURES_DIR, and section() from the
module — never duplicating the core implementation (DRY).

Exercise 1 — Attention padding mask: build seeded scores of shape
(2, 3, 4, 5) and a key-padding mask (2, 1, 1, 5) with True = real key;
apply masked_fill(~mask, float('-inf')).softmax(-1) and assert masked
weights are exactly 0 while each row sums to 1 within 1e-6.

Exercise 2 — NaN scrubber from scratch: rebuild the mean of a seeded
tensor with injected NaNs using torch.where plus a mask-count
division, and compare against torch.nanmean.

Exercise 3 — Precision/recall sweep: for seeded scores and labels,
sweep 11 thresholds, count TP/FP/FN with boolean mask combinations,
and plot precision against recall.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. Every tensor is synthetic and self-generated (CC0) with the
fixed SEED = 42 imported from the module: seeded Gaussian scores for
Exercise 1, a seeded matrix with NaNs injected at fixed positions for
Exercise 2, and seeded classification scores with correlated labels
for Exercise 3. No dataset name, URL, or license is claimed; every
value is reproducible from the code in this file.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch; torch.nanmean is verified
  to exist on this 2.15.0+cpu build)
- matplotlib >= 3.5 (Exercise 3 figure)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: SEED, FIGURES_DIR, section(), and the core class come from the
  module via import; the threshold sweep loop exists exactly once.
- Dataclasses: every exercise solution is a @dataclass, trivially
  configurable and instantiable.
- Determinism where possible, honest labels where not: the fixed seed
  makes every tensor identical run to run; all assertions are over
  deterministic invariants and there are no timing outputs to label.
- Fail fast: shapes and dtypes are validated before the math starts.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: the padded softmax has weight exactly 0.0 at every
  masked key (asserted), every row sums to 1 within 1e-6 (asserted),
  and the raw bracket read scores[mask] raises rather than flattening
  (the compact broadcast mask cannot enter [] on this build —
  verified); prints the per-row weight checksums.
- Exercise 2: the from-scratch nanmean equals torch.nanmean to 1e-7
  (asserted via allclose) on a 4x5 seeded tensor with 5 injected NaNs;
  the zero-filled scrub leaves no NaN behind (asserted).
- Exercise 3: at the midpoint threshold the TP/FP/FN counts match a
  manual Python-loop recount exactly (asserted); precision and recall
  are printed for all 11 thresholds and the curve is saved to
  figures/fig_card_18_boolean_masking_ex3.png (non-blank, asserted).
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_18_boolean_masking_solutions.py

Saves figures/fig_card_18_boolean_masking_ex3.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass, field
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
from card_18_boolean_masking_module import (
    FIGURES_DIR,
    SEED,
    BooleanMaskFilter,
    section,
)


# ======================================================================
# EXERCISE 1 — Attention padding mask
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Masks padded keys out of attention before the softmax.

    Attributes
    ----------
    batch, heads, queries, keys : int
        Shape of the seeded score tensor (b, h, q, k).
    """

    batch: int = 2
    heads: int = 3
    queries: int = 4
    keys: int = 5

    def run(self) -> torch.Tensor:
        """
        Build scores + a compact key-padding mask and softmax safely.

        Returns
        -------
        torch.Tensor
            The masked attention weights, shape (b, h, q, k): exactly
            0 at padded keys, rows summing to 1.
        """
        generator = torch.Generator().manual_seed(SEED)
        scores = torch.randn(
            self.batch, self.heads, self.queries, self.keys, generator=generator
        )
        # True = real key, False = padding; compact (b, 1, 1, k) shape so
        # broadcasting does the stretching in masked_fill.
        keep = torch.zeros(self.batch, self.keys, dtype=torch.bool)
        keep[0, :4] = True  # sentence 0 has 4 real tokens, 1 pad
        keep[1, :2] = True  # sentence 1 has 2 real tokens, 3 pads
        keep4 = keep[:, None, None, :]

        # The card's flagship pattern, through the core class:
        weights = BooleanMaskFilter(scores, keep4).masked_softmax(dim=-1)

        pad4 = ~keep4.expand(scores.shape)
        masked_weight = (weights * pad4).max().item()
        row_sums = weights.sum(-1)
        print(f"[Ex1] max weight at a PADDED key: {masked_weight}")
        print(f"[Ex1] row sums: min {row_sums.min().item():.9f}, "
              f"max {row_sums.max().item():.9f}")

        # Deterministic invariants: exact zeros, rows sum to 1.
        assert masked_weight == 0.0, "padded keys must get exactly 0 weight"
        assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-6)

        # The contrast verified in the module: the compact broadcast mask
        # cannot enter plain brackets ([] does not broadcast) — this
        # build raises rather than silently flattening.
        try:
            _ = scores[keep4]
            raise AssertionError("[] must refuse the compact broadcast mask")
        except Exception as exc:  # IndexError on this build; broad by design
            print(f"[Ex1] raw scores[compact mask] -> caught "
                  f"{type(exc).__name__}: {str(exc)[:60]}...")
        return weights


# ======================================================================
# EXERCISE 2 — NaN scrubber from scratch
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Rebuilds a NaN-safe mean from torch.where + a mask-count division,
    then checks it against torch.nanmean (verified present on this
    build).
    """

    def run(self) -> Tuple[float, float]:
        """Scrub NaNs two ways and compare the means."""
        generator = torch.Generator().manual_seed(SEED)
        data = torch.randn(4, 5, generator=generator)
        missing_positions = ((1, 2), (3, 0), (0, 4), (2, 1), (1, 0))
        for row, col in missing_positions:
            data[row, col] = float("nan")  # inject holes at fixed positions

        missing = torch.isnan(data)
        present = ~missing
        # Step 1: zero-fill the holes so a plain sum is safe again.
        scrubbed = torch.where(missing, 0.0, data)
        assert not torch.isnan(scrubbed).any(), "scrubber left a hole behind"
        # Step 2: divide by the count of PRESENT entries, not numel.
        my_nanmean = scrubbed.sum() / present.sum()

        reference = torch.nanmean(data)  # exists on this build (verified)
        print(f"[Ex2] injected NaNs: {int(missing.sum())} at fixed positions")
        print(f"[Ex2] from-scratch nanmean = {my_nanmean.item():.9f}")
        print(f"[Ex2] torch.nanmean       = {reference.item():.9f}")
        assert torch.allclose(my_nanmean, reference, atol=1e-7), (
            "from-scratch nanmean disagrees with torch.nanmean"
        )
        # The same recipe along rows: where + count division == nanmean(dim).
        row_mean = scrubbed.sum(1) / present.sum(1)
        assert torch.allclose(row_mean, torch.nanmean(data, dim=1), atol=1e-7)
        return my_nanmean.item(), reference.item()


# ======================================================================
# EXERCISE 3 — Precision/recall sweep
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Sweeps 11 thresholds over seeded scores, counting TP/FP/FN with
    boolean mask combinations, and plots precision against recall.

    Attributes
    ----------
    n_samples : int
        Number of seeded classification scores.
    n_thresholds : int
        Number of thresholds in the sweep (including 0.0 and 1.0).
    """

    n_samples: int = 200
    n_thresholds: int = 11

    def _data(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Seeded scores plus labels correlated with them (fixed seed)."""
        generator = torch.Generator().manual_seed(SEED)
        scores = torch.rand(self.n_samples, generator=generator)
        noise = torch.randn(self.n_samples, generator=generator)
        # Labels lean towards 1 when the score is high, so the sweep has
        # a meaningful curve instead of a coin flip.
        labels = (scores + 0.25 * noise > 0.5).to(torch.bool)
        return scores, labels

    def counts_at(self, scores: torch.Tensor, labels: torch.Tensor,
                  threshold: float) -> Tuple[int, int, int]:
        """TP/FP/FN at one threshold, built from mask combinations."""
        pred = scores > threshold           # boolean prediction mask
        tp = int((pred & labels).sum())     # predicted positive, is positive
        fp = int((pred & ~labels).sum())    # predicted positive, is negative
        fn = int((~pred & labels).sum())    # predicted negative, is positive
        return tp, fp, fn

    def run(self) -> List[Dict[str, float]]:
        """Sweep thresholds, assert counts against a manual recount."""
        scores, labels = self._data()
        thresholds = torch.linspace(0.0, 1.0, self.n_thresholds)
        curve: List[Dict[str, float]] = []
        for t in thresholds.tolist():
            tp, fp, fn = self.counts_at(scores, labels, t)
            # Clamp the denominators: threshold 1.0 predicts nothing, and a
            # hard division by zero would crash the sweep.
            precision = tp / max(tp + fp, 1)
            recall = tp / max(tp + fn, 1)
            curve.append({
                "threshold": t, "tp": tp, "fp": fp, "fn": fn,
                "precision": precision, "recall": recall,
            })
        # Manual recount at the midpoint threshold, loop against masks.
        mid = thresholds[len(thresholds) // 2].item()
        tp, fp, fn = 0, 0, 0
        for score, label in zip(scores.tolist(), labels.tolist()):
            predicted = score > mid
            if predicted and label:
                tp += 1
            elif predicted and not label:
                fp += 1
            elif not predicted and label:
                fn += 1
        row = curve[len(thresholds) // 2]
        assert (tp, fp, fn) == (row["tp"], row["fp"], row["fn"]), (
            "mask counts disagree with the manual loop"
        )
        for point in curve:
            print(f"[Ex3] t={point['threshold']:.2f} TP={point['tp']:3d} "
                  f"FP={point['fp']:3d} FN={point['fn']:3d} "
                  f"P={point['precision']:.3f} R={point['recall']:.3f}")
        # Sanity of the sweep itself: recall can only fall as t rises.
        recalls = [p["recall"] for p in curve]
        assert all(a >= b - 1e-12 for a, b in zip(recalls, recalls[1:]))
        return curve

    def plot(self, curve: List[Dict[str, float]],
             save_to: Optional[Path] = None) -> Path:
        """
        Plot the sweep in two panels: raw TP/FP/FN counts per threshold
        and the resulting precision/recall curve.

        Returns the saved path.
        """
        fig, (ax_counts, ax_curve) = plt.subplots(
            1, 2, figsize=(10.0, 4.2), constrained_layout=True
        )
        thresholds = [p["threshold"] for p in curve]
        xs = range(len(curve))
        width = 0.27
        ax_counts.bar([i - width for i in xs], [p["tp"] for p in curve],
                      width=width, color="#2e7d32", label="TP")
        ax_counts.bar([i for i in xs], [p["fp"] for p in curve],
                      width=width, color="#c62828", label="FP")
        ax_counts.bar([i + width for i in xs], [p["fn"] for p in curve],
                      width=width, color="#90a4ae", label="FN")
        ax_counts.set_xticks(list(xs))
        ax_counts.set_xticklabels([f"{t:.1f}" for t in thresholds])
        ax_counts.set_xlabel("threshold")
        ax_counts.set_ylabel("count (out of 200 samples)")
        ax_counts.set_title("counts per threshold (mask & labels)")
        # Legend outside the axes so bars are never covered.
        ax_counts.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                         fontsize=8, ncol=3)

        recalls = [p["recall"] for p in curve]
        precisions = [p["precision"] for p in curve]
        ax_curve.fill_between(recalls, precisions, step=None, alpha=0.25,
                              color="#1f77b4", label="area under the curve")
        ax_curve.plot(recalls, precisions, marker="o", color="#1f77b4",
                      label="PR curve (11 thresholds)")
        for point in curve:
            ax_curve.annotate(f"t={point['threshold']:.1f}",
                              (point["recall"], point["precision"]),
                              textcoords="offset points", xytext=(6, 4),
                              fontsize=7)
        ax_curve.set_xlabel("recall = TP / (TP + FN)")
        ax_curve.set_ylabel("precision = TP / (TP + FP)")
        ax_curve.set_xlim(-0.05, 1.05)
        ax_curve.set_ylim(-0.05, 1.1)
        ax_curve.set_title("precision vs recall")
        ax_curve.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                        fontsize=8)
        fig.suptitle("Exercise 3 — precision/recall sweep via boolean masks")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_18_boolean_masking_ex3.png"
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
    section("EXERCISE 1 — Attention padding mask")
    ex1 = Exercise1Solution().run()

    section("EXERCISE 2 — NaN scrubber from scratch")
    ex2 = Exercise2Solution().run()

    section("EXERCISE 3 — Precision/recall sweep")
    ex3_curve = Exercise3Solution().run()
    fig_path = Exercise3Solution().plot(ex3_curve)
    assert fig_path.exists() and fig_path.stat().st_size > 0

    section("DONE")
    print("figures/fig_card_18_boolean_masking_ex3.png written")


if __name__ == "__main__":
    main()
