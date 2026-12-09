"""
====================================================================
 Module Card 16 — Exercise Solutions: Argmax and Argmin along
 specific axes
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 16 (card_16_argmax_argmin_module.py). It imports
ExtremaLocator, SEED, FIGURES_DIR and section() from the module —
never copy-pasting them — so the learning module stays the single
source of truth (DRY).

Exercise 1 — Top-1 classifier evaluator: build seeded (N, C) logits
and labels, predict with argmax(dim=1), compute accuracy, and assert
the predictions equal torch.max(dim=1) indices.

Exercise 2 — Greedy decoder: build seeded (T, V) step scores, decode
with argmax(dim=1), and assert equality with torch.max(dim=1) indices
and topk(1) indices on this data, noting when exact ties could make
them disagree.

Exercise 3 — Peak finder with NaN guard: locate the peak of a seeded
1-D spectrum with argmax, verify the value at that index equals the
global max, then inject a NaN, show argmax jumps to the NaN position,
and fix it by masking NaNs to -inf first.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. Every input is synthetic and self-generated (CC0 — no license
restrictions): Exercise 1 uses the module's boosted_logits
construction (seeded noise plus a one-hot boost, so accuracy is
exactly 1.0), Exercise 2 uses seeded (T, V) step scores, and Exercise
3 builds a deterministic seeded spectrum with a clear spike plus an
injected NaN. All generation code lives in this file or in the
module, so every run is reproducible. No dataset name, URL, or
license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch)
- matplotlib >= 3.5 (the Exercise 1 and Exercise 3 figures)
- Standard library otherwise: dataclasses, math, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the core class, the boosted_logits construction, SEED and
  section() come from the module via import; each exercise computes
  its reference once and reuses it.
- Dataclasses: every exercise solution is a @dataclass so it is
  trivially instantiable with its own configuration.
- Fail fast: every exercise asserts its deterministic outcomes inside
  run(), so a silent wrong answer cannot pass as a success.
- Reproducibility: the single seeded generator fixes every random
  input; nothing is timed, so nothing is stochastic here.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: argmax(dim=1) predictions equal torch.max(dim=1)
  indices exactly, accuracy is exactly 1.0 on the boosted logits, and
  the missing-dim contrast prints 0.0. Saves
  figures/fig_card_16_argmax_argmin_ex1.png (non-blank).
- Exercise 2: the greedy token ids equal max(dim=1) indices and
  topk(1) indices on this seeded data; the tie caveat is recorded in
  the printed report (argmax promises first-occurrence on this build,
  topk's order among exact ties is not documented).
- Exercise 3: the clean spectrum's peak index is verified against the
  global max; the NaN injection moves argmax to the NaN position
  (asserted); the -inf mask restores the original peak index
  (asserted). Saves figures/fig_card_16_argmax_argmin_ex3.png
  (non-blank).
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_16_argmax_argmin_solutions.py

Saves figures/fig_card_16_argmax_argmin_ex1.png and
fig_card_16_argmax_argmin_ex3.png (Agg backend — headless-safe,
nothing is displayed).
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

# The module file is the single source of truth for the core class, the
# seeded constructions, the seed, and the figures directory — importing
# beats duplicating (DRY).
from card_16_argmax_argmin_module import (
    FIGURES_DIR,
    SEED,
    ExtremaLocator,
    section,
)


# ======================================================================
# EXERCISE 1 — Top-1 classifier evaluator
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Predicts classes, scores accuracy, and cross-checks max(dim=1).

    Attributes
    ----------
    n : int
        Batch size.
    classes : int
        Number of classes.
    """

    n: int = 64
    classes: int = 8

    def run(self) -> Dict[str, object]:
        """Evaluate top-1 accuracy and assert the index agreement."""
        # The module's seeded construction: noise plus a one-hot boost
        # on the true labels, so argmax(dim=1) recovers them exactly.
        logits, labels = ExtremaLocator.boosted_logits(
            n=self.n, classes=self.classes)
        preds = logits.argmax(dim=1)
        max_indices = logits.max(dim=1).indices
        accuracy = (preds == labels).float().mean().item()
        # The bug contrast from the card's claude note.
        buggy = (logits.argmax() == labels).float().mean().item()

        assert preds.dtype == torch.int64, "predictions must be int64"
        assert torch.equal(preds, max_indices), \
            "argmax(dim=1) must equal max(dim=1) indices"
        assert accuracy == 1.0, \
            "boosted logits must give exactly 1.0 accuracy"
        assert buggy == 0.0, "the missing-dim accuracy must collapse"

        print(f"[Ex1] predictions dtype: {preds.dtype}")
        print(f"[Ex1] accuracy (argmax(dim=1))      = {accuracy:.2f}")
        print(f"[Ex1] accuracy (argmax() flattened)  = {buggy:.2f} "
              "(the missing-dim bug)")
        print(f"[Ex1] argmax(dim=1) == max(dim=1).indices: True (asserted)")
        return {"preds": preds, "labels": labels, "accuracy": accuracy}

    def plot(self, preds: torch.Tensor, labels: torch.Tensor,
             save_to: Optional[Path] = None) -> Path:
        """Prediction correctness strip plus the accuracy contrast."""
        fig, (ax_strip, ax_bar) = plt.subplots(
            2, 1, figsize=(7.5, 4.6), constrained_layout=True)
        n_show = min(24, preds.shape[0])
        match = (preds[:n_show] == labels[:n_show]).tolist()
        ax_strip.imshow([[1.0 if m else 0.0] for m in match],
                        cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
        ax_strip.set_yticks(range(n_show))
        ax_strip.set_yticklabels([f"{i}" for i in range(n_show)],
                                 fontsize=5)
        ax_strip.set_xticks([])
        ax_strip.set_title("per-sample correctness (green = correct)",
                           fontsize=9)

        bars = ax_bar.bar(["argmax(dim=1)", "argmax() (no dim)"],
                          [1.0, 0.0], color=["#2e7d32", "#c62828"])
        for bar, value in zip(bars, [1.0, 0.0]):
            ax_bar.text(bar.get_x() + bar.get_width() / 2, value,
                        f"{value:.0%}", ha="center", va="bottom",
                        fontsize=10, fontweight="bold")
        ax_bar.set_ylim(0, 1.2)
        ax_bar.set_ylabel("accuracy")
        ax_bar.set_title("Exercise 1 — accuracy, correct dim vs the bug",
                         fontsize=9)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_16_argmax_argmin_ex1.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Greedy decoder
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Decodes (T, V) step scores into token ids three ways and compares.

    Attributes
    ----------
    steps : int
        Number of decoding steps (T).
    vocab : int
        Vocabulary size (V).
    """

    steps: int = 12
    vocab: int = 11

    def run(self) -> Dict[str, object]:
        """Decode greedily and assert the three spellings agree here."""
        generator = torch.Generator().manual_seed(SEED)
        scores = torch.randn(self.steps, self.vocab,
                             generator=generator) * 2.0
        greedy = scores.argmax(dim=1)
        via_max = scores.max(dim=1).indices
        via_topk = scores.topk(1, dim=1).indices.squeeze(1)
        values = scores.max(dim=1).values

        assert greedy.dtype == torch.int64, "token ids must be int64"
        assert torch.equal(greedy, via_max), \
            "argmax(dim=1) must equal max(dim=1) indices"
        assert torch.equal(greedy, via_topk), \
            "on this seeded data topk(1) must pick the same indices"

        # Tie audit: exact ties are where the three spellings COULD
        # disagree — argmax promises the first index on this build,
        # while topk's order among equal values is not documented.
        ties = int((scores == values.unsqueeze(1)).sum(dim=1).gt(1)
                   .sum().item())
        print(f"[Ex2] greedy token ids: {greedy.tolist()}")
        print(f"[Ex2] argmax == max(dim=1).indices == topk(1).indices: "
              "True (asserted on this data)")
        print(f"[Ex2] rows with exact ties in this data: {ties} — on "
              "ties argmax takes the first index; topk's order among "
              "equals is not documented, so audit ties before trusting "
              "agreement")

        assert ties == 0, "seeded continuous scores must be tie-free"
        return {"tokens": greedy, "ties": ties}


# ======================================================================
# EXERCISE 3 — Peak finder with NaN guard
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Finds a spectrum peak, breaks it with a NaN, and repairs it.

    Attributes
    ----------
    length : int
        Number of spectral bins.
    peak : int
        Bin index of the planted peak.
    nan_bin : int
        Bin index where the NaN is injected.
    """

    length: int = 64
    peak: int = 41
    nan_bin: int = 7

    def clean_spectrum(self) -> torch.Tensor:
        """Seeded noisy spectrum with one dominant spike."""
        generator = torch.Generator().manual_seed(SEED)
        spectrum = torch.abs(torch.randn(self.length,
                                         generator=generator)) * 0.5
        spectrum[self.peak] += 10.0  # the planted, unmistakable peak
        return spectrum

    def run(self) -> Dict[str, int]:
        """Locate the peak, demonstrate the NaN trap, and repair it."""
        spectrum = self.clean_spectrum()
        clean_peak = int(spectrum.argmax().item())
        # Index-and-value pairing: the located entry IS the maximum.
        assert spectrum[clean_peak].item() == spectrum.max().item(), \
            "the value at the argmax bin must equal the global max"

        # Plant the missing value: NaN wins the argmax contest.
        poisoned = spectrum.clone()
        poisoned[self.nan_bin] = float("nan")
        poisoned_peak = int(poisoned.argmax().item())
        assert poisoned_peak == self.nan_bin, \
            "the NaN bin must win argmax on this build"

        # The fix: mask NaNs to -inf so real values compete again.
        repaired = torch.where(
            torch.isnan(poisoned),
            torch.tensor(float("-inf")),
            poisoned,
        )
        repaired_peak = int(repaired.argmax().item())
        assert repaired_peak == clean_peak, \
            "the -inf mask must restore the true peak"

        print(f"[Ex3] clean peak bin          = {clean_peak} "
              f"(value {spectrum[clean_peak].item():.3f})")
        print(f"[Ex3] NaN at bin {self.nan_bin} -> argmax jumps to "
              f"{poisoned_peak} (the NaN wins)")
        print(f"[Ex3] after masking NaNs to -inf -> peak back at "
              f"{repaired_peak} (asserted)")
        return {"clean": clean_peak, "poisoned": poisoned_peak,
                "repaired": repaired_peak}

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """The clean, poisoned, and repaired spectra with their peaks."""
        spectrum = self.clean_spectrum()
        poisoned = spectrum.clone()
        poisoned[self.nan_bin] = float("nan")
        repaired = torch.where(torch.isnan(poisoned),
                               torch.tensor(float("-inf")), poisoned)
        panels = [
            ("clean", spectrum, int(spectrum.argmax().item())),
            ("poisoned (NaN wins)", poisoned, int(poisoned.argmax().item())),
            ("repaired (NaN -> -inf)", repaired,
             int(repaired.argmax().item())),
        ]
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8),
                                  constrained_layout=True)
        for ax, (name, data, peak) in zip(axes, panels):
            # NaN breaks plotting, so draw it as a gap at zero height.
            ys = [0.0 if math.isnan(v) else v for v in data.tolist()]
            xs = list(range(self.length))
            # Fill under the curve so the panel carries visible ink —
            # a bare 1-pixel line renders as a mostly-white image.
            ax.fill_between(xs, ys, color="#aec7e8", alpha=0.55)
            ax.plot(xs, ys, linewidth=1.4, color="#1f77b4",
                    label="magnitude")
            ax.plot(peak, ys[peak], "v", color="#c62828", markersize=10,
                    label=f"argmax -> bin {peak}")
            ax.axvline(self.nan_bin, color="#9e9e9e", linestyle="--",
                       linewidth=0.9)
            ax.set_title(f"{name}", fontsize=9)
            ax.set_xlabel("frequency bin")
            ax.set_ylabel("magnitude")
            # Legend outside the axes, below, so the line stays readable.
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30),
                      fontsize=7)
        fig.suptitle("Exercise 3 — peak finder and the NaN-wins trap")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_16_argmax_argmin_ex3.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Top-1 classifier evaluator")
    ex1 = Exercise1Solution()
    out1 = ex1.run()
    fig1 = ex1.plot(out1["preds"], out1["labels"])
    print(f"[Ex1] figure saved: {fig1}")
    assert fig1.exists() and fig1.stat().st_size > 0

    section("EXERCISE 2 — Greedy decoder")
    Exercise2Solution().run()

    section("EXERCISE 3 — Peak finder with NaN guard")
    ex3 = Exercise3Solution()
    ex3.run()
    fig3 = ex3.plot()
    print(f"[Ex3] figure saved: {fig3}")
    assert fig3.exists() and fig3.stat().st_size > 0

    section("DONE")
    print("figures/fig_card_16_argmax_argmin_ex1.png and "
          "fig_card_16_argmax_argmin_ex3.png written; "
          "all exercise self-checks passed")


if __name__ == "__main__":
    main()
