"""
====================================================================
 Module Card 65 — Exercise Solutions: ReduceLROnPlateau
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

Complete, tested solutions to the three exercises of card 65
(card_65_reduce_on_plateau_module.py). PlateauReducer, SEED,
FIGURES_DIR, DROP_SEQUENCE, and section() are imported from the
module — never duplicated — so the learning module stays the single
source of truth (DRY).

Exercise 1 — Drop-epoch prover: for the scripted sequence [1.0, 0.9,
0.88, 0.88, 0.88, 0.88, 0.5] with mode="min", factor=0.5, patience=2,
assert the exact drop epoch and the exact post-drop lr.

Exercise 2 — Patience-reset prover: show that one mid-sequence dip
resets the counter and shifts the drop epoch; assert both drop epochs
exactly.

Exercise 3 — Max-mode prover: with mode="max", factor=0.5, patience=2
and the accuracy-like sequence [0.50, 0.55, 0.60, 0.60, 0.60, 0.60,
0.65], assert the exact drop epoch and that a later gain resets the
counter.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. All metric sequences are scripted constants (CC0,
self-authored) imported or defined here; the SEED = 42 formality is
imported from the module. No dataset name, URL, or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card's subject is
  torch.optim.lr_scheduler.ReduceLROnPlateau)
- matplotlib >= 3.5 (one figure per exercise)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the scripted sequences, the drop-rule engine (feed /
  drop_epochs), and the seed come from the module via import.
- Dataclasses: each exercise is a @dataclass carrying its own
  configuration (sequence, factor, patience, mode).
- Fail-fast assertion-first: every deterministic claim ends in an
  assert that fails loudly if this build ever changes behavior.
- Honest labels: everything here is deterministic scripted float
  arithmetic; no stochastic values are printed or asserted.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: with patience=2, factor=0.5 the drop lands exactly at
  epoch index 5 (the third consecutive 0.88; num_bad 3 > 2) and the
  post-drop lr is exactly 0.05; a PASS line prints; saves
  figures/fig_card_65_reduce_on_plateau_ex1.png.
- Exercise 2: without the mid-dip the stall sequence drops at epoch
  index 5; with the dip [.., 0.80, ..] resetting the counter the drop
  shifts to epoch index 7 — asserted as the exact shift; saves
  figures/fig_card_65_reduce_on_plateau_ex2.png.
- Exercise 3: the max-mode accuracy sequence drops exactly at epoch
  index 5 and the final 0.65 gain resets the counter to 0; saves
  figures/fig_card_65_reduce_on_plateau_ex3.png.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_65_reduce_on_plateau_solutions.py

Saves figures/fig_card_65_reduce_on_plateau_ex1.png, ..._ex2.png,
and ..._ex3.png (Agg backend — headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt

import torch

# The module is the single source of truth (DRY).
from card_65_reduce_on_plateau_module import (
    DROP_SEQUENCE,
    FIGURES_DIR,
    SEED,
    PlateauReducer,
    section,
)

# The two patience-reset sequences from the exercise statement.
STALL_SEQUENCE: List[float] = [1.0, 0.9, 0.85, 0.86, 0.87, 0.88, 0.89]
DIP_SEQUENCE: List[float] = [1.0, 0.9, 0.85, 0.86, 0.80, 0.81, 0.82, 0.83, 0.84]
ACCURACY_SEQUENCE: List[float] = [0.50, 0.55, 0.60, 0.60, 0.60, 0.60, 0.65]


# ======================================================================
# EXERCISE 1 — Drop-epoch prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Proves the exact drop epoch and post-drop lr for the card's
    scripted sequence under mode="min", factor=0.5, patience=2.
    """

    factor: float = 0.5
    patience: int = 2
    base_lr: float = 0.1

    def run(self) -> Dict[str, object]:
        """Feed the sequence, assert the drop epoch and the exact lr."""
        lab = PlateauReducer(base_lr=self.base_lr, mode="min",
                              factor=self.factor, patience=self.patience)
        records = lab.feed(DROP_SEQUENCE)
        drops = lab.drop_epochs(DROP_SEQUENCE)
        assert drops == [5], f"expected the drop at epoch 5, got {drops}"
        assert records[5]["lr"] == 0.05, \
            f"expected post-drop lr 0.05, got {records[5]['lr']}"
        assert records[0]["lr"] == records[4]["lr"] == 0.1, \
            "lr must hold while the metric improves or stalls under patience"
        print(f"[Ex1] drop epochs: {drops}; post-drop lr = {records[5]['lr']:g} "
              f"(== {self.base_lr:g} x {self.factor:g})")
        return {"drops": drops, "post_drop_lr": records[5]["lr"], "records": records}

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Staircase + loss overlay with the asserted drop epoch marked."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        out = self.run()
        records = out["records"]
        epochs = [r["epoch"] for r in records]
        ax.plot(epochs, [r["metric"] for r in records], "o-", markersize=4,
                color="#1f77b4", linewidth=2.0, label="val loss")
        twin = ax.twinx()
        twin.step(epochs, [r["lr"] for r in records], where="post",
                  color="#d62728", linewidth=2.2, label="learning rate")
        twin.set_ylabel("learning rate")
        twin.axvline(5, color="#d62728", linestyle=":", linewidth=1.4,
                     label="drop at epoch 5 (num_bad 3 > patience 2)")
        ax.set_xlabel("epoch")
        ax.set_ylabel("validation loss")
        ax.set_ylim(0.3, 1.1)
        ax.grid(True, alpha=0.35)
        ax.set_title("Exercise 1 — exact drop epoch on the scripted sequence")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = twin.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper center",
                  bbox_to_anchor=(0.5, -0.20), fontsize=8)
        target = save_to or FIGURES_DIR / "fig_card_65_reduce_on_plateau_ex1.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Patience-reset prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Proves one mid-sequence improvement resets the patience counter
    and shifts the drop epoch, by running two sequences that differ
    only by that dip.
    """

    factor: float = 0.5
    patience: int = 2

    def run(self) -> Dict[str, List[int]]:
        """Assert both drop epochs and their exact shift."""
        lab = PlateauReducer(mode="min", factor=self.factor, patience=self.patience)
        stall_drops = lab.drop_epochs(STALL_SEQUENCE)
        dip_drops = lab.drop_epochs(DIP_SEQUENCE)
        # Derived from the documented rule (verified on this build):
        # STALL: bad epochs 3,4,5 (num_bad 1,2,3) -> drop at epoch 5.
        # DIP: the 0.80 at epoch 4 resets the counter, bad epochs 5,6,7
        # (num_bad 1,2,3) -> drop at epoch 7.
        assert stall_drops == [5], f"expected stall drop at 5, got {stall_drops}"
        assert dip_drops == [7], f"expected dip drop at 7, got {dip_drops}"
        print(f"[Ex2] without the dip the drop lands at {stall_drops}; with the "
              f"dip it shifts to {dip_drops} (the improvement reset num_bad)")
        return {"stall_drops": stall_drops, "dip_drops": dip_drops}

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Both loss curves side by side with their drop epochs marked."""
        fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0), constrained_layout=True)
        lab = PlateauReducer(mode="min", factor=self.factor, patience=self.patience)
        for ax, seq, name, expected in (
            (axes[0], STALL_SEQUENCE, "no dip (stall)", 5),
            (axes[1], DIP_SEQUENCE, "with mid-dip", 7),
        ):
            records = lab.feed(seq)
            ax.plot([r["epoch"] for r in records], [r["metric"] for r in records],
                    "o-", markersize=4, color="#1f77b4", linewidth=2.0, label="val loss")
            twin = ax.twinx()
            twin.step([r["epoch"] for r in records], [r["lr"] for r in records],
                      where="post", color="#d62728", linewidth=2.2, label="lr")
            twin.set_ylim(0.0, 0.115)
            twin.axvline(expected, color="#d62728", linestyle=":", linewidth=1.4,
                         label=f"drop at epoch {expected}")
            ax.set_title(f"{name}")
            ax.set_xlabel("epoch")
            ax.set_ylabel("validation loss")
            ax.grid(True, alpha=0.35)
        # Merge both panels' handles into one legend placed under the figure.
        h1, l1 = axes[0].get_legend_handles_labels()
        h2, l2 = axes[1].get_legend_handles_labels()
        axes[0].legend(h1 + h2, l1 + l2, loc="upper center",
                       bbox_to_anchor=(1.05, -0.20), fontsize=8)
        fig.suptitle("Exercise 2 — one improvement resets the counter and shifts the drop")
        target = save_to or FIGURES_DIR / "fig_card_65_reduce_on_plateau_ex2.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Max-mode prover
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Proves the mode="max" symmetry on the accuracy-like sequence:
    the drop lands at the same epoch arithmetic as min mode, and the
    final gain resets the counter.
    """

    factor: float = 0.5
    patience: int = 2
    base_lr: float = 0.1

    def run(self) -> Dict[str, object]:
        """Assert the exact max-mode drop epoch and the final reset."""
        lab = PlateauReducer(base_lr=self.base_lr, mode="max",
                             factor=self.factor, patience=self.patience)
        records = lab.feed(ACCURACY_SEQUENCE)
        drops = lab.drop_epochs(ACCURACY_SEQUENCE)
        assert drops == [5], f"expected max-mode drop at epoch 5, got {drops}"
        assert records[5]["lr"] == 0.05, "post-drop lr must be base_lr * factor"
        assert int(records[6]["num_bad"]) == 0, \
            "the final 0.65 gain must reset the counter"
        assert records[0]["lr"] == records[4]["lr"] == 0.1, \
            "lr must hold while accuracy climbs or stalls under patience"
        print(f"[Ex3] max-mode drop epochs: {drops}; post-drop lr = "
              f"{records[5]['lr']:g}; final gain reset num_bad to "
              f"{int(records[6]['num_bad'])}")
        return {"drops": drops, "records": records}

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Accuracy curve + lr staircase with the symmetric drop marked."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        out = self.run()
        records = out["records"]
        epochs = [r["epoch"] for r in records]
        ax.plot(epochs, [r["metric"] for r in records], "o-", markersize=4,
                color="#1f77b4", linewidth=2.0, label="accuracy (mode='max')")
        twin = ax.twinx()
        twin.step(epochs, [r["lr"] for r in records], where="post",
                  color="#d62728", linewidth=2.2, label="learning rate")
        twin.set_ylabel("learning rate")
        twin.set_ylim(0.0, 0.115)
        twin.axvline(5, color="#d62728", linestyle=":", linewidth=1.4,
                    label="drop at epoch 5 (num_bad 3 > patience 2)")
        ax.set_xlabel("epoch")
        ax.set_ylabel("accuracy")
        ax.grid(True, alpha=0.35)
        ax.set_title("Exercise 3 — mode='max' symmetric behavior")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = twin.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper center",
                  bbox_to_anchor=(0.5, -0.20), fontsize=8)
        target = save_to or FIGURES_DIR / "fig_card_65_reduce_on_plateau_ex3.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    torch.manual_seed(SEED)  # formality: scripted metrics follow
    section("EXERCISE 1 — Drop-epoch prover")
    ex1 = Exercise1Solution()
    print(f"[Ex1] figure saved: {ex1.plot()}")

    section("EXERCISE 2 — Patience-reset prover")
    ex2 = Exercise2Solution()
    ex2.run()
    print(f"[Ex2] figure saved: {ex2.plot()}")

    section("EXERCISE 3 — Max-mode prover")
    ex3 = Exercise3Solution()
    print(f"[Ex3] figure saved: {ex3.plot()}")

    section("DONE")
    print("all three exercises verified; figures written under build/figures/")


if __name__ == "__main__":
    main()
