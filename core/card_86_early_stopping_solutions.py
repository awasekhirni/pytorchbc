"""
====================================================================
 Module Card 86 — Exercise Solutions: Early stopping from scratch
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 86 (card_86_early_stopping_module.py). It imports the core
class EarlyStopper, SEED, FIGURES_DIR, section() and the training
helpers from the module — never copy-pasting them — so the learning
module stays the single source of truth (DRY).

Exercise 1 — Trigger prover: with patience 2 and mode "min", craft a
score sequence whose exact stop epoch you can derive by hand, assert
EarlyStopper agrees, and show that inserting one extra improvement
shifts the stop epoch by the size of the interrupted stall.

Exercise 2 — min_delta prover: prove that improvements smaller than
min_delta do NOT reset the counter, by running the same sequence with
min_delta 0.02 (stops) and min_delta 0.0 (never stops).

Exercise 3 — Best-restore prover: prove the stopper's restore returns
exactly the best epoch's weights, by comparing the restored model
tensor-for-tensor against the full run's stashed best state.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. The scripted score sequences of Exercises 1 and 2 are
deterministic constants in this file (CC0); Exercise 3 reuses the
module's own synthetic regression task (sine plus seeded noise,
split 48/72, generated in the module under SEED = 42). No dataset
name, URL, or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch; Exercise 3 trains a model)
- matplotlib >= 3.5 (Exercise 1 and 3 figures; Agg backend)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: EarlyStopper, SEED, run_full_training and run_stopped_training
  are imported from the module; every proof replays the same check().
- Dataclasses: each exercise is a @dataclass with its configuration
  as fields and a documented run() that asserts its outcome.
- Dependency injection: the sequences are fields, so the proofs are
  readable as data, and the assertions read as the specification.
- Determinism where possible: every asserted number is pure
  arithmetic or a seeded run; nothing stochastic is ever asserted.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: the crafted sequence [1.0, 0.8, 0.85, 0.9, 0.95, 0.7]
  stops at epoch 3 (best 0.8 at epoch 1, stop = best + patience);
  inserting the extra improvement 0.75 shifts the stop to epoch 4
  (best 0.75 at epoch 2) — one epoch later, the size of the
  interrupted stall. Figure fig_card_86_early_stopping_ex1.png shows
  both event tables.
- Exercise 2: [1.0, 0.9, 0.895, 0.89, 0.885, 0.88] with patience 3
  stops at epoch 4 when min_delta = 0.02 (the 0.005 gains do not
  clear the bar, so the counter climbs from epoch 2) and never stops
  when min_delta = 0.0 (every value is a new best).
- Exercise 3: the stopped run halts at epoch 153 (observed on this
  build), the restored model's every tensor equals the full run's
  stashed best state bit for bit (torch.equal), the val histories
  agree exactly up to the stop epoch, and the restored best
  (0.174) beats the full run's final val (0.224). Figure
  fig_card_86_early_stopping_ex3.png plots both val curves.
- The file exits 0 only after all three solutions' self-checks pass.

SECTION 6 — HOW TO RUN

    python card_86_early_stopping_solutions.py

Saves figures/fig_card_86_early_stopping_ex1.png and
figures/fig_card_86_early_stopping_ex3.png (Agg backend —
headless-safe, nothing is displayed). Deterministic under SEED = 42.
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

matplotlib.use("Agg")  # headless rendering: figures go to files
import matplotlib.pyplot as plt

import torch

# The module file is the single source of truth for the core class,
# the seed, the figures directory and the training helpers.
from card_86_early_stopping_module import (
    FIGURES_DIR,
    SEED,
    EarlyStopper,
    run_full_training,
    run_stopped_training,
    section,
)


# ======================================================================
# EXERCISE 1 — Trigger prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Craft a loss sequence, derive its stop epoch by hand, and prove
    EarlyStopper agrees — plus the one-extra-improvement shift.

    Attributes
    ----------
    base_seq : list of float
        The crafted feed; the best is 0.8 at epoch 1, so the stop
        must land at epoch 3 == best + patience (patience 2).
    dipped_seq : list of float
        The same feed with one extra improvement (0.75) at epoch 2;
        the best moves to epoch 2, so the stop shifts to epoch 4.
    """

    patience: int = 2
    base_seq: List[float] = field(
        default_factory=lambda: [1.0, 0.8, 0.85, 0.9, 0.95, 0.7])
    dipped_seq: List[float] = field(
        default_factory=lambda: [1.0, 0.8, 0.75, 0.85, 0.9, 0.95])

    def run(self) -> Dict[str, int]:
        """Assert both stop epochs and the exact shift; print the proof."""
        base = EarlyStopper(patience=self.patience).feed(self.base_seq)
        dipped = EarlyStopper(patience=self.patience).feed(self.dipped_seq)
        base_stop = int(base[-1]["epoch"])
        dipped_stop = int(dipped[-1]["epoch"])
        base_feed = ", ".join(f"{v:g}" for v in self.base_seq)
        dipped_feed = ", ".join(f"{v:g}" for v in self.dipped_seq)
        print(f"[Ex1] base   [{base_feed}] -> stop at epoch "
              f"{base_stop} (best {base[-1]['best']:g} at "
              f"{base[-1]['best_epoch']})")
        print(f"[Ex1] dipped [{dipped_feed}] -> stop at epoch "
              f"{dipped_stop} (best {dipped[-1]['best']:g} at "
              f"{dipped[-1]['best_epoch']})")
        print(f"[Ex1] the one extra improvement shifted the stop by "
              f"{dipped_stop - base_stop} epoch(s) — the size of the "
              f"interrupted stall")
        # The hand derivation, asserted: stop epoch == best + patience.
        assert base_stop == 3 == int(base[-1]["best_epoch"]) + self.patience
        assert dipped_stop == 4 == int(dipped[-1]["best_epoch"]) + self.patience
        assert dipped_stop - base_stop == 1
        self.plot(base, dipped)
        return {"base_stop": base_stop, "dipped_stop": dipped_stop}

    def plot(self, base: List[Dict[str, object]],
             dipped: List[Dict[str, object]],
             save_to: Optional[Path] = None) -> Path:
        """Event tables of both feeds, side by side."""
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2),
                                  constrained_layout=True)
        for ax, records, title in [
            (axes[0], base, "crafted feed -> stop at epoch 3"),
            (axes[1], dipped, "one extra improvement -> stop at epoch 4"),
        ]:
            epochs = [int(r["epoch"]) for r in records]
            scores = [float(r["score"]) for r in records]
            counters = [int(r["counter"]) for r in records]
            ax.plot(epochs, scores, "o-", color="#1f77b4", linewidth=2,
                    label="score")
            ax.plot(epochs, counters, "s--", color="#d62728", linewidth=1.6,
                    label="counter")
            ax.axhline(float(records[-1]["best"]), color="#2e7d32",
                       linestyle=":", linewidth=1.4,
                       label=f"best {float(records[-1]['best']):g}")
            best_ep = int(records[-1]["best_epoch"])
            stop_ep = int(records[-1]["epoch"])
            ax.axvline(best_ep, color="#2e7d32", linestyle="--", alpha=0.6)
            ax.plot([stop_ep], [float(records[stop_ep]["score"])], "X",
                    color="#c62828", markersize=10, label=f"stop at {stop_ep}")
            ax.set_xlabel("epoch")
            ax.set_title(title, fontsize=10)
            ax.grid(True, alpha=0.35)
        axes[0].set_ylabel("score / counter")
        # Shared legend outside the axes so curves are never covered.
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8,
                   bbox_to_anchor=(0.5, -0.04))
        fig.suptitle("Exercise 1 — trigger prover: stop = best epoch + patience")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_86_early_stopping_ex1.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        assert target.exists() and target.stat().st_size > 0
        print(f"[Ex1] figure saved: {target}")
        return target


# ======================================================================
# EXERCISE 2 — min_delta prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Prove that improvements smaller than min_delta do NOT reset the
    counter: the same sequence stops with min_delta 0.02 and never
    stops with min_delta 0.0.

    Attributes
    ----------
    seq : list of float
        Gains of 0.005 after the first 0.1 drop — far below the bar.
    """

    seq: List[float] = field(
        default_factory=lambda: [1.0, 0.9, 0.895, 0.89, 0.885, 0.88])

    def run(self) -> Dict[str, object]:
        """Run both min_delta settings and assert the outcomes."""
        with_bar = EarlyStopper(patience=3, min_delta=0.02).feed(self.seq)
        without_bar = EarlyStopper(patience=3, min_delta=0.0).feed(self.seq)
        feed = ", ".join(f"{v:g}" for v in self.seq)
        print(f"[Ex2] feed [{feed}] with patience 3")
        print(f"[Ex2] min_delta=0.02: stopped after {len(with_bar)} checks "
              f"(stop at epoch {with_bar[-1]['epoch']}; the 0.005 gains "
              f"never reset the counter)")
        print(f"[Ex2] min_delta=0.00: stopped after {len(without_bar)} "
              f"checks (every value is a new best, so it never stops)")
        assert int(with_bar[-1]["epoch"]) == 4, "expected stop at epoch 4"
        assert int(with_bar[-1]["best_epoch"]) == 1  # best is still 0.9
        assert float(with_bar[-1]["best"]) == 0.9
        assert without_bar[-1]["stop"] is False, "must never stop"
        assert len(without_bar) == len(self.seq)
        return {"bar_stop": int(with_bar[-1]["epoch"]),
                "no_bar_stopped": False}


# ======================================================================
# EXERCISE 3 — Best-restore prover
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Prove the restore returns exactly the best epoch's weights: the
    stopped run and the full run are seeded identically, so their
    trajectories are bit-identical and every tensor of the restored
    model must equal the full run's stashed best state.
    """

    def run(self) -> Dict[str, object]:
        """Run both training helpers and assert the tensor-level proof."""
        full = run_full_training()
        stopped = run_stopped_training()
        stop_ep = int(stopped["stop_epoch"])
        best_ep = int(stopped["best_epoch"])
        print(f"[Ex3] full run: {len(full['val_history'])} epochs, best "
              f"{full['best_val']:.4f} @ epoch {full['best_epoch']}; "
              f"stopped run: halt at {stop_ep}, best "
              f"{stopped['best_val']:.4f} @ epoch {best_ep}")
        # 1. Identical trajectories: the val histories agree exactly
        #    up to the stop epoch (bit for bit, not approximately).
        assert (stopped["val_history"]
                == full["val_history"][:stop_ep + 1]), "trajectories differ"
        # 2. The restored weights ARE the best epoch's weights.
        restored = stopped["model"].state_dict()
        best_state = full["best_state"]
        for key, tensor in best_state.items():
            assert torch.equal(restored[key], tensor), \
                f"restored weights differ from the best on {key}"
        print(f"[Ex3] all {len(best_state)} restored tensors equal the "
              f"best-epoch state (torch.equal)")
        # 3. The restored best beats the full run's final weights.
        assert stopped["val_at_restore"] == full["best_val"]
        assert full["best_val"] < full["val_history"][-1]
        print(f"[Ex3] restored val {stopped['val_at_restore']:.4f} < "
              f"full-run final val {full['val_history'][-1]:.4f} "
              f"(the best beats the last)")
        self.plot(full, stopped)
        return {"stop_epoch": stop_ep, "best_epoch": best_ep}

    def plot(self, full: Dict[str, object], stopped: Dict[str, object],
             save_to: Optional[Path] = None) -> Path:
        """Both val curves with the stop and the restored best marked."""
        fig, ax = plt.subplots(figsize=(8.5, 4.4), constrained_layout=True)
        val = [float(v) for v in full["val_history"]]
        epochs = list(range(len(val)))
        stop_ep = int(stopped["stop_epoch"])
        best_ep = int(stopped["best_epoch"])
        ax.plot(epochs, val, color="#1f77b4", linewidth=1.6,
                label="full run (no stopping)")
        ax.plot(epochs[:stop_ep + 1], val[:stop_ep + 1], color="#9e9e9e",
                linewidth=2.4, label=f"stopped run (halts at {stop_ep})")
        ax.axvline(best_ep, color="#2e7d32", linestyle="--", alpha=0.7,
                   label=f"best epoch {best_ep}")
        ax.plot([best_ep], [float(stopped["best_val"])], "*",
                color="#2e7d32", markersize=14,
                label="restored best weights")
        ax.plot([epochs[-1]], [val[-1]], "X", color="#c62828", markersize=9,
                label="full-run final weights")
        ax.set_xlabel("epoch")
        ax.set_ylabel("validation loss")
        ax.set_title("Exercise 3 — restore returns the best epoch's weights")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
        ax.grid(True, alpha=0.3)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_86_early_stopping_ex3.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        assert target.exists() and target.stat().st_size > 0
        print(f"[Ex3] figure saved: {target}")
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    torch.manual_seed(SEED)  # formality: the training helpers seed themselves
    section("EXERCISE 1 — Trigger prover")
    Exercise1Solution().run()

    section("EXERCISE 2 — min_delta prover")
    Exercise2Solution().run()

    section("EXERCISE 3 — Best-restore prover")
    Exercise3Solution().run()

    section("DONE")
    print("figures/fig_card_86_early_stopping_ex1.png and "
          "fig_card_86_early_stopping_ex3.png written")


if __name__ == "__main__":
    main()
