"""
====================================================================
 Module Card 69 — Exercise Solutions: Configuring DataLoader
 (batching, shuffling, workers)
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

Complete, tested solutions to the three exercises of card 69
(card_69_dataloader_config_module.py). The core class DataLoaderLab,
the seed, and the figure directory are imported from the module —
never duplicated — so the module stays the single source of truth (DRY).

Exercise 1 — Batch-count prover: assert the floor/ceil formula over a
grid of (n, batch_size, drop_last) combinations against real iteration.

Exercise 2 — Shuffle auditor: assert what is stable — the shuffled
multiset equals the dataset multiset across epochs, and the unshuffled
order equals the dataset order — and verify that epoch orders differ
under the seeded generator before asserting it.

Exercise 3 — Reproducibility prover: build two loaders with
identically-seeded generators and assert identical index sequences
across epochs; also assert that the same loader's second epoch differs.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
claimed. All inputs are synthetic and self-generated (CC0) identity
shelves (x_i = i, label_i = i) built by DataLoaderLab.dataset() from
the module, iterated with num_workers=0. No dataset name, URL, or
license is invented.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch: DataLoader, TensorDataset)
- matplotlib >= 3.5 (Exercise 1 and Exercise 3 figures)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: DataLoaderLab, SEED, FIGURES_DIR, and section() come from the
  module via import; the solutions add verification and plotting only.
- Dataclasses: each exercise is a @dataclass with documented run()
  and plot(), trivially instantiable and testable.
- Formula-as-contract: Exercise 1 treats floor/ceil as a specification
  asserted against real iteration, including the b > n edge where
  drop_last yields zero batches.
- Determinism everywhere: every shuffle flows from the seeded
  generator (SEED = 42), so even the "different epochs" assertion is
  deterministic and re-runnable.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: for every (n, b, drop_last) combination in the grid —
  including 13/4, 13/16, 12/4, 7/3, and 5/8 — the real batch count
  equals ceil(n/b) without drop_last and floor(n/b) with it; the
  batch sizes match the prediction too. Saves
  figures/fig_card_69_dataloader_config_ex1.png, non-blank.
- Exercise 2: the unshuffled order equals 0..n-1; the shuffled orders
  across two epochs differ (deterministic under the seeded generator)
  while their sorted multisets equal the full item set each time.
- Exercise 3: two loaders built with identically-seeded generators
  serve identical epoch-1 sequences (and identical epoch-2 sequences);
  the same loader's epoch 1 and epoch 2 differ because the generator
  state advances. Saves
  figures/fig_card_69_dataloader_config_ex3.png, non-blank.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_69_dataloader_config_solutions.py

Saves figures/fig_card_69_dataloader_config_ex1.png and
figures/fig_card_69_dataloader_config_ex3.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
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
from torch.utils.data import DataLoader

# The module file is the single source of truth for the core class, the
# seed, and the figure directory (DRY).
from card_69_dataloader_config_module import (
    FIGURES_DIR,
    SEED,
    DataLoaderLab,
    section,
)


# ======================================================================
# EXERCISE 1 — Batch-count prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """Runner for Exercise 1: the floor/ceil formula vs real iteration."""

    grid: Tuple[Tuple[int, int], ...] = ((13, 4), (13, 16), (12, 4), (7, 3), (5, 8))

    def run(self) -> Dict[str, object]:
        """Assert formula == reality for every (n, b, drop_last) combo."""
        checked = 0
        results: List[Dict[str, int]] = []
        for n, b in self.grid:
            for drop in (False, True):
                lab = DataLoaderLab(n_items=n, batch_size=b, drop_last=drop)
                sizes = lab.batch_sizes()
                predicted = lab.expected_batch_count(drop_last=drop)
                assert len(sizes) == predicted, (
                    f"n={n}, b={b}, drop_last={drop}: served {len(sizes)}, "
                    f"formula says {predicted}"
                )
                assert sum(sizes) == (n if not drop else predicted * b), (
                    f"n={n}, b={b}, drop_last={drop}: sizes {sizes} lose samples"
                )
                results.append({
                    "n": n, "b": b, "drop": int(drop),
                    "formula": predicted, "actual": len(sizes),
                })
                checked += 1
        for row in results:
            print(f"[Ex1] n={row['n']:>2}, b={row['b']:>2}, drop_last={bool(row['drop'])}: "
                  f"formula {row['formula']} == actual {row['actual']}")
        print(f"[Ex1] {checked} combinations verified (incl. b > n: drop_last gives 0 batches)")
        fig_path = self.plot(results)
        assert fig_path.exists() and fig_path.stat().st_size > 0
        return {"checked": checked, "results": results}

    def plot(self, results: List[Dict[str, int]], save_to: Optional[Path] = None) -> Path:
        """Grouped bars: formula vs actual batch count per combination."""
        labels = [f"n={r['n']},b={r['b']},drop={bool(r['drop'])}" for r in results]
        positions = range(len(results))
        width = 0.38
        fig, ax = plt.subplots(figsize=(10.5, 4.2), constrained_layout=True)
        ax.bar([p - width / 2 for p in positions], [r["formula"] for r in results],
               width=width, color="#1f77b4", label="formula (floor/ceil)")
        ax.bar([p + width / 2 for p in positions], [r["actual"] for r in results],
               width=width, color="#f5b400", label="actual iteration")
        ax.set_xticks(list(positions))
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=7)
        ax.set_ylabel("number of batches")
        ax.set_title("Exercise 1 — batch-count formula vs real iteration (identical bars)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), fontsize=8)
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_69_dataloader_config_ex1.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Shuffle auditor
# ======================================================================

@dataclass
class Exercise2Solution:
    """Runner for Exercise 2: assert what is stable under shuffling."""

    n_items: int = 13

    def run(self) -> Dict[str, object]:
        """Unshuffled == dataset order; shuffled holds the multiset."""
        plain = DataLoaderLab(n_items=self.n_items, batch_size=4, shuffle=False)
        plain_order = plain.item_order()
        assert plain_order == list(range(self.n_items)), "unshuffled order drifted"
        print(f"[Ex2] shuffle=False: order == dataset order 0..{self.n_items - 1}: True")

        # ONE loader object iterated twice: the real "across epochs" story.
        lab = DataLoaderLab(n_items=self.n_items, batch_size=self.n_items, shuffle=True)
        e1, e2 = lab.epoch_orders(2)
        assert sorted(e1) == sorted(e2) == list(range(self.n_items)), "multiset changed"
        assert e1 != e2, "verified on this build: the same loader's two epochs differ"
        print(f"[Ex2] shuffle=True: same loader, epoch orders differ ({e1 != e2}) "
              "while the multiset is the full item set in both epochs")
        return {
            "plain_order_ok": True,
            "epoch1": e1,
            "epoch2": e2,
            "multiset_ok": True,
        }


# ======================================================================
# EXERCISE 3 — Reproducibility prover
# ======================================================================

@dataclass
class Exercise3Solution:
    """Runner for Exercise 3: two seeded generators, identical orders."""

    n_items: int = 13

    def run(self) -> Dict[str, object]:
        """Two loaders with identically-seeded generators agree, fully."""
        loader_a = DataLoaderLab(n_items=self.n_items, batch_size=self.n_items, shuffle=True)
        loader_b = DataLoaderLab(n_items=self.n_items, batch_size=self.n_items, shuffle=True)
        # Each lab iterates ONE loader object for two epochs; the two
        # identically-seeded generators advance in lockstep.
        a1, a2 = loader_a.epoch_orders(2)
        b1, b2 = loader_b.epoch_orders(2)
        assert a1 == b1, "two seeded loaders disagreed on epoch 1"
        assert a2 == b2, "two seeded loaders disagreed on epoch 2"
        assert a1 != a2, "same loader: epoch 2 should differ (generator advances)"
        print(f"[Ex3] epoch 1 (both loaders): {a1}")
        print(f"[Ex3] epoch 2 (both loaders): {a2}")
        print("[Ex3] two identically-seeded generators advance in lockstep: "
              "identical sequences on every epoch; one loader's own epoch 2 "
              "differs from its epoch 1")
        fig_path = self.plot(a1, a2)
        assert fig_path.exists() and fig_path.stat().st_size > 0
        return {"epoch1": a1, "epoch2": a2, "agree": True}

    def plot(self, e1: List[int], e2: List[int], save_to: Optional[Path] = None) -> Path:
        """Two strips: the identical epoch-1 orders and the differing epoch 2."""
        fig, axes = plt.subplots(3, 1, figsize=(10.5, 3.6), constrained_layout=True)
        strips = [("loader A epoch 1", e1, "#c8e6c9"), ("loader B epoch 1", e1, "#bbdefb"),
                  ("same loader, epoch 2", e2, "#ffe0b2")]
        for ax, (title, order, color) in zip(axes, strips):
            for pos, item in enumerate(order):
                ax.add_patch(plt.Rectangle((pos, 0), 0.9, 1, facecolor=color,
                                           edgecolor="#37474f", linewidth=0.6))
                ax.text(pos + 0.45, 0.5, str(item), ha="center", va="center", fontsize=7)
            ax.set_xlim(-0.1, len(order))
            ax.set_ylim(-0.4, 1.4)
            ax.axis("off")
            ax.set_title(title, fontsize=8, loc="left")
        fig.suptitle("Exercise 3 — seeded generators: A == B on every epoch; "
                     "epoch 2 differs from epoch 1", fontsize=9)
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_69_dataloader_config_ex3.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Batch-count prover")
    Exercise1Solution().run()

    section("EXERCISE 2 — Shuffle auditor")
    Exercise2Solution(n_items=13).run()

    section("EXERCISE 3 — Reproducibility prover")
    Exercise3Solution(n_items=13).run()

    section("DONE")
    print("figures/fig_card_69_dataloader_config_ex1.png + "
          "figures/fig_card_69_dataloader_config_ex3.png written")


if __name__ == "__main__":
    main()
