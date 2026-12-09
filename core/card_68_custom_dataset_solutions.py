"""
====================================================================
 Module Card 68 — Exercise Solutions: Creating custom Dataset classes
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

Complete, tested solutions to the three exercises of card 68
(card_68_custom_dataset_module.py). The core class DatasetBuilder, the
raw dataset classes, the seed, and the figure directory are imported
from the module — never duplicated — so the module stays the single
source of truth (DRY).

Exercise 1 — Parity prover: build the custom tuple Dataset and a
TensorDataset over the same seeded tensors and assert element-wise
equality of EVERY item over the whole set, including ds[-1] and ds[0].

Exercise 2 — Dict dataset: build the dict-output variant over the same
data, assert the exact key set and value equality with the tuple
variant for every index, and assert the DataLoader batch is a dict
with (B, 2) features and (B,) labels.

Exercise 3 — Index auditor: verify empirically what slicing does on
this build first, then assert ds[i], ds[-1], and the slice behavior all
match that verified reality (a plain tuple of sliced tensors, not a
Dataset), and that the out-of-range index raises IndexError.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
claimed. All inputs are synthetic and self-generated (CC0), built from
the fixed SEED = 42 imported from the module through
DatasetBuilder.generate(): twelve rows of two features in [-2, 2] and
labels from the seeded model y = 4*x1 - 3*x2 + 0.5 + noise. The
slicing and error probes reuse the same shelf. No dataset name, URL,
or license is invented.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch: Dataset, TensorDataset,
  DataLoader)
- matplotlib >= 3.5 (Exercise 1 and Exercise 3 figures)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: DatasetBuilder, TupleRegressionDataset, DictRegressionDataset,
  SEED, FIGURES_DIR, and section() come from the module via import;
  the solutions add verification and plotting only.
- Dataclasses: each exercise is a @dataclass with documented run()
  and plot(), trivially instantiable and testable.
- Verify-then-assert: Exercise 3 first observes the real slicing
  behavior on this build, then asserts the observation — the exercise
  is a template for documenting version-dependent behavior honestly.
- Determinism everywhere: every value flows from SEED = 42, so every
  assertion is exact (torch.equal); nothing stochastic is asserted.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: all 12 items of the custom Dataset equal the
  TensorDataset items element-wise (torch.equal on both tuple slots),
  including index 0 and index -1; the parity flag from the module's
  own checker is True. Saves figures/fig_card_68_custom_dataset_ex1.png,
  non-blank, overlaying both datasets' items (visually one set of
  points).
- Exercise 2: every dict sample has exactly {"features", "label"}
  with values equal to the tuple variant's items; the DataLoader
  batch is a dict with features (12, 2) float32 and labels (12,)
  float32 (batch_size = 12).
- Exercise 3: ds[i] and ds[-1] match the underlying tensors; the
  verified slice behavior is a plain tuple of sliced tensors on BOTH
  the custom Dataset and TensorDataset (not a Dataset), matching
  (features[:3], labels[:3]); ds[99] raises IndexError naming the
  bound. Saves figures/fig_card_68_custom_dataset_ex3.png, non-blank.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_68_custom_dataset_solutions.py

Saves figures/fig_card_68_custom_dataset_ex1.png and
figures/fig_card_68_custom_dataset_ex3.png (Agg backend —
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
# dataset classes, the seed, and the figure directory (DRY).
from card_68_custom_dataset_module import (
    FIGURES_DIR,
    SEED,
    DatasetBuilder,
    TupleRegressionDataset,
    section,
)


# ======================================================================
# EXERCISE 1 — Parity prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """Runner for Exercise 1: custom Dataset == TensorDataset, element-wise."""

    n_samples: int = 12

    def run(self) -> Dict[str, object]:
        """Assert element-wise parity over the WHOLE set, incl. [-1] and [0]."""
        builder = DatasetBuilder(n_samples=self.n_samples)
        mine: TupleRegressionDataset = builder.build()
        reference = builder.tensor_dataset()
        assert len(mine) == len(reference) == self.n_samples

        matches = 0
        for i in range(len(mine)):
            mx, my = mine[i]
            rx, ry = reference[i]
            assert torch.equal(mx, rx), f"features differ at index {i}"
            assert torch.equal(my, ry), f"labels differ at index {i}"
            matches += 1
        # the module's own whole-set checker must agree (DRY: one impl)
        assert builder.parity_with_tensor_dataset()
        print(f"[Ex1] {matches}/{len(mine)} items identical to TensorDataset "
              "(element-wise, whole set)")
        print(f"[Ex1] ds[0] equal: {torch.equal(mine[0][0], reference[0][0])}; "
              f"ds[-1] equal: {torch.equal(mine[-1][0], reference[-1][0])}")

        fig_path = self.plot(mine, reference)
        assert fig_path.exists() and fig_path.stat().st_size > 0
        return {"matches": matches, "n": len(mine)}

    def plot(
        self,
        mine: TupleRegressionDataset,
        reference,
        save_to: Optional[Path] = None,
    ) -> Path:
        """Overlay both datasets' items: identical data draws as one point set."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        ref_x = torch.stack([reference[i][0] for i in range(len(reference))])
        ref_y = torch.stack([reference[i][1] for i in range(len(reference))])
        ax.scatter(
            ref_x[:, 0].tolist(),
            ref_y.tolist(),
            marker="o",
            s=90,
            facecolors="none",
            edgecolors="#1f77b4",
            linewidths=1.8,
            label="TensorDataset items",
        )
        mine_x = torch.stack([mine[i][0] for i in range(len(mine))])
        mine_y = torch.stack([mine[i][1] for i in range(len(mine))])
        ax.scatter(
            mine_x[:, 0].tolist(),
            mine_y.tolist(),
            marker="x",
            s=42,
            color="#c62828",
            linewidths=1.4,
            label="custom Dataset items",
        )
        ax.set_xlabel("feature 1 (x1)")
        ax.set_ylabel("label y")
        ax.set_title(
            f"Exercise 1 — parity: {len(mine)}/{len(mine)} items element-wise equal"
        )
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_68_custom_dataset_ex1.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Dict dataset
# ======================================================================

@dataclass
class Exercise2Solution:
    """Runner for Exercise 2: the named-catalogue variant, keys and values."""

    n_samples: int = 12

    def run(self) -> Dict[str, object]:
        """Assert the exact key set, per-index value equality, and batch shapes."""
        builder = DatasetBuilder(n_samples=self.n_samples)
        dict_ds = builder.build_dict()
        tuple_ds = builder.build()

        for i in range(len(dict_ds)):
            sample = dict_ds[i]
            assert set(sample) == {"features", "label"}, \
                f"key schema wrong at index {i}: {set(sample)}"
            assert torch.equal(sample["features"], tuple_ds[i][0])
            assert torch.equal(sample["label"], tuple_ds[i][1])
        print(f"[Ex2] every sample has exactly {{'features', 'label'}} and equals "
              "the tuple variant item-for-item")

        batch = next(iter(DataLoader(dict_ds, batch_size=self.n_samples, num_workers=0)))
        assert set(batch) == {"features", "label"}, "batch schema wrong"
        assert tuple(batch["features"].shape) == (self.n_samples, 2)
        assert tuple(batch["label"].shape) == (self.n_samples,)
        print(f"[Ex2] default collate batches dicts too: keys {sorted(batch)}, "
              f"features {tuple(batch['features'].shape)}, "
              f"labels {tuple(batch['label'].shape)}")
        return {
            "keys": set(batch),
            "features_shape": tuple(batch["features"].shape),
            "label_shape": tuple(batch["label"].shape),
        }


# ======================================================================
# EXERCISE 3 — Index auditor
# ======================================================================

@dataclass
class Exercise3Solution:
    """Runner for Exercise 3: index semantics, verified-then-asserted."""

    n_samples: int = 12

    def run(self) -> Dict[str, object]:
        """
        Verify the real slicing behavior FIRST, then assert the index
        semantics match the verified reality (verify-then-assert).
        """
        builder = DatasetBuilder(n_samples=self.n_samples)
        ds = builder.build()
        features, labels = builder.generate()

        # --- verify: what does a slice ACTUALLY return on this build? ---
        observed = ds[:3]
        is_raw_tuple = (
            isinstance(observed, tuple)
            and isinstance(observed[0], torch.Tensor)
            and isinstance(observed[1], torch.Tensor)
        )
        print(f"[Ex3] VERIFIED on this build: ds[:3] is a plain tuple of sliced "
              f"tensors: {is_raw_tuple} (type {type(observed).__name__}) — "
              "NOT a Dataset; the loader's sampler never passes slices")

        # --- assert the classic index semantics -------------------------
        for i in (0, 3, len(ds) - 1):
            assert torch.equal(ds[i][0], features[i])
            assert torch.equal(ds[i][1], labels[i])
        assert torch.equal(ds[-1][0], features[-1])
        assert torch.equal(ds[-1][1], labels[-1])
        print(f"[Ex3] ds[i] == data[i] and ds[-1] == data[-1]: True "
              f"(checked i in {{0, 3, {len(ds) - 1}, -1}})")

        # --- assert the slice matches the VERIFIED behavior ---------------
        assert is_raw_tuple, "slice behavior differs from the verified reality"
        assert torch.equal(observed[0], features[:3])
        assert torch.equal(observed[1], labels[:3])
        ref = builder.tensor_dataset()[:3]
        assert torch.equal(ref[0], features[:3]) and torch.equal(ref[1], labels[:3]), \
            "TensorDataset slice disagrees with the custom slice"
        print("[Ex3] slice contents == (features[:3], labels[:3]) and match "
              "TensorDataset's slice")

        # --- assert the failure boundary ---------------------------------
        try:
            ds[len(ds)]
            raise AssertionError("out-of-range index did not raise")  # pragma: no cover
        except IndexError as exc:
            print(f"[Ex3] ds[{len(ds)}] raises the natural IndexError: {exc}")

        fig_path = self.plot(ds, features, labels)
        assert fig_path.exists() and fig_path.stat().st_size > 0
        return {
            "slice_is_raw_tuple": is_raw_tuple,
            "negative_ok": True,
            "index_error_raised": True,
        }

    def plot(
        self,
        ds: TupleRegressionDataset,
        features: torch.Tensor,
        labels: torch.Tensor,
        save_to: Optional[Path] = None,
    ) -> Path:
        """Index semantics: the shelf by index, the slice span, and ds[-1]."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        indices = list(range(len(ds)))
        ax.scatter(indices, labels.tolist(), s=48, color="#37474f",
                   label="label y by shelf index i")
        ax.axvspan(-0.5, 2.5, color="#c8e6c9", alpha=0.5,
                   label="ds[:3] -> plain tuple of 3 rows (verified)")
        ax.annotate(
            "ds[-1] -> last row",
            xy=(indices[-1], float(labels[-1])),
            xytext=(indices[-1] - 3.2, float(labels[-1]) + 1.2),
            arrowprops=dict(arrowstyle="->", color="#c62828", linewidth=1.4),
            fontsize=9,
            color="#c62828",
        )
        ax.set_xlabel("shelf index i")
        ax.set_ylabel("label y")
        ax.set_xticks(indices)
        ax.set_title("Exercise 3 — index semantics: ds[i], ds[-1], and ds[:3]")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_68_custom_dataset_ex3.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Parity prover")
    Exercise1Solution(n_samples=12).run()

    section("EXERCISE 2 — Dict dataset")
    Exercise2Solution(n_samples=12).run()

    section("EXERCISE 3 — Index auditor")
    Exercise3Solution(n_samples=12).run()

    section("DONE")
    print("figures/fig_card_68_custom_dataset_ex1.png + "
          "figures/fig_card_68_custom_dataset_ex3.png written")


if __name__ == "__main__":
    main()
