"""
====================================================================
 Module Card 70 — Exercise Solutions: Handling variable-length data
 with custom collate_fn
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

Complete, tested solutions to the three exercises of card 70
(card_70_collate_fn_module.py). The core class CollateBuilder, the
card-mirror SeqDS and collate, the seed, and the figure directory are
imported from the module — never duplicated — so the module stays the
single source of truth (DRY).

Exercise 1 — Ragged prover: prove that the default collate raises
the verified RuntimeError on the ragged dataset, and that the custom
pad_collate instead returns a (B, L_max) padded matrix plus the
lengths tensor; assert every shape.

Exercise 2 — Pad-correctness prover: assert that each padded row's
first length[i] entries are exactly the original sequence and every
entry beyond is exactly the padding value.

Exercise 3 — Parity prover: on equal-length items the custom
pad_collate must agree exactly with the default collate. Assert the
padded matrices are value-for-value equal and the derived attention
mask is all-True.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
claimed. All inputs are synthetic and self-generated (CC0) token-id
sequences drawn by the module's SeqDS with its private
torch.Generator().manual_seed(SEED), so every value is fixed on every
run. Exercise 2 deliberately configures a padding_value of -1, which
no token id can equal, so the pad-correctness check never depends on
the drawn values. No dataset name, URL, or license is invented.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch: DataLoader,
  default_collate, pad_sequence)
- matplotlib >= 3.5 (one figure per exercise)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: CollateBuilder, SeqDS, SEED, FIGURES_DIR, and section() come
  from the module via import; the solutions add verification and
  plotting only, never a second collate implementation.
- Dataclasses: each exercise is a @dataclass with documented run()
  and plot(), trivially instantiable and testable.
- Contract-as-assertion: every exercise states its claim as an
  assertion over deterministic tensors — the real exception class
  and message, the positional pad contract, and the parity values.
- Determinism everywhere: every tensor value flows from the module's
  fixed SEED; nothing stochastic is printed or asserted.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: iterating the ragged dataset through the DEFAULT
  collate raises RuntimeError matching "stack expects each tensor to
  be equal size"; the pad_collate loader yields two batches with
  shapes (3, 5) and (3, 7) — L_max equals the max true length of each
  batch (5 for lengths 3, 5, 4; 7 for lengths 2, 7, 6) — and the
  lengths vectors equal those true lengths in iteration order. Saves
  figures/fig_card_70_collate_fn_ex1.png, non-blank.
- Exercise 2: with padding_value = -1, every padded row's first
  length[i] entries equal the original sequence and all remaining
  entries are exactly -1; the positional pad-cell count equals
  sum(L_max - lengths). Saves
  figures/fig_card_70_collate_fn_ex2.png, non-blank.
- Exercise 3: on four equal-length items the default collate's
  (x, y) and pad_collate's (x, lengths, y) agree value-for-value
  (torch.equal both parts), lengths are all L, and the derived mask
  arange(L)[None, :] < lengths[:, None] is all-True. Saves
  figures/fig_card_70_collate_fn_ex3.png, non-blank.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_70_collate_fn_solutions.py

Saves figures/fig_card_70_collate_fn_ex1.png,
figures/fig_card_70_collate_fn_ex2.png, and
figures/fig_card_70_collate_fn_ex3.png (Agg backend — headless-safe,
nothing is displayed). Works offline on CPU-only and GPU hosts alike.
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
from matplotlib.patches import Rectangle

import torch
from torch.utils.data import DataLoader

# The module file is the single source of truth for the core class,
# the card-mirror dataset/collate, the seed, and the figure directory.
from card_70_collate_fn_module import (
    FIGURES_DIR,
    SEED,
    CollateBuilder,
    collate,
    section,
)


# ======================================================================
# EXERCISE 1 — Ragged prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Runner for Exercise 1: the default collate's verified failure and
    the pad_collate's verified shapes, over a two-batch ragged shelf.

    Attributes
    ----------
    lengths : tuple of int
        True lengths of the six toy sequences (two batches of three).
    batch_size : int
        Batch size of the integrated loader.
    """

    lengths: Tuple[int, ...] = (3, 5, 4, 2, 7, 6)
    batch_size: int = 3
    vocab: int = 100
    seed: int = SEED

    def run(self) -> Dict[str, object]:
        """Assert the ragged error and the padded shapes per batch."""
        builder = CollateBuilder(
            lengths=self.lengths, batch_size=self.batch_size,
            vocab=self.vocab, seed=self.seed,
        )

        # (a) the default collate raises the verified class + message.
        try:
            list(DataLoader(builder.dataset(), batch_size=self.batch_size,
                            num_workers=0))
            raise AssertionError("the default collate should have raised")
        except RuntimeError as exc:
            error_line = f"caught RuntimeError: {exc}"
        print(f"[Ex1] ragged shelf -> DEFAULT collate: {error_line}")
        assert "stack expects each tensor to be equal size" in error_line

        # (b) the custom pad_collate returns (B, L_max) + true lengths.
        per_batch: List[Dict[str, object]] = []
        for xb, lens, yb in builder.loader():
            B, L_max = xb.shape
            # L_max must be the maximum TRUE length of THIS batch.
            assert L_max == max(lens.tolist()), "L_max is not the batch max"
            assert tuple(lens.shape) == (B,) and tuple(yb.shape) == (B,)
            per_batch.append({
                "shape": tuple(xb.shape),
                "lengths": lens.tolist(),
                "report": builder.padding_report(lens.tolist()),
            })
            print(f"[Ex1] pad_collate batch: x {tuple(xb.shape)}, "
                  f"lengths {lens.tolist()}, y {tuple(yb.shape)}")
        # The shelf splits 3 + 3; iteration order is dataset order.
        assert [b["shape"] for b in per_batch] == [(3, 5), (3, 7)]
        assert per_batch[0]["lengths"] == [3, 5, 4]
        assert per_batch[1]["lengths"] == [2, 7, 6]

        fig_path = self.plot(per_batch)
        assert fig_path.exists() and fig_path.stat().st_size > 0
        return {"error": error_line, "batches": per_batch}

    def plot(
        self, per_batch: List[Dict[str, object]], save_to: Optional[Path] = None
    ) -> Path:
        """Grouped bars: useful vs padded cells per batch (the waste)."""
        labels = [f"batch {k + 1}\n(lengths {b['lengths']})"
                  for k, b in enumerate(per_batch)]
        useful = [b["report"]["useful"] for b in per_batch]  # type: ignore[index]
        padded = [b["report"]["padded_cells"] for b in per_batch]  # type: ignore[index]
        positions = range(len(per_batch))
        width = 0.38
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        bars1 = ax.bar([p - width / 2 for p in positions], useful, width=width,
                       color="#2e7d32", label="useful cells (sum of true lengths)")
        bars2 = ax.bar([p + width / 2 for p in positions], padded, width=width,
                       color="#f5b400", label="padded cells (B x L_max)")
        for k, (u, p) in enumerate(zip(useful, padded)):
            ax.text(k - width / 2, u, str(u), ha="center", va="bottom", fontsize=9)
            ax.text(k + width / 2, p, f"{p} ({(p - u) / p:.0%} waste)",
                    ha="center", va="bottom", fontsize=9)
        ax.set_xticks(list(positions))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel("cells in the padded batch")
        ax.set_title("Exercise 1 — pad_collate shapes: (B, L_max) per batch "
                     "and the padding price")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=8)
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_70_collate_fn_ex1.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Pad-correctness prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Runner for Exercise 2: the positional pad contract, row by row.

    padding_value is -1 on purpose: token ids are drawn from [0, vocab)
    so no real token can ever equal the filler, making the
    real-versus-pad check independent of the drawn values.
    """

    lengths: Tuple[int, ...] = (3, 5, 4, 2)
    vocab: int = 100
    padding_value: int = -1
    seed: int = SEED

    def run(self) -> Dict[str, object]:
        """Assert first length[i] entries == sequence, rest == pad value."""
        builder = CollateBuilder(
            lengths=self.lengths, vocab=self.vocab,
            padding_value=self.padding_value, batch_size=len(self.lengths),
            seed=self.seed,
        )
        dataset = builder.dataset()
        xb, lens, yb = next(iter(builder.loader()))
        print(f"[Ex2] padding_value = {self.padding_value}; "
              f"padded batch {tuple(xb.shape)}")

        # Iteration order is dataset order (shuffle=False): batch item i
        # IS dataset item i — asserted, not assumed.
        for i in range(len(dataset)):
            seq = dataset.data[i]
            true_len = int(lens[i])
            assert true_len == seq.size(0), f"length tag {i} is wrong"
            assert xb[i, :true_len].tolist() == seq.tolist(), f"row {i} real part"
            assert bool((xb[i, true_len:] == self.padding_value).all()), (
                f"row {i} pad part"
            )
            tail = xb[i, true_len:].tolist()
            print(f"[Ex2] row {i}: real {xb[i, :true_len].tolist()} "
                  f"(len {true_len}), pad cells {tail}")

        # The positional pad count: every cell beyond a true length.
        pad_cells = int(sum(max(self.lengths) - l for l in self.lengths))
        assert int((xb.shape[1] - lens).sum()) == pad_cells
        print(f"[Ex2] positional pad cells: {pad_cells} "
              f"(== sum(L_max - lengths) over the batch)")

        fig_path = self.plot(xb, lens)
        assert fig_path.exists() and fig_path.stat().st_size > 0
        return {"padded": xb, "lengths": lens.tolist(), "pad_cells": pad_cells}

    def plot(
        self, xb: torch.Tensor, lens: torch.Tensor, save_to: Optional[Path] = None
    ) -> Path:
        """Cell grid of the padded batch: real cells colored, pad grey."""
        fig, ax = plt.subplots(figsize=(7.5, 3.6), constrained_layout=True)
        rows = xb.tolist()
        max_len = xb.shape[1]
        for i, row in enumerate(rows):
            for j in range(max_len):
                beyond = j >= int(lens[i])
                value = row[j]
                color = "#e0e0e0" if beyond else plt.cm.viridis(value / 99.0)
                ax.add_patch(Rectangle((j, -i), 0.92, 0.92, facecolor=color,
                                       edgecolor="#37474f", linewidth=0.7,
                                       hatch="//" if beyond else None))
                ax.text(j + 0.46, -i + 0.46, str(value), ha="center",
                        va="center", fontsize=9,
                        color="#455a64" if beyond else "white")
            ax.text(max_len + 0.25, -i + 0.46, f"len {int(lens[i])}",
                    ha="left", va="center", fontsize=9, color="#455a64")
        ax.set_xlim(-0.15, max_len + 1.6)
        ax.set_ylim(-len(rows) + 0.1, 1.0)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title("Exercise 2 — pad correctness: first length[i] entries are "
                     "the sequence, the rest are exactly the pad value (-1)")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_70_collate_fn_ex2.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Parity prover
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Runner for Exercise 3: on equal-length items, pad_collate output
    equals default-collate output value for value (nothing to pad).
    """

    length: int = 5
    n_items: int = 4
    vocab: int = 100
    seed: int = SEED

    def run(self) -> Dict[str, object]:
        """Assert parity between the default and the custom collate."""
        builder = CollateBuilder(
            lengths=(self.length,) * self.n_items,
            vocab=self.vocab, batch_size=self.n_items, seed=self.seed,
        )
        # Default-collate path: no custom collate_fn at all.
        default_x, default_y = next(iter(DataLoader(
            builder.dataset(), batch_size=self.n_items, num_workers=0)))
        # The card-snippet collate path (module-level `collate`).
        card_x, card_y = next(iter(DataLoader(
            builder.dataset(), batch_size=self.n_items, num_workers=0,
            collate_fn=collate)))
        # Custom pad_collate path.
        padded_x, lens, padded_y = next(iter(builder.loader()))

        assert torch.equal(default_x, padded_x), "padded matrix differs"
        assert torch.equal(default_y, padded_y), "labels differ"
        assert torch.equal(card_x, padded_x), "card-snippet matrix differs"
        assert torch.equal(card_y, padded_y), "card-snippet labels differ"
        assert lens.tolist() == [self.length] * self.n_items
        # The derived attention mask is all-True: nothing was padded.
        mask = torch.arange(padded_x.shape[1])[None, :] < lens[:, None]
        assert bool(mask.all()), "mask should be all-True on equal lengths"
        print(f"[Ex3] default x {tuple(default_x.shape)} == pad_collate x "
              f"{tuple(padded_x.shape)}: {torch.equal(default_x, padded_x)} "
              "(values asserted equal with torch.equal)")
        print(f"[Ex3] the card-snippet collate (module-level `collate`) also "
              "agrees value-for-value on equal-length items")
        print(f"[Ex3] lengths {lens.tolist()}; derived mask all-True: "
              f"{bool(mask.all())} (nothing to mask when lengths are equal)")

        fig_path = self.plot(default_x, padded_x)
        assert fig_path.exists() and fig_path.stat().st_size > 0
        return {"x": padded_x, "lengths": lens.tolist(), "parity": True}

    def plot(
        self, default_x: torch.Tensor, padded_x: torch.Tensor,
        save_to: Optional[Path] = None,
    ) -> Path:
        """Two panels: the two matrices, annotated with their values."""
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.4), constrained_layout=True)
        for ax, matrix, title in (
            (axes[0], default_x, "default collate x"),
            (axes[1], padded_x, "pad_collate x"),
        ):
            ax.imshow(matrix.numpy(), cmap="viridis", vmin=0, vmax=99,
                      aspect="auto")
            for i in range(matrix.shape[0]):
                for j in range(matrix.shape[1]):
                    ax.text(j, i, str(int(matrix[i, j])), ha="center",
                            va="center", fontsize=8, color="white")
            ax.set_title(title)
            ax.set_xlabel("sequence position")
            ax.set_ylabel("batch item")
        fig.suptitle("Exercise 3 — parity on equal-length items: the matrices "
                     "are value-for-value identical (no padding happened)")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_70_collate_fn_ex3.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Ragged prover")
    Exercise1Solution().run()

    section("EXERCISE 2 — Pad-correctness prover")
    Exercise2Solution().run()

    section("EXERCISE 3 — Parity prover")
    Exercise3Solution().run()

    section("DONE")
    print("figures/fig_card_70_collate_fn_ex1.png + ex2.png + ex3.png written")


if __name__ == "__main__":
    main()
