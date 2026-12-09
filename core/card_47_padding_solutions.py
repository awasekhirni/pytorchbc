"""
====================================================================
 Module Card 47 — Exercise Solutions: Padding 1D/2D tensors manually
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 47 (card_47_padding_module.py). It imports the core class
TensorPadder, SEED, FIGURES_DIR and section() from the module — never
copy-pasting the core implementation — so the learning module stays
the single source of truth (DRY).

Exercise 1 — Manual-vs-builtin prover: implement pad_constant(x, pads,
value) with the zeros canvas plus a single slice assignment, and
assert allclose against the builtin for a battery of asymmetric pad
combinations on 1-D and 2-D inputs.

Exercise 2 — Reflect padder: implement reflect padding manually — the
mirror must NOT repeat the edge sample — first verifying the exact
reflection semantics on the hand example [0, 1, 2, 3, 4] with pads
(2, 2), then assert allclose to the builtin with mode='reflect'.

Exercise 3 — Batch padder: turn a list of variable-length 1-D tensors
into a (batch, L) zero-padded matrix plus a lengths vector; assert
the shapes and that each row's first length[i] entries equal the
original sequence.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. Every input is self-generated synthetic data (CC0 — no
license restrictions): hand-written toy strips, torch.arange matrices,
and one seeded random battery built from SEED = 42 imported from the
module, so every run is bit-identical. No dataset name, URL, or
license is claimed, because none is used.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10 (validated on 3.12)
- torch >= 2.0 — the card is a PyTorch padding card; the builtin
  reference torch.nn.functional.pad is the ground truth each
  exercise proves against.
- matplotlib >= 3.5 — one figure per exercise (Agg backend).
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the canvas recipe, the mirror recipe and the batch recipe are
  reused from TensorPadder where the exercise allows; the local
  implementations exist only because the exercise asks to write them,
  and each one is proven against the module's builtin wrapper.
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own configuration.
- Fail fast: each local helper validates pads and tensors before
  touching data, mirroring the module's validation.
- Determinism where possible: every assertion is deterministic; the
  only randomness is the seeded battery, which is identical every run.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: the manual canvas prover asserts allclose to the
  builtin for a battery of six asymmetric pad combinations on 1-D and
  2-D inputs (including all four sides different); prints the max
  absolute difference (exactly 0.0) and saves
  figures/fig_card_47_padding_ex1.png, non-blank.
- Exercise 2: the hand example [0, 1, 2, 3, 4] with pads (2, 2) must
  produce [2, 1, 0, 1, 2, 3, 4, 3, 2] (edge samples 0 and 4 appear
  exactly once); the battery asserts allclose to the builtin on 2-D
  input (this build's non-constant modes need batched input); saves
  figures/fig_card_47_padding_ex2.png, non-blank.
- Exercise 3: the batch padder turns lengths [3, 1, 5, 2] into a
  (4, 5) zero-padded matrix plus the lengths vector [3, 1, 5, 2];
  asserts each row's first length[i] entries equal the original and
  the rest are zeros; saves figures/fig_card_47_padding_ex3.png,
  non-blank.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_47_padding_solutions.py

Saves figures/fig_card_47_padding_ex1.png, _ex2.png and _ex3.png
(Agg backend — headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F

# The module file is the single source of truth for the core class,
# the seed and the figures directory — importing beats duplicating.
from card_47_padding_module import (
    FIGURES_DIR,
    SEED,
    TensorPadder,
    section,
)


# ======================================================================
# EXERCISE 1 — Manual-vs-builtin prover (canvas + slice assignment)
# ======================================================================

def pad_constant(
    x: torch.Tensor, pads: Sequence[int], value: float = 0.0
) -> torch.Tensor:
    """
    The exercise's local prover: constant padding via a zeros canvas
    and ONE slice assignment, no cat calls.

    ``pads`` follows the library's convention — (left, right) for the
    last dim, then (top, bottom) — because the whole point of the
    exercise is to prove the manual canvas matches the builtin
    argument-for-argument.

    Raises
    ------
    TypeError / ValueError
        On non-tensor input, non-int or negative pads (the manual
        recipe never crops — the builtin's negative-pad cropping is
        demonstrated in the module's Section B).
    """
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"x must be a torch.Tensor, got {type(x).__name__}")
    if not pads:
        return x.clone()
    for entry in pads:
        if isinstance(entry, bool) or not isinstance(entry, int):
            raise TypeError(f"pad entries must be int, got {type(entry).__name__}")
        if entry < 0:
            raise ValueError("the manual canvas requires pads >= 0")
    if len(pads) not in (2, 4):
        raise ValueError(f"pads must have 2 or 4 entries, got {len(pads)}")
    if x.dim() == 1:
        left, right = pads
        canvas = torch.full((x.numel() + left + right,), value,
                            dtype=x.dtype, device=x.device)
        canvas[left : left + x.numel()] = x  # the single placement
        return canvas
    if x.dim() == 2:
        left, right, top, bottom = pads
        h, w = x.shape
        canvas = torch.full((h + top + bottom, w + left + right), value,
                            dtype=x.dtype, device=x.device)
        canvas[top : top + h, left : left + w] = x  # one placement
        return canvas
    raise ValueError(f"canvas recipe supports 1-D/2-D, got {x.dim()}-D")


@dataclass
class Exercise1Solution:
    """Runner for Exercise 1: prove manual canvas == builtin pad."""

    # Asymmetric battery: (input_ndim, pads) — all four sides differ.
    battery: Tuple[Tuple[int, Tuple[int, ...]], ...] = (
        (1, (2, 1)),
        (1, (0, 3)),
        (1, (5, 0)),
        (2, (1, 1, 1, 2)),
        (2, (2, 1, 0, 3)),
        (2, (0, 0, 4, 4)),
    )

    def run(self) -> float:
        """
        Assert allclose for the whole battery; return the max abs
        difference across the battery (deterministically 0.0).
        """
        generator = torch.Generator().manual_seed(SEED)
        max_diff = 0.0
        for ndim, pads in self.battery:
            if ndim == 1:
                x = torch.randint(1, 9, (7,), generator=generator,
                                  dtype=torch.float32)
            else:
                x = torch.randint(1, 9, (3, 4), generator=generator,
                                  dtype=torch.float32)
            manual = pad_constant(x, pads, value=0.0)
            builtin = F.pad(x, pads, mode="constant", value=0.0)
            assert manual.shape == builtin.shape, (pads, manual.shape)
            assert torch.allclose(manual, builtin), pads
            max_diff = max(max_diff, (manual - builtin).abs().max().item())
            print(f"[Ex1] pads {pads} on {ndim}-D -> shape "
                  f"{tuple(manual.shape)} matches builtin")
        assert max_diff == 0.0
        print(f"[Ex1] max abs difference across battery: {max_diff}")
        return max_diff

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Side-by-side manual vs builtin grids + their zero difference."""
        x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        pads = (2, 1, 1, 2)
        manual = pad_constant(x, pads, value=9.0)
        builtin = F.pad(x, pads, mode="constant", value=9.0)
        diff = (manual - builtin).abs()

        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2),
                                 constrained_layout=True)
        for ax, matrix, title, cmap in (
            (axes[0], manual, "(a) manual: canvas + slice assignment", "viridis"),
            (axes[1], builtin, "(b) builtin: F.pad constant", "viridis"),
            (axes[2], diff, "(c) |manual - builtin| (all zeros)", "Blues"),
        ):
            data = matrix.detach().cpu()
            ax.imshow(data, cmap=cmap)
            for k, val in enumerate(data.flatten().tolist()):
                i, j = divmod(k, data.shape[1])
                ax.text(j, i, f"{val:g}", ha="center", va="center",
                        fontsize=7, color="white" if k % 2 == 0 else "black")
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("column (w)", fontsize=9)
            ax.set_ylabel("row (h)", fontsize=9)
            ax.set_xticks(range(data.shape[1]))
            ax.set_yticks(range(data.shape[0]))
        fig.suptitle("Exercise 1 — manual canvas proves equal to the builtin",
                     fontsize=12)
        target = save_to if save_to else FIGURES_DIR / "fig_card_47_padding_ex1.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Reflect padder (mirror WITHOUT repeating the edge)
# ======================================================================

def pad_reflect(x: torch.Tensor, left: int, right: int) -> torch.Tensor:
    """
    The exercise's local reflect padder for the last dimension.

    Semantics, verified on the hand example: the left mirror reads
    x[left - i] for padded slot i (so the original edge is never
    repeated), and the right mirror reads x[n - 1 - d] at distance d
    from the right edge. Supports 1-D tensors and 2-D tensors (last
    dim). Raises ValueError for pads >= the padded dimension size,
    mirroring the builtin's RuntimeError condition with a fail-fast
    message.
    """
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"x must be a torch.Tensor, got {type(x).__name__}")
    n = x.shape[-1]
    if left < 0 or right < 0:
        raise ValueError("reflect pads must be >= 0")
    if left >= n or right >= n:
        raise ValueError(
            f"reflect requires pads < dim size {n}; got ({left}, {right})"
        )
    idx = ([left - i for i in range(left)] + list(range(n))
           + [n - 1 - d for d in range(1, right + 1)])
    index = torch.tensor(idx, dtype=torch.long, device=x.device)
    if x.dim() == 1:
        return x[index]
    return x.index_select(-1, index)


@dataclass
class Exercise2Solution:
    """Runner for Exercise 2: verify the mirror semantics, then prove."""

    # (left, right) battery — all below the padded dim size.
    battery: Tuple[Tuple[int, int], ...] = ((2, 2), (1, 1), (3, 0), (0, 3), (4, 1))

    def run(self) -> List[float]:
        """
        First verify the hand example, then assert allclose to the
        builtin on a 2-D input (this build's reflect needs batched
        input). Returns the battery outputs for inspection.
        """
        # (1) Hand example first: the semantics must be exact.
        hand = pad_reflect(torch.arange(5, dtype=torch.float32), 2, 2)
        expected = torch.tensor([2.0, 1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 3.0, 2.0])
        assert torch.equal(hand, expected), hand.tolist()
        print("[Ex2] hand example [0..4], pads (2,2) ->", hand.tolist())
        assert hand.tolist().count(0.0) == 1 and hand.tolist().count(4.0) == 1
        print("[Ex2] edges 0 and 4 appear exactly once — no edge repeat")

        # (2) Battery vs builtin: this build needs 2-D input for reflect.
        outputs: List[float] = []
        for left, right in self.battery:
            row = torch.arange(6, dtype=torch.float32).reshape(1, 6)
            manual = pad_reflect(row, left, right)
            builtin = F.pad(row, (left, right), mode="reflect")
            assert torch.allclose(manual, builtin), (left, right)
            outputs.extend(manual[0].tolist())
            print(f"[Ex2] pads ({left},{right}) on 1x6 -> {manual[0].tolist()}")
        return outputs

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """The padded strip with mirrored cells marked by source index."""
        x = torch.arange(5, dtype=torch.float32)
        left, right = 2, 2
        padded = pad_reflect(x, left, right)
        # Source index of every output cell (for the mirror annotation).
        idx = [2, 1] + list(range(5)) + [3, 2]
        fig, axes = plt.subplots(2, 1, figsize=(12.5, 4.2),
                                 constrained_layout=True)
        axes[0].bar(range(5), x.tolist(), color="#3949ab")
        for j, val in enumerate(x.tolist()):
            axes[0].text(j, val + 0.15, f"x[{j}]={val:g}", ha="center",
                         fontsize=9)
        axes[0].set_title("(a) input strip x = [0, 1, 2, 3, 4]", fontsize=10)
        axes[0].set_xticks(range(5))
        axes[0].set_xlabel("index", fontsize=9)
        axes[0].set_ylabel("value", fontsize=9)

        mirror_color = ["#c62828"] * left + ["#3949ab"] * 5 + ["#c62828"] * right
        axes[1].bar(range(len(padded)), padded.tolist(), color=mirror_color)
        for j, val in enumerate(padded.tolist()):
            axes[1].text(j, val + 0.15, f"{val:g}", ha="center", fontsize=9)
        axes[1].set_title(
            "(b) reflect pads (2, 2): mirrored cells read x[left-i] and "
            "x[n-1-d] — red bars are the invented mirror cells", fontsize=10,
        )
        axes[1].set_xticks(range(len(padded)))
        axes[1].set_xticklabels([f"out[{j}]" for j in range(len(padded))],
                                fontsize=8)
        axes[1].set_xlabel("padded index", fontsize=9)
        axes[1].set_ylabel("value", fontsize=9)
        axes[1].set_ylim(0, max(padded.tolist()) + 1.0)
        # Legend outside the axes so bars are never covered.
        axes[1].legend(
            ["mirror cell (invented)", "original cell"],
            loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8,
        )
        fig.suptitle(
            "Exercise 2 — reflect mirrors the neighborhood, edge not repeated",
            fontsize=12,
        )
        target = save_to if save_to else FIGURES_DIR / "fig_card_47_padding_ex2.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Batch padder (variable-length -> rectangular + lengths)
# ======================================================================

@dataclass
class Exercise3Solution:
    """Runner for Exercise 3: pad variable-length sequences to a batch."""

    sequences: Optional[List[torch.Tensor]] = None  # None -> default toy batch

    def run(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Build the (batch, L) zero-padded matrix + lengths vector and
        assert the contract: correct shapes, prefix equality per row,
        zeros after each prefix.
        """
        if self.sequences is None:
            self.sequences = [
                torch.tensor([1.0, 2.0, 3.0]),
                torch.tensor([4.0]),
                torch.tensor([5.0, 6.0, 7.0, 8.0, 9.0]),
                torch.tensor([2.0, 2.0]),
            ]
        lengths = [seq.numel() for seq in self.sequences]
        max_len = max(lengths)
        batch = torch.zeros(
            (len(self.sequences), max_len), dtype=self.sequences[0].dtype
        )
        for i, seq in enumerate(self.sequences):
            if seq.numel():
                batch[i, : seq.numel()] = seq

        assert batch.shape == (len(self.sequences), max_len)
        assert torch.equal(
            batch.sum(dim=1),
            torch.tensor([seq.sum() for seq in self.sequences]),
        ), "padded rows must keep the original sum (padding is zeros)"
        for i, seq in enumerate(self.sequences):
            assert torch.equal(batch[i, : seq.numel()], seq)
            assert torch.equal(batch[i, seq.numel():],
                               torch.zeros(max_len - seq.numel()))
        lengths_t = torch.tensor(lengths, dtype=torch.long)
        assert lengths_t.tolist() == lengths
        print(f"[Ex3] lengths {lengths_t.tolist()} -> batch shape "
              f"{tuple(batch.shape)}")
        for i, seq in enumerate(self.sequences):
            print(f"[Ex3] row {i}: first {lengths[i]} entries "
                  f"{batch[i, : lengths[i]].tolist()} == original")
        return batch, lengths_t

    def plot(self, batch: torch.Tensor, lengths: torch.Tensor,
             save_to: Optional[Path] = None) -> Path:
        """The padded batch with real (blue) vs invented (grey) cells."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        data = batch.detach().cpu()
        # 1 where original data lives, 0 in the invented zero cells.
        mask = torch.zeros_like(data)
        for i, ln in enumerate(lengths.tolist()):
            mask[i, :ln] = 1.0
        ax.imshow(mask, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                val = data[i, j].item()
                ax.text(j, i, f"{val:g}", ha="center", va="center",
                        fontsize=10,
                        color="#0d47a1" if mask[i, j] > 0 else "#9e9e9e")
        ax.set_title(
            "Exercise 3 — (batch, L) zero padding: blue = original data, "
            "grey = invented zeros", fontsize=11,
        )
        ax.set_xlabel("time step (L = max length)", fontsize=9)
        ax.set_ylabel("sequence (batch)", fontsize=9)
        ax.set_xticks(range(data.shape[1]))
        ax.set_yticks(range(data.shape[0]))
        # Legend outside the plot area so cells are never covered.
        from matplotlib.patches import Patch
        ax.legend(
            [Patch(color="#90caf9"), Patch(color="#eceff1")],
            [f"original (lengths {lengths.tolist()})", "zero padding"],
            loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8,
        )
        target = save_to if save_to else FIGURES_DIR / "fig_card_47_padding_ex3.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Manual-vs-builtin prover")
    ex1 = Exercise1Solution()
    ex1.run()
    fig1 = ex1.plot()
    print(f"[Ex1] figure saved: {fig1}")

    section("EXERCISE 2 — Reflect padder")
    ex2 = Exercise2Solution()
    ex2.run()
    fig2 = ex2.plot()
    print(f"[Ex2] figure saved: {fig2}")

    section("EXERCISE 3 — Batch padder")
    ex3 = Exercise3Solution()
    batch, lengths = ex3.run()
    fig3 = ex3.plot(batch, lengths)
    print(f"[Ex3] figure saved: {fig3}")

    section("DONE")
    assert fig1.exists() and fig1.stat().st_size > 0
    assert fig2.exists() and fig2.stat().st_size > 0
    assert fig3.exists() and fig3.stat().st_size > 0
    print("figures/fig_card_47_padding_ex1.png, _ex2.png, _ex3.png written")


if __name__ == "__main__":
    main()
