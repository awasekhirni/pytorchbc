"""
====================================================================
 Module Card 23 — Exercise Solutions: Transposing and permuting axes
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 23 (card_23_transpose_permute_module.py). It imports the core
class AxisPermuter, the SEED, the FIGURES_DIR, and the section()
helper from the module — never copy-pasting them — so the learning
module stays the single source of truth (DRY).

Exercise 1 — Image format converter: convert a seeded (H, W, C)
image to (C, H, W) with permute and BACK with the inverse
permutation; assert the round trip on values and shape.

Exercise 2 — Stride inspector: for a battery of transpose/permute
calls print the shape/stride pairs and verify the rule "permute
applies the same permutation to the strides".

Exercise 3 — Attention axes fixer: permute seeded scores (B, H, S,
D) to (B, S, H, D), apply a per-head operation (mean over H), apply a
per-head normalization, permute back, and assert shapes and values
against an einsum or loop reference.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. All inputs are self-generated synthetic tensors (CC0) built
with the fixed SEED = 42 imported from the module: a seeded random
image for the format converter, a seeded (2, 3, 4) tensor for the
stride battery, and seeded random attention scores for the axes
fixer. No dataset name, URL, or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12).
- torch >= 2.0 (the card mandates PyTorch).
- matplotlib >= 3.5 (the exercise figures).
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: AxisPermuter, SEED, and section() come from the module via
  import; the inverse-permutation logic lives once, in
  AxisPermuter.inverse_order.
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own configuration.
- Reference-first verification: every layout spell is asserted against
  an einsum expression or a plain loop, because the reference is what
  the learner can check by eye and the spell is what production code
  should use.
- Determinism: every input is seeded, so every run() assertion is
  exact; the only printed value that is not asserted is nothing —
  this file has no stochastic outputs.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: a seeded (2, 3, 4) channels-last image permutes to
  (4, 2, 3) with permute(2, 0, 1), the permuted tensor is
  non-contiguous with reordered strides, and the inverse
  permutation (its argsort) restores the original bit-for-bit
  (values and shape asserted with torch.equal). Figure
  figures/fig_card_23_transpose_permute_ex1.png saved, non-blank.
- Exercise 2: for the whole battery (identity, swaps, rotations,
  reversal, negative-axis spelling) the rule stride_after[i] ==
  stride_before[order[i]] holds on every axis, asserted; the
  transpose entries swap the two corresponding strides. Figure
  figures/fig_card_23_transpose_permute_ex2.png saved.
- Exercise 3: seeded (2, 3, 4, 5) scores permute to (2, 4, 3, 5);
  the head-mean over H matches an einsum reference ('bhsd->bsd'
  divided by H) and a plain triple loop; the per-head normalization
  on the swapped layout, permuted back with the self-inverse
  permute(0, 2, 1, 3), matches the direct computation in the
  original layout (allclose to 1e-6, and exact equality is reported
  alongside). Figure figures/fig_card_23_transpose_permute_ex3.png
  saved.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_23_transpose_permute_solutions.py

Saves figures/fig_card_23_transpose_permute_ex1.png, _ex2.png and
_ex3.png (Agg backend — headless-safe, nothing is displayed). Works
offline on CPU-only and GPU hosts alike.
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
# the seed, and the figures directory — importing beats duplicating.
from card_23_transpose_permute_module import (
    FIGURES_DIR,
    SEED,
    AxisPermuter,
    section,
)


# ======================================================================
# EXERCISE 1 — Image format converter
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Runner for Exercise 1: the channels-last -> channels-first
    converter with a verified inverse round trip.

    Attributes
    ----------
    h, w, c : int
        Height, width and channel count of the seeded synthetic image.
    """

    h: int = 2
    w: int = 3
    c: int = 4

    def run(self) -> Dict[str, object]:
        """
        Convert (H, W, C) -> (C, H, W) and back; assert the round trip.

        Returns
        -------
        dict
            The shapes, the permuted strides, the inverse order, and
            the round-trip verdict.
        """
        generator = torch.Generator().manual_seed(SEED)
        img = torch.rand((self.h, self.w, self.c), generator=generator)
        permuter = AxisPermuter(img, (2, 0, 1))
        chw = permuter.permuted()
        back = permuter.round_trip()

        print(f"[Ex1] image (H, W, C) = {tuple(img.shape)}, contiguous: "
              f"{img.is_contiguous()}, strides {img.stride()}")
        print(f"[Ex1] permute(2, 0, 1) -> (C, H, W) = {tuple(chw.shape)}, "
              f"contiguous: {chw.is_contiguous()}, strides {chw.stride()}")
        print(f"[Ex1] inverse order = {permuter.inverse_order()} (argsort "
              "of the forward order)")
        print(f"[Ex1] round trip -> {tuple(back.shape)}, bit-for-bit "
              f"equal: {torch.equal(back, img)}")
        # Spot check the axis meaning: chw[c, h, w] == img[h, w, c].
        spot = (chw[3, 1, 2].item() == img[1, 2, 3].item())
        print(f"[Ex1] spot value chw[3, 1, 2] == img[1, 2, 3]: {spot}")

        assert tuple(chw.shape) == (self.c, self.h, self.w)
        assert not chw.is_contiguous()
        assert chw.stride() == (1, self.w * self.c, self.c)
        assert permuter.inverse_order() == (1, 2, 0)
        assert torch.equal(back, img) and tuple(back.shape) == tuple(img.shape)
        assert spot
        return {
            "input_shape": tuple(img.shape),
            "converted_shape": tuple(chw.shape),
            "converted_strides": tuple(chw.stride()),
            "inverse_order": permuter.inverse_order(),
            "round_trip": torch.equal(back, img),
        }

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Render the image in both layouts; return the path."""
        generator = torch.Generator().manual_seed(SEED)
        img = torch.rand((self.h, self.w, self.c), generator=generator)
        chw = img.permute(2, 0, 1)
        fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2),
                                 constrained_layout=True)
        # Display (H, W*C): the channels-last reading order.
        axes[0].imshow(img.reshape(self.h, self.w * self.c).numpy(),
                       cmap="viridis", aspect="auto")
        axes[0].set_yticks(range(self.h))
        axes[0].set_yticklabels([f"h={i}" for i in range(self.h)])
        axes[0].set_xticks([i * self.c + self.c / 2 - 0.5
                            for i in range(self.w)])
        axes[0].set_xticklabels([f"w={i}" for i in range(self.w)])
        axes[0].set_xlabel("W axis (channels nested inside each w column)")
        axes[0].set_title(f"(a) input: (H, W, C) = {tuple(img.shape)} "
                          "(channels-last)", fontsize=9)
        # Display (C, H*W): the channels-first reading order.
        axes[1].imshow(chw.reshape(self.c, self.h * self.w).numpy(),
                       cmap="viridis", aspect="auto")
        axes[1].set_yticks(range(self.c))
        axes[1].set_yticklabels([f"c={i}" for i in range(self.c)])
        axes[1].set_xticks([i * self.w + self.w / 2 - 0.5
                            for i in range(self.h)])
        axes[1].set_xticklabels([f"h={i}" for i in range(self.h)])
        axes[1].set_xlabel("H axis (widths nested inside each h column)")
        axes[1].set_title(f"(b) permute(2, 0, 1) -> (C, H, W) = "
                          f"{tuple(chw.shape)} (channels-first)", fontsize=9)
        fig.suptitle("Exercise 1 — the same image in two axis orders "
                     "(zero-copy view)", fontsize=10)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_23_transpose_permute_ex1.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Stride inspector
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Runner for Exercise 2: the shape/stride battery that verifies the
    rule "permute applies the same permutation to the strides".
    """

    def battery(self) -> List[Tuple[str, Tuple[int, ...]]]:
        """The named permutation battery (orders for a 3-D tensor)."""
        return [
            ("identity", (0, 1, 2)),
            ("swap axes 0, 1", (1, 0, 2)),
            ("swap axes 1, 2", (0, 2, 1)),
            ("rotate", (2, 0, 1)),
            ("reverse", (2, 1, 0)),
            ("negative spelling", (-1, 0, 1)),  # verified legal on this build
        ]

    def _rows(self) -> List[Dict[str, object]]:
        """Compute the battery report silently (run prints, plot draws)."""
        generator = torch.Generator().manual_seed(SEED)
        x = torch.rand((2, 3, 4), generator=generator)
        rows: List[Dict[str, object]] = []
        for name, order in self.battery():
            lab = AxisPermuter(x, order)
            out = lab.permuted()
            rule_holds = all(out.stride()[i] == x.stride()[order[i]]
                             for i in range(x.dim()))
            rows.append({
                "name": name,
                "order": lab.order,  # negative entries normalized
                "input_shape": tuple(x.shape),
                "output_shape": tuple(out.shape),
                "input_strides": x.stride(),
                "output_strides": out.stride(),
                "rule_holds": bool(rule_holds),
                "contiguous": bool(out.is_contiguous()),
            })
        return rows

    def run(self) -> List[Dict[str, object]]:
        """
        Print the battery and assert the stride rule on every row.

        Returns
        -------
        list of dict
            One report row per battery entry.
        """
        rows = self._rows()
        print("[Ex2] name               order       out shape    out strides  "
              "rule holds  contiguous")
        for row in rows:
            print(f"      {row['name']:<18} {str(row['order']):<11} "
                  f"{str(row['output_shape']):<12} "
                  f"{str(row['output_strides']):<12} "
                  f"{row['rule_holds']!s:<12} {row['contiguous']}")
        # The verified rule, asserted on every battery entry.
        assert all(row["rule_holds"] for row in rows)
        # The identity keeps contiguity; genuine reorders break it.
        by_name = {row["name"]: row for row in rows}
        assert by_name["identity"]["contiguous"]
        assert not by_name["swap axes 0, 1"]["contiguous"]
        # The negative spelling normalizes to (2, 0, 1) — same result.
        assert by_name["negative spelling"]["order"] == (2, 0, 1)
        assert (by_name["negative spelling"]["output_strides"]
                == by_name["rotate"]["output_strides"])
        return rows

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Render the battery as a table figure; return the path."""
        rows = self._rows()
        fig, ax = plt.subplots(figsize=(9.0, 4.2), constrained_layout=True)
        ax.axis("off")
        cells = [[str(row["name"]), str(row["order"]),
                  str(row["output_shape"]), str(row["output_strides"]),
                  "yes" if row["rule_holds"] else "no"]
                 for row in rows]
        table = ax.table(
            cellText=cells,
            colLabels=["name", "order", "output shape",
                       "output strides", "rule holds"],
            cellLoc="center", loc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.scale(1.0, 1.5)
        ax.set_title("Exercise 2 — permute applies the same permutation "
                     "to shape AND strides (input strides (12, 4, 1))",
                     fontsize=9)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_23_transpose_permute_ex2.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Attention axes fixer
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Runner for Exercise 3: the attention axes fixer on (B, H, S, D)
    scores with einsum and loop references.

    Attributes
    ----------
    b, h, s, d : int
        Batch, head, sequence and feature sizes of the seeded scores.
    """

    b: int = 2
    h: int = 3
    s: int = 4
    d: int = 5

    def run(self) -> Dict[str, object]:
        """
        Fix the axes, apply the per-head operations, permute back, and
        verify everything against references.

        Returns
        -------
        dict
            The shapes at each stage, the reference errors, and the
            self-inverse round-trip verdict.
        """
        generator = torch.Generator().manual_seed(SEED)
        scores = torch.randn((self.b, self.h, self.s, self.d),
                             generator=generator)  # (B, H, S, D)

        # Part 1 — permute to (B, S, H, D) and take the mean over H.
        swapped = scores.permute(0, 2, 1, 3)          # (B, S, H, D)
        head_mean = swapped.mean(dim=2)               # (B, S, D)
        einsum_ref = torch.einsum("bhsd->bsd", scores) / self.h
        loop_ref = torch.empty_like(head_mean)
        for b in range(self.b):
            for s_i in range(self.s):
                for d_i in range(self.d):
                    loop_ref[b, s_i, d_i] = scores[b, :, s_i, d_i].mean()

        # Part 2 — a per-head normalization in the swapped layout,
        # then permute BACK. permute(0, 2, 1, 3) swaps axes 1 and 2,
        # so it is its own inverse.
        centered = swapped - swapped.mean(dim=1, keepdim=True)  # over S
        restored = centered.permute(0, 2, 1, 3)                # (B, H, S, D)
        direct_ref = scores - scores.mean(dim=2, keepdim=True)  # over S

        exact = torch.equal(restored, direct_ref)
        max_err = float((restored - direct_ref).abs().max().item())
        print(f"[Ex3] scores (B, H, S, D) = {tuple(scores.shape)} -> "
              f"permute(0, 2, 1, 3) -> (B, S, H, D) {tuple(swapped.shape)}")
        print(f"[Ex3] head mean over H -> {tuple(head_mean.shape)}; "
              f"einsum ref max err = "
              f"{float((head_mean - einsum_ref).abs().max()):.2e}, "
              f"loop ref max err = "
              f"{float((head_mean - loop_ref).abs().max()):.2e}")
        print(f"[Ex3] per-head normalization, permuted back -> "
              f"{tuple(restored.shape)}; equal to direct computation: "
              f"{exact} (max err {max_err:.2e})")

        assert tuple(swapped.shape) == (self.b, self.s, self.h, self.d)
        assert tuple(head_mean.shape) == (self.b, self.s, self.d)
        assert torch.allclose(head_mean, einsum_ref)
        assert torch.allclose(head_mean, loop_ref)
        assert tuple(restored.shape) == tuple(scores.shape)
        assert torch.allclose(restored, direct_ref, atol=1e-6)
        return {
            "input_shape": tuple(scores.shape),
            "swapped_shape": tuple(swapped.shape),
            "head_mean_shape": tuple(head_mean.shape),
            "restored_shape": tuple(restored.shape),
            "einsum_max_err": float((head_mean - einsum_ref).abs().max()),
            "round_trip_exact": exact,
            "round_trip_max_err": max_err,
        }

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Show the (S, D) score slice of head 0 before/after; return path."""
        generator = torch.Generator().manual_seed(SEED)
        scores = torch.randn((self.b, self.h, self.s, self.d),
                             generator=generator)
        raw = scores[0, 0]                          # (S, D) of head 0
        centered = scores - scores.mean(dim=2, keepdim=True)
        fixed = centered[0, 0]                      # same slice, normalized
        fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2),
                                 constrained_layout=True)
        for ax, matrix, title in (
            (axes[0], raw, "scores[0, 0] — raw (S, D) slice"),
            (axes[1], fixed, "after per-head normalization over S"),
        ):
            im = ax.imshow(matrix.numpy(), cmap="coolwarm", aspect="auto")
            ax.set_xlabel("D axis (features)")
            ax.set_ylabel("S axis (sequence)")
            ax.set_title(title, fontsize=9)
            fig.colorbar(im, ax=ax, shrink=0.85)
        fig.suptitle("Exercise 3 — attention scores, head 0 of "
                     f"(B={self.b}, H={self.h}, S={self.s}, D={self.d})",
                     fontsize=10)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_23_transpose_permute_ex3.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Image format converter")
    ex1 = Exercise1Solution()
    ex1.run()
    fig1 = ex1.plot()
    print(f"[Ex1] figure saved: {fig1}")

    section("EXERCISE 2 — Stride inspector")
    ex2 = Exercise2Solution()
    ex2.run()
    fig2 = ex2.plot()
    print(f"[Ex2] figure saved: {fig2}")

    section("EXERCISE 3 — Attention axes fixer")
    ex3 = Exercise3Solution()
    ex3.run()
    fig3 = ex3.plot()
    print(f"[Ex3] figure saved: {fig3}")

    section("DONE")
    print("figures/fig_card_23_transpose_permute_ex1.png, _ex2.png, "
          "_ex3.png written")


if __name__ == "__main__":
    main()
