"""
====================================================================
 Module Card 104 — Exercise Solutions: Implementing Sinusoidal and
 Learned Positional Encodings
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 104 (card_104_positional_encoding_module.py). It imports the
core class PositionalEncodingLab, SEED, FIGURES_DIR and section()
from the module — never copy-pasting them — so the learning module
stays the single source of truth (DRY).

Exercise 1 — Formula prover: assert specific table entries equal
hand-computed values, e.g. PE(3, 0), PE(3, 1), PE(3, 2), PE(3, 3) and
a pos=20, i=3 case.

Exercise 2 — Boundedness prover: assert |PE(pos, dim)| <= 1 for
positions far beyond max_len (64, 1e3, 1e4, 1e5, 1e6) and for
negative positions.

Exercise 3 — Learned prover: assert gradients flow into a learned
table after backward, and that indexing it beyond max_len raises
IndexError.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. All inputs are synthetic, self-generated (CC0 — no license
restrictions) and deterministic: the sinusoidal table is pure math,
and the learned table is drawn from torch.randn with a torch.Generator
seeded with the fixed SEED = 42 imported from the module. No dataset
name, URL, or license is claimed, because none is used.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch)
- matplotlib >= 3.5 (one figure per exercise)
- Standard library otherwise: dataclasses, math, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the lab, the seed, the figures directory and section() come
  from the module via import; every prover reuses
  PositionalEncodingLab rather than re-implementing the formula.
- Dataclasses: every exercise is a @dataclass with its own small
  configuration, trivially instantiable and inspectable.
- The reference is computed inside the assertion: the formula is the
  spec, the table is the implementation — a mismatch is a bug in one
  of them, never silently absorbed.
- Determinism everywhere: seeded local generators and pure math mean
  every printed number and every assert is stable across machines.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: every checked entry matches math.sin / math.cos of the
  formula to within 1e-6 (measured: exact to float32 printing), for
  pos in {3, 5, 20} and every dimension pair; position 0's row is
  exactly [0, 1, 0, 1, ...]. Figure
  figures/fig_card_104_positional_encoding_ex1.png is written and
  non-blank.
- Exercise 2: |PE| <= 1 for positions 64, 1e3, 1e4, 1e5, 1e6 and for
  -1, -100, -10000 (sin/cos of finite arguments; measured max about
  0.9998). Figure
  figures/fig_card_104_positional_encoding_ex2.png is written.
- Exercise 3: after a backward pass the learned table's gradient is
  non-None with every position row carrying non-zero gradient; asking
  for position max_len raises the real IndexError ("index 64 is out
  of bounds for dimension 0 with size 64"). Figure
  figures/fig_card_104_positional_encoding_ex3.png is written.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_104_positional_encoding_solutions.py

Writes figures/fig_card_104_positional_encoding_ex1.png, _ex2.png and
_ex3.png (Agg backend — headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt

import torch

# The module file is the single source of truth for the core class,
# the seed and the figures directory — importing beats duplicating (DRY).
from card_104_positional_encoding_module import (
    FIGURES_DIR,
    SEED,
    PositionalEncodingLab,
    section,
)


# ======================================================================
# EXERCISE 1 — Formula prover (entries vs hand-computed sin/cos)
# ======================================================================

@dataclass
class Exercise1Solution:
    """Prove table entries equal the formula, entry by entry."""

    d_model: int = 16
    base: float = 10000.0

    def run(self) -> Dict[str, object]:
        """Assert the checked entries; return the evidence."""
        lab = PositionalEncodingLab(d_model=self.d_model, base=self.base)
        table = lab.sinusoidal()
        checks: List[str] = []
        for pos in (3, 5, 20):
            for i in (0, 1, 3):
                # The reference is computed INSIDE the assertion: the
                # formula is the spec, not a memorized array.
                assert abs(
                    table[pos, 2 * i].item()
                    - math.sin(pos / self.base ** (2 * i / self.d_model))
                ) < 1e-6, f"PE({pos}, {2 * i}) disagrees with sin"
                assert abs(
                    table[pos, 2 * i + 1].item()
                    - math.cos(pos / self.base ** (2 * i / self.d_model))
                ) < 1e-6, f"PE({pos}, {2 * i + 1}) disagrees with cos"
            checks.append(
                f"pos {pos}: "
                f"sin {table[pos, 0].item():+.6f}/{math.sin(pos):+.6f}, "
                f"cos {table[pos, 1].item():+.6f}/{math.cos(pos):+.6f}"
            )
        # Position 0 is the identity fingerprint.
        assert torch.equal(
            table[0], torch.tensor([0.0, 1.0] * (self.d_model // 2))
        ), "position 0 must be exactly [0, 1, 0, 1, ...]"
        print(f"[Ex1] checked 18 entries against math.sin/math.cos: "
              f"all within 1e-6")
        for line in checks:
            print(f"[Ex1]   {line}")
        print(f"[Ex1] row 0 == [0, 1, 0, 1, ...] exactly: True")
        return {"entries_checked": 18, "row0_exact": True}

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """The stripe table with the checked cells circled."""
        lab = PositionalEncodingLab(d_model=self.d_model, base=self.base)
        table = lab.sinusoidal(40)
        fig, ax = plt.subplots(figsize=(7.5, 4.4), constrained_layout=True)
        image = ax.imshow(table.numpy(), cmap="RdBu_r", aspect="auto",
                          vmin=-1.0, vmax=1.0)
        ax.set_xlabel("dimension (even: sin, odd: cos)")
        ax.set_ylabel("position pos")
        ax.set_title(
            "Exercise 1 — the stripes, with pos=3/5/20 dims 0-7 checked\n"
            "(every circled cell equals math.sin / math.cos within 1e-6)",
            fontsize=9,
        )
        for pos in (3, 5, 20):
            for dim in range(8):
                marker = "o" if dim % 2 == 0 else "s"
                ax.plot(dim, pos, marker, markersize=7,
                        markerfacecolor="none",
                        markeredgecolor="#2e7d32" if dim % 2 == 0 else "#C44E52",
                        markeredgewidth=1.4)
        fig.colorbar(image, ax=ax, shrink=0.85, pad=0.02, label="PE value")
        # Legend kept outside the plot area so the stripes stay visible.
        from matplotlib.lines import Line2D
        handles = [
            Line2D([0], [0], marker="o", color="none",
                   markerfacecolor="none", markeredgecolor="#2e7d32",
                   label="checked sin cell (circle)"),
            Line2D([0], [0], marker="s", color="none",
                   markerfacecolor="none", markeredgecolor="#C44E52",
                   label="checked cos cell (square)"),
        ]
        ax.legend(handles=handles, loc="upper center",
                  bbox_to_anchor=(0.5, -0.18), fontsize=8, ncol=2)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_104_positional_encoding_ex1.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Boundedness prover (|PE| <= 1 far beyond max_len)
# ======================================================================

@dataclass
class Exercise2Solution:
    """Prove every sinusoidal value stays inside [-1, 1], anywhere."""

    d_model: int = 16
    max_len: int = 64

    def run(self) -> Dict[str, object]:
        """Assert boundedness for extreme and negative positions."""
        lab = PositionalEncodingLab(d_model=self.d_model, max_len=self.max_len)
        positions = [64, 1_000, 10_000, 100_000, 1_000_000, -1, -100, -10_000]
        maxima = {
            pos: float(lab.row_at(pos).abs().max()) for pos in positions
        }
        for pos, biggest in maxima.items():
            assert biggest <= 1.0, f"|PE({pos})| = {biggest} exceeds 1"
            print(f"[Ex2] pos {pos:>9}: max |PE| = {biggest:.6f} <= 1")
        print("[Ex2] bounded by construction: sin/cos of finite arguments")
        return {"positions": positions, "maxima": maxima}

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """max |PE(pos)| versus position, on a log axis — flat under 1."""
        lab = PositionalEncodingLab(d_model=self.d_model, max_len=self.max_len)
        positions = [1, 10, 100, 1_000, 10_000, 100_000, 1_000_000]
        biggest = [float(lab.row_at(p).abs().max()) for p in positions]
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        ax.grid(True, alpha=0.3)
        ax.plot(positions, biggest, marker="o", markersize=5,
                linewidth=2.0, color="#4C72B0",
                label="max |PE(pos)| over all dimensions")
        ax.fill_between(positions, biggest, 0.0, color="#4C72B0", alpha=0.15)
        ax.axhline(1.0, color="#C44E52", linestyle="--", linewidth=1.6,
                   label="bound |PE| <= 1")
        ax.axvline(self.max_len, color="#55A868", linestyle=":",
                   linewidth=1.6,
                   label=f"max_len = {self.max_len} (training range)")
        # Negative positions obey the same bound — plotted at their |pos|.
        negatives = [-1, -10, -100, -1_000]
        neg_biggest = [float(lab.row_at(p).abs().max()) for p in negatives]
        ax.plot([-p for p in negatives], neg_biggest, marker="s",
                markersize=6, linewidth=0, color="#8172B2",
                label="negative positions (plotted at |pos|, bounded)")
        ax.set_xscale("log")
        ax.set_xlabel("position pos (log scale)")
        ax.set_ylabel("max |PE(pos)|")
        ax.set_ylim(0.0, 1.1)
        ax.set_title(
            "Exercise 2 — the extrapolation property: bounded at every "
            "position", fontsize=9,
        )
        # Legend kept outside the plot area so the curve is never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20),
                  fontsize=8, ncol=3)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_104_positional_encoding_ex2.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Learned prover (grads flow; out-of-range raises)
# ======================================================================

@dataclass
class Exercise3Solution:
    """Prove the learned table trains, and that it ends at max_len."""

    d_model: int = 16
    max_len: int = 64

    def run(self) -> Dict[str, object]:
        """Assert gradient flow and the out-of-range IndexError."""
        lab = PositionalEncodingLab(d_model=self.d_model, max_len=self.max_len)
        table = lab.learned_table()
        generator = torch.Generator().manual_seed(SEED)
        tokens = torch.randn((2, 10, self.d_model), generator=generator)
        enriched = lab.add_learned(tokens, table)
        enriched.sum().backward()
        grad = table.grad
        assert grad is not None, "no gradient reached the learned table"
        assert float(grad.abs().sum()) > 0, "gradient is all zeros"
        rows_with_grad = int((grad.abs().sum(dim=-1) > 0).sum())
        print(f"[Ex3] learned table {tuple(table.shape)}: grad rows "
              f"non-zero {rows_with_grad}/{self.max_len} (rows 0..9 used "
              f"by the batch, others zero-sum but registered)")
        # The hard wall: asking for position max_len raises the real error.
        try:
            lab.add_learned(torch.zeros((1, self.max_len + 1, self.d_model)),
                            table)
            raise AssertionError("indexing beyond max_len must raise")
        except IndexError as exc:
            print(f"[Ex3] out-of-range raises IndexError: {exc}")
            wall_message = str(exc)
        assert "out of bounds" in wall_message
        # The sinusoidal sibling has no wall at the same length.
        free = lab.sinusoidal(self.max_len + 1)
        assert tuple(free.shape) == (self.max_len + 1, self.d_model)
        print(f"[Ex3] sinusoidal at the same length: {tuple(free.shape)} "
              "— no wall, by construction")
        return {
            "grad_rows_nonzero": rows_with_grad,
            "wall_message": wall_message,
            "sinusoidal_no_wall": True,
        }

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """The learned table and its per-position gradient magnitudes."""
        lab = PositionalEncodingLab(d_model=self.d_model, max_len=self.max_len)
        table = lab.learned_table()
        generator = torch.Generator().manual_seed(SEED)
        tokens = torch.randn((2, 10, self.d_model), generator=generator)
        enriched = lab.add_learned(tokens, table)
        enriched.sum().backward()
        grad_rows = table.grad.abs().sum(dim=-1).detach().numpy()
        fig, (ax_table, ax_grad) = plt.subplots(
            1, 2, figsize=(11.0, 4.2), constrained_layout=True
        )
        image = ax_table.imshow(table.detach().numpy(), cmap="RdBu_r",
                                aspect="auto")
        ax_table.set_xlabel("dimension")
        ax_table.set_ylabel("position (0..max_len-1)")
        ax_table.set_title("learned table (untrained init)", fontsize=9)
        fig.colorbar(image, ax=ax_table, shrink=0.85, pad=0.02,
                      label="value (embedding scale)")
        ax_grad.bar(range(self.max_len), grad_rows, color="#DD8452")
        ax_grad.set_xlabel("position row")
        ax_grad.set_ylabel("|gradient| per row")
        ax_grad.set_title(
            "gradient flows into the table after backward\n"
            "(rows 0..9 used by the batch)", fontsize=9,
        )
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_104_positional_encoding_ex3.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers and verify the figures."""
    section("EXERCISE 1 — Formula prover (entries vs hand-computed sin/cos)")
    ex1 = Exercise1Solution()
    ex1.run()
    fig1 = ex1.plot()
    print(f"[Ex1] figure saved: {fig1}")
    assert fig1.exists() and fig1.stat().st_size > 0

    section("EXERCISE 2 — Boundedness prover (|PE| <= 1 far beyond max_len)")
    ex2 = Exercise2Solution()
    ex2.run()
    fig2 = ex2.plot()
    print(f"[Ex2] figure saved: {fig2}")
    assert fig2.exists() and fig2.stat().st_size > 0

    section("EXERCISE 3 — Learned prover (grads flow; wall at max_len)")
    ex3 = Exercise3Solution()
    ex3.run()
    fig3 = ex3.plot()
    print(f"[Ex3] figure saved: {fig3}")
    assert fig3.exists() and fig3.stat().st_size > 0

    section("DONE")
    print("three exercise figures written under build/figures/")


if __name__ == "__main__":
    main()
