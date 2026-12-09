"""
====================================================================
 Module Card 07 — Exercise Solutions: Inspect tensor attributes
 (shape, dtype, device)
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 07 (card_07_tensor_attributes_module.py). It imports
TensorInspector, SEED, FIGURES_DIR, and section() from the module —
never copy-pasting the core implementation — so the learning module
stays the single source of truth (DRY).

Exercise 1 — A forward() precondition helper: write assert_compatible
(a, b, same_dtype=True, same_device=True) that raises a TypeError
naming the first mismatch, and demonstrate it catching a device
mismatch.

Exercise 2 — Stride arithmetic by hand: compute the flat storage
offset of element (i, j) from the strides of a tensor and its
transpose, and verify both against the tensors themselves.

Exercise 3 — Batch summarizer: given a dict of named tensors of
mixed shapes and dtypes, render a metadata table, flag the
non-contiguous and degenerate rows, and return the report.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. All inputs are self-generated synthetic tensors (CC0): a
deterministic 3x4 arange grid and its transpose for the stride
arithmetic, a CPU tensor and a meta-device tensor for the device
mismatch demo (meta carries metadata only — a second warehouse
without needing CUDA), and a dictionary of six mixed tensors for the
batch summarizer, whose random entries are built from
torch.Generator().manual_seed(SEED) with SEED = 42 imported from the
module. Every value is identical on every run. No dataset name, URL,
or license is claimed, because none is used.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch)
- matplotlib >= 3.5 (Exercise 2 and Exercise 3 figures)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: TensorInspector, SEED, FIGURES_DIR, and section() come from
  the module via import; every metadata read in these exercises goes
  through inspect() — the single source — instead of re-reading
  attributes ad hoc.
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own configuration and inspectable at a glance.
- Dependency injection: assert_compatible takes the tensors it checks
  as arguments, so the same helper serves forward() methods and tests
  without touching module state.
- Determinism where possible, honest labels where not: every expected
  value in the assertions is a literal; there is no stochastic output
  anywhere in this file, so nothing needs an indicative label.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: assert_compatible(a, a) passes; a float32-versus-float64
  pair raises TypeError naming both dtypes; a cpu-versus-meta pair
  raises TypeError naming both devices (structured comparison —
  a.device == b.device — never strings); same_dtype=False skips the
  dtype check; saves figures/fig_card_07_tensor_attributes_ex1.png,
  non-blank.
- Exercise 2: for t = arange(12).reshape(3, 4) and t.t(): the storage
  offset of t[1, 2] is 1*4 + 2*1 = 6 and t.flatten()[6] equals t[1,
  2]; the storage offset of t.t()[1, 2] is 1*1 + 2*4 = 9, and because
  the transpose shares storage, t.flatten()[9] equals t.t()[1, 2]
  while the LOGICAL flat index of t.t()[1, 2] is 5; saves
  figures/fig_card_07_tensor_attributes_ex2.png, non-blank.
- Exercise 3: the summarizer returns one report row per named tensor
  (name, shape, dtype, device, contiguous, numel, bytes, flags); the
  transposed-view row is flagged "non-contiguous", the 0-dim row
  "0-dim scalar", the zero-size row "zero-size"; saves
  figures/fig_card_07_tensor_attributes_ex3.png, non-blank.
- The file exits 0 only after every assertion above has passed.

SECTION 6 — HOW TO RUN

    python card_07_tensor_attributes_solutions.py

Saves figures/fig_card_07_tensor_attributes_ex1.png, _ex2.png and
_ex3.png (Agg backend — headless-safe, nothing is displayed). Works
offline on CPU-only and GPU hosts alike.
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

# The module file is the single source of truth for the core class,
# the seed, the figures directory, and the section printer.
from card_07_tensor_attributes_module import (
    FIGURES_DIR,
    SEED,
    TensorInspector,
    section,
)


def _save(fig: "plt.Figure", target: Path) -> Path:
    """Save a figure to `target` and close it (headless hygiene)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return target


# ======================================================================
# EXERCISE 1 — A forward() precondition helper
# ======================================================================

@dataclass
class ForwardPreconditions:
    """
    The forward() door check: shape, dtype, and device compatibility.

    assert_compatible raises a TypeError naming the FIRST mismatch it
    finds, so the error message points at the actual problem instead
    of a downstream crash site three layers away.
    """

    @staticmethod
    def assert_compatible(
        a: torch.Tensor,
        b: torch.Tensor,
        same_dtype: bool = True,
        same_device: bool = True,
    ) -> None:
        """
        Check that two tensors can legally interact in a forward pass.

        Parameters
        ----------
        a, b : torch.Tensor
            The tensors about to interact (input vs weight, for
            example).
        same_dtype : bool, optional
            Require a.dtype == b.dtype (default True).
        same_device : bool, optional
            Require a.device == b.device (default True), compared
            structurally — never with strings, per the card's note.

        Raises
        ------
        TypeError
            If either argument is not a tensor, or the first enabled
            check fails. The message names both sides of the mismatch.
        """
        if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
            raise TypeError(
                "assert_compatible requires two torch.Tensors, got "
                f"{type(a).__name__} and {type(b).__name__}"
            )
        if same_dtype and a.dtype != b.dtype:
            raise TypeError(
                f"dtype mismatch: {a.dtype} vs {b.dtype} — cast one side "
                "explicitly instead of relying on silent promotion"
            )
        # Structured comparison: handles cpu, cuda:0, mps, meta, ...
        # A string comparison like a.device == 'cpu' is always False.
        if same_device and a.device != b.device:
            raise TypeError(
                f"device mismatch: {a.device} vs {b.device} — compare with "
                "x.device == y.device and move one tensor to match"
            )


@dataclass
class Exercise1Solution:
    """Runner for Exercise 1: demonstrate every branch of the door check."""

    def run(self) -> Dict[str, str]:
        """Exercise the passing branch and both catching branches."""
        cpu = torch.zeros(2, 2)                       # cpu, float32
        cpu64 = torch.zeros(2, 2, dtype=torch.float64)  # cpu, float64
        # The meta device carries metadata only: a second warehouse for
        # the device-mismatch demo without needing CUDA on this host.
        meta = torch.zeros(2, 2, device="meta")

        outcomes: Dict[str, str] = {}

        # Branch 1: identical tensors pass silently.
        ForwardPreconditions.assert_compatible(cpu, cpu)
        outcomes["identical pair"] = "passed (no error)"

        # Branch 2: dtype mismatch, caught and named.
        try:
            ForwardPreconditions.assert_compatible(cpu, cpu64)
            outcomes["dtype mismatch"] = "no error (WRONG)"  # pragma: no cover
        except TypeError as exc:
            outcomes["dtype mismatch"] = f"caught TypeError: {exc}"

        # Branch 3: device mismatch (cpu vs meta), caught and named.
        try:
            ForwardPreconditions.assert_compatible(cpu, meta)
            outcomes["device mismatch"] = "no error (WRONG)"  # pragma: no cover
        except TypeError as exc:
            outcomes["device mismatch"] = f"caught TypeError: {exc}"

        # Branch 4: downgrading the requirement skips the dtype check.
        ForwardPreconditions.assert_compatible(cpu, cpu64, same_dtype=False)
        outcomes["dtype check off"] = "passed (same_dtype=False skips it)"

        for label, result in outcomes.items():
            print(f"[Ex1] {label:<18} -> {result}")

        # The deterministic branches must hold on every machine.
        assert outcomes["identical pair"] == "passed (no error)"
        assert "dtype mismatch" in outcomes["dtype mismatch"]
        assert "device mismatch" in outcomes["device mismatch"]

        fig_path = self.plot(outcomes)
        assert fig_path.exists() and fig_path.stat().st_size > 0
        return outcomes

    def plot(self, outcomes: Dict[str, str], save_to: Optional[Path] = None) -> Path:
        """Render the four branch outcomes as a labelled status board."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        labels = list(outcomes)
        colors = [
            "#c62828" if "caught" in outcomes[k] else "#2e7d32"
            for k in labels
        ]
        ax.barh(range(len(labels)), [1] * len(labels), color=colors)
        for y, key in enumerate(labels):
            verdict = "RAISES (good)" if "caught" in outcomes[key] else "passes"
            ax.text(
                0.02, y, f"{key}: {verdict}", va="center", fontsize=9,
                color="white", fontweight="bold",
            )
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels([])
        ax.set_xlim(0, 1)
        ax.set_xticks([])
        ax.set_title("Exercise 1 — assert_compatible: four branches, four verdicts")
        ax.invert_yaxis()
        # Legend outside the plot area so the board is never covered.
        from matplotlib.patches import Patch

        ax.legend(
            handles=[
                Patch(color="#2e7d32", label="passes"),
                Patch(color="#c62828", label="raises TypeError (caught)"),
            ],
            loc="upper center", bbox_to_anchor=(0.5, -0.06), fontsize=8,
        )
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_07_tensor_attributes_ex1.png"
        )
        return _save(fig, target)


# ======================================================================
# EXERCISE 2 — Stride arithmetic by hand
# ======================================================================

@dataclass
class StrideArithmetic:
    """
    Flat storage offsets computed BY HAND from the strides, then
    verified against the tensors themselves.

    Attributes
    ----------
    rows, cols : int
        Shape of the base grid (contiguous, so the base's own flat
        index equals its storage offset).
    i, j : int
        The element whose storage slot both layouts are asked to name.
    """

    rows: int = 3
    cols: int = 4
    i: int = 1
    j: int = 2

    def base(self) -> torch.Tensor:
        """The contiguous base grid t = arange(12).reshape(3, 4)."""
        return torch.arange(
            self.rows * self.cols, dtype=torch.float32
        ).reshape(self.rows, self.cols)

    def storage_offset(self, tensor: torch.Tensor, i: int, j: int) -> int:
        """The by-hand formula: offset = i * stride(0) + j * stride(1)."""
        return i * tensor.stride(0) + j * tensor.stride(1)


@dataclass
class Exercise2Solution:
    """Runner for Exercise 2: compute, verify, and draw both offsets."""

    def run(self) -> Dict[str, int]:
        """Compute both storage offsets by hand and verify each one."""
        demo = StrideArithmetic()
        t = demo.base()
        tt = t.t()  # non-contiguous view sharing t's storage

        # Layout 1: the contiguous base. Storage offset == logical flat
        # index, which is exactly what contiguity means.
        offset_t = demo.storage_offset(t, demo.i, demo.j)   # 1*4 + 2*1 = 6
        assert offset_t == 6, "t[1, 2] must live at storage slot 6"
        assert t.flatten()[offset_t].item() == t[demo.i, demo.j].item(), \
            "the by-hand offset must land on the element itself"

        # Layout 2: the transposed view. Same shelf, different aisle
        # map: the same logical element sits at a DIFFERENT slot.
        offset_tt = demo.storage_offset(tt, demo.i, demo.j)  # 1*1 + 2*4 = 9
        assert offset_tt == 9, "t.t()[1, 2] must live at storage slot 9"
        assert t.flatten()[offset_tt].item() == tt[demo.i, demo.j].item(), \
            "the transpose reads the base's storage, so slot 9 holds t.t()[1, 2]"

        # And the logical index within the VIEW differs from the storage
        # slot — the whole point of strides.
        logical_tt = demo.i * tt.shape[1] + demo.j  # 1*3 + 2 = 5
        assert tt.flatten()[logical_tt].item() == tt[demo.i, demo.j].item()

        print(f"[Ex2] t strides {t.stride()} -> t[1, 2] storage offset = "
              f"{demo.i}*{t.stride(0)} + {demo.j}*{t.stride(1)} = {offset_t}")
        print(f"[Ex2] verified: t.flatten()[{offset_t}] = "
              f"{t.flatten()[offset_t].item():g} equals t[1, 2] = "
              f"{t[demo.i, demo.j].item():g}")
        print(f"[Ex2] t.t() strides {tt.stride()} -> t.t()[1, 2] storage "
              f"offset = {demo.i}*{tt.stride(0)} + {demo.j}*{tt.stride(1)} = {offset_tt}")
        print(f"[Ex2] verified: t.flatten()[{offset_tt}] = "
              f"{t.flatten()[offset_tt].item():g} equals t.t()[1, 2] = "
              f"{tt[demo.i, demo.j].item():g} (shared storage)")
        print(f"[Ex2] logical index of t.t()[1, 2] within the view: "
              f"{logical_tt} — different from the storage slot {offset_tt}")

        fig_path = self.plot(demo, t, offset_t, offset_tt)
        assert fig_path.exists() and fig_path.stat().st_size > 0
        return {
            "offset_t": offset_t,
            "offset_tt": offset_tt,
            "logical_tt": logical_tt,
        }

    def plot(
        self,
        demo: StrideArithmetic,
        t: torch.Tensor,
        offset_t: int,
        offset_tt: int,
        save_to: Optional[Path] = None,
    ) -> Path:
        """Draw the one shared storage shelf with both marked slots."""
        fig, ax = plt.subplots(figsize=(7.5, 3.6), constrained_layout=True)
        values = t.flatten().tolist()
        n = len(values)
        for slot in range(n):
            is_t = slot == offset_t
            is_tt = slot == offset_tt
            color = "#6a1b9a" if is_tt else ("#c62828" if is_t else "#bbdefb")
            ax.add_patch(
                plt.Rectangle(
                    (slot * 1.05, 0.4), 1.0, 1.0, facecolor=color,
                    edgecolor="#455a64", linewidth=0.8,
                )
            )
            ax.text(
                slot * 1.05 + 0.5, 0.9, str(values[slot]), ha="center",
                va="center", fontsize=9,
            )
            if is_t:
                ax.text(slot * 1.05 + 0.5, 1.65, "t[1,2]\nslot 6",
                        ha="center", va="bottom", fontsize=7.5, color="#c62828")
            if is_tt:
                ax.text(slot * 1.05 + 0.5, -0.25, "t.t()[1,2]\nslot 9",
                        ha="center", va="top", fontsize=7.5, color="#6a1b9a")
        ax.text(0.0, -1.15,
                f"one shared storage of {n} floats (numel {t.numel()} x 4 bytes "
                f"= {t.numel() * 4} bytes):\nstrides {t.stride()} vs "
                f"{t.t().stride()} place the same element at different slots",
                fontsize=8)
        ax.set_xlim(-0.2, n * 1.05 + 0.2)
        ax.set_ylim(-1.7, 2.6)
        ax.axis("off")
        ax.set_title("Exercise 2 — by-hand stride arithmetic on one storage shelf")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_07_tensor_attributes_ex2.png"
        )
        return _save(fig, target)


# ======================================================================
# EXERCISE 3 — Batch summarizer
# ======================================================================

@dataclass
class BatchSummarizer:
    """
    One row per named tensor: metadata from inspect() plus flags for
    the odd ones — non-contiguous, 0-dim, zero-size.

    Attributes
    ----------
    inspector : TensorInspector
        The module's single metadata source (DRY); injectable for
        tests.
    """

    inspector: TensorInspector = field(default_factory=TensorInspector)

    def tensors(self) -> Dict[str, torch.Tensor]:
        """
        The toy batch: six named tensors of mixed shapes, dtypes, and
        layouts, built deterministically from SEED where random.
        """
        generator = torch.Generator().manual_seed(SEED)
        return {
            "features": torch.randn((8, 16), generator=generator),
            "labels": torch.randint(0, 3, (8,), generator=generator),
            "padding_mask": torch.ones((8, 16), dtype=torch.bool),
            "score": torch.tensor(0.75),  # 0-dim scalar: the odd one
            "empty_batch": torch.zeros((0, 16)),  # zero-size: degenerate
            "transposed_view": torch.randn((16, 8), generator=generator).t(),
        }

    def flags_for(self, tensor: torch.Tensor) -> List[str]:
        """The odd-one-out rules: non-contiguous, 0-dim, zero-size."""
        flags: List[str] = []
        if not tensor.is_contiguous():
            flags.append("non-contiguous")
        if tensor.dim() == 0:
            flags.append("0-dim scalar")
        if tensor.numel() == 0:
            flags.append("zero-size")
        return flags

    def report(self) -> Dict[str, Dict[str, object]]:
        """One inspect() row per name, with a 'flags' entry added."""
        report: Dict[str, Dict[str, object]] = {}
        for name, tensor in self.tensors().items():
            row = self.inspector.inspect(tensor)
            row["flags"] = self.flags_for(tensor)
            report[name] = row
        return report


@dataclass
class Exercise3Solution:
    """Runner for Exercise 3: summarize, flag, and tabulate the batch."""

    def run(self) -> Dict[str, Dict[str, object]]:
        """Build the report, assert the flags, print and plot it."""
        summarizer = BatchSummarizer()
        report = summarizer.report()

        # The odd rows must be flagged — this is the whole exercise.
        assert report["transposed_view"]["flags"] == ["non-contiguous"]
        assert report["score"]["flags"] == ["0-dim scalar"]
        assert report["empty_batch"]["flags"] == ["zero-size"]
        assert report["features"]["flags"] == []
        assert report["padding_mask"]["dtype"] == "torch.bool"
        assert report["features"]["total_bytes"] == 8 * 16 * 4

        print(f"[Ex3] batch summary ({len(report)} named tensors):")
        for name, row in report.items():
            flag_text = ", ".join(row["flags"]) if row["flags"] else "ok"  # type: ignore[union-attr]
            print(
                f"        {name:<16} shape={row['shape']!s:<8} "
                f"dtype={row['dtype']!s:<15} contiguous={row['contiguous']!s:<5} "
                f"bytes={row['total_bytes']:>4}  flags: {flag_text}"
            )

        fig_path = self.plot(report)
        assert fig_path.exists() and fig_path.stat().st_size > 0
        return report

    def plot(
        self,
        report: Dict[str, Dict[str, object]],
        save_to: Optional[Path] = None,
    ) -> Path:
        """Render the summary table, flagging odd rows in red."""
        fig, ax = plt.subplots(figsize=(9.5, 4.4), constrained_layout=True)
        headers = ["name", "shape", "dtype", "device", "contiguous",
                   "numel", "bytes", "flags"]
        cell_text = []
        cell_colors = []
        for name, row in report.items():
            flags = row["flags"]
            flag_text = ", ".join(flags) if flags else "ok"
            cell_text.append([
                name, str(row["shape"]), str(row["dtype"]),
                str(row["device"]), str(row["contiguous"]),
                str(row["numel"]), str(row["total_bytes"]), flag_text,
            ])
            # Odd rows get a warning tint so the eye finds them first.
            cell_colors.append(["#ffebee"] * len(headers) if flags
                               else ["#ffffff"] * len(headers))
        table = ax.table(
            cellText=cell_text, cellColours=cell_colors,
            colLabels=headers, colWidths=[0.17, 0.10, 0.15, 0.08, 0.13,
                                          0.08, 0.08, 0.21],
            cellLoc="left", loc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7.5)
        table.scale(1.0, 1.6)
        ax.axis("off")
        ax.set_title(
            "Exercise 3 — batch summarizer: flagged rows = non-contiguous / "
            "0-dim / zero-size"
        )
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_07_tensor_attributes_ex3.png"
        )
        return _save(fig, target)


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — A forward() precondition helper")
    Exercise1Solution().run()

    section("EXERCISE 2 — Stride arithmetic by hand")
    Exercise2Solution().run()

    section("EXERCISE 3 — Batch summarizer")
    Exercise3Solution().run()

    section("DONE")
    print("figures/fig_card_07_tensor_attributes_ex1.png, _ex2.png and "
          "_ex3.png written")


if __name__ == "__main__":
    main()
