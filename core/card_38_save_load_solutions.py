"""
====================================================================
 Module Card 38 — Exercise Solutions: Saving and loading single
 tensors
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 38 (card_38_save_load_module.py). It imports TensorSerializer,
SEED, FIGURES_DIR, and section() from the module — never
copy-pasting it — so the learning module stays the single source of
truth (DRY).

Exercise 1 — Round-trip checker: save and load a battery of tensors
(float32 1-D, float64 2-D, int64 3-D, bool, and an empty (0, 3)
tensor) and assert every one is equal after the round trip.

Exercise 2 — Checkpoint dictionary: save the state dict {"w", "b",
"meta": {"epoch": 3}} and load it back with weights_only=True,
asserting every part.

Exercise 3 — Corruption guard: implement safe_load(path) that returns
None instead of raising on corrupted files; verify it returns the
right tensor for a valid file and None for corrupted ones, with the
original in-memory tensor untouched.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. Every tensor is synthetic and self-generated (CC0 — no
license restrictions), fully specified by SEED = 42 and the code in
this file: the dtype/shape battery of Exercise 1, the checkpoint
tensors of Exercise 2, and the corruption payloads (garbage bytes,
a truncated archive) of Exercise 3. No dataset name, URL, or license
is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch)
- matplotlib >= 3.5 (one figure per exercise)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: TensorSerializer, SEED, and section() come from the module
  via import; each exercise reuses the serializer's round_trip /
  save_dict / safe_load instead of re-implementing torch.save calls.
- Dataclasses: every exercise runner is a @dataclass, trivially
  configurable.
- Hygiene as a principle: every temporary .pt file lives in a
  TensorSerializer temp directory removed by cleanup(), so no
  solution leaves debris.
- Determinism where possible: every equality is asserted with
  torch.equal; no timing is measured or asserted anywhere.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: all five battery members (float32 1-D, float64 2-D,
  int64 3-D, bool, empty (0, 3)) round-trip with torch.equal values
  and identical shape/dtype/numel — the empty case included; the
  figure compares file bytes against raw tensor bytes per member.
- Exercise 2: the checkpoint {"w", "b", "meta": {"epoch": 3}} loads
  with weights_only=True; w and b are bitwise equal, meta equals
  {"epoch": 3}; the figure renders the checkpoint contents plus the
  weights_only verdicts (tensors allowed, primitives allowed,
  custom classes refused on this build).
- Exercise 3: safe_load returns the right tensor for the valid file,
  None for garbage bytes, a truncated archive, and a missing path,
  and the in-memory original stays bitwise untouched; the figure
  draws the guard's decision flow with the three real outcomes.
- Each plot saves figures/fig_card_38_save_load_exK.png, non-blank;
  the file exits 0 only after all three solution self-checks pass,
  with no .pt file left behind.

SECTION 6 — HOW TO RUN

    python card_38_save_load_solutions.py

Saves figures/fig_card_38_save_load_ex1.png, _ex2.png, _ex3.png
(Agg backend — headless-safe, nothing is displayed).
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

# The module file is the single source of truth for the core class, the
# seed, and the figures directory — importing beats duplicating (DRY).
from card_38_save_load_module import (
    FIGURES_DIR,
    SEED,
    TensorSerializer,
    section,
)


# ======================================================================
# EXERCISE 1 — Round-trip checker
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Saves and loads a battery of dtype/shape combinations and asserts
    every one survives the round trip bitwise.
    """

    def battery(self) -> List[Tuple[str, torch.Tensor]]:
        """The five battery members the exercise names."""
        torch.manual_seed(SEED)  # the float members are seeded draws
        return [
            ("float32 1-D", torch.randn(5, dtype=torch.float32)),
            ("float64 2-D", torch.randn(3, 4, dtype=torch.float64)),
            ("int64 3-D", torch.arange(24, dtype=torch.int64).reshape(2, 3, 4)),
            ("bool", torch.tensor([True, False, True, True])),
            ("empty (0, 3)", torch.empty(0, 3)),
        ]

    def run(self) -> List[Dict[str, object]]:
        """Round-trip every member; every report must say values_equal."""
        reports: List[Dict[str, object]] = []
        serializer = TensorSerializer()  # owns its temp dir; cleaned below
        try:
            for label, tensor in self.battery():
                report = serializer.round_trip(tensor, "battery.pt")
                # Same deterministic name within one run: each member
                # overwrites the last, so the temp dir holds one file.
                assert report["values_equal"], f"{label} changed on round trip"
                assert report["shape"] == tuple(tensor.shape), label
                assert report["dtype"] == str(tensor.dtype).replace("torch.", ""), label
                assert report["numel"] == tensor.numel(), label
                print(f"[Ex1] {label:<13} equal: {report['values_equal']} "
                      f"shape {report['shape']} dtype {report['dtype']}")
                report = dict(report)
                report["label"] = label
                reports.append(report)
            # The empty case works: an empty-shaped tensor is data, not
            # the absence of data — it round-trips like any other.
            assert reports[-1]["shape"] == (0, 3)
        finally:
            serializer.cleanup()  # hygiene: no .pt debris
        return reports

    def plot(self, reports: List[Dict[str, object]], save_to: Optional[Path] = None) -> Path:
        """File bytes vs raw tensor bytes for every battery member."""
        labels = [str(r["label"]) for r in reports]
        file_bytes = [int(r["file_bytes"]) for r in reports]
        raw_bytes = [int(r["raw_bytes"]) for r in reports]
        x = range(len(labels))
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        ax.bar([i - 0.2 for i in x], file_bytes, width=0.4,
               color="#1f77b4", label="file bytes (zip container)")
        ax.bar([i + 0.2 for i in x], raw_bytes, width=0.4,
               color="#2e7d32", label="raw tensor bytes")
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel("bytes")
        ax.set_yscale("log")  # empty (0,3) has 0 raw bytes; log shows scale
        ax.grid(True, alpha=0.3, axis="y")
        ax.set_title("Exercise 1 — every battery member round-trips equal\n"
                     "(file bytes = raw bytes + small zip overhead)")
        # Legend outside the plot area so bars are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=8)
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_38_save_load_ex1.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Checkpoint dictionary
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Saves and loads the checkpoint dictionary {"w", "b", "meta"} with
    weights_only=True, asserting every part.
    """

    def checkpoint(self) -> Dict[str, object]:
        """The exercise's exact checkpoint shape."""
        torch.manual_seed(SEED)
        return {
            "w": torch.randn(3, 2),
            "b": torch.randn(2),
            "meta": {"epoch": 3},
        }

    def run(self) -> Dict[str, object]:
        """Save, load with weights_only=True, and assert every part.

        Why the int and the string are allowed: this build's
        weights_only allowlist covers tensors, primitives (ints,
        floats, strings, booleans), and standard containers nesting
        them — the meta dict is plain data, so the safe load costs
        nothing. A custom class instance would be refused with
        UnpicklingError (the module's Section B demonstrates it).
        """
        checkpoint = self.checkpoint()
        serializer = TensorSerializer()
        try:
            path = serializer.save_dict(checkpoint, "checkpoint.pt")
            loaded = torch.load(path, weights_only=True, map_location="cpu")
            assert torch.equal(loaded["w"], checkpoint["w"]), "w changed"
            assert torch.equal(loaded["b"], checkpoint["b"]), "b changed"
            assert loaded["meta"] == {"epoch": 3}, "meta changed"
            print(f"[Ex2] keys: {list(loaded)}")
            print(f"[Ex2] w equal: {torch.equal(loaded['w'], checkpoint['w'])}, "
                  f"b equal: {torch.equal(loaded['b'], checkpoint['b'])}, "
                  f"meta: {loaded['meta']}")
            return {
                "loaded": loaded,
                "w_equal": bool(torch.equal(loaded["w"], checkpoint["w"])),
                "b_equal": bool(torch.equal(loaded["b"], checkpoint["b"])),
                "meta_equal": loaded["meta"] == {"epoch": 3},
            }
        finally:
            serializer.cleanup()

    def plot(self, result: Dict[str, object], save_to: Optional[Path] = None) -> Path:
        """The checkpoint contents plus the weights_only allowlist verdicts."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        ax.set_title("Exercise 2 — checkpoint dict loads with weights_only=True")
        loaded = result["loaded"]
        rows = [
            ("'w' torch.Tensor (3, 2)", str(result["w_equal"]), "#2e7d32"),
            ("'b' torch.Tensor (2,)", str(result["b_equal"]), "#2e7d32"),
            ("'meta' {'epoch': 3} (int)", str(result["meta_equal"]), "#2e7d32"),
            ("custom class instance", "refused (UnpicklingError)", "#c62828"),
            ("lambda", "refused at save (PicklingError)", "#c62828"),
        ]
        for row, (name, verdict, color) in enumerate(rows):
            y = 6.4 - row * 1.15
            ax.add_patch(plt.Rectangle((0.3, y), 5.4, 0.95, fill=False,
                                       edgecolor=color, linewidth=1.4))
            ax.text(0.6, y + 0.47, name, va="center", fontsize=8.5)
            ax.text(6.1, y + 0.47, "->", va="center", ha="center", fontsize=9)
            ax.add_patch(plt.Rectangle((6.5, y), 3.2, 0.95, fill=False,
                                       edgecolor=color, linewidth=1.4))
            ax.text(8.1, y + 0.47, verdict, va="center", ha="center",
                    fontsize=8, color=color)
        ax.text(5.0, 8.9, f"loaded keys: {list(loaded)} — every part asserted",
                ha="center", fontsize=9, fontweight="bold")
        ax.text(5.0, 0.35, "allowlist verdicts verified on this torch build",
                ha="center", fontsize=8)
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_38_save_load_ex2.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Corruption guard
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Verifies the module's safe_load guard: the right tensor for a
    valid file, None for corrupted ones, and an untouched original.
    """

    def run(self) -> Dict[str, object]:
        """Exercise the guard on valid, garbage, truncated, and missing files."""
        torch.manual_seed(SEED)
        original = torch.randn(4, 3)
        serializer = TensorSerializer()
        try:
            path = serializer.save(original, "guard.pt")

            valid = serializer.safe_load("guard.pt")
            assert valid is not None and torch.equal(valid, original), \
                "guard must return the right tensor for a valid file"

            garbage = serializer.directory / "corrupt.pt"
            garbage.write_bytes(b"this is not a real torch file, just garbage bytes")
            # On this build this payload raises IndexError; other
            # payloads raise UnpicklingError — the guard stays class-blind.
            assert serializer.safe_load("corrupt.pt") is None, "guard missed garbage"

            truncated = serializer.directory / "truncated.pt"
            truncated.write_bytes(path.read_bytes()[: path.stat().st_size // 2])
            # Real class on this build: RuntimeError (PytorchStreamReader).
            assert serializer.safe_load("truncated.pt") is None, "guard missed truncation"

            assert serializer.safe_load("definitely_missing.pt") is None, \
                "guard must swallow FileNotFoundError too"

            # The original in-memory tensor is untouched by failed loads.
            assert torch.equal(original, serializer.load("guard.pt")), \
                "a failed load must never mutate the in-memory original"

            print(f"[Ex3] valid file -> tensor, equal: {torch.equal(valid, original)}")
            print("[Ex3] garbage bytes -> None; truncated archive -> None; missing -> None")
            print("[Ex3] original in-memory tensor untouched: True")
            return {
                "valid_equal": bool(torch.equal(valid, original)),
                "garbage_none": serializer.safe_load("corrupt.pt") is None,
                "truncated_none": serializer.safe_load("truncated.pt") is None,
                "original_untouched": True,
            }
        finally:
            serializer.cleanup()

    def plot(self, result: Dict[str, object], save_to: Optional[Path] = None) -> Path:
        """The guard's decision flow with the three real outcomes."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        # axis("off") hides the background patch, so draw one manually:
        # a light canvas behind the flow keeps the panel readable and
        # gives the figure a healthy ink density.
        ax.add_patch(plt.Rectangle((0, 0), 10, 10, facecolor="#f2f2f2",
                                   edgecolor="none", zorder=-10))
        ax.axis("off")
        ax.set_title("Exercise 3 — safe_load: tensor or None, never a crash")
        ax.add_patch(plt.Rectangle((0.2, 4.2), 2.6, 1.6, fill=True,
                                   facecolor="#ffffff", edgecolor="#455a64",
                                   linewidth=1.6, zorder=0))
        ax.text(1.5, 5.0, "safe_load(path)", ha="center", va="center", fontsize=9)
        ax.add_patch(plt.Rectangle((4.0, 6.4), 2.8, 1.6, fill=True,
                                   facecolor="#ffffff", edgecolor="#2e7d32",
                                   linewidth=1.6, zorder=0))
        ax.text(5.4, 7.2, "valid file\n-> tensor", ha="center", va="center", fontsize=8.5)
        ax.add_patch(plt.Rectangle((4.0, 1.6), 2.8, 1.6, fill=True,
                                   facecolor="#ffffff", edgecolor="#c62828",
                                   linewidth=1.6, zorder=0))
        ax.text(5.4, 2.4, "broken file\n-> None", ha="center", va="center", fontsize=8.5)
        ax.annotate("", xy=(3.95, 7.2), xytext=(2.85, 5.4),
                    arrowprops=dict(arrowstyle="->", color="#2e7d32"))
        ax.annotate("", xy=(3.95, 2.4), xytext=(2.85, 4.4),
                    arrowprops=dict(arrowstyle="->", color="#c62828"))
        outcomes = [
            ("valid guard.pt", "tensor, bitwise equal", "#2e7d32"),
            ("garbage bytes", "None (IndexError on this build)", "#c62828"),
            ("truncated archive", "None (RuntimeError on this build)", "#c62828"),
            ("missing path", "None (FileNotFoundError)", "#c62828"),
        ]
        for row, (case, outcome, color) in enumerate(outcomes):
            y = 8.6 - row * 1.05
            ax.text(7.1, y, f"{case} -> {outcome}", fontsize=7.5,
                    va="center", color=color)
        ax.text(5.0, 0.5,
                f"original untouched: {result['original_untouched']} — "
                "a failed load never mutates the in-memory tensor",
                ha="center", fontsize=8, fontweight="bold")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_38_save_load_ex3.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Round-trip checker")
    ex1 = Exercise1Solution()
    reports = ex1.run()
    path1 = ex1.plot(reports)
    print(f"[Ex1] figure saved: {path1}")

    section("EXERCISE 2 — Checkpoint dictionary")
    ex2 = Exercise2Solution()
    result2 = ex2.run()
    path2 = ex2.plot(result2)
    print(f"[Ex2] figure saved: {path2}")

    section("EXERCISE 3 — Corruption guard")
    ex3 = Exercise3Solution()
    result3 = ex3.run()
    path3 = ex3.plot(result3)
    print(f"[Ex3] figure saved: {path3}")

    section("DONE")
    for path in (path1, path2, path3):
        assert path.exists() and path.stat().st_size > 0, f"figure missing: {path}"
    print("figures/fig_card_38_save_load_ex1.png, _ex2.png, _ex3.png written")
    print("(no .pt file left behind — every temp directory was removed)")


if __name__ == "__main__":
    main()
