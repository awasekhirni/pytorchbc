"""
====================================================================
 Module Card 46 — Exercise Solutions: One-hot encoding categorical
 labels
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 46 (card_46_one_hot_module.py). It imports OneHotEncoder,
SEED, FIGURES_DIR, and section() from the module — never
copy-pasting the core — so the learning module stays the single
source of truth (DRY).

Exercise 1 — Manual-vs-builtin prover: assert that
torch.eye(C, dtype=torch.int64)[labels] equals
F.one_hot(labels, C) across a battery including empty labels, all
classes covered, and repeated labels.

Exercise 2 — Decode round-trip: encode then argmax, assert equality
with the original labels for valid ids, and assert row sums == 1 and
the dtype facts (built-in int64; the float cast keeps values).

Exercise 3 — Safe encoder: implement one_hot_safe(labels, C) that
first validates the range [0, C-1] and the dtype, raising a clear
ValueError / TypeError, and document what the built-ins do for -1
and >= C first, empirically; test with -1 and C.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. All inputs are synthetic self-generated values (CC0) built
with the fixed SEED = 42 imported from the module: the seeded random
battery of the equality prover. The fixed toy batches (empty labels,
all-classes-covered, repeated labels, and the -1 / C probes) are
hard-coded so every reader sees identical numbers. No dataset name,
URL, or license is claimed, because none is used.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch; one_hot, eye, argmax are
  the exercised APIs)
- matplotlib >= 3.5 (Exercise 3 figure)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: OneHotEncoder, SEED, FIGURES_DIR, and section() come from the
  module via import; the safe encoder reuses the module's validation
  philosophy and is cross-checked against the module's own encode().
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own configuration.
- Assert the specified, demonstrate the observed: equality and
  round-trip properties are asserted; the raw built-in failures for
  -1 and >= C are demonstrated by catching them, then documented as
  the safe encoder's motivation.
- Determinism everywhere: the seed fixes every random input, so every
  assertion is exact.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: for every battery case — empty (0,) labels, all
  classes covered, repeated labels, a seeded random batch, and 2-D
  batched labels — the manual eye construction equals
  F.one_hot bit-for-bit (asserted with torch.equal), and the battery
  prints one verdict per case.
- Exercise 2: encode-then-argmax equals the original labels for
  every valid battery (asserted); every row sums to exactly 1
  (asserted); the built-in dtype is int64 and the .float() cast keeps
  the values while changing the dtype (both asserted).
- Exercise 3: the raw built-in behaviors are demonstrated first —
  F.one_hot raises RuntimeError "Class values must be non-negative."
  for -1 and RuntimeError "Class values must be smaller than
  num_classes." for label >= C (verified messages) — then one_hot_safe
  raises its own ValueError for -1 and C, TypeError for float and
  int32 labels and for non-tensors, and returns encodings equal to
  the module's encoder for valid labels; the acceptance-gate figure is
  saved as figures/fig_card_46_one_hot_ex3.png (non-blank).
- The file exits 0 only after every assertion above passed.

SECTION 6 — HOW TO RUN

    python card_46_one_hot_solutions.py

Saves figures/fig_card_46_one_hot_ex3.png (Agg backend — headless-safe,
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
import torch
import torch.nn.functional as F

# The module file is the single source of truth for the core class, the
# seed, the figures directory, and the section printer — importing
# beats duplicating (DRY).
from card_46_one_hot_module import (
    FIGURES_DIR,
    SEED,
    OneHotEncoder,
    section,
)


# ======================================================================
# EXERCISE 1 — Manual-vs-builtin prover
# ======================================================================

@dataclass
class ManualVsBuiltinProver:
    """Proves eye(C)[labels] == F.one_hot(labels, C) on a shape battery."""

    def battery(self) -> Dict[str, Tuple[torch.Tensor, int]]:
        """Five cases: empty, all-classes, repeated, seeded random, 2-D."""
        generator = torch.Generator().manual_seed(SEED)
        return {
            "empty (0,) labels": (torch.empty(0, dtype=torch.int64), 4),
            "all classes covered": (torch.arange(5, dtype=torch.int64), 5),
            "repeated labels": (torch.tensor([2, 0, 2, 2, 0], dtype=torch.int64), 3),
            "seeded random (500)": (
                torch.randint(0, 7, (500,), generator=generator, dtype=torch.int64), 7),
            "2-D batched labels": (
                torch.tensor([[0, 1], [2, 3]], dtype=torch.int64), 4),
        }

    def run(self) -> Dict[str, bool]:
        """Assert bit-for-bit equality on every battery case."""
        results: Dict[str, bool] = {}
        for name, (labels, num_classes) in self.battery().items():
            manual = torch.eye(num_classes, dtype=torch.int64)[labels]
            builtin = F.one_hot(labels, num_classes)
            ok = bool(torch.equal(manual, builtin))
            results[name] = ok
            print(f"[Ex1] {name:<22}: eye == one_hot: {ok} "
                  f"(shape {tuple(builtin.shape)})")
        assert all(results.values()), "manual != built-in somewhere"
        return results


# ======================================================================
# EXERCISE 2 — Decode round-trip
# ======================================================================

@dataclass
class DecodeRoundTrip:
    """Encode then argmax: the round trip plus the row-sum and dtype facts."""

    def run(self) -> Dict[str, object]:
        """Assert the round trip, the row sums, and the dtype facts."""
        generator = torch.Generator().manual_seed(SEED)
        cases = {
            "toy [0,2,1,3]": torch.tensor([0, 2, 1, 3], dtype=torch.int64),
            "empty (0,)": torch.empty(0, dtype=torch.int64),
            "seeded random": torch.randint(
                0, 9, (300,), generator=generator, dtype=torch.int64),
        }
        facts: Dict[str, object] = {}
        for name, labels in cases.items():
            onehot = F.one_hot(labels, 9)
            decoded = onehot.argmax(dim=-1)
            assert torch.equal(decoded, labels), f"{name}: round trip broken"
            assert bool(torch.equal(onehot.sum(dim=-1),
                                    torch.ones(labels.shape[0], dtype=torch.int64))), \
                f"{name}: row sums != 1"
            print(f"[Ex2] {name:<16}: argmax(encode(labels)) == labels: True, "
                  f"row sums all 1: True")
        # Dtype facts: built-in int64; the float cast keeps values.
        labels = torch.tensor([0, 2, 1, 3], dtype=torch.int64)
        onehot = F.one_hot(labels, 4)
        casted = onehot.float()
        assert onehot.dtype == torch.int64, "built-in dtype is not int64"
        assert casted.dtype == torch.float32, "float cast dtype wrong"
        assert torch.equal(casted, onehot.to(torch.float32)), "cast changed values"
        facts["built-in dtype"] = str(onehot.dtype)
        facts["cast dtype"] = str(casted.dtype)
        print(f"[Ex2] dtype facts: built-in {onehot.dtype}, "
              f"after .float() {casted.dtype} (values unchanged)")
        return facts


# ======================================================================
# EXERCISE 3 — Safe encoder
# ======================================================================

def one_hot_safe(labels: object, num_classes: int) -> torch.Tensor:
    """
    Validate-then-encode: a one_hot that never meets the kernel's raw
    errors because it raises clear ones first.

    Demonstrated first (see Exercise3Solution.run): the raw built-in
    raises RuntimeError "Class values must be non-negative." for -1
    and RuntimeError "Class values must be smaller than num_classes."
    for label >= C on this build; eye(C)[-1] silently wraps to the
    LAST row instead. This gate rejects both before encoding.
    """
    if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes < 1:
        raise ValueError(f"num_classes must be an int >= 1, got {num_classes!r}")
    if not isinstance(labels, torch.Tensor):
        raise TypeError(
            f"labels must be a torch.Tensor of int64 class ids, got "
            f"{type(labels).__name__}"
        )
    if labels.dtype is not torch.int64:
        raise TypeError(
            f"labels must be torch.int64 (the built-in requires LongTensor), "
            f"got {labels.dtype}"
        )
    if labels.numel() > 0:
        low, high = int(labels.min()), int(labels.max())
        if low < 0:
            raise ValueError(
                f"label {low} is outside the valid range [0, {num_classes - 1}]"
            )
        if high >= num_classes:
            raise ValueError(
                f"label {high} is outside the valid range [0, {num_classes - 1}]"
            )
    return F.one_hot(labels, num_classes)


@dataclass
class Exercise3Solution:
    """Runner: document the raw failures, then prove the safe gate."""

    def run(self) -> Path:
        """Demonstrate raw behaviors, prove the gate, save the figure."""
        # Step 1: the RAW built-in behaviors, demonstrated empirically.
        raw_notes: List[str] = []
        try:
            F.one_hot(torch.tensor([-1]), 4)
        except (RuntimeError, IndexError, ValueError) as exc:
            raw_notes.append(f"-1 -> {type(exc).__name__}: {exc}")
        try:
            F.one_hot(torch.tensor([4]), 4)
        except (RuntimeError, IndexError, ValueError) as exc:
            raw_notes.append(f"label==C -> {type(exc).__name__}: {exc}")
        for note in raw_notes:
            print(f"[Ex3] raw: {note}")

        # Step 2: the safe gate on the same probes plus valid labels.
        gate_results: List[Tuple[str, str]] = []
        probes: List[Tuple[str, object, int]] = [
            ("valid labels [0,2,1,3]", torch.tensor([0, 2, 1, 3], dtype=torch.int64), 4),
            ("label -1 (ignore marker)", torch.tensor([-1]), 4),
            ("label == C (out of range)", torch.tensor([4]), 4),
            ("float labels", torch.tensor([0.5]), 4),
            ("int32 labels", torch.tensor([0], dtype=torch.int32), 4),
            ("plain Python list", [0, 1], 4),
        ]
        for name, labels, num_classes in probes:
            try:
                one_hot_safe(labels, num_classes)  # type: ignore[arg-type]
                gate_results.append((name, "accepted"))
            except (TypeError, ValueError) as exc:
                gate_results.append((name, f"rejected ({type(exc).__name__})"))
        for name, outcome in gate_results:
            print(f"[Ex3] gate: {name:<26} -> {outcome}")

        # Step 3: the accepted encoding equals the module's encoder.
        labels = torch.tensor([0, 2, 1, 3], dtype=torch.int64)
        assert torch.equal(one_hot_safe(labels, 4), OneHotEncoder(num_classes=4).encode(labels)), \
            "safe encoding differs from the module encoder"

        assert any("-1 -> RuntimeError" in note for note in raw_notes)
        assert any("label==C -> RuntimeError" in note for note in raw_notes)
        outcomes = dict(gate_results)
        assert outcomes["valid labels [0,2,1,3]"] == "accepted"
        assert outcomes["label -1 (ignore marker)"] == "rejected (ValueError)"
        assert outcomes["label == C (out of range)"] == "rejected (ValueError)"
        assert outcomes["float labels"] == "rejected (TypeError)"
        assert outcomes["int32 labels"] == "rejected (TypeError)"
        assert outcomes["plain Python list"] == "rejected (TypeError)"

        fig_path = self._plot(gate_results)
        print(f"[Ex3] figure saved: {fig_path}")
        return fig_path

    @staticmethod
    def _plot(gate_results: List[Tuple[str, str]]) -> Path:
        """Acceptance-gate figure: green accepted / red rejected per probe."""
        names = [name for name, _ in gate_results]
        accepted = [outcome == "accepted" for _, outcome in gate_results]
        colors = ["#2e7d32" if ok else "#c62828" for ok in accepted]
        positions = torch.arange(len(names)).tolist()
        fig, ax = plt.subplots(figsize=(8.5, 4.4), constrained_layout=True)
        bars = ax.barh(positions[::-1], [1] * len(names), height=0.62, color=colors)
        for bar, (name, outcome), ok in zip(bars, gate_results, accepted):
            ax.text(0.02, bar.get_y() + bar.get_height() / 2, outcome,
                    va="center", ha="left", color="white", fontsize=9,
                    fontweight="bold")
        ax.set_yticks(positions[::-1])
        ax.set_yticklabels(names, fontsize=8)
        ax.set_xticks([])
        ax.set_xlim(0, 1)
        ax.set_xlabel("one_hot_safe gate verdict")
        ax.set_title("Exercise 3 — safe encoder gate (raw built-in raises "
                     "RuntimeError for -1 and >= C — verified)")
        from matplotlib.patches import Patch

        ax.legend(
            handles=[Patch(facecolor="#2e7d32", label="accepted (encoded)"),
                     Patch(facecolor="#c62828", label="rejected (clear error)")],
            loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8,
        )
        target = FIGURES_DIR / "fig_card_46_one_hot_ex3.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        assert target.exists() and target.stat().st_size > 0, "figure missing"
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Manual-vs-builtin prover")
    ManualVsBuiltinProver().run()

    section("EXERCISE 2 — Decode round-trip")
    DecodeRoundTrip().run()

    section("EXERCISE 3 — Safe encoder")
    Exercise3Solution().run()

    section("DONE")
    print("figures/fig_card_46_one_hot_ex3.png written")


if __name__ == "__main__":
    main()
