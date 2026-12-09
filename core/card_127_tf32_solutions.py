"""
====================================================================
 Module Card 127 — Exercise Solutions: Enabling TensorFloat-32
 (TF32) on Ampere+ GPUs
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 127 (card_127_tf32_module.py). It imports the core class
TF32Lab, the mask function mask_tf32_precision, SEED, FIGURES_DIR
and section() from the module — never duplicating the core (DRY).
Every assertion below was verified empirically on this torch
2.15.0+cpu build; hardware speedup claims stay narrated and are
never measured.

Exercise 1 — API prover: verify the precision-knob surface —
set_float32_matmul_precision round-trips for each accepted string,
and the real behavior of bad arguments.

Exercise 2 — Simulation prover: quantize fp32 operands to 10
mantissa bits with the int32 bit-mask, assert the masked-matmul
relative error stays within the verified bound, and assert
small-but-normal values survive the mask.

Exercise 3 — Bit-layout prover: derive each format's mantissa-bit
count from its machine epsilon and assert the three-way table
matches — fp32 23, bf16 7, fp16 10, TF32 10 with 8 exponent bits.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no dataset exists or is needed (the
card's input_dataset field says so). All inputs are self-generated
synthetic values (CC0): seeded matrix pairs from the module's
per-trial generators and constant probe tensors. No dataset name,
URL, or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card is a torch.backends precision-knob card)
- matplotlib >= 3.5 (one figure per exercise; Agg backend)
- Standard library otherwise: dataclasses, math, pathlib, typing,
  warnings.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the bit-mask and the trial loop come from the module via
  import; each solution verifies, it never re-implements.
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own configuration.
- Leave no trace: every global-flag mutation restores the initial
  value in a finally block.
- Assert what is deterministic: every round-trip, error bound, and
  bit count below is deterministic and asserted; hardware speedups
  are narrated and never measured or asserted.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: asserts each of 'highest', 'high', 'medium'
  round-trips through get_float32_matmul_precision; asserts the
  invalid string 'turbo' emits a UserWarning, does NOT raise on
  this build, and leaves the setting unchanged; asserts a
  non-string argument raises RuntimeError; restores the initial
  setting. Saves figures/fig_card_127_tf32_ex1.png.
- Exercise 2: asserts the masked-matmul relative error over 12
  seeded trials stays within the verified bound (worst ~7.8e-4 at
  size 64, bound 2e-3), that the error is nonzero (precision is
  genuinely spent), and that small-but-normal values (1e-30,
  1e-20, 2**-100) survive the mask nonzero with ratios within
  [0.5, 2]. Saves figures/fig_card_127_tf32_ex2.png.
- Exercise 3: asserts the mantissa-bit counts derived from eps
  (fp32 23, bf16 7, fp16 10, TF32 10), the exponent-bit counts
  (8, 8, 5, 8), the 19-bit total for TF32, TF32 eps == fp16 eps,
  and TF32's standalone max within 0.1 percent of fp32's. Saves
  figures/fig_card_127_tf32_ex3.png.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_127_tf32_solutions.py

Saves figures/fig_card_127_tf32_ex1.png, _ex2.png and _ex3.png
(Agg backend — headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never screen
import matplotlib.pyplot as plt

import torch

# The module file is the single source of truth for the core class,
# the bit-mask, the seed, the figures directory, and the printer.
from card_127_tf32_module import (
    FIGURES_DIR,
    SEED,
    PRECISION_STRINGS,
    TF32Lab,
    mask_tf32_precision,
    section,
)


# ======================================================================
# EXERCISE 1 — API PROVER
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Verify the precision-knob surface: the three accepted strings
    round-trip, bad arguments behave as observed on this build, and
    the initial setting is restored afterwards.
    """

    def run(self) -> Dict[str, object]:
        """Exercise the knob and assert every verified behavior."""
        initial = torch.get_float32_matmul_precision()
        try:
            # Round-trips for every accepted string (verified).
            roundtrips: Dict[str, bool] = {}
            for level in PRECISION_STRINGS:
                torch.set_float32_matmul_precision(level)
                roundtrips[level] = (
                    torch.get_float32_matmul_precision() == level
                )
            assert all(roundtrips.values()), roundtrips
            # The interaction observed on this build: 'high' flips the
            # matmul flag True, 'highest' restores False.
            torch.set_float32_matmul_precision("high")
            flag_on_high = torch.backends.cuda.matmul.allow_tf32 is True
            torch.set_float32_matmul_precision("highest")
            flag_off_highest = (
                torch.backends.cuda.matmul.allow_tf32 is False
            )
            assert flag_on_high, "'high' must set allow_tf32 True"
            assert flag_off_highest, "'highest' must restore False"

            # Invalid string: warns, no exception, no effect (verified
            # real behavior on this build — it does NOT raise).
            torch.set_float32_matmul_precision("medium")  # a known value
            before = torch.get_float32_matmul_precision()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                torch.set_float32_matmul_precision("turbo")
            after = torch.get_float32_matmul_precision()
            warned = any("no effect" in str(w.message) for w in caught)
            assert warned, "the invalid string must warn"
            assert before == after, "the invalid string must not change it"

            # Non-string argument: the loud failure, verified.
            raised = False
            try:
                torch.set_float32_matmul_precision(None)  # type: ignore[arg-type]
            except RuntimeError:
                raised = True
            assert raised, "a non-string argument must raise RuntimeError"

            print(f"[Ex1] round-trips: {roundtrips} (all asserted)")
            print("       invalid string 'turbo': warns=True, setting "
                  "unchanged, no exception (asserted)")
            print("       set_float32_matmul_precision(None): raises "
                  "RuntimeError (asserted)")
            print(f"       interaction: 'high' -> allow_tf32 True, "
                  f"'highest' -> False (asserted)")
            return {"roundtrips": roundtrips, "initial": initial}
        finally:
            # Leave no trace: restore the setting this exercise found.
            torch.set_float32_matmul_precision(initial)

    def plot(self, result: Dict[str, object],
             save_to: Path = FIGURES_DIR / "fig_card_127_tf32_ex1.png"
             ) -> Path:
        """Draw the verified knob surface as a table panel."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        rows = [
            ("argument", "observed on this build (verified)"),
            ("'highest' / 'high' / 'medium'",
             "round-trips through get_float32_matmul_precision"),
            ("'high' or 'medium'", "sets matmul.allow_tf32 = True"),
            ("'highest'", "restores matmul.allow_tf32 = False"),
            ("'turbo' (invalid)",
             "UserWarning, no effect, NO exception"),
            ("None (wrong type)", "raises RuntimeError"),
        ]
        for r, (left, right) in enumerate(rows):
            y = 8.2 - r * 1.35
            face = "#e3f2fd" if r == 0 else "#ffffff"
            for x, w, cell in ((0.4, 3.4, left), (3.9, 5.7, right)):
                ax.add_patch(plt.Rectangle((x, y), w, 1.15,
                                           facecolor=face,
                                           edgecolor="#37474f",
                                           linewidth=0.7))
                ax.text(x + w / 2, y + 0.57, cell, ha="center",
                        va="center", fontsize=8, linespacing=1.2)
        ax.set_title("Exercise 1 — the precision knob, verified on this "
                     "build")
        fig.savefig(save_to, dpi=150)
        plt.close(fig)
        return save_to


# ======================================================================
# EXERCISE 2 — SIMULATION PROVER
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Run the honestly-labelled simulation: quantize operands to 10
    mantissa bits, assert the error bound, and assert small-but-
    normal values survive the mask.
    """

    def run(self) -> Dict[str, object]:
        """Compute and assert the simulation's verified outcomes."""
        lab = TF32Lab(matrix_size=64, trials=12)
        sim = lab.simulate_tf32_matmul()

        assert sim["within_bound"], "error must stay within the bound"
        assert sim["error_is_nonzero"], "precision must be spent"
        assert sim["worst_error"] <= lab.simulation_bound()
        assert sim["worst_error"] > 1e-4, "the error must be visible"
        assert sim["tiny_all_nonzero"], "small normals must survive"
        assert sim["tiny_ratios_within_half_and_two"], "magnitudes intact"
        assert sim["tiny_in_fp16"] == 0.0, "the fp16 contrast (card 125)"
        assert "not the hardware mode" in str(sim["label"])

        print(f"[Ex2] {sim['label']}")
        print(f"       worst relative error {sim['worst_error']:.2e} <= "
              f"bound {sim['bound']:.1e} (asserted); per-trial: "
              f"{[round(e, 5) for e in sim['errors']]}")  # type: ignore
        print(f"       1e-30 after the mask: "
              f"{sim['masked_tiny_values'][0]:.3e} (nonzero, ratio in "
              f"[0.5, 2] — asserted); in fp16: "
              f"{sim['tiny_in_fp16']:.1f}")
        return sim

    def plot(self, sim: Dict[str, object],
             save_to: Path = FIGURES_DIR / "fig_card_127_tf32_ex2.png"
             ) -> Path:
        """Draw the simulation's error distribution and bound."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        errors: List[float] = sim["errors"]  # type: ignore
        ax.bar(range(1, len(errors) + 1), errors, color="#1565c0")
        ax.axhline(sim["worst_error"], color="#ef6c00", linestyle=":",
                   linewidth=1.4,
                   label=f"worst {sim['worst_error']:.2e}")
        ax.axhline(sim["bound"], color="#b71c1c", linestyle="--",
                   linewidth=1.4, label=f"bound {sim['bound']:.1e}")
        ax.set_xlabel("seeded trial")
        ax.set_ylabel("masked vs full matmul, relative error")
        ax.set_title("Exercise 2 — the honest simulation: TF32's 10 "
                     "mantissa bits, on CPU")
        ax.grid(True, axis="y", alpha=0.3)
        ax.text(0.5, 0.96, str(sim["label"]), transform=ax.transAxes,
                ha="center", va="top", fontsize=8,
                bbox=dict(boxstyle="round", facecolor="#fffde7"))
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16),
                  fontsize=8)
        fig.savefig(save_to, dpi=150)
        plt.close(fig)
        return save_to


# ======================================================================
# EXERCISE 3 — BIT-LAYOUT PROVER
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Derive every format's mantissa-bit count from its machine
    epsilon and assert the three-way table matches TF32's 19-bit
    definition.
    """

    def run(self) -> Dict[str, Dict[str, float]]:
        """Build and assert the three-way comparison table."""
        facts = TF32Lab().format_table()

        # Mantissa bits from eps (eps == 2**-mantissa_bits here).
        assert facts["fp32"]["mantissa_bits"] == 23
        assert facts["bf16"]["mantissa_bits"] == 7
        assert facts["fp16"]["mantissa_bits"] == 10
        assert facts["tf32"]["mantissa_bits"] == 10, "TF32 keeps 10"
        # Exponent bits: fp32 8, bf16 8, fp16 5, TF32 8 (fp32's range).
        assert facts["fp32"]["exponent_bits"] == 8
        assert facts["bf16"]["exponent_bits"] == 8
        assert facts["fp16"]["exponent_bits"] == 5
        assert facts["tf32"]["exponent_bits"] == 8
        # The totals and the family relationships.
        assert facts["tf32"]["bits"] == 19, "1 + 8 + 10 = 19"
        assert facts["tf32"]["eps"] == facts["fp16"]["eps"], (
            "TF32 and fp16 keep the same 10 fraction bits"
        )
        assert 0.999 <= (facts["tf32"]["max"]
                         / facts["fp32"]["max"]) <= 1.0, (
            "TF32 keeps fp32's 8-bit exponent, so nearly its max"
        )

        print("[Ex3] three-way table (all cells asserted):")
        for name in ("fp32", "tf32", "bf16", "fp16"):
            row = facts[name]
            print(f"       {name:<5} bits {row['bits']:.0f} "
                  f"(1+{row['exponent_bits']:.0f}+"
                  f"{row['mantissa_bits']:.0f}), eps {row['eps']:.2e}, "
                  f"max {row['max']:.4e}")
        return facts

    def plot(self, facts: Dict[str, Dict[str, float]],
             save_to: Path = FIGURES_DIR / "fig_card_127_tf32_ex3.png"
             ) -> Path:
        """Draw the mantissa-bit comparison as a bar panel."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        keys = ["fp32", "tf32", "bf16", "fp16"]
        labels = ["fp32", "TF32", "bf16", "fp16"]
        mantissa = [facts[k]["mantissa_bits"] for k in keys]
        bars = ax.bar(labels, mantissa,
                      color=["#1565c0", "#2e7d32", "#ef6c00", "#6a1b9a"])
        for bar, value in zip(bars, mantissa):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.4,
                    f"{value:.0f}", ha="center", fontsize=10)
        ax.set_ylabel("mantissa (fraction) bits, derived from eps")
        ax.set_title("Exercise 3 — the precision family's fraction bits "
                     "(asserted)")
        ax.grid(True, axis="y", alpha=0.3)
        ax.text(0.02, 0.96,
                "TF32 = fp16's 10 fraction bits\n+ fp32's 8 exponent bits "
                "(19 total)",
                transform=ax.transAxes, va="top", fontsize=9,
                bbox=dict(boxstyle="round", facecolor="#f1f8e9"))
        fig.savefig(save_to, dpi=150)
        plt.close(fig)
        return save_to


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — API PROVER")
    ex1 = Exercise1Solution()
    result1 = ex1.run()
    path1 = ex1.plot(result1)
    print(f"[Ex1] figure saved: {path1}")

    section("EXERCISE 2 — SIMULATION PROVER")
    ex2 = Exercise2Solution()
    result2 = ex2.run()
    path2 = ex2.plot(result2)
    print(f"[Ex2] figure saved: {path2}")

    section("EXERCISE 3 — BIT-LAYOUT PROVER")
    ex3 = Exercise3Solution()
    result3 = ex3.run()
    path3 = ex3.plot(result3)
    print(f"[Ex3] figure saved: {path3}")

    section("DONE")
    print("figures/fig_card_127_tf32_ex1.png, _ex2.png, _ex3.png "
          "written — all exercise self-checks passed")


if __name__ == "__main__":
    main()
