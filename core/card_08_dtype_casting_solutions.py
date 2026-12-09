"""
====================================================================
 Module Card 08 — Exercise Solutions: Cast tensor data types
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

Complete, tested solutions to the three exercises of card 08
(card_08_dtype_casting_module.py). The core class DtypeCaster, SEED,
FIGURES_DIR, and section() are imported from the module file — the
module stays the single source of truth (DRY).

Exercise 1 — Mixed-precision rehearsal: build seeded weight and
activation tensors, run the same matmul in float32 and float16,
measure and print the relative error with a stated tolerance.

Exercise 2 — Compression ladder: for one fixed seeded tensor, tabulate
storage bytes and relative error per dtype and plot them together.

Exercise 3 — Label-contract fixer: given float class labels, build the
int64 tensor an embedding layer requires, and demonstrate the cryptic
error torch raises when you forget.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
claimed. Every input is self-generated synthetic data (CC0) built from
the fixed SEED = 42 imported from the module: a seeded weight matrix
and activation matrix for Exercise 1, one seeded unit-scale vector for
Exercise 2 (unit scale keeps float16 overflow out of the accuracy
measurement, which Exercise 1's tolerance statement wants), and seeded
float class labels for Exercise 3. All generation code lives in this
file, so every run is byte-identical.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch; float16 matmul runs on CPU
  wheels too, which this sandbox uses)
- matplotlib >= 3.5 (Exercise 2 figure)
- Standard library otherwise: math, time, dataclasses, pathlib,
  typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the caster, the seed, and the figures directory come from the
  module via import; the relative-error formula exists once, in one
  helper, shared by two exercises.
- Dataclasses: every exercise is a @dataclass with its own
  configuration (sizes, tolerance), trivially instantiable and
  inspectable.
- Tolerances stated before measurement: Exercise 1 declares its
  tolerance as a field, so the pass/fail line exists before the first
  number is computed — the module's own rule.
- Determinism where possible, honest labels where not: every tensor
  comes from a seeded generator; the one wall-clock timing is printed
  with an "indicative" label and never asserted.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: the float32 and float16 matmuls agree to a relative
  error far below the stated 1e-2 tolerance (about 3e-4 for the seeded
  sizes — asserted below tolerance, printed exactly); an indicative
  timing line is printed and never asserted; two runs produce
  byte-identical tensors (asserted).
- Exercise 2: for the seeded 4096-element vector, the ladder prints
  bytes and relative error per dtype — float64 and float32 exact (0),
  float16 about 2e-4, bfloat16 about 2e-3, int32 about 5e-1 — and
  saves figures/fig_card_08_dtype_casting_ex2.png, non-blank.
- Exercise 3: feeding the float labels straight into the embedding
  raises RuntimeError ("Expected tensor for argument #1 'indices' to
  have one of the following scalar types: Long, Int; but got
  torch.FloatTensor"), which the demo catches and prints; labels.long()
  satisfies the contract and the embedding returns shape (5, 4)
  (asserted).
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_08_dtype_casting_solutions.py

Saves figures/fig_card_08_dtype_casting_ex2.png (Agg backend —
headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import math
import time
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
from card_08_dtype_casting_module import (
    FIGURES_DIR,
    SEED,
    DtypeCaster,
    section,
)


def relative_error(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    """
    Norm-relative error: ||candidate - reference|| / ||reference||.

    One formula shared by Exercises 1 and 2 (DRY). The norm form
    summarizes a whole tensor's deviation into one honest number that
    stays comparable across sizes.
    """
    difference = candidate.to(torch.float64) - reference.to(torch.float64)
    return float((difference.norm() / reference.to(torch.float64).norm()).item())


# ======================================================================
# EXERCISE 1 — Mixed-precision rehearsal
# ======================================================================

@dataclass
class MixedPrecisionRehearsal:
    """
    One seeded matmul run twice: float32 versus float16.

    Attributes
    ----------
    rows, inner, cols : int
        The shapes of the activation and weight matrices.
    tolerance : float
        The relative-error budget, stated BEFORE any measurement —
        the module's own rule that a tolerance must precede the cast.
    """

    rows: int = 64
    inner: int = 32
    cols: int = 16
    tolerance: float = 1e-2

    def tensors(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Seeded (activations, weights) pair, identical on every run."""
        generator = torch.Generator(device="cpu").manual_seed(SEED)
        activations = torch.randn((self.rows, self.inner), generator=generator)
        weights = torch.randn((self.inner, self.cols), generator=generator)
        return activations, weights

    def run_rehearsal(self) -> Tuple[float, torch.Tensor, torch.Tensor]:
        """
        Compute the same matmul in both precisions.

        Returns
        -------
        (relative_error, float32_result, float16_result)
        """
        activations, weights = self.tensors()
        wide = activations @ weights  # float32 reference
        narrow = (activations.half() @ weights.half()).float()  # half, then back
        return relative_error(wide, narrow), wide, narrow

    def indicative_timing_ms(self, repeats: int = 10) -> Tuple[float, float]:
        """
        Median matmul time per precision in milliseconds.

        Wall-clock timings are stochastic by nature: they are printed
        with an "indicative" label and NEVER asserted. On this CPU-only
        host float16 has no tensor cores, so the "fast" format is often
        the slower one — itself a lesson worth printing.
        """
        activations, weights = self.tensors()
        half_weights = weights.half()
        timings: Dict[str, List[float]] = {"float32": [], "float16": []}
        for _ in range(repeats):
            start = time.perf_counter()
            _ = activations @ weights
            timings["float32"].append((time.perf_counter() - start) * 1000.0)
            start = time.perf_counter()
            _ = activations.half() @ half_weights
            timings["float16"].append((time.perf_counter() - start) * 1000.0)
        medians = {name: sorted(values)[len(values) // 2] for name, values in timings.items()}
        return medians["float32"], medians["float16"]


@dataclass
class Exercise1Solution:
    """Runner for Exercise 1: measure, print, and verify the rehearsal."""

    def run(self) -> float:
        """Rehearse the mixed-precision matmul and check the tolerance."""
        rehearsal = MixedPrecisionRehearsal()
        error, wide, narrow = rehearsal.run_rehearsal()
        print(f"[Ex1] matmul shapes: ({rehearsal.rows}, {rehearsal.inner}) @ "
              f"({rehearsal.inner}, {rehearsal.cols}), seeded with SEED={SEED}")
        print(f"[Ex1] float32 result norm : {wide.norm().item():.6f}")
        print(f"[Ex1] float16 result norm : {narrow.norm().item():.6f}")
        print(f"[Ex1] relative error      : {error:.3e} "
              f"(stated tolerance {rehearsal.tolerance:g})")
        wide_ms, half_ms = rehearsal.indicative_timing_ms()
        print(f"[Ex1] indicative timing   : float32 {wide_ms:.3f} ms vs "
              f"float16 {half_ms:.3f} ms (stochastic — indicative, never asserted)")
        # Deterministic branches: error exists but stays far under budget.
        assert 0.0 < error < rehearsal.tolerance, "relative error outside stated tolerance"
        # Reproducibility: the same seed rebuilds byte-identical tensors.
        a1, w1 = rehearsal.tensors()
        a2, w2 = rehearsal.tensors()
        assert torch.equal(a1, a2) and torch.equal(w1, w2)
        return error


# ======================================================================
# EXERCISE 2 — Compression ladder
# ======================================================================

@dataclass
class CompressionLadder:
    """
    Bytes and relative error per dtype for one fixed seeded tensor.

    Attributes
    ----------
    size : int
        Element count of the seeded vector (unit scale, so float16
        overflow stays out of the accuracy measurement).
    dtypes : tuple of torch.dtype
        The rungs walked by the ladder.
    """

    size: int = 4096
    dtypes: Tuple[torch.dtype, ...] = (
        torch.float64,
        torch.float32,
        torch.float16,
        torch.bfloat16,
        torch.int32,
    )

    def source_tensor(self) -> torch.Tensor:
        """The one fixed seeded tensor every rung is measured against."""
        generator = torch.Generator(device="cpu").manual_seed(SEED)
        return torch.randn((self.size,), generator=generator)

    def run(self) -> List[Dict[str, object]]:
        """One {dtype, bytes, relative error} record per rung."""
        caster = DtypeCaster()
        source = self.source_tensor()
        records: List[Dict[str, object]] = []
        for rung in self.dtypes:
            casted = caster.cast(source, rung)
            back = casted.to(torch.float64)  # round trip for a fair comparison
            records.append(
                {
                    "dtype": rung,
                    "name": str(rung).replace("torch.", ""),
                    "bytes": caster.memory_bytes(casted),
                    "relative_error": relative_error(source, back),
                }
            )
        return records

    def plot(self, records: List[Dict[str, object]], save_to: Optional[Path] = None) -> Path:
        """Storage bytes (bars) beside relative error (log markers)."""
        fig, ax = plt.subplots(figsize=(7.5, 4.6), constrained_layout=True)
        names = [str(record["name"]) for record in records]
        storage = [int(record["bytes"]) for record in records]
        bars = ax.bar(names, storage, color="#4c72b0", width=0.55)
        for bar, record in zip(bars, records):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{int(record['bytes'])} B",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        ax.set_ylabel("storage bytes")
        ax.set_ylim(0.0, max(storage) * 1.3)

        # Right axis: relative error on a log scale; exact rungs get a
        # floored marker plus an annotation, since log(0) does not exist.
        err_ax = ax.twinx()
        err_ax.set_yscale("log")
        err_ax.set_ylim(1e-6, 1.0)
        for x, record in enumerate(records):
            error = float(record["relative_error"])
            plotted = max(error, 1e-6)
            err_ax.scatter([x], [plotted], color="#dd8452", marker="D", s=48, zorder=5)
            label = f"{error:.0e}" if error > 0 else "exact"
            err_ax.annotate(
                label,
                (x, plotted),
                textcoords="offset points",
                xytext=(0, 7),
                ha="center",
                fontsize=8,
                color="#8a4b0f",
            )
        err_ax.set_ylabel("relative error (log scale)")

        handles = [
            plt.Rectangle((0, 0), 1, 1, color="#4c72b0"),
            plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#dd8452"),
        ]
        # Legend outside the axes so no bar is covered.
        ax.legend(
            handles,
            ["storage bytes", "relative error after round trip"],
            loc="upper center",
            bbox_to_anchor=(0.5, -0.12),
            fontsize=8,
            ncol=2,
        )
        ax.set_title(f"Exercise 2 — compression ladder ({self.size} seeded values)")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_08_dtype_casting_ex2.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


@dataclass
class Exercise2Solution:
    """Runner for Exercise 2: tabulate the ladder and plot it."""

    def run(self) -> List[Dict[str, object]]:
        """Print the bytes/error trade per dtype and save the figure."""
        ladder = CompressionLadder()
        records = ladder.run()
        for record in records:
            print(
                f"[Ex2] {str(record['name']):<10} {int(record['bytes']):>6} B, "
                f"relative error {float(record['relative_error']):.3e}"
            )
        fig_path = ladder.plot(records)
        print(f"[Ex2] figure saved: {fig_path}")
        # Deterministic invariants: bytes follow numel x element size,
        # and the wider float rungs cannot be less accurate than the
        # narrower ones for this seeded unit-scale vector.
        by_name = {str(r["name"]): r for r in records}
        source = ladder.source_tensor()
        assert int(by_name["float32"]["bytes"]) == 4 * ladder.size
        assert int(by_name["float64"]["bytes"]) == 8 * ladder.size
        assert int(by_name["float16"]["bytes"]) == 2 * ladder.size
        assert int(by_name["int32"]["bytes"]) == 4 * ladder.size
        assert float(by_name["float64"]["relative_error"]) == 0.0
        assert float(by_name["float32"]["relative_error"]) == 0.0
        assert 0.0 < float(by_name["float16"]["relative_error"]) < 1e-2
        assert float(by_name["bfloat16"]["relative_error"]) > float(by_name["float16"]["relative_error"])
        assert float(by_name["int32"]["relative_error"]) > 1e-2  # truncation is lossy
        assert fig_path.exists() and fig_path.stat().st_size > 0
        assert source.numel() == ladder.size
        return records


# ======================================================================
# EXERCISE 3 — Label-contract fixer
# ======================================================================

@dataclass
class LabelContractFixer:
    """
    Turns float class labels into the int64 contract an embedding
    demands — and shows the cryptic error when you forget.
    """

    num_classes: int = 10
    batch: int = 5
    embedding_dim: int = 4

    def float_labels(self) -> torch.Tensor:
        """Seeded labels stored as floats — the accident to fix."""
        generator = torch.Generator(device="cpu").manual_seed(SEED)
        return torch.randint(
            0, self.num_classes, (self.batch,), generator=generator
        ).float()

    def embedding(self) -> torch.nn.Embedding:
        """The layer whose contract we must satisfy."""
        # Embedding weights are seeded too, so the demo is reproducible.
        torch.manual_seed(SEED)
        return torch.nn.Embedding(self.num_classes, self.embedding_dim)

    def demonstrate(self) -> Tuple[str, torch.Tensor]:
        """
        Return (the caught error text, the fixed embedding output).

        The bug is run FIRST, inside a try block, so the demo shows
        the failure instead of merely describing it.
        """
        embedding = self.embedding()
        labels = self.float_labels()
        caught = "no error (unexpected)"  # pragma: no cover — unreachable by design
        try:
            embedding(labels)  # type: ignore[arg-type]  # the bug: float indices
        except RuntimeError as exc:
            caught = f"RuntimeError: {exc}"
        fixed = labels.long()  # the fix: int64, cast at the boundary
        output = embedding(fixed)
        return caught, output


@dataclass
class Exercise3Solution:
    """Runner for Exercise 3: catch the cryptic error, apply the fix."""

    def run(self) -> str:
        """Demonstrate the contract violation and its one-line fix."""
        fixer = LabelContractFixer()
        caught, output = fixer.demonstrate()
        labels = fixer.float_labels()
        print(f"[Ex3] float labels : {labels.tolist()} (dtype {labels.dtype})")
        print(f"[Ex3] raw error    : {caught}")
        print(f"[Ex3] fixed labels : dtype {labels.long().dtype}, "
              f"embedding output shape {tuple(output.shape)}")
        # Deterministic branches: the contract bites and the fix works.
        assert caught.startswith("RuntimeError"), "embedding must reject float indices"
        assert "scalar types: Long, Int" in caught, "the cryptic message, verbatim"
        assert labels.long().dtype is torch.int64
        assert labels.tolist() == [int(value) for value in labels.tolist()]
        assert tuple(output.shape) == (fixer.batch, fixer.embedding_dim)
        assert output.requires_grad  # an embedding is differentiable — a nice bonus fact
        return caught


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Mixed-precision rehearsal")
    Exercise1Solution().run()

    section("EXERCISE 2 — Compression ladder")
    Exercise2Solution().run()

    section("EXERCISE 3 — Label-contract fixer")
    Exercise3Solution().run()

    section("DONE")
    print("figures/fig_card_08_dtype_casting_ex2.png written")


if __name__ == "__main__":
    main()
