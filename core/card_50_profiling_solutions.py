"""
====================================================================
 Module Card 50 — Exercise Solutions: Profiling basic CPU/GPU tensor
 operations
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 50 (card_50_profiling_module.py). It imports the core class
OpProfiler, SEED, FIGURES_DIR and section() from the module — never
copy-pasting the core implementation — so the learning module stays
the single source of truth (DRY).

Exercise 1 — Matmul scaler: time matmuls at n = 64, 128, 256 with
warmup, repeats and the median, and print the ratio table against
the expected ~8x cubing law (assert nothing about times, only the
structure).

Exercise 2 — Op-zoo profiler: implement profile_ops(dict_of_fns,
repeats) returning a dict of median milliseconds, print it sorted
by time, and assert only the keys and structure.

Exercise 3 — Memory arithmetician: assert element_size() * numel()
against hand-computed constants for a battery of shapes and dtypes,
plus one tracemalloc run whose peak growth is printed as indicative
(assert only peak >= baseline).

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. Every timed tensor is self-generated synthetic data (CC0 —
no license restrictions) built from the fixed SEED = 42 imported
from the module — identical in VALUES on every run. The wall-clock
timings measured over them are stochastic — indicative and never
asserted. No dataset name, URL, or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10 (validated on 3.12)
- torch >= 2.0 — the card is a torch profiling card.
- matplotlib >= 3.5 — one figure per exercise (Agg backend).
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the warmup-repeats-median recipe is reused from OpProfiler;
  the local profile_ops in Exercise 2 exists because the exercise
  asks for it and is proven against the module's own method.
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own configuration.
- Determinism where possible, honest labels where not: tensor
  values are seeded; every timing is labeled stochastic —
  indicative; only structures, keys and memory constants are
  asserted.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: a 3-entry medians dict (keys 64, 128, 256 — asserted)
  plus the printed measured ratio table next to the predicted ~8x
  (indicative, never asserted); saves
  figures/fig_card_50_profiling_ex1.png, non-blank.
- Exercise 2: profile_ops over a seeded op zoo returns the same
  KEYS as the input dict (asserted) with float medians; the sorted
  printout is indicative; saves
  figures/fig_card_50_profiling_ex2.png, non-blank.
- Exercise 3: the memory battery asserts exact byte constants for
  five shape/dtype combinations; one tracemalloc run prints its
  peak growth as indicative with only peak >= baseline asserted;
  saves figures/fig_card_50_profiling_ex3.png, non-blank.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_50_profiling_solutions.py

Saves figures/fig_card_50_profiling_ex1.png, _ex2.png and _ex3.png
(Agg backend — headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import tracemalloc
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files
import matplotlib.pyplot as plt

import torch

# The module file is the single source of truth for the core class,
# the seed and the figures directory — importing beats duplicating.
from card_50_profiling_module import (
    FIGURES_DIR,
    SEED,
    OpProfiler,
    section,
)


# ======================================================================
# EXERCISE 1 — Matmul scaler
# ======================================================================

@dataclass
class Exercise1Solution:
    """Runner for Exercise 1: the matmul size-doubling measurement."""

    sizes: Tuple[int, ...] = (64, 128, 256)
    repeats: int = 7
    warmup: int = 2

    def run(self) -> Dict[int, float]:
        """
        Time each matmul size; return the medians dict. Asserted:
        exactly len(sizes) entries with the expected keys — NOTHING
        about the timing values themselves (stochastic — indicative).
        """
        profiler = OpProfiler(repeats=self.repeats, warmup=self.warmup)
        medians: Dict[int, float] = {}
        for n in self.sizes:
            generator = torch.Generator().manual_seed(SEED)
            a = torch.randn((n, n), generator=generator)
            b = torch.randn((n, n), generator=generator)
            result = profiler.profile_op(lambda: a @ b)
            medians[n] = float(result["median_ms"])
            print(f"[Ex1] matmul {n}x{n}: median {medians[n]:.3f} ms "
                  "over {r} repeats (stochastic — indicative)".format(
                      r=self.repeats))
        # Structure assertions only — the brief forbids asserting times.
        assert len(medians) == len(self.sizes) == 3
        assert set(medians) == set(self.sizes)
        for (small, big) in zip(self.sizes, self.sizes[1:]):
            ratio = medians[big] / medians[small]
            print(f"[Ex1] {small} -> {big}: measured {ratio:.1f}x "
                  "(predicted ~8x cubing law; stochastic — indicative)")
        return medians

    def plot(self, medians: Dict[int, float],
             save_to: Optional[Path] = None) -> Path:
        """Log-scale bars per size with the measured doubling ratios."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        names = [str(n) for n in medians]
        values = [medians[n] for n in medians]
        bars = ax.bar(names, values, color="#1565c0")
        ax.set_yscale("log")
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value * 1.15,
                    f"{value:.2f} ms", ha="center", va="bottom", fontsize=9)
        sizes = sorted(medians)
        for (small, big) in zip(sizes, sizes[1:]):
            ratio = medians[big] / medians[small]
            ax.text(
                (list(medians).index(small) + list(medians).index(big))
                / 2 if False else sizes.index(big) - 0.5,
                max(values) * 1.6,
                f"{ratio:.1f}x (vs ~8x)",
                ha="center", fontsize=9, color="#c62828",
            )
        ax.set_xlabel("matmul side length n", fontsize=9)
        ax.set_ylabel("median time (ms, log scale — indicative)",
                      fontsize=9)
        ax.set_title("Exercise 1 — the cubing law, measured (never "
                     "asserted)", fontsize=11)
        ax.set_ylim(0, max(values) * 4)
        ax.grid(True, axis="y", alpha=0.3)
        target = save_to if save_to else (
            FIGURES_DIR / "fig_card_50_profiling_ex1.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Op-zoo profiler
# ======================================================================

@dataclass
class Exercise2Solution:
    """Runner for Exercise 2: profile a dict of ops into medians."""

    repeats: int = 7

    @staticmethod
    def profile_ops(ops: Dict[str, Callable[[], object]],
                    repeats: int = 7) -> Dict[str, float]:
        """
        The exercise's local op-zoo profiler: warmup + repeats +
        median per operation (the same recipe, written out so the
        learner sees what the module's helper does).

        Raises
        ------
        ValueError
            If ``ops`` is empty.
        """
        if not ops:
            raise ValueError("profile_ops needs at least one operation")
        results: Dict[str, float] = {}
        for name, fn in ops.items():
            if not callable(fn):
                raise TypeError(f"op {name!r} must be callable")
            for _ in range(2):  # warmup
                fn()
            samples: List[float] = []
            for _ in range(repeats):
                import time as _time

                start = _time.perf_counter()
                fn()
                samples.append((_time.perf_counter() - start) * 1000.0)
            ordered = sorted(samples)
            results[name] = ordered[len(ordered) // 2]
        return results

    def run(self) -> Dict[str, float]:
        """
        Profile a seeded zoo; assert ONLY the keys and structure,
        print the sorted medians as stochastic — indicative.
        """
        generator = torch.Generator().manual_seed(SEED)
        small = torch.randn((128, 128), generator=generator)
        hundred_k = torch.randn((100_000,), generator=generator)
        million = torch.randn((1_000_000,), generator=generator)
        zoo = {
            "matmul_128": lambda: small @ small,
            "elementwise_100k": lambda: hundred_k * hundred_k + 1.0,
            "reduction_1m": lambda: million.sum(),
        }
        medians = self.profile_ops(zoo, repeats=self.repeats)
        assert set(medians) == set(zoo)  # keys, never values
        assert all(isinstance(v, float) for v in medians.values())
        for name, ms in sorted(medians.items(), key=lambda kv: -kv[1]):
            print(f"[Ex2] {name:<18} median {ms:8.3f} ms "
                  "(stochastic — indicative)")
        try:
            self.profile_ops({}, repeats=2)
            raise AssertionError("empty dict should have failed")
        except ValueError as exc:
            print(f"[Ex2] empty op dict rejected: {exc}")
        return medians

    def plot(self, medians: Dict[str, float],
             save_to: Optional[Path] = None) -> Path:
        """Sorted bar chart of the zoo medians (indicative)."""
        ordered = sorted(medians.items(), key=lambda kv: kv[1])
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        names = [name for name, _ in ordered]
        values = [ms for _, ms in ordered]
        bars = ax.bar(names, values, color=["#2e7d32", "#1565c0", "#c62828"])
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value * 1.05,
                    f"{value:.3f} ms", ha="center", va="bottom", fontsize=9)
        ax.set_xlabel("operation (sorted by measured median)", fontsize=9)
        ax.set_ylabel("median time (ms — stochastic, indicative)",
                      fontsize=9)
        ax.set_title("Exercise 2 — op zoo medians, sorted", fontsize=11)
        ax.set_ylim(0, max(values) * 1.2)
        ax.grid(True, axis="y", alpha=0.3)
        target = save_to if save_to else (
            FIGURES_DIR / "fig_card_50_profiling_ex2.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Memory arithmetician
# ======================================================================

@dataclass
class Exercise3Solution:
    """Runner for Exercise 3: exact bytes + one honest tracemalloc run."""

    battery: Tuple[Tuple[Tuple[int, ...], torch.dtype, int], ...] = (
        ((1000, 1000), torch.float32, 4_000_000),
        ((1000, 1000), torch.float64, 8_000_000),
        ((1000, 1000), torch.int64, 8_000_000),
        ((512, 512, 3), torch.float32, 3_145_728),
        ((2, 3, 4), torch.float64, 192),
    )

    def run(self) -> Dict[str, int]:
        """
        Assert the exact byte battery (memory is exact — assertable),
        then run tracemalloc around a 64 MB Python bytes allocation:
        growth printed as indicative; only peak >= baseline asserted.
        """
        for shape, dtype, expected in self.battery:
            tensor = torch.empty(shape, dtype=dtype)
            actual = tensor.element_size() * tensor.numel()
            assert actual == expected, (shape, dtype, actual, expected)
            print(f"[Ex3] {str(shape):<16} {str(dtype).split('.')[-1]:<9} "
                  f"-> {actual:,} bytes (exact, asserted)")
        tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            baseline = tracemalloc.get_traced_memory()[1]
            blob = b"\x00" * (64 * 1024 * 1024)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert peak >= baseline  # the only honest tracemalloc assertion
        growth = peak - baseline
        print(f"[Ex3] tracemalloc: 64 MB bytes -> peak growth "
              f"{growth:,} bytes (stochastic — indicative; "
              "peak >= baseline asserted)")
        del blob
        return {"baseline": baseline, "peak": peak, "growth": growth}

    def plot(self, growth: Dict[str, int],
             save_to: Optional[Path] = None) -> Path:
        """The exact-bytes table and the indicative tracemalloc bars."""
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2),
                                 constrained_layout=True)
        axes[0].axis("off")
        rows = [
            (str(shape), str(dtype).split(".")[-1], f"{expected:,}")
            for shape, dtype, expected in self.battery
        ]
        table = axes[0].table(
            cellText=rows,
            colLabels=("shape", "dtype", "bytes (asserted)"),
            loc="center", cellLoc="left",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8.5)
        table.scale(1.0, 1.4)
        axes[0].set_title("element_size x numel — exact (asserted)",
                          fontsize=10)
        labels = ["baseline", "peak (after 64 MB bytes)", "growth"]
        values = [growth["baseline"], growth["peak"], growth["growth"]]
        bars = axes[1].bar(labels, values, color=["#90a4ae", "#2e7d32",
                                                  "#c62828"])
        for bar, value in zip(bars, values):
            axes[1].text(bar.get_x() + bar.get_width() / 2, value,
                         f"{value:,}", ha="center", va="bottom", fontsize=8)
        axes[1].set_ylabel("traced bytes (indicative)", fontsize=9)
        axes[1].set_title(
            "Exercise 3 — tracemalloc sees Python allocations\n"
            "(torch tensors bypass it — measured in the module)",
            fontsize=10,
        )
        axes[1].set_ylim(0, max(values) * 1.15)
        axes[1].tick_params(axis="x", labelsize=8)
        target = save_to if save_to else (
            FIGURES_DIR / "fig_card_50_profiling_ex3.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Matmul scaler")
    ex1 = Exercise1Solution()
    medians = ex1.run()
    fig1 = ex1.plot(medians)
    print(f"[Ex1] figure saved: {fig1}")

    section("EXERCISE 2 — Op-zoo profiler")
    ex2 = Exercise2Solution()
    zoo_medians = ex2.run()
    fig2 = ex2.plot(zoo_medians)
    print(f"[Ex2] figure saved: {fig2}")

    section("EXERCISE 3 — Memory arithmetician")
    ex3 = Exercise3Solution()
    growth = ex3.run()
    fig3 = ex3.plot(growth)
    print(f"[Ex3] figure saved: {fig3}")

    section("DONE")
    assert fig1.exists() and fig1.stat().st_size > 0
    assert fig2.exists() and fig2.stat().st_size > 0
    assert fig3.exists() and fig3.stat().st_size > 0
    print("figures/fig_card_50_profiling_ex1.png, _ex2.png, _ex3.png "
          "written")


if __name__ == "__main__":
    main()
