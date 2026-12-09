"""
====================================================================
 Module Card 02 — Exercise Solutions: Create tensors from Python
 lists & NumPy arrays
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 02 (card_02_tensor_creation_module.py). It imports the core
class TensorFactory, SEED, FIGURES_DIR and section() from the module
— never copy-pasting them — so the learning module stays the single
source of truth (DRY).

Exercise 1 — Copy vs zero-copy timing benchmark: time torch.tensor
against torch.from_numpy on a ten-million-element float32 NumPy
array, report the medians and plot the comparison.

Exercise 2 — Round-trip dtype fidelity audit: for a set of NumPy
dtypes, verify that converting to a tensor and back with .numpy()
preserves dtype and values, and render the comparison table.

Exercise 3 — Validated DataFrame ingestion helper: implement
from_pandas(df, dtype=None) that turns a numeric pandas DataFrame
into a tensor and rejects non-numeric columns with a clear TypeError.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. All inputs are self-generated synthetic values (CC0) built
with the fixed SEED = 42 imported from the module — a seeded
ten-million-element float32 array for the timing exercise and small
hand-built arrays/frames for the fidelity and DataFrame exercises.
No dataset name, URL or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch)
- numpy >= 1.24 (the half of the bridge the exercises audit)
- pandas >= 1.5 — justified only by Exercise 3: the card's first use
  case is a CSV-parsed feature matrix, and in real pipelines such
  matrices arrive as pandas DataFrames (pandas.read_csv), so the
  exercise bridges the most common tabular entry point; pandas 2.2.3
  is already installed in this environment alongside numpy.
- matplotlib >= 3.5 (Exercise 1 and 2 figures)
- Standard library otherwise: dataclasses, pathlib, typing,
  statistics not needed — medians are computed like the module does.

SECTION 4 — DESIGN PRINCIPLES

- DRY: TensorFactory, SEED, FIGURES_DIR and section() come from the
  module via import; the median-timing logic lives in one helper.
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own configuration (element counts, dtypes).
- Single responsibility: one class per exercise, run() measures or
  audits, plot() renders; validation helpers never print.
- Determinism where possible, honest labels where not: seeds are
  fixed; wall-clock timings are stochastic and are printed as
  indicative and never asserted.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: prints the median copy time and the median zero-copy
  time for a ten-million-element array (on this sandbox roughly
  single-digit milliseconds vs a small fraction of a millisecond —
  stochastic — indicative, never asserted), and saves
  figures/fig_card_02_tensor_creation_ex1.png (log-scale bars).
  Asserted instead: both routes produce tensors with equal shape
  and equal values, the zero-copy route shares the array's first
  byte and the copy route does not.
- Exercise 2: prints a six-row comparison table (float32, float64,
  int32, int64, uint8, bool) and saves
  figures/fig_card_02_tensor_creation_ex2.png; every dtype survives
  the tensor round trip unchanged with identical values — asserted.
- Exercise 3: a mixed int/float DataFrame becomes a (4, 2) tensor
  with exact values; a dtype=torch.float32 request casts to float32
  — asserted; a DataFrame containing a string column and a non-
  DataFrame input are both rejected with TypeError — asserted.
- The file exits 0 only after all three solutions' self-checks pass.

SECTION 6 — HOW TO RUN

    python card_02_tensor_creation_solutions.py

Saves figures/fig_card_02_tensor_creation_ex1.png and
figures/fig_card_02_tensor_creation_ex2.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
import torch

# The module file stays the single source of truth for the core class,
# the seed and the figures directory — importing beats duplicating (DRY).
from card_02_tensor_creation_module import (
    FIGURES_DIR,
    SEED,
    TensorFactory,
    section,
)


def _median_ms(fn: Callable[[], object], repeats: int = 5) -> float:
    """
    Median wall-clock duration of fn() in milliseconds.

    The median over repeats is stabler than a single shot, but it is
    still wall-clock time: callers must label it indicative and never
    assert it.
    """
    samples: List[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000.0)
    samples.sort()
    return samples[len(samples) // 2]


# ======================================================================
# EXERCISE 1 — Copy vs zero-copy timing benchmark
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Times the copy route (torch.tensor) against the zero-copy route
    (torch.from_numpy) on one large NumPy array.

    Attributes
    ----------
    n_elements : int
        Array size; 10**7 float32 values is ~40 MB — large enough for
        a measurable copy, small enough to stay seconds-fast.
    repeats : int
        Timed runs per route; the median is reported.
    """

    n_elements: int = 10**7
    repeats: int = 5

    def run(self) -> Tuple[float, float]:
        """
        Measure both routes and return (copy_ms, zero_copy_ms).

        Deterministic facts are asserted (shapes, values, the
        memory-sharing flags); the two timings are stochastic and are
        printed as indicative only.
        """
        if isinstance(self.n_elements, bool) or not isinstance(self.n_elements, int):
            raise TypeError("n_elements must be int")
        if self.n_elements <= 0 or isinstance(self.repeats, bool) \
                or not isinstance(self.repeats, int) or self.repeats <= 0:
            raise ValueError("n_elements and repeats must be positive")
        rng = np.random.default_rng(SEED)  # same array on every run
        big = rng.random(self.n_elements).astype(np.float32)

        copy_ms = _median_ms(lambda: torch.tensor(big), self.repeats)
        zero_copy_ms = _median_ms(lambda: torch.from_numpy(big), self.repeats)
        print(f"[Ex1] array: {self.n_elements:,} float32 elements "
              f"({big.nbytes / 1e6:.1f} MB)")
        print(f"[Ex1] copy route     (torch.tensor):   median {copy_ms:.3f} ms "
              "(stochastic — indicative)")
        print(f"[Ex1] zero-copy route (from_numpy):   median {zero_copy_ms:.3f} ms "
              "(stochastic — indicative)")

        # Deterministic invariants: both routes carry identical data,
        # but only from_numpy shares the array's first byte.
        t_copy = torch.tensor(big)
        t_zero = torch.from_numpy(big)
        assert t_copy.shape == t_zero.shape == (self.n_elements,)
        assert torch.equal(t_copy, t_zero), "routes disagree on values"
        assert not TensorFactory.shares_memory_with(t_copy, big), "copy must not share"
        assert TensorFactory.shares_memory_with(t_zero, big), "zero-copy must share"
        return copy_ms, zero_copy_ms

    def plot(self, copy_ms: float, zero_copy_ms: float,
             save_to: Optional[Path] = None) -> Path:
        """Log-scale bar chart of the two medians; returns the saved path."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        bars = ax.bar(["torch.tensor\n(copies)", "from_numpy\n(zero-copy)"],
                      [copy_ms, zero_copy_ms], color=["#c62828", "#2e7d32"],
                      width=0.5)
        ax.set_yscale("log")  # ms vs a fraction of a ms needs a log axis
        for bar, value in zip(bars, [copy_ms, zero_copy_ms]):
            ax.text(bar.get_x() + bar.get_width() / 2, value,
                    f"{value:.3f} ms", ha="center", va="bottom", fontsize=10)
        ax.set_ylabel("median conversion time (ms, log scale)")
        ax.set_title(
            f"Exercise 1 — copy vs zero-copy on {self.n_elements:,} float32 values")
        # Legend outside the axes: the bars must never be covered.
        ax.legend([bars[0]], ["wall-clock medians — stochastic, indicative only"],
                  loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_02_tensor_creation_ex1.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Round-trip dtype fidelity audit
# ======================================================================

def _sample_array(np_dtype: np.dtype) -> np.ndarray:
    """
    A small, distinct, dtype-pure sample array.

    np.arange refuses boolean stop values in numpy 2.x, so booleans
    get an explicit pattern instead; every other dtype uses arange.
    """
    if np_dtype == np.bool_:
        return np.array([True, False, True, False])
    return np.arange(4, dtype=np_dtype)


@dataclass
class Exercise2Solution:
    """
    Audits the card's dtype-fidelity metric: for every dtype in a
    fixed set, numpy -> tensor -> numpy must preserve dtype and
    values exactly.
    """

    dtypes: Tuple[np.dtype, ...] = field(default_factory=lambda: (
        np.float32, np.float64, np.int32, np.int64, np.uint8, np.bool_,
    ))

    def audit(self) -> List[Tuple[np.dtype, torch.dtype, np.dtype, bool, int]]:
        """
        Return one row per dtype: (numpy dtype, torch dtype,
        round-trip dtype, values preserved, itemsize in bytes).
        """
        rows: List[Tuple[np.dtype, torch.dtype, np.dtype, bool, int]] = []
        for np_dtype in self.dtypes:
            source = _sample_array(np_dtype)  # distinct, dtype-pure values
            tensor = torch.from_numpy(source)
            back = tensor.numpy()
            # Real dtype objects (not their strings) so the fidelity
            # assertion compares like with like.
            rows.append((np.dtype(np_dtype), tensor.dtype, back.dtype,
                         bool(np.array_equal(back, source)), int(source.itemsize)))
        return rows

    def run(self) -> List[Tuple[np.dtype, torch.dtype, np.dtype, bool, int]]:
        """Print the comparison table and assert every row is faithful."""
        rows = self.audit()
        header = (f"{'numpy dtype':<12} {'torch dtype':<12} "
                  f"{'round trip':<12} {'values ok':<10} {'bytes'}")
        print(f"[Ex2] {header}")
        for np_dtype, torch_dtype, rt_dtype, ok, nbytes in rows:
            print(f"[Ex2] {str(np_dtype):<12} {str(torch_dtype):<12} "
                  f"{str(rt_dtype):<12} {str(ok):<10} {nbytes}")
        # The audit's whole point: fidelity must hold on every row.
        for np_dtype, _t, rt_dtype, ok, _b in rows:
            assert rt_dtype == np_dtype, f"dtype lost for {np_dtype}"
            assert ok, f"values lost for {np_dtype}"
        return rows

    def plot(self, rows: List[Tuple[np.dtype, torch.dtype, np.dtype, bool, int]],
             save_to: Optional[Path] = None) -> Path:
        """Render the comparison table itself as a figure."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        cell_text = [[str(r[0]), str(r[1]), str(r[2]), str(r[3]), str(r[4])]
                     for r in rows]
        table = ax.table(cellText=cell_text,
                         colLabels=["numpy dtype", "torch dtype",
                                    "round trip", "values ok", "bytes"],
                         cellLoc="left", loc="center")
        table.auto_set_font_size(False)
        table.scale(1.0, 1.7)
        ax.axis("off")
        ax.set_title("Exercise 2 — round-trip dtype fidelity audit (all faithful)")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_02_tensor_creation_ex2.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Validated DataFrame ingestion helper
# ======================================================================

@dataclass
class FromPandasFrame:
    """
    The card's first use case made concrete: a CSV-parsed feature
    matrix arrives as a pandas DataFrame, and this helper turns it
    into a tensor while refusing non-numeric columns loudly.

    pandas is justified because real CSV pipelines (pandas.read_csv)
    hand DataFrames to the training code; the module's from_list
    route then becomes the last mile after this first mile.
    """

    def from_pandas(self, df: pd.DataFrame,
                    dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """
        Convert a numeric DataFrame into a tensor.

        Parameters
        ----------
        df : pandas.DataFrame
            Every column must be numeric; string or object columns
            are rejected before any conversion happens.
        dtype : torch.dtype or None
            Optional cast applied after the values are extracted
            (None preserves the DataFrame's common numpy dtype).

        Returns
        -------
        torch.Tensor
            Shape (rows, columns) tensor sharing the freshly
            extracted numpy buffer.

        Raises
        ------
        TypeError
            If df is not a DataFrame, dtype is not a torch dtype, or
            any column of df is non-numeric.
        """
        if not isinstance(df, pd.DataFrame):
            raise TypeError(
                f"df must be a pandas.DataFrame, got {type(df).__name__}"
            )
        if dtype is not None and not isinstance(dtype, torch.dtype):
            raise TypeError(
                f"dtype must be a torch.dtype, got {type(dtype).__name__}"
            )
        for column in df.columns:  # fail fast, naming the offending column
            if not pd.api.types.is_numeric_dtype(df[column]):
                raise TypeError(
                    f"column {column!r} is non-numeric "
                    f"({df[column].dtype}); a feature matrix needs numbers"
                )
        values = df.to_numpy()  # fresh numeric buffer (always a copy)
        if dtype is None:
            return torch.from_numpy(values)
        return torch.as_tensor(values).to(dtype)  # .to copies when it casts

    def demo_frame(self) -> pd.DataFrame:
        """A tiny self-generated feature matrix (CC0): 4 rows, 2 columns."""
        return pd.DataFrame({
            "feature_a": [1, 2, 3, 4],
            "feature_b": [0.5, 1.5, 2.5, 3.5],
        })


@dataclass
class Exercise3Solution:
    """Runner for Exercise 3: happy path plus both rejection branches."""

    def run(self) -> torch.Tensor:
        """Convert the demo frame, cast it, and prove the rejections."""
        helper = FromPandasFrame()
        df = helper.demo_frame()
        tensor = helper.from_pandas(df)
        print(f"[Ex3] frame shape {df.shape} -> tensor shape "
              f"{tuple(tensor.shape)}, dtype {tensor.dtype} "
              "(common dtype of int + float columns)")
        print(f"[Ex3] first row: {tensor[0].tolist()} "
              f"matches df.iloc[0]: {df.iloc[0].tolist()}")

        cast = helper.from_pandas(df, dtype=torch.float32)
        print(f"[Ex3] with dtype=torch.float32 -> dtype {cast.dtype}, "
              f"values {cast[0].tolist()}")

        # Deterministic branches: the rejections must fire, by name.
        try:
            helper.from_pandas(df.assign(name=["a", "b", "c", "d"]))
        except TypeError as exc:
            print(f"[Ex3] string column rejected: {exc}")
            assert "non-numeric" in str(exc)
        else:  # pragma: no cover — the guard above must fire
            raise AssertionError("string column was not rejected")
        try:
            helper.from_pandas([1, 2, 3])  # type: ignore[arg-type]
        except TypeError as exc:
            print(f"[Ex3] non-DataFrame rejected: {exc}")
            assert "DataFrame" in str(exc)
        else:  # pragma: no cover
            raise AssertionError("non-DataFrame was not rejected")

        assert tensor.shape == (4, 2), "shape mismatch"
        assert tensor[0].tolist() == [1.0, 0.5], "value mismatch"
        assert cast.dtype == torch.float32, "cast failed"
        assert torch.equal(cast, tensor.to(torch.float32)), "cast changed values"
        return tensor


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Copy vs zero-copy timing benchmark")
    ex1 = Exercise1Solution()
    copy_ms, zero_copy_ms = ex1.run()
    fig1 = ex1.plot(copy_ms, zero_copy_ms)
    print(f"[Ex1] figure saved: {fig1}")

    section("EXERCISE 2 — Round-trip dtype fidelity audit")
    ex2 = Exercise2Solution()
    rows = ex2.run()
    fig2 = ex2.plot(rows)
    print(f"[Ex2] figure saved: {fig2}")

    section("EXERCISE 3 — Validated DataFrame ingestion helper")
    Exercise3Solution().run()

    section("DONE")
    print("figures/fig_card_02_tensor_creation_ex1.png + "
          "figures/fig_card_02_tensor_creation_ex2.png written")


if __name__ == "__main__":
    main()
