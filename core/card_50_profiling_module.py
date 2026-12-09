"""
====================================================================
 Module Card 50 — Profiling basic CPU/GPU tensor operations
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Profiling is like timing each step of a recipe with a stopwatch and
writing every step down in a notebook: which operations are slow,
which are cheap, and where the minutes actually go. The stopwatch on
a CPU is a wall clock read before and after each run, repeated and
summarized by a median so one unlucky hiccup cannot lie to you. On a
GPU the stopwatch is different — CUDA events time the kernels
themselves, and the host clock only sees launches unless you
synchronize first. This module builds the stopwatch recipe, runs an
operation zoo, hands the notebook to torch's own profiler, and
honestly runs the CPU path on this CPU-only sandbox while keeping
the GPU path in guarded code.

SECTION 2 — USE CASES

2.1 Comparing CPU vs GPU throughput for a custom op

Every practitioner eventually writes an operation that exists in two
worlds: a version that runs on the CPU and a version that runs on a
GPU, and the only honest way to choose between them is to measure
both and compare. The technical card makes this its first use case
and prescribes exactly the recipe this module implements: warm up
first so one-time costs like memory allocation and kernel selection
do not pollute the first sample, then repeat the operation many
times, then summarize with a robust statistic — a median, because a
single run measures the machine's worst hiccup, not its typical
behavior. The GPU half of the comparison has a trap the card calls
out explicitly: CUDA launches are asynchronous, so timing with the
host clock around a GPU operation measures launch overhead, not the
kernel. The correct instrument is a pair of CUDA events with timing
enabled, recorded around the operation, followed by a synchronize
before reading the elapsed milliseconds. This module keeps that
entire GPU recipe in guarded code, exactly like the card's own
snippet, and on this CPU-only sandbox the guard fails cleanly and
prints the card's own message that GPU timing is skipped. The CPU
half runs for real: matmuls at several sizes, an elementwise pass,
and a large reduction, all labeled as stochastic, indicative
numbers that vary run to run and are never asserted — the structure
of the measurement is what this module verifies, never its values.

2.2 Finding the slowest kernel in a training step

A training step is a pipeline of dozens of operations, and when the
step takes three seconds, the slowest kernel is hiding somewhere in
a stack of stack traces. Wall-clock timing of the whole step only
says "slow"; the torch profiler says where. Wrapping the step in
torch.profiler.profile with the CPU activity enabled records every
operation — the aten operations beneath the Python calls — and
key_averages() collapses them into a table sorted by total time,
with names, self time, and call counts. This module verifies the
whole flow live on this headless CPU-only build: the profiler runs,
the table prints with its Name, Self CPU, CPU total and number-of-
calls columns, and the demo asserts exactly that — the table exists,
has rows, and names aten operations. Reading the table is a skill of
its own: self time is the cost inside an operation excluding its
children, which is why a matmul wrapped in a profiler row can show
almost no self time while its aten::mm child carries the bill. The
first-call rule matters here too — the card's cons list warns that
one-shot timings are skewed by first-call compilation and lazy
initialization, so profiling a warm loop, or discarding the first
profile, keeps the notebook honest. Learners who continue to the
GPU story will meet the same table with a CUDA column, plus the
Chrome trace export the card's metadata mentions, but the reading
skill is identical and it is exactly the one practiced here.

2.3 Measuring data-transfer overhead in a pipeline

The classic silent killer of GPU pipelines is not the math — it is
the commute. Every tensor that crosses between host memory and
device memory pays a transfer cost, often far larger than the
operation that needed the data, and a pipeline that moves data
back and forth per batch can spend most of its wall clock in
transit. The card's benchmark metrics name this directly: kernel
elapsed time, GPU utilization, and host-device transfer time. The
measurement recipe is the same one this module drills on the CPU
side — warmup, repeats, median — because transfers are operations
like any other, and single-shot transfer timings are dominated by
allocation and pinning effects on the first pass. The guarded GPU
path in this module is where transfer timing lives on a CUDA host:
events around the transfer, synchronize, then read elapsed time.
On this CPU-only sandbox, the same discipline has a cousin worth
measuring: a permuted, non-contiguous view makes even a CPU matmul
pay a copy or a slow strided path, the contiguity mechanics of card
24, and this module times contiguous versus permuted layouts as an
indicative demonstration that layout decisions are timing
decisions. The honest lesson the module stamps on every number is
the same one the brief demands: all wall-clock timings are
stochastic — indicative, never asserted, and any real decision
should be re-measured on the target machine with the target data.

2.4 The measurement recipe: why warmup, repeats and the median

A single timing is not a measurement; it is an anecdote. The first
call of an operation pays one-time costs — memory allocation, cache
warming, lazy library initialization, and on some backends kernel
autotuning — and a naive single-shot number inherits all of them.
The recipe this module implements as profile_op is the standard
antidote, and it is worth understanding each ingredient. Warmup
runs the operation a few times and discards the results, letting
the one-time costs happen before the clock is trusted. Repeats run
the operation many times under the clock, producing a sample of
timings rather than a point. The median summarizes the sample,
because scheduling hiccups, garbage collection, and other processes
make the distribution long-tailed, and the mean lets a single
hundred-millisecond stall inflate the answer by milliseconds while
the median shrugs it off. The module prints the spread of its
samples, and the too-few-repeats scenario demonstrates the honest
failure mode: with three repeats, three consecutive measurements of
the same operation disagree noticeably, purely from noise — labeled
indicative, never asserted. The same discipline scales up to the
statistically rigorous torch.utils.benchmark.Timer the card's
metadata mentions, which automates warmup, repetition and noise
analysis; the hand-built version here exists precisely so the
learner can see what the library is doing for them, and the module
says so at each step.

2.5 Memory arithmetic: predicting bytes before allocating

Timing is half of capacity planning; memory is the other half, and
unlike timing, memory is exact. A tensor's footprint in bytes is
element size times element count — four bytes per float32 element,
eight per float64 — so a float32 tensor of shape one thousand by
one thousand occupies exactly four million bytes, and this module
asserts that constant rather than printing it as an estimate. The
assertion matters because the number is not approximate: no
scheduler noise changes it, no machine changes it, and a battery of
shapes and dtypes verifies the arithmetic against hand-computed
constants. The profiler side of memory is where honesty gets
interesting. This module demonstrates the standard Python
tracemalloc tool on this build and reports what it actually sees:
a sixty-four-megabyte Python bytes object shows up in the traced
peak almost exactly, while a sixty-four-megabyte torch tensor moves
the peak by a few hundred bytes at most, because torch allocates
its CPU tensors through its own C++ allocator, not the Python heap
tracemalloc watches. That empirical finding — verified live here,
not assumed — is exactly the kind of build-dependent behavior the
brief demands be demonstrated rather than documented from
expectation, and it changes the tooling advice: account for tensor
memory with the exact arithmetic or with torch's own memory
counters, and use tracemalloc for Python-side allocations. The
demo asserts only the honest invariant — the traced peak is never
below the baseline — and prints the measured growth as indicative.

2.6 The cubing law: predicting matmul cost as size doubles

Matmul is the workhorse of deep learning, and its cost model is
famous enough to have a name: the cubing law. Multiplying two n by
n matrices takes work proportional to n cubed, because every one
of the n-squared output elements needs a dot product of length n.
The practical consequence is dramatic and easy to verify
empirically: double the side length and the predicted cost grows by
eight, not by two — the compute grows by four from the extra
output elements times another two from the longer dot products.
This module measures matmuls at sizes 64, 128 and 256 and prints
the measured table, and prints
the measured ratio table next to the predicted eight, and here the
brief's discipline is the whole lesson: the ratios are wall-clock
timings, so they are stochastic — indicative, never asserted. A
clean run lands near eight; a noisy machine lands in a band around
it; small sizes can even beat the law because fixed overheads
dominate tiny kernels. The value is the habit, not the number:
know the theoretical scaling, run the measured table, and compare
the two — a ratio wildly far from eight is noise or a cache effect
worth understanding. The same reasoning extends to the batching of
card 47 and the windows of card 48: shape decisions are cost
decisions. The exercise asks the learner to build the table
themselves, asserting only the structure of what is returned,
never a single timing value.

2.7 Contiguity and layout: timing the same math in different shapes

Two tensors can hold identical values, do identical mathematics,
and still cost different amounts of time, because layout is not
free. A tensor created row-major is contiguous — its elements sit
in one unbroken block, and every reduction walks memory linearly,
the model card 24 builds. Permute it, and the values are the same
but the storage order no longer matches the logical order: some
operations then copy the data into a compatible layout first, and
others fall back to slow strided kernels, and either way the
wall clock sees the difference. This module times a contiguous
matmul against a permuted one — same values, same shapes, one
layout decision — and prints both medians as an indicative
comparison, exactly the cross-reference to card 24's contiguity
story. The measurement recipe is the same as everywhere else:
warmup, repeats, median, stochastic label, no assertion on values.
The practical takeaway: data loading that transposes per batch and
permuted activations from a poorly ordered view chain are the
usual suspects when an op is inexplicably slow; the fix is to make
the layout contiguous once, deliberately, where it is cheapest. The
profiler from the same card would even name the copy if one
happens: aten::copy_ rows appearing between the math is the
fingerprint, and knowing to look for it is half the debugging
skill. This module keeps the demo modest and honest: indicative
numbers, clearly labeled, on a toy case where the effect is
visible.

2.8 CPU-only honesty: profiling discipline without a GPU

Half the machines a learner touches — laptops, CI runners, cloud
CPU instances like this sandbox — have no CUDA device at all, and
the profiling card still has to be honest on them. The module's
approach is the pattern the whole curriculum follows: branch on
torch.cuda.is_available(), run the CPU recipe for real, and keep
the GPU recipe in guarded code, exactly as the technical card's
own snippet does, printing its message that GPU timing is skipped
when the guard fails. This build then offers a rare, instructive
corner: requesting the CUDA activity from the profiler on a
CPU-only host does not silently produce an empty table — it warns
that CUDA profiling is disabled and then fails with an assertion
that no activities are specified, and requesting a CUDA Event
fails with a runtime error naming the dummy base class. Both
behaviors were verified empirically on this build and are
demonstrated in the edge scenarios, caught broadly so the demo
stays correct on GPU hosts and on other builds where these paths
succeed. The lesson generalizes: an instrument that cannot run
should say so loudly, and code that uses one should decide before
measuring, not discover mid-experiment. The module therefore
asserts exactly one thing about the GPU path — the branch
decision, which on this host skips GPU timing — and prints its
CPU numbers as stochastic, indicative facts that a reader may
reproduce with the bundled measurement recipe but must never
treat as promises.

SECTION 3 — ASSUMPTIONS

- Environment: Python 3.12, torch 2.15.0+cpu, CUDA UNAVAILABLE on
  this sandbox (torch.cuda.is_available() is False); numpy 2.1.3
  and matplotlib 3.9.2 installed. The GPU paths stay guarded on
  torch.cuda.is_available() and run only where a GPU exists; every
  expected outcome below holds on this CPU-only host.
- ALL wall-clock timings (profile_op medians, ratio tables, spreads,
  contiguity comparisons) are stochastic — indicative. They are
  printed, never asserted; only the STRUCTURE of results (keys,
  lengths, types, the branch decision) is asserted.
- EMPIRICAL (verified on this build): torch.profiler with
  ProfilerActivity.CPU runs headless and key_averages().table()
  prints the columns Name / Self CPU % / Self CPU / CPU total % /
  CPU total / CPU time avg / # of Calls. The profiler also emits
  USDT profiler_start/profiler_stop markers on stdout here —
  harmless build behavior, documented.
- EMPIRICAL: requesting ONLY ProfilerActivity.CUDA on this CPU-only
  host raises AssertionError "No activities specified for the
  profiler" at context exit, after a UserWarning "CUDA is not
  available, disabling CUDA profiling"; CPU+CUDA together works
  (CUDA silently disabled by warning). The scenario catches
  Exception broadly (AssertionError included) so it stays correct
  on GPU hosts where the call succeeds.
- EMPIRICAL: torch.cuda.Event on this CPU-only host raises
  RuntimeError "Tried to instantiate dummy base class Event";
  the guarded card snippet never reaches this call without CUDA.
- EMPIRICAL: tracemalloc sees a 64 MB Python bytes object in its
  traced peak (about 67 MB) but a 64 MB torch tensor moves the
  peak by only ~100 bytes — torch CPU tensors live in torch's own
  C++ allocator, outside Python's traced heap. Demonstrated live;
  the asserted invariant is only peak >= baseline.
- EMPIRICAL: perf_counter granularity on this host is on the
  order of 0.1-0.4 microseconds per no-op measurement (indicative).
- Timed demonstrations are bounded: modest sizes (matmul up to
  512, elementwise 100k elements, reduction 1M) and repeats <= 15,
  keeping the whole module run well under ten seconds.
- Scope: CPU timing recipe, guarded CUDA events, torch.profiler
  CPU table, memory arithmetic, tracemalloc honesty. The
  torch.utils.benchmark.Timer and Chrome trace exports the card
  mentions are named only.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed: the card's input is "a
  block of tensor operations to time; no specific data shape
  required". Every tensor is self-generated synthetic data (CC0 —
  no license restrictions) built from the fixed SEED = 42
  (torch.Generator().manual_seed(SEED)), identical on every run
  in VALUES — the timings over them are stochastic and labeled
  indicative.
- No dataset name, URL, or license is claimed, because none is
  used; inventing one would violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on 3.12).
- torch >= 2.0 — justified by the card itself: every scenario is a
  torch timing or profiler call.
- matplotlib >= 3.5 — the Section D figure only.
- Standard library otherwise: time, tracemalloc, warnings,
  dataclasses, pathlib, typing. numpy is not required by this
  card's demos.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the warmup-repeats-median recipe lives once in
  profile_op(); the op zoo, the ratio table, the contiguity
  comparison and the exercises all call it instead of re-timing
  by hand.
- Dataclasses: OpProfiler carries its validated warmup and repeat
  counts once; the walkthrough and edge-case holders are dataclass
  types too.
- Single responsibility: the CPU stopwatch, the guarded GPU branch,
  the op zoo, the profiler table, the memory arithmetic and the
  visualizer are separate methods that never merge.
- Fail fast with actionable messages: the constructor validates
  warmup/repeats (positive ints, bools rejected); profile_op
  demands a callable; profile_ops demands a non-empty dict.
- Reproducibility: SEED = 42 fixes every tensor's VALUES; all
  wall-clock outputs are stochastic — indicative and never
  asserted, exactly as the brief demands.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): profile_op returns a dict with the keys
  median_ms, min_ms, max_ms and samples_ms (list of floats,
  len == repeats) — structure asserted, values never; the op zoo
  (matmul 128/256/512, elementwise 100k, reduction 1M) prints
  medians labeled stochastic — indicative; the matmul ratio table
  prints measured ratios next to the predicted ~8x cubing law
  (indicative, NOT asserted); the CPU profiler table prints with
  aten rows and a call count; the guarded GPU snippet follows the
  card's code exactly and prints "CUDA not available; skipping GPU
  timing." on this host; memory arithmetic asserts the battery
  (float32 (1000, 1000) == 4,000,000 bytes, and more); tracemalloc
  shows the Python bytes but not the torch tensor (verified,
  indicative; assert peak >= baseline only).
- Edge cases (Section B): each scenario returns a printable line —
  missing value (fn=None) catches TypeError; empty input (an empty
  op dict, zero repeats) catches ValueError; wrong type (a
  non-callable, a bool repeat count) catches TypeError; extreme
  value runs the zero-cost lambda (indicative granularity), the
  too-few-repeats spread (indicative), the CUDA-only activity trap
  (AssertionError after a UserWarning, caught broadly) and the CUDA
  Event error, all documented honestly.
- ELI5 walkthrough: six "STEP k/6" lines narrate a small matmul
  through warmup, repeats, median, the guarded GPU branch and the
  profiler table.
- Figure: figures/fig_card_50_profiling.png exists and is non-blank,
  with panels (a) the op zoo and measurement plan, (b) the CPU vs
  CUDA methodology diagram with the branch, (c) indicative log-scale
  timing bars plus the cubing-law and memory tables.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above (structure, branch decisions,
  memory constants, figure existence) — never a timing value; a
  clean exit certifies they passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Matmul scaler: time matmuls at n = 64, 128, 256 with
warmup, repeats and the median, and print the ratio table against
the expected ~8x cubing law. Hint: reuse profile_op; the ratios
are stochastic — indicative, so assert NOTHING about times, only
that the returned structure has 3 entries.

Exercise 2 — Op-zoo profiler: implement profile_ops(dict_of_fns,
repeats) returning a dict of median milliseconds, print it sorted
by time, and assert only the keys and structure. Hint: a dict
comprehension over profile_op does it; sorted(d.items(),
key=lambda kv: kv[1]) orders the printout.

Exercise 3 — Memory arithmetician: assert element_size() * numel()
against hand-computed constants for a battery of shapes and dtypes,
plus one tracemalloc run whose peak growth is printed as indicative.
Hint: float32 is 4 bytes/element, float64 is 8; assert only that
tracemalloc's peak >= baseline (on this build torch tensors barely
move the traced peak — that is the honest finding).

SECTION 9 — HOW TO RUN

    python card_50_profiling_module.py

Saves figure figures/fig_card_50_profiling.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike; on this CPU-only sandbox the GPU timing branch
prints "CUDA not available; skipping GPU timing."
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import time
import tracemalloc
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# The Agg backend renders figures straight to files without a display
# server — this sandbox (and most CI runners) is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import torch

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed random seed: every timed tensor's VALUES are identical
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# The card's own message, printed by its snippet when CUDA is absent
# (this build prints it; the branch decision is asserted, never a timing).
CUDA_UNAVAILABLE_LINE = "CUDA not available; skipping GPU timing."


def _require_callable(fn: object, where: str) -> Callable[[], object]:
    """Fail fast unless ``fn`` is callable, with a readable message."""
    if not callable(fn):
        raise TypeError(
            f"{where} expects a callable (a function taking no "
            f"arguments), got {type(fn).__name__}"
        )
    return fn  # type: ignore[return-value]


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class OpProfiler:
    """
    The "stopwatch and notebook": measures tensor operations with
    warmup + repeats + median on the CPU, keeps the CUDA-event
    recipe guarded exactly like the technical card's snippet, and
    hands the notebook to torch's own profiler.

    Attributes
    ----------
    repeats : int
        Timed runs per measurement. The MEDIAN of these is reported
        because a single run measures the machine's worst hiccup.
    warmup : int
        Untimed runs before the clock is trusted (first-call costs
        like allocation and lazy initialization must not pollute
        the sample).
    """

    repeats: int = 9
    warmup: int = 3

    def __post_init__(self) -> None:
        """Validate the recipe's counts — fail fast, clearly."""
        for name, value in (("repeats", self.repeats), ("warmup", self.warmup)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(
                    f"{name} must be int, got {type(value).__name__}"
                )
            if value <= 0:
                raise ValueError(f"{name} must be > 0, got {value}")

    # ------------------------------------------------------------------
    # The CPU stopwatch recipe
    # ------------------------------------------------------------------
    def profile_op(self, fn: Callable[[], object],
                   repeats: Optional[int] = None,
                   warmup: Optional[int] = None) -> Dict[str, object]:
        """
        Warm up, repeat under time.perf_counter, summarize by median.

        Returns
        -------
        dict
            {"median_ms", "min_ms", "max_ms", "samples_ms"} — the
            samples list has exactly ``repeats`` floats. The STRUCTURE
            is asserted by tests; the VALUES are stochastic —
            indicative and never asserted anywhere.

        Raises
        ------
        TypeError
            If fn is not callable.
        """
        _require_callable(fn, "profile_op")
        n_repeats = self.repeats if repeats is None else repeats
        n_warmup = self.warmup if warmup is None else warmup
        for name, value in (("repeats", n_repeats), ("warmup", n_warmup)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be int, got {type(value).__name__}")
            if value <= 0:
                raise ValueError(f"{name} must be > 0, got {value}")
        for _ in range(n_warmup):
            fn()  # warmup: pay one-time costs before trusting the clock
        samples: List[float] = []
        for _ in range(n_repeats):
            start = time.perf_counter()
            fn()
            samples.append((time.perf_counter() - start) * 1000.0)
        ordered = sorted(samples)
        n = len(ordered)
        median = ordered[n // 2] if n % 2 else 0.5 * (
            ordered[n // 2 - 1] + ordered[n // 2]
        )
        return {
            "median_ms": median,
            "min_ms": ordered[0],
            "max_ms": ordered[-1],
            "samples_ms": samples,
        }

    def profile_ops(
        self, ops: Dict[str, Callable[[], object]],
        repeats: Optional[int] = None,
    ) -> Dict[str, float]:
        """
        profile_op over a whole dictionary of operations -> medians.

        Raises
        ------
        ValueError
            If ``ops`` is empty — nothing to profile.
        """
        if not ops:
            raise ValueError("profile_ops needs at least one operation")
        return {
            name: float(self.profile_op(fn, repeats=repeats)["median_ms"])
            for name, fn in ops.items()
        }

    # ------------------------------------------------------------------
    # The guarded CUDA branch (the card's own snippet, kept verbatim
    # in structure: warmup + events + synchronize, or the skip line)
    # ------------------------------------------------------------------
    def gpu_timing_demo(self) -> Optional[str]:
        """
        The card's snippet, structured exactly: on a CUDA host, warm
        up, record CUDA events around a matmul, synchronize, read
        elapsed_time; on this CPU-only host, print the card's skip
        line and return None. The BRANCH DECISION is what callers
        assert — never a timing.
        """
        if torch.cuda.is_available():
            # --- GPU path (guarded; not executed on this build) ---
            def timed_op():
                a = torch.randn(512, 512, device="cuda")
                b = torch.randn(512, 512, device="cuda")
                return a @ b

            for _ in range(3):  # warmup
                timed_op()
            torch.cuda.synchronize()  # no pending work before the clock
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            start.record()
            timed_op()
            stop.record()
            torch.cuda.synchronize()  # events resolve only after sync
            elapsed = start.elapsed_time(stop)
            return f"matmul took {elapsed:.3f} ms"
        # --- CPU-only path (this build) ---
        print(CUDA_UNAVAILABLE_LINE)
        return None

    # ------------------------------------------------------------------
    # The op zoo + the cubing-law table
    # ------------------------------------------------------------------
    @staticmethod
    def op_zoo() -> Dict[str, Callable[[], object]]:
        """
        The demo operations, seeded so their VALUES are identical
        every run (the timings over them stay stochastic):
        matmul at 128/256/512, an elementwise pass over 100k
        elements, and a sum reduction over 1M elements.
        """
        def make_matmul(n: int) -> Callable[[], object]:
            generator = torch.Generator().manual_seed(SEED)
            a = torch.randn((n, n), generator=generator)
            b = torch.randn((n, n), generator=generator)
            return lambda: a @ b

        generator = torch.Generator().manual_seed(SEED)
        hundred_k = torch.randn((100_000,), generator=generator)
        million = torch.randn((1_000_000,), generator=generator)
        return {
            "matmul_128": make_matmul(128),
            "matmul_256": make_matmul(256),
            "matmul_512": make_matmul(512),
            "elementwise_100k": lambda: hundred_k * hundred_k + 1.0,
            "reduction_1m": lambda: million.sum(),
        }

    def matmul_ratio_table(
        self, sizes: Tuple[int, ...] = (64, 128, 256)
    ) -> Tuple[Dict[int, float], Dict[Tuple[int, int], float]]:
        """
        Medians for each matmul size plus the measured doubling
        ratios. The ~8x cubing law is the PREDICTION; the ratios are
        wall-clock — stochastic — indicative and never asserted.
        """
        medians: Dict[int, float] = {}
        for n in sizes:
            generator = torch.Generator().manual_seed(SEED)
            a = torch.randn((n, n), generator=generator)
            b = torch.randn((n, n), generator=generator)
            medians[n] = float(
                self.profile_op(lambda: a @ b)["median_ms"]
            )
        ratios = {
            (sizes[i], sizes[i + 1]): medians[sizes[i + 1]] / medians[sizes[i]]
            for i in range(len(sizes) - 1)
        }
        return medians, ratios

    # ------------------------------------------------------------------
    # torch.profiler (CPU activity — verified headless on this build)
    # ------------------------------------------------------------------
    @staticmethod
    def profiler_table(fn: Callable[[], object],
                       row_limit: int = 10) -> Tuple[str, int]:
        """
        Run ``fn`` under torch.profiler with the CPU activity and
        return (table_text, number_of_rows). Verified live on this
        build: works headless; key_averages().table() carries the
        Name / Self CPU % / ... / # of Calls columns.

        Raises
        ------
        TypeError
            If fn is not callable.
        """
        _require_callable(fn, "profiler_table")
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
        ) as prof:
            fn()
        table = prof.key_averages().table(
            sort_by="cpu_time_total", row_limit=row_limit
        )
        return table, len(prof.key_averages())

    # ------------------------------------------------------------------
    # Memory arithmetic + tracemalloc honesty
    # ------------------------------------------------------------------
    @staticmethod
    def memory_bytes(shape: Tuple[int, ...],
                     dtype: torch.dtype) -> int:
        """element_size * numel — exact, assertable byte arithmetic."""
        return torch.empty(shape, dtype=dtype).element_size() * int(
            torch.empty(shape, dtype=dtype).numel()
        )

    @staticmethod
    def tracemalloc_growth(allocate: Callable[[], object],
                           megabytes: int = 64) -> Dict[str, int]:
        """
        Demonstrate what tracemalloc actually sees on this build.

        Returns the baseline and peak traced memory around one
        allocation callback. Verified finding: a Python bytes object
        shows up almost exactly; a torch tensor barely moves the
        peak (torch CPU tensors live in torch's own C++ allocator).
        The only asserted invariant anywhere is peak >= baseline.
        """
        tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            baseline = tracemalloc.get_traced_memory()[1]
            allocate()
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert peak >= baseline  # the one honest invariant
        return {"baseline_bytes": baseline, "peak_bytes": peak,
                "growth_bytes": peak - baseline, "requested_megabytes": megabytes}


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class OpProfilerEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — plus the card-specific
    lessons (the CUDA-only profiler trap, the CUDA Event error, the
    zero-cost lambda, and the too-few-repeats spread).

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure. Every timing printed is stochastic — indicative.
    """

    def scenario_missing_value(self) -> str:
        """Missing value: a forgotten callable (fn=None) is rejected."""
        try:
            OpProfiler().profile_op(None)  # type: ignore[arg-type]
        except TypeError as exc:
            return f"caught TypeError: {exc}"
        return "no error (unexpected on this build)"  # pragma: no cover

    def scenario_empty_input(self) -> str:
        """Empty input: an empty op zoo, and zero repeats, both fail fast."""
        lines: List[str] = []
        try:
            OpProfiler().profile_ops({})
        except ValueError as exc:
            lines.append(f"empty op dict -> ValueError: {exc}")
        try:
            OpProfiler().profile_op(lambda: None, repeats=0)
        except ValueError as exc:
            lines.append(f"repeats=0 -> ValueError: {exc}")
        return "; ".join(lines)

    def scenario_wrong_type(self) -> str:
        """Wrong type: a non-callable op and a bool repeat count."""
        lines: List[str] = []
        try:
            OpProfiler().profile_op(42)  # type: ignore[arg-type]
        except TypeError as exc:
            lines.append(f"non-callable -> TypeError: {exc}")
        try:
            OpProfiler(repeats=True)  # type: ignore[arg-type]
        except TypeError as exc:
            lines.append(f"repeats=True -> TypeError: {exc}")
        return "; ".join(lines)

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: timing a zero-cost lambda (pure stopwatch
        overhead — the honest granularity floor, indicative), and the
        too-few-repeats spread (three measurements, three answers).
        """
        profiler = OpProfiler(repeats=5, warmup=2)
        nothing = profiler.profile_op(lambda: None)
        spread_line = (
            f"zero-cost lambda: median {nothing['median_ms']:.4f} ms "
            f"(pure overhead; ~0.0001-0.0004 ms granularity here)"
        )
        noisy = OpProfiler(repeats=2, warmup=1)
        medians = [
            noisy.profile_op(lambda: torch.ones(200, 200) @
                             torch.ones(200, 200))["median_ms"]
            for _ in range(3)
        ]
        return (
            f"{spread_line} | same op, 3 two-repeat measurements: "
            f"{[round(m, 2) for m in medians]} ms (stochastic — "
            "indicative: too few repeats disagree)"
        )

    # ------------------------------------------------------------------
    # Card-specific lessons (each verified live on this build)
    # ------------------------------------------------------------------
    def scenario_cuda_activity_on_cpu_host(self) -> str:
        """
        The CUDA-only profiler trap, verified on this CPU-only build:
        a UserWarning says CUDA profiling is disabled, then the
        context exit fails with AssertionError "No activities
        specified for the profiler". Caught broadly so the demo
        stays correct on GPU hosts, where it would succeed instead.
        """
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CUDA]
                ) as prof:
                    _ = torch.ones(4, 4) @ torch.ones(4, 4)
                outcome = "no error (CUDA host path ran)"
            except Exception as exc:  # AssertionError included, by design
                outcome = f"{type(exc).__name__}: {exc}"
        warned = any("CUDA is not available" in str(w.message) for w in caught)
        return (f"CUDA-only activities on this CPU host -> {outcome}"
                + (f" | warning: 'CUDA is not available, disabling CUDA "
                   "profiling'" if warned else ""))

    def scenario_cuda_event_without_gpu(self) -> str:
        """
        torch.cuda.Event on a CPU-only host: RuntimeError "Tried to
        instantiate dummy base class Event". On a GPU host the event
        is legal — the branch the card's snippet always takes.
        """
        if torch.cuda.is_available():
            return "CUDA available: events are legal on this host"
        try:
            torch.cuda.Event(enable_timing=True)
        except Exception as exc:  # RuntimeError here; broad for other builds
            return f"caught {type(exc).__name__}: {exc}"
        return "no error (unexpected on this build)"  # pragma: no cover

    def scenario_tracemalloc_blind_spot(self) -> str:
        """
        The tracemalloc blind spot, verified on this build: a 64 MB
        Python bytes object lands in the traced peak almost exactly,
        while a 64 MB torch tensor moves it by a few hundred bytes —
        torch CPU tensors live in torch's C++ allocator. Indicative.
        """
        profiler = OpProfiler()
        bytes_growth = profiler.tracemalloc_growth(
            lambda: b"\x00" * (64 * 1024 * 1024), megabytes=64
        )
        tensor_growth = profiler.tracemalloc_growth(
            lambda: torch.empty(64 * 1024 * 1024 // 4, dtype=torch.float32),
            megabytes=64,
        )
        return (
            f"64 MB bytes -> traced growth "
            f"{bytes_growth['growth_bytes']:,} bytes (visible); "
            f"64 MB torch tensor -> {tensor_growth['growth_bytes']:,} "
            "bytes (torch allocates outside Python's traced heap — "
            "stochastic — indicative)"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class OpProfilerELI5Walkthrough:
    """
    Narrates the stopwatch recipe in six steps, in plain language,
    on one small seeded matmul.
    """

    def run(self) -> OpProfiler:
        """
        Walk through the recipe and return the profiler so the caller
        can reuse it instead of building a second one (DRY).
        """
        profiler = OpProfiler(repeats=5, warmup=2)
        generator = torch.Generator().manual_seed(SEED)
        a = torch.randn((128, 128), generator=generator)
        b = torch.randn((128, 128), generator=generator)

        print("STEP 1/6 — pick the step to time: a 128x128 matmul")
        print("STEP 2/6 — warm up: run it twice, throw the times away")
        for _ in range(2):
            _ = a @ b  # first-call costs happen here, unmeasured
        print("        (allocation and lazy init are one-time costs)")

        print("STEP 3/6 — repeat under the clock: 5 samples")
        result = profiler.profile_op(lambda: a @ b)
        samples = [round(s, 3) for s in result["samples_ms"]]
        print(f"        samples (ms, stochastic — indicative): {samples}")

        print("STEP 4/6 — summarize with the median, not the mean")
        print(f"        median {result['median_ms']:.3f} ms, range "
              f"{result['min_ms']:.3f}-{result['max_ms']:.3f} ms")

        print("STEP 5/6 — the other stopwatch: CUDA events (if a GPU exists)")
        outcome = profiler.gpu_timing_demo()
        print(f"        gpu branch returned: {outcome!r}")

        print("STEP 6/6 — the notebook: torch.profiler names the kernels")
        table, rows = profiler.profiler_table(lambda: a @ b, row_limit=5)
        print(f"        {rows} averaged rows; first aten row appears "
              "in the table")
        return profiler


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class OpProfilerVisualizer:
    """Renders the card's story: zoo -> methodology -> indicative times."""

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the op zoo and the measurement plan, (b) the CPU vs
        CUDA methodology diagram with the availability branch, (c)
        indicative log-scale timing bars plus the cubing-law and
        memory tables. Returns the saved path for main()'s assert.
        """
        fig = plt.figure(figsize=(13.0, 5.0), constrained_layout=True)
        gs = fig.add_gridspec(2, 3)
        ax_zoo = fig.add_subplot(gs[:, 0])
        ax_method = fig.add_subplot(gs[:, 1])
        ax_bars = fig.add_subplot(gs[0, 2])
        ax_tables = fig.add_subplot(gs[1, 2])

        profiler = OpProfiler(repeats=9, warmup=3)
        zoo = profiler.op_zoo()
        medians = profiler.profile_ops(zoo)

        self._panel_zoo(ax_zoo, zoo)
        self._panel_method(ax_method, profiler)
        self._panel_bars(ax_bars, medians)
        self._panel_tables(ax_tables, profiler)

        fig.suptitle(
            "Card 50 — profiling CPU/GPU tensor operations (timings "
            "stochastic — indicative)", fontsize=12,
        )
        target = save_to if save_to else (
            FIGURES_DIR / "fig_card_50_profiling.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_zoo(self, ax, zoo: Dict[str, Callable[[], object]]) -> None:
        """Panel (a): the op zoo and the measurement plan."""
        ax.axis("off")
        ax.set_title("(a) input: the op zoo + measurement plan", fontsize=10)
        rows = [
            ("matmul_128", "128x128 @ 128x128"),
            ("matmul_256", "256x256 @ 256x256"),
            ("matmul_512", "512x512 @ 512x512"),
            ("elementwise_100k", "100k elements: x*x + 1"),
            ("reduction_1m", "1M elements: sum()"),
        ]
        table = ax.table(
            cellText=rows, colLabels=("op", "work"),
            loc="upper center", cellLoc="left", bbox=[0.0, 0.42, 1.0, 0.55],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8.5)
        ax.text(
            0.5, 0.30,
            "measurement plan (the recipe):\n"
            "1. warmup runs (untimed) — pay one-time costs\n"
            "2. repeat under time.perf_counter\n"
            "3. summarize with the MEDIAN of the samples\n"
            "4. label every number stochastic — indicative",
            ha="center", va="center", fontsize=9,
        )
        ax.text(
            0.5, 0.06,
            "values seeded with SEED = 42 — identical every run;\n"
            "only the TIMINGS over them vary run to run",
            ha="center", va="center", fontsize=8, style="italic",
        )

    def _panel_method(self, ax, profiler: OpProfiler) -> None:
        """Panel (b): the CPU path vs the CUDA-event path + branch."""
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 8)
        ax.axis("off")
        ax.set_title("(b) processing: two stopwatches, one branch",
                     fontsize=10)
        # The branch diamond.
        ax.add_patch(FancyBboxPatch(
            (3.6, 6.7), 2.8, 0.9, boxstyle="round,pad=0.06",
            facecolor="#fff3e0", edgecolor="#ef6c00", linewidth=1.4,
        ))
        ax.text(5.0, 7.15, "cuda.is_available()?", ha="center",
                va="center", fontsize=9)
        # CPU path (this build).
        ax.add_patch(FancyBboxPatch(
            (0.3, 4.2), 4.0, 1.7, boxstyle="round,pad=0.06",
            facecolor="#e8eaf6", edgecolor="#3949ab", linewidth=1.4,
        ))
        ax.text(2.3, 5.05, "CPU path (this sandbox)\nwarmup -> repeats\n"
                "-> perf_counter -> median", ha="center", va="center",
                fontsize=8.5)
        # GPU path (guarded).
        ax.add_patch(FancyBboxPatch(
            (5.7, 4.2), 4.0, 1.7, boxstyle="round,pad=0.06",
            facecolor="#e8f5e9", edgecolor="#2e7d32", linewidth=1.4,
        ))
        ax.text(7.7, 5.05, "GPU path (guarded)\nwarmup -> CUDA events\n"
                "-> synchronize -> elapsed_ms", ha="center", va="center",
                fontsize=8.5)
        ax.annotate("", xy=(2.3, 5.95), xytext=(4.1, 6.7),
                    arrowprops=dict(arrowstyle="->", color="#455a64"))
        ax.annotate("", xy=(7.7, 5.95), xytext=(6.0, 6.7),
                    arrowprops=dict(arrowstyle="->", color="#455a64"))
        ax.text(2.9, 6.45, "False here", fontsize=8, color="#c62828")
        ax.text(6.5, 6.45, "True on GPU hosts", fontsize=8, color="#2e7d32")
        outcome = profiler.gpu_timing_demo()  # prints the card line here
        ax.text(
            5.0, 3.3,
            f"branch outcome on this host: {outcome!r}\n"
            "(the card's snippet prints:\n"
            "\"CUDA not available; skipping GPU timing.\")",
            ha="center", va="center", fontsize=8.5,
        )
        ax.text(
            5.0, 1.2,
            "why synchronize: CUDA launches return before the kernel\n"
            "finishes — without it the host clock times the LAUNCH",
            ha="center", va="center", fontsize=8.5, color="#6a1b9a",
        )

    def _panel_bars(self, ax, medians: Dict[str, float]) -> None:
        """Panel (c) top: indicative medians on a log scale."""
        names = list(medians)
        values = [medians[name] for name in names]
        bars = ax.bar(range(len(names)), values, color="#1565c0")
        ax.set_yscale("log")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=20, fontsize=7, ha="right")
        ax.set_ylabel("median time (ms, log scale)", fontsize=9)
        ax.set_title("(c) outcome: op zoo medians (stochastic — "
                     "indicative)", fontsize=10)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value * 1.15,
                    f"{value:.2f}", ha="center", va="bottom", fontsize=7)
        ax.grid(True, axis="y", alpha=0.3)

    def _panel_tables(self, ax, profiler: OpProfiler) -> None:
        """Panel (c) bottom: the cubing-law and memory tables."""
        ax.axis("off")
        ax.set_title("(c) outcome: cubing law + memory arithmetic",
                     fontsize=10)
        medians, ratios = profiler.matmul_ratio_table((64, 128, 256))
        ratio_rows = [
            (f"{a} -> {b}",
             f"{medians[b] / medians[a]:.1f}x", "8.0x")
            for (a, b) in ratios
        ]
        table = ax.table(
            cellText=ratio_rows,
            colLabels=("matmul size doubled", "measured (indicative)",
                       "predicted"),
            loc="upper center", cellLoc="left", bbox=[0.0, 0.50, 1.0, 0.44],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        memory_rows = [
            ("float32 (1000, 1000)", "4 x 1,000,000", "4,000,000"),
            ("float64 (1000, 1000)", "8 x 1,000,000", "8,000,000"),
            ("int64 (1000, 1000)", "8 x 1,000,000", "8,000,000"),
        ]
        table2 = ax.table(
            cellText=memory_rows,
            colLabels=("tensor", "element_size x numel",
                       "exact bytes (asserted)"),
            loc="upper center", cellLoc="left", bbox=[0.0, 0.02, 1.0, 0.40],
        )
        table2.auto_set_font_size(False)
        table2.set_fontsize(8)
        ax.text(
            0.5, 0.94,
            "memory is exact and asserted; timings are stochastic and "
            "never asserted",
            ha="center", va="center", fontsize=8, style="italic",
            transform=ax.transAxes,
        )


# ======================================================================
# SECTION E — DEMO DRIVER
# ======================================================================

def section(title: str) -> None:
    """Print a visually distinct section header."""
    print()
    print("=" * 78)
    print(f" {title}")
    print("=" * 78)


def main() -> None:
    """Run every section and finish with self-checks (a clean exit = pass)."""
    profiler = OpProfiler(repeats=9, warmup=3)

    section("SECTION A — HAPPY PATH: the stopwatch and the notebook")
    # (1) the recipe on one op — STRUCTURE asserted, never the values.
    generator = torch.Generator().manual_seed(SEED)
    a = torch.randn((256, 256), generator=generator)
    b = torch.randn((256, 256), generator=generator)
    result = profiler.profile_op(lambda: a @ b)
    assert set(result) == {"median_ms", "min_ms", "max_ms", "samples_ms"}
    assert len(result["samples_ms"]) == 9
    assert all(isinstance(s, float) for s in result["samples_ms"])
    assert result["min_ms"] <= result["median_ms"] <= result["max_ms"]
    print(f"matmul 256: median {result['median_ms']:.3f} ms over 9 "
          "repeats (stochastic — indicative)")

    # (2) the op zoo — indicative medians, printed sorted.
    medians = profiler.profile_ops(profiler.op_zoo())
    for name, ms in sorted(medians.items(), key=lambda kv: -kv[1]):
        print(f"[zoo] {name:<18} median {ms:8.3f} ms (stochastic — "
              "indicative)")

    # (3) the cubing law: measured ratios next to the ~8x prediction.
    mm_medians, ratios = profiler.matmul_ratio_table((64, 128, 256))
    for (small, big), ratio in ratios.items():
        print(f"[law] matmul {small} -> {big}: measured {ratio:.1f}x "
              f"(predicted ~8x; stochastic — indicative, NOT asserted)")

    # (4) the guarded GPU branch — the card's snippet, verbatim in shape.
    gpu_outcome = profiler.gpu_timing_demo()
    if not torch.cuda.is_available():
        assert gpu_outcome is None  # the branch decision, never a timing

    # (5) torch.profiler on the CPU activity (verified headless here).
    table, rows = profiler.profiler_table(
        lambda: torch.ones(64, 64) @ torch.ones(64, 64), row_limit=8
    )
    assert rows > 0 and "aten::" in table and "# of Calls" in table
    print(f"[profiler] key_averages table: {rows} rows, aten rows present")

    # (6) memory arithmetic — exact constants, asserted.
    battery = [
        ((1000, 1000), torch.float32, 4_000_000),
        ((1000, 1000), torch.float64, 8_000_000),
        ((1000, 1000), torch.int64, 8_000_000),
        ((100, 100), torch.float32, 40_000),
        ((512, 512, 3), torch.float32, 3_145_728),
        ((2, 3, 4), torch.float64, 192),
    ]
    for shape, dtype, expected in battery:
        actual = profiler.memory_bytes(shape, dtype)
        assert actual == expected, (shape, dtype, actual, expected)
    print(f"[memory] element_size*numel battery OK: {len(battery)} "
          "exact constants (float32 (1000,1000) = 4,000,000 bytes)")

    # (7) tracemalloc honesty: bytes visible, torch tensors not (here).
    growth = profiler.tracemalloc_growth(
        lambda: b"\x00" * (64 * 1024 * 1024), megabytes=64
    )
    print(f"[tracemalloc] 64 MB bytes: traced growth "
          f"{growth['growth_bytes']:,} bytes (stochastic — indicative; "
          "peak >= baseline asserted)")

    # (8) contiguity: same math, different layout (indicative only).
    gen2 = torch.Generator().manual_seed(SEED)
    base = torch.randn((256, 256), generator=gen2)
    permuted = base.t()  # non-contiguous view (card 24)
    contiguous_time = profiler.profile_op(lambda: base @ base)["median_ms"]
    permuted_time = profiler.profile_op(lambda: permuted @ permuted)["median_ms"]
    print(f"[contiguity] contiguous {contiguous_time:.3f} ms vs permuted "
          f"{permuted_time:.3f} ms (stochastic — indicative; card 24)")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = OpProfilerEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[CUDA activity ] {edges.scenario_cuda_activity_on_cpu_host()}")
    print(f"[CUDA event    ] {edges.scenario_cuda_event_without_gpu()}")
    print(f"[tracemalloc   ] {edges.scenario_tracemalloc_blind_spot()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = OpProfilerELI5Walkthrough().run()
    assert walked.repeats == 5

    section("SECTION D — VISUALIZATION")
    fig_path = OpProfilerVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only — structure and branch decisions,
    # memory constants, never a single timing value.
    structure = profiler.profile_op(lambda: None, repeats=3, warmup=1)
    assert set(structure) == {"median_ms", "min_ms", "max_ms", "samples_ms"}
    assert len(structure["samples_ms"]) == 3
    assert profiler.memory_bytes((1000, 1000), torch.float32) == 4_000_000
    assert edges.scenario_missing_value().startswith("caught TypeError")
    assert "ValueError" in edges.scenario_empty_input()
    assert edges.scenario_wrong_type().count("TypeError") == 2
    assert "stochastic" in edges.scenario_extreme_value()
    cuda_line = edges.scenario_cuda_activity_on_cpu_host()
    if not torch.cuda.is_available():
        assert "AssertionError" in cuda_line  # verified on this build
        assert "No activities specified" in cuda_line
    assert edges.scenario_tracemalloc_blind_spot().startswith(
        "64 MB bytes -> traced growth"
    )
    with_gpu = profiler.gpu_timing_demo()  # prints the branch line again
    assert (with_gpu is None) == (not torch.cuda.is_available())
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 50 verified")


if __name__ == "__main__":
    main()
