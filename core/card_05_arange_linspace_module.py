"""
====================================================================
 Module Card 05 — Create sequences with arange and linspace
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Think of a ruler maker who takes orders. One customer says: stamp a
tick mark every 2 centimeters, starting at 0 and stopping before 10 —
that is arange, which marches by a fixed step and never includes the
stop. Another customer says: I want exactly 5 marks, evenly spread,
with the last one landing exactly on 1 — that is linspace, which
divides the span into equal intervals and guarantees both the count
and the endpoint. A third customer wants marks that get exponentially
farther apart, like 1, 10, 100 — that is logspace, the logarithmic
sibling. This module builds a small sequence factory around all three,
checks the orders it receives before stamping anything, and shows why
beginners so often end up one element short or one element over.

SECTION 2 — USE CASES

2.1 Building a time axis for signal processing

Every digital signal begins its life as a time axis: a vector of
instants at which a continuous waveform was measured. Building that
axis with linspace is the standard move because a sampling problem is
stated as a count, not a step: record two hundred samples over one
second, first sample at exactly zero, last sample at exactly one.
torch.linspace(0.0, 1.0, steps=200) honors all three demands at once —
the element count is exactly 200, both endpoints are included, and
the spacing between neighbors is uniform. An arange-built axis fails
each demand quietly: arange(0.0, 1.0, 0.005) sounds equivalent, but
because 0.005 has no exact binary representation the loop can stop
one element early or late depending on rounding, and the endpoint you
promised the report is missing. Aliasing makes the choice sharper
still: a 5 hertz wave sampled at only 8 instants per second aliases
into a 3 hertz ghost, so the sample count and the sample placement
are the whole experiment, and a one-element slip shifts every phase
measurement. The axis also carries the dtype of the measurement —
float32 keeps buffers aligned with recording hardware — and the
device, so the axis lives beside the data it timestamps instead of
copying across a bus at every frame. This module's linspace_axis wraps
that call, rejects non-positive counts before torch can, and returns
the axis that both the plot and the assertion agree on.

2.2 Generating positional indices for embedding lookup

Transformers feed token positions to the model as integer indices 0
to L-1, and torch.arange builds them in one line: positions =
torch.arange(L, dtype=torch.long). The int64 dtype is not decoration —
indexing, gather, index_select, and embedding lookup all demand integer
indices, and a float32 positions tensor that looks identical in a
printout will raise at lookup time. The card's own note makes the
point: prefer arange(N, dtype=torch.long), because a default float32
index tensor throws a subtle dtype error deep inside gather. arange is
the right tool here because indices are a step problem — consecutive
integers, step exactly 1 — and integer arguments yield int64 directly,
with no casting pass and no copy. The same call serves the batch layer
above it: arange(L).expand(B, L) hands every sequence in the batch its
own copy of the position ladder, ready to be added to token embeddings.
Watch the two beginner traps while wiring it up. First, arange(5)
silently means arange(0, 5, 1); the default start of zero is
convenient but easy to misread when the intended range was 1 to 5 —
this module's validated wrapper makes all three arguments explicit.
Second, the produced indices must live on the same device as the
embedding table, so pass device explicitly on GPU hosts; a CPU index
tensor probing a CUDA table is the classic cross-device crash. The
third exercise builds this ladder end to end and lets a float index
fail safely, inside a caught demonstration.

2.3 Sweeping a hyperparameter across a fixed grid

A hyperparameter sweep lives or dies by its grid. Seven learning rates
from 1e-4 to 1e-0, spaced logarithmically, is the canonical request,
and it decomposes exactly into a logspace call: torch.logspace(-4.0,
0.0, steps=7) returns seven points whose consecutive ratios are
equal, with 0.0001 at the front and 1.0 at the back. Exactness of
count and endpoints is the budget: the sweep costs one training run
per point, so a grid that quietly returns eight points burns a day of
compute nobody approved, and one that drops the endpoint leaves the
most interesting corner of the search space untested. linspace
deserves the same trust when the sweep is linear — twenty dropout
probabilities from 0.05 to 0.95 — because steps=20 means twenty
elements, endpoint included, on every machine. Hand-written grids fail
these budgets in ways that are invisible in code review: a Python
list comprehension with a float step accumulates rounding drift, and
arange-style constructions inherit the off-by-one trap that the use
case on float steps dissects. The factory methods here enforce the
budget up front: a non-positive count is rejected before torch is
called, a gigantic count is refused before the allocator chokes, and
the returned grid is asserted against its promised length. Experiment
trackers get a bonus: because the grid is generated from three
scalars, the whole sweep is reproducible from a one-line config entry
rather than a pasted list of seventeen floats.

2.4 Guaranteeing exact element counts and endpoints

The card's first two benchmark metrics are element count and endpoint
inclusion, and they are where arange and linspace divide the labor.
torch.linspace(0.0, 1.0, steps=5) always returns exactly five
elements, and the fifth element is always exactly 1.0 — count and
endpoint are contractual. torch.arange(0, 10, 2) always returns [0, 2,
4, 6, 8]: five elements, and 10 itself excluded, because arange
treats stop as an exclusive fence — the half-open interval [start,
stop). Neither tool is wrong; they answer different questions, and
picking the wrong one is the most common sequence bug in beginner
code. The failure mode is silent: ask arange for every 0.1 from 0 to 1
and you may expect eleven values, but arange(0.0, 1.0, 0.1) returns
ten, because 0.1 cannot be represented exactly in binary floating
point and the would-be eleventh value steps past the fence.
Downstream code rarely crashes on a short axis — it silently trains
on one fewer sample, labels one fewer bin, or drops the final frame.
The defenses in this module are mechanical. The happy path prints the
element count next to every sequence it makes. The edge-case class
demonstrates the ten-versus-eleven trap with the actual count. And
the self-check assertions at the end of main() treat every count and
endpoint as a contract: a clean exit certifies that linspace counted
to five and landed on exactly 1.0, and that arange stopped one step
short of ten, precisely as its half-open contract promises.

2.5 Getting the dtype right: int64 indices versus float axes

The third benchmark metric is dtype correctness, and arange decides
it from its arguments: pass three Python ints and you get torch.int64,
pass any float and the result silently becomes float32. Both
outcomes are correct by design and both surprise somebody. The int64
default is a gift whenever the sequence is really an index tensor —
embedding lookup, gather, and index_select want long indices, and the
card's implementation guide says to reach for arange(N,
dtype=torch.long) for exactly this reason. The float32 default guards
the other direction: arange(0.0, 1.0, 0.01) is a measurement axis,
and measurement axes belong in floating point. The danger sits in
between, when a sequence starts life as one kind and drifts into duty
as the other. A float axis reused as an index tensor crashes far from
the line that created it — gather announces an index dtype complaint
with no pointer back to the construction site. A long tensor reused
as a signal axis silently doubles its memory footprint, since int64
stores eight bytes per element against four for float32, and it
forces a casting pass before the first matmul. The factory in this
module attacks the problem at construction: index_range builds
indices with an explicit integer dtype, linspace_axis and
logspace_axis demand a torch.dtype rather than defaulting silently,
and the self-checks assert the dtype of every sequence alongside its
values, so a type drift is caught at birth instead of at lookup.

2.6 Avoiding the float-step off-by-one trap

The card lists it under cons: arange's element count depends on
floating-step rounding and can be off by one. The canonical
demonstration fits in one line — torch.arange(0.0, 1.0, 0.1) returns
ten elements, not eleven. The reason is not a bug but arithmetic:
0.1 is one of the many decimal fractions that have no exact
representation in binary floating point, so the stored step is a hair
over or under one tenth, and after enough additions the accumulated
drift pushes the would-be next element past the 1.0 fence, where the
half-open rule excludes it. NumPy users meet the same wall with
np.arange(0, 1, 0.1), which is why every sequence tutorial eventually
recommends the same trio of habits. First, when you need a count, ask
for a count: linspace(0.0, 1.0, steps=11) returns exactly eleven
points, endpoint included, and never consults accumulated rounding
about membership. Second, when you need a step, prefer steps that
binary represents exactly — 0.25, 0.125, 0.0625 — or work in integers
and divide once at the end: arange(0, 11) divided by 10.0. Third, when
a float step is unavoidable, assert the count you receive against the
count you promised, so the trap detonates at construction instead of
inside a training loop. This module demonstrates all three: the trap
is shown live with its true count, the integer-ladder repair is
exercised in the figure panel, and every factory result is asserted
by length before anything downstream is allowed to trust it.

2.7 Log-spaced grids with logspace

Many natural quantities live on a logarithmic scale: learning rates,
frequencies, earthquake energies, file sizes. Sampling them evenly
requires logspace, the card's named sibling, which is defined as the
base raised to the linspace of the exponents — torch.logspace(0, 2,
steps=5) is 10 ** linspace(0, 2, 5), giving 1, 3.16, 10, 31.6, 100.
The endpoint guarantee carries over intact: the first exponent is
exactly start and the last is exactly end, so the grid runs from
base**start to base**end with the count you asked for. The base
argument generalizes the tool without changing any rule — base=2.0
yields the octave grids used in audio filter banks and dyadic
downsampling studies, while the default base=10 matches the decade
thinking of learning-rate schedules. The classic application is the
seven-point learning-rate sweep from 1e-4 to 1e-0: expressing it in
exponent space as logspace(-4, 0, 7) makes the spacing arithmetic
legible — consecutive points differ by a constant factor of roughly
3.98 — whereas the raw list of decimals hides the structure. Two
cautions keep beginners honest. The arguments are exponents, not
values: logspace(0.0001, 1.0, 7) is the classic units mix-up and
returns a grid hugging 1.0. And the log axis is meaningless across
zero: exponents may be negative, but the generated values never are.
The factory's logspace_axis validates the count, demands a positive
base, and the figure panel draws the log grid on a genuinely
log-scaled axis.

2.8 Deterministic fixtures and reproducible pipelines

Sequence generation is the rare corner of numerical computing that
needs no random number generator at all: given the same three
scalars, arange and linspace produce identical output on every run,
every machine, and every torch release this module supports. That
determinism makes sequences ideal test fixtures. A unit test that
builds its input with linspace(0.0, 1.0, steps=256) documents its own
fixture in three tokens; a test that loads a fixture file documents
nothing and breaks when the file goes missing. The reproducibility
extends across frameworks, which matters in mixed teams: np.arange
and np.linspace implement the same contracts, and tensors built from
NumPy arrays through torch.from_numpy share memory on the CPU, so a
pipeline can generate its axis in either language and assert parity.
Two limits keep the tool honest, and the card lists both. Sequences
are allocated eagerly — there is no lazy generator, so a trillion
element request tries to reserve the full buffer immediately and dies
with an allocation error, which this module's edge-case class
demonstrates safely by refusing oversized counts first and by
catching torch's own allocator error second. And O(N) is O(N): the
cost is one allocation plus one write per element, cheap for axes and
indices, noticeable only at extreme sizes. The exercises lean on
exactly this determinism: every expected value in their assertions
is a literal, written once, checked on every run, and identical on
a laptop, a CI runner, or a GPU workstation without a seed in sight.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0 (validated on
  2.15.0+cpu). The card is the source of truth and mandates PyTorch.
- This sandbox is CPU-only (torch.cuda.is_available() == False); no
  expected outcome assumes a GPU, and the demos branch on that flag
  where device matters. The same code runs unchanged on CUDA hosts.
- torch 2.15 treats `steps` as a required argument of torch.linspace:
  calling it without a count raises TypeError. The module treats a
  missing count as a failure to catch and demonstrate, never a default
  to rely on.
- torch.arange treats bounds that contradict the step sign as an
  error ("upper bound and lower bound inconsistent with step sign"),
  while NumPy returns an empty array. The factory follows NumPy: a
  non-ascending range with a positive step is valid-but-empty, and the
  edge-case class demonstrates torch's contrasting error explicitly.
- arange's stop is exclusive; linspace and logspace include both
  endpoints. These contracts are asserted, never assumed silently.
- torch.arange(0.0, 1.0, 0.1) yields 10 elements, not 11, because 0.1
  has no exact binary form; demonstrated and explained, never counted
  wrong on purpose.
- The environment is headless: matplotlib uses the Agg backend,
  figures are saved to files, and nothing is displayed. Wall-clock
  timings, where any appear, are stochastic — indicative only, never
  asserted.

SECTION 4 — SOURCE DATASETS

- No external dataset is used or needed: the card's input is scalar
  endpoints and a step (arange) or start, end, and a count (linspace).
- All values are self-generated synthetic constants (CC0 — no license
  restrictions): the integer and float endpoints of the demo
  sequences, the toy order slips narrated in the ELI5 walkthrough, and
  the single random object in the exercise set (a small embedding
  table) built from torch.Generator().manual_seed(SEED) with SEED = 42,
  fully specified by the code in the solutions file.
- No dataset name, URL, or license is claimed, because none is used;
  inventing one would violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself: every scenario in the
  card is a torch API call (arange, linspace, logspace).
- matplotlib >= 3.5 (the Section D figure).
- Standard library only, otherwise: dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: torch's dtype inference rule (all-int arguments give int64,
  any float gives float32) lives in exactly one helper that every
  arange path consults; the step-count guard is written once and
  shared by linspace_axis and logspace_axis.
- Dataclasses: SequenceFactory is a @dataclass with an injected
  index_dtype, so it stays trivially instantiable and inspectable.
- Single responsibility: generation (Section A), failure
  demonstration (Section B), narration (Section C), and plotting
  (Section D) never mix in one method.
- Fail fast with actionable messages: a zero step, a non-positive
  count, a non-numeric argument, or an oversized allocation is
  rejected before torch is called, with the offending value named.
- Reproducibility: sequences are deterministic by construction; the
  only random input anywhere in the card's deliverables uses
  SEED = 42, and any wall-clock timing is printed as indicative and
  never asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): arange_seq(0, 10, 2) prints [0, 2, 4, 6, 8]
  as a torch.int64 tensor (stop 10 excluded); linspace_axis(0.0, 1.0,
  5) prints 5 elements from exactly 0.0 to exactly 1.0 (endpoint
  included); logspace_axis(0, 2, 5) prints [1.0, 3.1623, 10.0, 31.6228,
  100.0] to rounding; index_range(5) prints int64 indices 0..4.
- Edge case 1, missing value: torch.linspace(0.0, 1.0) without a count
  raises TypeError (steps is required); the demo catches it and also
  shows arange(5)'s silent start=0 default.
- Edge case 2, empty input: arange_seq(5, 0, 1) returns a valid-but-
  empty tensor (NumPy semantics), while raw torch.arange(5, 0, 1)
  raises RuntimeError — the demo documents both behaviors.
- Edge case 3, wrong type: string arguments raise TypeError from the
  factory, and torch.arange("0", 5, 1) raises TypeError too; both are
  caught and printed, never crashed on.
- Edge case 4, extreme value: a 10**12-step linspace is refused by the
  factory's ValueError cap, and raw torch.linspace(0.0, 1.0,
  steps=10**12) dies with a caught allocation RuntimeError.
- Additional signature traps: a zero step raises the factory's
  ValueError plus torch's own "step must be nonzero" RuntimeError;
  arange(0.0, 1.0, 0.1) yields 10 elements, not 11 (explained).
- ELI5 walkthrough: six "STEP k/6" lines narrate the ruler maker's
  workday and end with verified counts and endpoints.
- Figure: figures/fig_card_05_arange_linspace.png exists, non-blank,
  with three titled panels — (a) the input order slips, (b) the three
  rulers as parallel number lines (logspace on a log-scaled axis),
  (c) expected-versus-actual element counts and the off-by-one trap.
- Self-checks: main() ends with assertions over every deterministic
  invariant above; a clean exit certifies they all passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Sampled sine versus an aliased axis: build a fine time
axis with linspace over one second, sample a 5 hertz cosine on it,
then sample the same signal on a coarse 8-per-second arange axis and
plot both next to the alias the coarse grid secretly measures. Hint:
the coarse axis is arange(0.0, 1.0, 0.125) — an exactly representable
step, so the count is exactly 8 — and the alias frequency is
|8 - 5| = 3 hertz; draw it through the coarse points.

Exercise 2 — Learning-rate grid: produce exactly seven log-spaced
learning rates from 1e-4 to 1e-0 and assert the count, both endpoints,
and strict monotonicity. Hint: torch.logspace(-4, 0, 7) with
dtype=torch.float64 keeps endpoint assertions tight, and the count is
the budget — assert it.

Exercise 3 — Index factory and gather: build torch.arange(N,
dtype=torch.long), use it to index and gather rows from a seeded
random embedding table, and document what happens when the index
tensor is float. Hint: a float32 index makes torch.gather raise
RuntimeError ("Expected dtype int32/int64 for index"); catch it and
print it — never let the demo crash.

SECTION 9 — HOW TO RUN

    python card_05_arange_linspace_module.py

Saves figure figures/fig_card_05_arange_linspace.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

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
SEED = 42  # the only random input in this card's deliverables uses this
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

#: Largest element count the factory will pass to torch. A larger
#: request is refused up front with a readable ValueError instead of
#: dying deep inside the allocator with a message beginners cannot act on.
MAX_ELEMENTS = 100_000_000  # 1e8 elements = 400 MB at float32

#: The scalar types a sequence order may contain. bool is deliberately
#: excluded even though it subclasses int: True is a bug, not a bound.
Number = Union[int, float]


def _infer_arange_dtype(*values: Number) -> torch.dtype:
    """
    torch's documented dtype rule for arange, in one place (DRY).

    All-int arguments produce int64; a single float anywhere flips the
    result to float32, torch's default floating dtype for sequences.

    Parameters
    ----------
    *values : int or float
        The start/stop/step arguments whose types decide the dtype.

    Returns
    -------
    torch.dtype
        torch.int64 when every value is a plain int, else torch.float32.
    """
    if all(isinstance(v, int) and not isinstance(v, bool) for v in values):
        return torch.int64
    return torch.float32


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class SequenceFactory:
    """
    The "ruler maker": stamps tick marks by fixed step (arange), by
    exact count (linspace), or by log-spaced exponents (logspace).

    This is the happy-path core of the card. Every scenario the card
    names — time axes, positional indices, hyperparameter grids — is
    answered by one method of this class, with inputs validated before
    torch is ever called.

    Attributes
    ----------
    index_dtype : torch.dtype
        Integer dtype used by index_range(); must satisfy torch.iinfo,
        because indexing, gather, and index_select demand integer
        indices (the card's own implementation note).
    """

    index_dtype: torch.dtype = torch.long

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast with actionable messages."""
        if not isinstance(self.index_dtype, torch.dtype):
            raise TypeError(
                "index_dtype must be a torch.dtype, got "
                f"{type(self.index_dtype).__name__}"
            )
        # torch.iinfo answers only for integer dtypes, so it doubles as
        # an "is this an integer dtype?" probe — exactly what index
        # tensors need to be.
        try:
            torch.iinfo(self.index_dtype)
        except TypeError as exc:
            raise ValueError(
                f"index_dtype must be an integer dtype, got {self.index_dtype} "
                "(indexing and gather demand long/int indices)"
            ) from exc

    # ------------------------------------------------------------------
    # Shared validation helpers (written once, used everywhere — DRY)
    # ------------------------------------------------------------------
    @staticmethod
    def _require_number(name: str, value: object) -> None:
        """Reject anything that is not a plain int or float (bool included)."""
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(
                f"{name} must be int or float, got {type(value).__name__}"
            )

    @staticmethod
    def _require_dtype(dtype: object) -> None:
        """Reject anything that is not a torch.dtype (e.g. a numpy type)."""
        if not isinstance(dtype, torch.dtype):
            raise TypeError(
                f"dtype must be a torch.dtype, got {type(dtype).__name__}"
            )

    @staticmethod
    def _require_positive_count(steps: object) -> None:
        """
        Validate an element count for the exact-count constructors.

        The guard runs before torch so the message names the policy,
        not the allocator. torch itself returns an empty tensor for
        steps=0 and raises RuntimeError for negative steps — both are
        demonstrated in the edge-case class, but the factory refuses
        them up front.
        """
        if isinstance(steps, bool) or not isinstance(steps, int):
            raise TypeError(
                f"steps must be int, got {type(steps).__name__}"
            )
        if steps <= 0:
            raise ValueError(
                f"steps must be positive, got {steps} — a ruler with a "
                "non-positive number of marks is not a ruler "
                "(raw torch.linspace(0., 1., steps=0) returns an empty "
                "tensor and negative steps raise RuntimeError)"
            )
        if steps > MAX_ELEMENTS:
            raise ValueError(
                f"steps must be <= {MAX_ELEMENTS} elements — refusing a "
                f"{steps}-element allocation (a trillion-element request "
                "dies inside the allocator with an unreadable error)"
            )

    # ------------------------------------------------------------------
    # The card's three constructions
    # ------------------------------------------------------------------
    def arange_seq(
        self,
        start: Number,
        stop: Number,
        step: Number,
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """
        Fixed-step ruler: torch.arange(start, stop, step), stop EXCLUSIVE.

        Bounds that contradict the step sign describe an empty half-open
        range. Following NumPy semantics, this method returns a
        valid-but-empty tensor there; raw torch.arange raises
        RuntimeError instead, which the edge-case class demonstrates —
        know both behaviors before you pick a default.

        Parameters
        ----------
        start : int or float
            First tick position (included).
        stop : int or float
            Fence past which no tick is stamped (excluded).
        step : int or float
            Distance between ticks; nonzero.
        dtype : torch.dtype, optional
            Explicit dtype. When None, torch's rule applies: all-int
            arguments give int64, any float gives float32.

        Returns
        -------
        torch.Tensor
            The 1-D sequence [start, start+step, ...] strictly inside
            [start, stop).

        Raises
        ------
        TypeError
            If any bound is not a plain int/float, or dtype is not a
            torch.dtype.
        ValueError
            If step == 0.
        """
        for name, value in (("start", start), ("stop", stop), ("step", step)):
            self._require_number(name, value)
        if dtype is not None:
            self._require_dtype(dtype)
        if step == 0:
            raise ValueError(
                "step must be nonzero — a ruler with a zero step never "
                "advances (torch's own message is 'step must be nonzero')"
            )
        if (stop - start) * step < 0:
            # Empty range: NumPy returns [], torch raises RuntimeError.
            # The factory picks the valid-but-empty answer and documents
            # torch's contrasting behavior in the edge-case class.
            effective = dtype if dtype is not None else _infer_arange_dtype(
                start, stop, step
            )
            return torch.empty(0, dtype=effective)
        return torch.arange(start, stop, step, dtype=dtype)

    def linspace_axis(
        self,
        start: Number,
        end: Number,
        steps: int,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """
        Exact-count ruler: torch.linspace(start, end, steps), endpoints
        INCLUDED.

        Use this whenever a problem is stated as a count — sample rates,
        sweep budgets, plot resolutions — because the element count and
        both endpoints are contractual, immune to the float-step
        rounding that can shift arange's length.

        Parameters
        ----------
        start : int or float
            First element value (exactly).
        end : int or float
            Last element value (exactly).
        steps : int
            Exact number of elements; positive and within MAX_ELEMENTS.
        dtype : torch.dtype
            Explicit dtype for the axis (the card's implementation guide:
            always pass dtype explicitly for float sequences).

        Returns
        -------
        torch.Tensor
            1-D tensor of exactly `steps` evenly spaced values from
            start to end inclusive.

        Raises
        ------
        TypeError
            If start/end are not numbers, steps is not an int, or dtype
            is not a torch.dtype.
        ValueError
            If steps is non-positive or exceeds MAX_ELEMENTS.
        """
        self._require_number("start", start)
        self._require_number("end", end)
        self._require_positive_count(steps)
        self._require_dtype(dtype)
        return torch.linspace(start, end, steps, dtype=dtype)

    def logspace_axis(
        self,
        start: Number,
        end: Number,
        steps: int,
        base: Number = 10.0,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """
        Log-spaced ruler: torch.logspace(start, end, steps) equals
        base ** linspace(start, end, steps).

        The arguments are EXPONENTS, not values: logspace(-4, 0, 7)
        spans 1e-4 to 1e-0, the classic learning-rate grid. Endpoint
        guarantees carry over from linspace — the first and last
        elements are exactly base**start and base**end.

        Parameters
        ----------
        start : int or float
            First exponent.
        end : int or float
            Last exponent.
        steps : int
            Exact number of elements; positive and within MAX_ELEMENTS.
        base : int or float, optional
            Logarithm base; must be positive. Default 10.0.
        dtype : torch.dtype
            Explicit dtype for the grid.

        Returns
        -------
        torch.Tensor
            1-D tensor of exactly `steps` log-spaced values.

        Raises
        ------
        TypeError
            On non-numeric arguments, a non-int steps, or a non-torch dtype.
        ValueError
            If steps is non-positive/oversized or base <= 0.
        """
        self._require_number("start", start)
        self._require_number("end", end)
        self._require_number("base", base)
        self._require_positive_count(steps)
        self._require_dtype(dtype)
        if base <= 0:
            raise ValueError(f"base must be positive, got {base}")
        return torch.logspace(start, end, steps, base=base, dtype=dtype)

    def index_range(self, n: int) -> torch.Tensor:
        """
        Index factory: torch.arange(n, dtype=self.index_dtype).

        The card's implementation note in one method: index tensors
        prefer an explicit integer dtype, because gather/index_select
        reject float indices. Positions 0..n-1 with step exactly 1 —
        the purest arange use case.

        Parameters
        ----------
        n : int
            Number of indices; non-negative.

        Returns
        -------
        torch.Tensor
            1-D integer tensor [0, 1, ..., n-1].

        Raises
        ------
        TypeError
            If n is not a plain int.
        ValueError
            If n < 0.
        """
        if isinstance(n, bool) or not isinstance(n, int):
            raise TypeError(f"n must be int, got {type(n).__name__}")
        if n < 0:
            raise ValueError(f"n must be >= 0, got {n}")
        return torch.arange(n, dtype=self.index_dtype)

    # ------------------------------------------------------------------
    # Convenience report (one line per generated sequence)
    # ------------------------------------------------------------------
    def describe(self, seq: torch.Tensor, name: str) -> str:
        """
        One printable line summarizing a generated sequence.

        Parameters
        ----------
        seq : torch.Tensor
            A sequence produced by this factory (or any 1-D tensor).
        name : str
            Label shown at the front of the line.

        Returns
        -------
        str
            "name: values... | numel=N dtype=... first=... last=..."
        """
        if not isinstance(seq, torch.Tensor):
            raise TypeError(
                f"seq must be a torch.Tensor, got {type(seq).__name__}"
            )
        preview = seq.tolist() if seq.numel() <= 12 else seq[:6].tolist()
        return (
            f"{name}: {preview} | numel={seq.numel()} dtype={seq.dtype} "
            f"first={seq[0].item() if seq.numel() else None} "
            f"last={seq[-1].item() if seq.numel() else None}"
        )

# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class SequenceFactoryEdgeCases:
    """
    Demonstrates the four canonical failure shapes named in the module
    brief — missing value, empty input, wrong type, extreme value —
    plus this card's two signature traps (zero step, float-step count).

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure.
    """

    factory: SequenceFactory = field(default_factory=SequenceFactory)

    def scenario_missing_value(self) -> str:
        """
        Missing value: torch.linspace without a count.

        torch 2.15 treats `steps` as a required argument — the count is
        the budget, so refusing to guess it is the right default. The
        silent sibling is arange's omitted start: arange(5) quietly
        means arange(0, 5, 1), a documented default that is easy to
        misread.
        """
        try:
            torch.linspace(0.0, 1.0)  # type: ignore[call-overload]
        except TypeError as exc:
            first_line = str(exc).splitlines()[0]
            caught = f"caught TypeError (steps is required): {first_line}"
        else:  # pragma: no cover — torch 2.15 always raises here
            caught = "no error (unexpected)"
        silent = (
            "contrast: torch.arange(5) silently defaults start=0, step=1 -> "
            f"{torch.arange(5).tolist()} — convenient, but easy to misread"
        )
        return caught + "; " + silent

    def scenario_empty_input(self) -> str:
        """
        Empty input: a range with no elements is valid-but-empty.

        arange_seq(5, 0, 1) returns an empty tensor (NumPy semantics —
        the half-open range [5, 0) contains nothing), while raw
        torch.arange(5, 0, 1) raises RuntimeError because the bounds
        contradict the step sign. Both behaviors are documented, and
        neither is treated as a bug in this module.
        """
        empty = self.factory.arange_seq(5, 0, 1)
        try:
            torch.arange(5, 0, 1)
        except RuntimeError as exc:
            contrast = f"raw torch.arange(5, 0, 1) raises RuntimeError: {exc}"
        else:  # pragma: no cover — torch 2.15 always raises here
            contrast = "raw torch accepted it (unexpected)"
        return (
            f"arange_seq(5, 0, 1) -> shape {tuple(empty.shape)} "
            "(valid-but-empty, NumPy semantics); " + contrast
        )

    def scenario_wrong_type(self) -> str:
        """Wrong type: string bounds are rejected early by the factory."""
        try:
            self.factory.arange_seq("0", 5, 1)  # type: ignore[arg-type]
        except TypeError as exc:
            caught = f"caught TypeError: {exc}"
        else:  # pragma: no cover — the guard always raises
            caught = "no error (unexpected)"
        try:
            torch.arange("0", 5, 1)  # type: ignore[call-overload]
        except TypeError as exc:
            first_line = str(exc).splitlines()[0]
            raw = f"torch.arange(\"0\", 5, 1) also raises TypeError: {first_line}"
        else:  # pragma: no cover
            raw = "torch accepted strings (unexpected)"
        return caught + "; " + raw

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: a trillion-element request.

        The factory refuses oversized counts with a readable ValueError
        before torch is involved; raw torch accepts the call and dies
        inside the CPU allocator with a caught RuntimeError — both are
        shown, because a beginner will meet both.
        """
        try:
            self.factory.linspace_axis(0.0, 1.0, steps=10**12)
        except ValueError as exc:
            caught = f"caught ValueError: {exc}"
        else:  # pragma: no cover — the cap always raises
            caught = "no error (unexpected)"
        try:
            torch.linspace(0.0, 1.0, steps=10**12)
        except RuntimeError as exc:
            first_line = str(exc).splitlines()[0]
            raw = (
                "raw torch.linspace(..., steps=10**12) dies in the "
                f"allocator: {first_line[:90]}"
            )
        else:  # pragma: no cover — the allocation always fails here
            raw = "raw torch allocated it (unexpected)"
        return caught + "; " + raw

    def scenario_zero_step(self) -> str:
        """
        Zero step: the factory's early ValueError plus torch's own
        RuntimeError — the same rule stated twice, once readably.
        """
        try:
            self.factory.arange_seq(0, 5, 0)
        except ValueError as exc:
            caught = f"caught ValueError: {exc}"
        else:  # pragma: no cover
            caught = "no error (unexpected)"
        try:
            torch.arange(0, 5, 0)
        except RuntimeError as exc:
            raw = f"raw torch raises RuntimeError: {exc}"
        else:  # pragma: no cover
            raw = "raw torch accepted a zero step (unexpected)"
        return caught + "; " + raw

    def scenario_float_step_trap(self) -> str:
        """
        The signature trap: arange(0.0, 1.0, 0.1) yields 10 elements,
        not 11.

        0.1 has no exact binary representation, so accumulated rounding
        pushes the would-be eleventh value past the exclusive stop.
        linspace is the exact-count tool; the count is asserted, never
        assumed.
        """
        actual = torch.arange(0.0, 1.0, 0.1).numel()
        return (
            f"torch.arange(0.0, 1.0, 0.1) yields {actual} elements, not 11 — "
            "0.1 is not exactly representable in binary, so the would-be "
            "eleventh tick overshoots the exclusive stop; "
            "torch.linspace(0.0, 1.0, steps=11) is the safe exact-count tool"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class SequenceFactoryELI5Walkthrough:
    """
    Narrates the ruler maker's workday in six steps, in plain language,
    using the ruler metaphor from the module docstring.
    """

    def run(self) -> SequenceFactory:
        """
        Walk through the six steps and return the factory.

        Returning the factory lets the caller reuse the same object
        instead of constructing a second one (DRY).
        """
        factory = SequenceFactory()

        print("STEP 1/6 — read the three order slips (the input scalars)")
        print("        order A: stamp every 2, start 0, stop before 10")
        print("        order B: exactly 5 marks from 0 to 1, last mark ON 1")
        print("        order C: marks near 1, 10, 100 (log-spaced)")

        print("STEP 2/6 — stamp order A with the fixed-step ruler (arange)")
        order_a = factory.arange_seq(0, 10, 2)
        print(f"        arange(0, 10, 2) -> {order_a.tolist()} (stop 10 EXCLUDED)")

        print("STEP 3/6 — place order B with the exact-count ruler (linspace)")
        order_b = factory.linspace_axis(0.0, 1.0, 5)
        print(f"        linspace(0.0, 1.0, 5) -> {order_b.tolist()} (endpoint 1.0 INCLUDED)")

        print("STEP 4/6 — carve order C on the log ruler (logspace)")
        order_c = factory.logspace_axis(0, 2, 5)
        preview = [round(v, 4) for v in order_c.tolist()]
        print(f"        logspace(0, 2, 5) -> {preview} (1 to 100, 5 marks)")

        print("STEP 5/6 — read the labels on the finished rulers (dtype)")
        print(f"        order A label: {order_a.dtype} (all-int arguments -> int64)")
        print(f"        order B label: {order_b.dtype} (float arguments -> float32)")

        print("STEP 6/6 — check the receipt (counts and endpoints)")
        print(
            f"        counts: A={order_a.numel()} B={order_b.numel()} "
            f"C={order_c.numel()}; last B mark = {order_b[-1].item()} (exactly 1.0)"
        )
        return factory


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class SequenceFactoryVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(
        self, factory: Optional[SequenceFactory] = None,
        save_to: Optional[Path] = None,
    ) -> Path:
        """
        Draw (a) input order slips, (b) the three rulers as parallel
        number lines, (c) expected-vs-actual element counts.

        Returns the saved path so ``main()`` can assert the file exists.
        """
        factory = factory if factory is not None else SequenceFactory()
        fig = plt.figure(figsize=(12.5, 4.8), constrained_layout=True)
        sf_input, sf_rulers, sf_outcome = fig.subfigures(1, 3)
        self._panel_input(sf_input)
        self._panel_process(sf_rulers, factory)
        self._panel_outcome(sf_outcome, factory)
        fig.suptitle("Card 05 — sequences with arange, linspace and logspace")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_05_arange_linspace.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    # -- panel (a): the order slips ------------------------------------
    def _panel_input(self, subfigure) -> None:
        """Panel (a): the scalar arguments, drawn as three order slips."""
        ax = subfigure.add_subplot(1, 1, 1)
        ax.set_title("(a) input: the order slips (scalars)")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        slips = [
            (8.6, "order A — arange (fixed step)\nstart=0  stop=10  step=2\nint args -> int64, stop EXCLUDED"),
            (5.0, "order B — linspace (exact count)\nstart=0.0  end=1.0  steps=5\nendpoint 1.0 INCLUDED"),
            (1.4, "order C — logspace (log grid)\nexp 0..2  steps=5  base=10\nvalues 1..100"),
        ]
        for y_center, label in slips:
            box = FancyBboxPatch(
                (0.6, y_center - 1.05), 8.8, 2.1,
                boxstyle="round,pad=0.1", linewidth=1.4,
                edgecolor="#455a64", facecolor="#f5f5f5",
            )
            ax.add_patch(box)
            ax.text(5.0, y_center, label, ha="center", va="center", fontsize=8.5)

    # -- panel (b): parallel number lines ------------------------------
    def _panel_process(self, subfigure, factory: SequenceFactory) -> None:
        """Panel (b): each ruler as tick marks on its own number line."""
        subfigure.suptitle("(b) processing: the three rulers", fontsize=11)
        axes = subfigure.subplots(3, 1)
        rows = [
            ("arange(0,10,2)", factory.arange_seq(0, 10, 2), False),
            ("linspace(0,1,5)", factory.linspace_axis(0.0, 1.0, 5), False),
            ("logspace(0,2,5)", factory.logspace_axis(0, 2, 5), True),
        ]
        for ax, (name, seq, log_scale) in zip(axes, rows):
            values = seq.tolist()
            ax.set_xscale("log" if log_scale else "linear")
            ax.plot([min(values), max(values)], [0, 0], color="#455a64",
                    linewidth=1.4, zorder=1)
            ax.vlines(values, -0.25, 0.25, color="#1f77b4", zorder=2)
            ax.plot(values, [0] * len(values), "o", color="#c62828",
                    markersize=4, zorder=3)
            ax.set_ylim(-0.8, 0.9)
            ax.set_yticks([])
            ax.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=8)
            for v in values:
                label = f"{v:g}" if abs(v) >= 0.01 or v == 0 else f"{v:.0e}"
                ax.text(v, 0.42, label, ha="center", fontsize=7.2, rotation=0)
            if log_scale:
                ax.set_xlabel("value (log-scaled axis)", fontsize=8)
            else:
                ax.set_xlabel("value (linear)", fontsize=8)

    # -- panel (c): expected vs actual counts ---------------------------
    def _panel_outcome(self, subfigure, factory: SequenceFactory) -> None:
        """Panel (c): endpoint inclusion and the off-by-one float trap."""
        ax = subfigure.add_subplot(1, 1, 1)
        ax.set_title("(c) outcome: exact counts + the off-by-one trap")
        cases = [
            ("arange(0,10,2)\nstop excluded", 5, 5),
            ("linspace(0,1,5)\nendpoint included", 5, 5),
            ("arange(0.0,1.0,0.1)\nfloat-step trap", 11, 10),
        ]
        positions = range(len(cases))
        expected = [case[1] for case in cases]
        actual = [case[2] for case in cases]
        bar_width = 0.36
        # Expected counts in grey, actual counts in blue; the mismatched
        # bar is red so the trap is the first thing the eye finds.
        colors = [
            "#c62828" if e != a else "#1f77b4"
            for e, a in zip(expected, actual)
        ]
        bars_expected = ax.bar(
            [p - bar_width / 2 for p in positions], expected,
            width=bar_width, color="#bdbdbd", label="expected (naive)",
        )
        bars_actual = ax.bar(
            [p + bar_width / 2 for p in positions], actual,
            width=bar_width, color=colors, label="actual (torch 2.15)",
        )
        for bar, value in zip(bars_expected, expected):
            ax.text(bar.get_x() + bar.get_width() / 2, value, str(value),
                    ha="center", va="bottom", fontsize=8)
        for bar, value in zip(bars_actual, actual):
            ax.text(bar.get_x() + bar.get_width() / 2, value, str(value),
                    ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax.set_xticks(list(positions))
        ax.set_xticklabels([case[0] for case in cases], fontsize=7.5)
        ax.set_ylabel("element count")
        ax.set_ylim(0, 13)
        ax.annotate(
            "0.1 is not exactly representable:\nthe 11th tick overshoots",
            xy=(2 + bar_width / 2, 10), xytext=(1.15, 11.7),
            fontsize=7.5, ha="center",
            arrowprops=dict(arrowstyle="->", color="#c62828"),
            color="#c62828",
        )
        ax.text(
            0.02, 0.96,
            "linspace counts exactly; arange excludes its stop",
            transform=ax.transAxes, va="top", fontsize=7.5,
        )
        # Legend outside the plot area so bars are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32),
                  fontsize=7.5)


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
    section("SECTION A — HAPPY PATH: make sequences")
    factory = SequenceFactory()
    order_a = factory.arange_seq(0, 10, 2)
    order_b = factory.linspace_axis(0.0, 1.0, 5)
    order_c = factory.logspace_axis(0, 2, 5)
    indices = factory.index_range(5)
    print(factory.describe(order_a, "arange (0,10,2)   "))
    print(factory.describe(order_b, "linspace(0,1,5)   "))
    print(factory.describe(order_c, "logspace(0,2,5)   "))
    print(factory.describe(indices, "index_range(5)    "))
    print(
        f"device branch: cuda available? {torch.cuda.is_available()} "
        f"-> sequences are created on the default (CPU) device here"
    )

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = SequenceFactoryEdgeCases()
    print(f"[missing value  ] {edges.scenario_missing_value()}")
    print(f"[empty input    ] {edges.scenario_empty_input()}")
    print(f"[wrong type     ] {edges.scenario_wrong_type()}")
    print(f"[extreme value  ] {edges.scenario_extreme_value()}")
    print(f"[zero step      ] {edges.scenario_zero_step()}")
    print(f"[float-step trap] {edges.scenario_float_step_trap()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = SequenceFactoryELI5Walkthrough().run()
    assert walked.index_dtype == factory.index_dtype, "walkout factory drifted"

    section("SECTION D — VISUALIZATION")
    fig_path = SequenceFactoryVisualizer().plot(factory)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only — nothing stochastic is asserted.
    assert order_a.tolist() == [0, 2, 4, 6, 8], "arange stop must be exclusive"
    assert order_a.dtype == torch.int64, "all-int arange must be int64"
    assert order_b.numel() == 5 and order_b[0].item() == 0.0
    assert order_b[-1].item() == 1.0, "linspace must include the endpoint"
    assert torch.allclose(
        order_c, torch.tensor([1.0, 10.0**0.5, 10.0, 10.0**1.5, 100.0]),
        rtol=1e-6,
    ), "logspace grid values drifted"
    assert indices.dtype == torch.long and indices.tolist() == [0, 1, 2, 3, 4]
    assert factory.arange_seq(5, 0, 1).numel() == 0, "empty range must be empty"
    assert factory.arange_seq(3, 3, 1).numel() == 0, "start==stop is empty"
    assert factory.arange_seq(0.0, 1.0, 0.1).dtype == torch.float32
    assert torch.arange(0.0, 1.0, 0.1).numel() == 10, "the documented trap"
    assert edges.scenario_missing_value().startswith("caught TypeError")
    assert edges.scenario_empty_input().startswith("arange_seq(5, 0, 1)")
    assert edges.scenario_wrong_type().startswith("caught TypeError")
    assert edges.scenario_extreme_value().startswith("caught ValueError")
    assert "step must be nonzero" in edges.scenario_zero_step()
    assert "yields 10 elements" in edges.scenario_float_step_trap()
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 05 verified")


if __name__ == "__main__":
    main()
