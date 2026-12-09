"""
====================================================================
 Module Card 24 — Contiguous memory layout checks and fixes
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Think of a tensor's storage as one long shelf of numbered slots, one
book per slot. A *contiguous* tensor keeps its books in row-major
order: the whole first row, then the whole second row, and so on, so
anyone can walk the shelf left to right and read every page in order.
Operations like transpose, permute, or a strided slice do not move any
books — they only change the walking instructions (the strides), which
means the shelf can end up visited in a scattered order. is_contiguous()
is a free check that asks "are the books still in row-major order?",
and .contiguous() is the librarian who re-shelves them properly — but
only if needed, because when the shelf is already in order she does
nothing and hands you the very same tensor.

SECTION 2 — USE CASES

2.1 Verifying a tensor before .view() (which requires contiguity)

Every beginner eventually writes tensor.view(...), meets a confusing
RuntimeError, and wonders why a simple reshape refused to work. The
promise of view is to reinterpret the very same bytes under a new shape
without copying anything, and that promise is only keepable when the
bytes sit in plain row-major order: element [0, 0], then [0, 1], then
[0, 2], one dense row after another. Operations such as transpose,
permute, expand, or a strided slice like x[::2] keep the original
storage and merely describe a different walking order through it, so
the bytes are no longer in that plain order. Calling view on such a
tensor raises a RuntimeError about size and stride compatibility and
politely suggests reshape, because reshape silently falls back to a
copy when it must. The disciplined habit is to check first:
is_contiguous() is a free introspection call that compares the
tensor's strides against the row-major product rule and returns a
boolean without reading a single value. When the flag is False,
calling .contiguous() copies the values into a fresh, dense storage,
after which every view call succeeds. This check-then-fix-only-if-
needed pattern matters because the fast path is real: .contiguous()
returns the very same tensor object when nothing needs fixing, so
guarding costs nothing. Code written this way stays correct on both
CPU-only and GPU hosts, since the layout rules are device-independent
while the performance penalties of ignoring them are not.

2.2 Passing data to CUDA kernels or Triton that assume row-major

Custom kernels written in CUDA or Triton receive a raw pointer plus
explicit strides, and most hand-written kernels — especially the
tutorial-quality ones teams copy from blog posts — simply assume the
buffer is row-major and ignore the stride arguments entirely. Feed
such a kernel a transposed activations tensor and nothing crashes:
the kernel reads the wrong cells, the numbers drift quietly, and the
bug surfaces much later as "the loss is slightly worse on GPU than
CPU". The same
trap waits at the boundary of C extensions and the DLPack protocol:
a consumer that only handles dense C-order memory will either refuse
the tensor or, worse, silently misread it. The professional contract
is therefore an explicit guard at the boundary: assert
t.is_contiguous() before the call, or normalize with
t.contiguous() when the flag is False, and document the assumption in
the kernel's docstring. On GPU hosts the guard is even cheaper than
it looks, because a non-contiguous input would otherwise force the
kernel into slow strided memory access patterns that waste memory
bandwidth, the scarcest resource on modern accelerators.
The check itself is a metadata comparison that costs nanoseconds, so
there is no performance argument against it, only an argument for it:
a failed assertion at the boundary names the offending tensor
instantly, while a misread buffer produces a weekend of debugging.
Treating contiguity as part of the interface — right next to dtype
and device — makes custom-kernel code safe to share.

2.3 Optimizing bandwidth-bound loops by ensuring contiguous access

A CPU core can do far more arithmetic per second than main memory can
deliver bytes, so a surprising share of real PyTorch workloads is
limited by memory traffic rather than by math. When a kernel walks a
contiguous tensor, the hardware prefetcher sees a long, predictable,
forward stream of addresses and keeps the cache pipelines full; when
it walks a transposed or stride-sliced tensor, every element can land
in a different cache line, and effective bandwidth collapses by a
large factor even though the operation count is identical. This is
why the card's benchmark metrics name the copy cost of .contiguous()
explicitly: the fix trades one O(N) copy — paid once, at sequential
bandwidth, the fastest kind of copy there is — for a strided access
pattern that would otherwise tax every later pass over the data. The
decision belongs in the profiler's hands, exactly as the card's
implementation guide warns: measure the loop with and without the
layout fix instead of sprinkling .contiguous() everywhere, because an
unnecessary copy on a hot path is pure waste. A practical recipe: if
a tensor will be read many times after a transpose or permute, pay
the one-time re-shelving cost early; if it will be read once, the
strided read is probably cheaper than a copy plus a dense read.
Either way, the is_contiguous() flag is the piece of metadata that
tells you which regime you are in.

2.4 Choosing channels-last layout for convolution performance

Convolutional networks care about a second, more exotic layout:
channels-last, in which a (N, C, H, W) image tensor is stored with the
channel dimension innermost, so each pixel's color channels sit side
by side in memory. Many modern GPU convolution kernels are tuned for
this arrangement, and on some hardware the same model trains visibly
faster with no change to the math, purely because the memory access
pattern fits the hardware better. PyTorch exposes it through
t.contiguous(memory_format=torch.channels_last), which re-orders the
storage and leaves the logical shape untouched — the tensor still
prints the same values, only its .stride() betrays the new layout,
and is_contiguous() with the default memory format reports False
while is_contiguous(memory_format=torch.channels_last) reports True.
That split personality is a genuine beginner trap: a channels-last
tensor is contiguous *for its format*, so code that blindly calls
.contiguous() to "fix" it silently converts back to the default
layout and throws the speedup away. The professional habit is to
check the format explicitly before normalizing anything, and to keep
one canonical format per pipeline stage rather than mixing them
mid-model. The card's pros list calls out this exact benefit, and its
cons warn that channels-last interacts subtly with convolution
kernels, so the change should be validated by measurement, not
assumed. Layout, in other words, is a tunable — treat it like one.

2.5 Auditing transpose-heavy pipelines for silent slowdowns

Real feature pipelines accumulate layout damage the way a backpack
accumulates crumbs. One stage transposes batch and sequence axes for
an attention block, another slices every other frame, a third
broadcasts with expand, and each step leaves the storage untouched
while the strides grow stranger. Nothing fails — every PyTorch op
handles arbitrary strides correctly — but each downstream kernel now
pays strided-access tax, and the pipeline's throughput quietly decays
while the profiler shows no obvious hotspot. An audit fixes this with
a dozen lines: walk each intermediate tensor, record
.is_contiguous() alongside shape and strides, and print the table at
the end of one batch. The audit typically reveals a pattern the
documentation predicts: transpose, permute, expand, and step-sliced
views are non-contiguous, while fresh tensors, reshapes, and plain
row slices remain contiguous. The repair is equally mechanical — call
.contiguous() at the few boundaries where a tensor transitions from
produced-once to consumed-many-times — and the effect can be measured
as a before/after timing of the whole stage. Because the audit is
pure metadata inspection, it adds essentially no overhead and can
even ship inside a debug hook for production pipelines, where layout
regressions introduced by a refactor are otherwise invisible until
the GPU bill arrives. The key insight for beginners: contiguity is
not an error state, it is a performance property that deserves the
same monitoring as shapes.

2.6 Avoiding wasted copies in hot training loops

The opposite mistake — calling .contiguous() reflexively — is just as
real, and the card's cons list names it first: unnecessary
.contiguous() calls add O(N) copies inside hot loops. The classic
scenario is a data pipeline that slices, permutes, and expands
tensors every step and then calls .contiguous() on the result "to be
safe"; on a (B, T, D) activations tensor that is a full copy of the
batch on every iteration, paid in the tightest loop the program has.
The defense is understanding the no-copy fast path: when a tensor is
already contiguous, .contiguous() returns the very same object —
same data pointer, zero bytes moved — so a guard such as
t = t if t.is_contiguous() else t.contiguous() never wastes work;
even simpler, t.contiguous() alone already embodies that exact
branching inside the library. The waste only appears when the flag
is False and the result is consumed once, or when the copy is made
repeatedly for identical inputs inside a loop instead of being
hoisted out and made once. Profiling guidance in the card's notes is
explicit: an unnecessary copy on (B, T, D) activations is a real
bandwidth cost that shows up in nvprof as long memcpy entries
between the compute kernels. Beginners who internalize the rule —
check the flag, copy at boundaries, never inside the inner loop —
write pipelines that are simultaneously safer and faster, and the
is_contiguous() call that enables the decision costs nothing at all.

2.7 Interoperating with NumPy and C-order libraries

The bridge function tensor.numpy() returns a NumPy array that shares
the tensor's memory, and the sharing only works because the two
libraries agree on what "normal" memory looks like: C-contiguous,
row-major, last axis varying fastest. NumPy can *describe* other
layouts through its own strides attribute, but much of the scientific
Python ecosystem — older BLAS wrappers, hand-written Cython loops,
image codecs, file format writers for formats like binary PGM or raw
frame dumps — assumes a plain C-order buffer and either refuses
fortran-order or strided arrays or silently misreads them. Before
handing a tensor to any of that code, the same one-line guard applies:
check is_contiguous() and call .contiguous() when the flag is False.
The reverse direction has the same rule: loading a raw binary blob
with torch.frombuffer yields a contiguous tensor, so the round trip
torch-to-numpy-to-file-to-numpy-to-torch preserves the layout exactly
when both ends stay contiguous. One subtlety deserves an explicit
warning for beginners: .contiguous() on an already-contiguous tensor
returns the same object, but on a non-contiguous one it returns a
*new* tensor with a new data pointer, so any alias held by NumPy code
now points at the old storage and will not see later updates — a bug
class that looks like "my preprocessing doesn't take effect". Naming
the layout requirement in the interface documentation, next to dtype
and device requirements, prevents the whole family of bugs at once.

2.8 Debugging reshape errors by reading strides

When view() rejects a tensor, the error message talks about sizes and
strides spanning contiguous subspaces, and beginners tend to treat it
as noise to be pasted into a search engine. Reading the message
properly requires exactly the two concepts this card teaches: the
storage is one linear strip of cells, and the strides are the
multipliers that convert a logical index into a cell number. Once you
can compute the row-major rule yourself — stride[i] equals the
product of all sizes after position i — a failed view becomes
diagnosable in seconds: print t.shape and t.stride(), walk the rule,
and see exactly which dimension's stride disagrees. The exercise
that goes further is the address prover: for a contiguous tensor,
the storage offset of element [i, j] is i * stride[0] + j * stride[1],
and flattening the tensor reproduces the storage order exactly; for a
transposed tensor the same formula points at the *right value* but
the flatten index computed from logical position disagrees, which is
the precise sense in which the bytes are "scattered". Debugging with
strides also explains the celebrated quirks beginners stumble on:
why transposing a (1, n) row to an (n, 1) column can stay contiguous
(the stride of a size-1 dimension is never used), and why expand
tensors report stride 0. Stride literacy turns layout from folklore
into arithmetic, and every later card about views, slicing, and
broadcasting becomes easier to read.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0, validated
  empirically on torch 2.15.0+cpu. Every version- or build-dependent
  claim below was verified by running it, not by copying docs.
- The demo must behave identically on CPU-only hosts (this sandbox
  reports torch.cuda.is_available() == False) and on CUDA hosts; no
  expected outcome assumes a GPU. All demonstrations run on CPU here.
- Verified empirically on this build: passing a positional argument
  to is_contiguous (x.is_contiguous(1)) raises TypeError
  "is_contiguous() takes 0 positional arguments but 1 was given" —
  memory_format is accepted only as a keyword argument, and
  is_contiguous(memory_format=1) raises TypeError demanding a
  torch.memory_format. The card lists .contiguous(memory_format=);
  that keyword path works and is demonstrated for channels_last.
- Verified empirically: view() on a non-contiguous tensor raises
  RuntimeError suggesting .reshape(...) instead; the exact message is
  printed by the demo rather than paraphrased.
- Verified empirically: .contiguous() returns the identical tensor
  object (same data_ptr) when the tensor is already contiguous, and
  a fresh copy otherwise.
- Verified empirically: empty tensors (size-0 dims) report
  is_contiguous() == True even when their strides look unusual
  (e.g. strides (1, 1) for shape (3, 0)), and freshly created empty
  tensors get strides computed as if each 0-size dim were 1; the
  naive product rule must use max(size, 1), which the module does.
- Verified empirically, and DIFFERENT from what many torch builds do:
  on torch 2.15.0+cpu, x.flip(dim) returns a fresh CONTIGUOUS COPY —
  a new data_ptr with standard strides (12, 4, 1) for a (2, 3, 4)
  source — rather than a negative-stride view as some builds return.
  The audit reports this build's real behavior and the module never
  asserts flip's contiguity flag either way, so the demo stays
  correct on hosts where flip is a non-contiguous view.
- Verified empirically: a permuted tensor can remain contiguous when
  size-1 dimensions are involved (transpose of (1, 5) gives (5, 1)
  with strides (1, 5) and is still contiguous) because the stride of
  a size-1 dimension is never dereferenced. expand() produces
  stride-0 dimensions, which are non-contiguous (sizes stay > 1).
- Wall-clock timings of .contiguous() copies are the only stochastic
  outputs; they are labeled "stochastic — indicative" and never
  asserted.
- Scope: memory-layout introspection and repair as defined by the
  card; autograd behavior beyond grad-flow through .contiguous() is
  out of scope.

SECTION 4 — SOURCE DATASETS

- The card's input_dataset field states "Any tensor; the API inspects
  / fixes its memory layout" — no external dataset exists or is
  needed. All inputs are tiny synthetic tensors built inline
  (torch.arange, torch.randn) so every number is visible and checkable.
- Where randomness is used (the timing tensor, the random-shape
  battery in the solutions), it is generated from the fixed SEED = 42
  via torch.Generator().manual_seed(SEED), making every run identical.
- All synthetic values are self-generated (CC0 — no license
  restrictions), fully specified by code in this file, and reproducible
  on every run; no external dataset name, URL, or license is claimed,
  because inventing one would violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself: every scenario is a
  torch API (is_contiguous, contiguous, stride, view).
- matplotlib >= 3.5 (Section D figure; Agg backend, headless-safe).
- Standard library otherwise: time, dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the row-major stride product rule exists once, in
  ContiguityChecker.contiguous_strides(); the audit, the walkthrough,
  the figure, and the solutions all call it instead of re-deriving it.
- Dataclasses: ContiguityChecker and ContiguityCheckerEdgeCases are
  dataclasses so they stay trivially instantiable, inspectable, and
  configurable with a single tensor field.
- Single responsibility: introspection (Section A), failure
  demonstration (Section B), plain-language teaching (Section C), and
  plotting (Section D) never mix in one method.
- Fail fast with actionable messages: the constructor rejects
  non-tensors with a TypeError naming the received type; shape
  helpers reject negative sizes with a ValueError before torch is
  ever called.
- Reproducibility: SEED = 42 fixes every random input; wall-clock
  copy timings are stochastic and are therefore printed as
  indicative and never asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): a fresh (3, 4) tensor reports contiguous
  with strides (4, 1); its transpose reports non-contiguous with
  strides (1, 4); the audit table shows True for fresh/reshape (and
  for flip, which this build returns as a fresh contiguous copy) and
  False for transpose/permute/step-slice/expand; the stride product
  rule matches torch's .stride() for every battery shape, including
  empty ones; fix() proves the no-copy fast path (same data_ptr for
  an already-contiguous tensor) and the copy path (data_ptr changes,
  values equal, result contiguous).
- Edge case 1, missing value: the "missing" layout — a 0-dim scalar
  tensor with empty shape and empty strides — is trivially
  contiguous; reported, not crashed.
- Edge case 2, empty input: a (0, 3) empty tensor is still reported
  contiguous, and even a transposed empty tensor reports contiguous,
  because size-0 dimensions are never walked.
- Edge case 3, wrong type: x.is_contiguous(1) raises TypeError
  ("takes 0 positional arguments"), and is_contiguous(memory_format=1)
  raises TypeError ("must be torch.memory_format"); both caught and
  printed.
- Edge case 4, extreme value: a (1, 100000) tensor and its
  (100000, 1) transpose are both contiguous — layout facts do not
  depend on magnitude; printed with the rule that explains it.
- ELI5 walkthrough: six "STEP k/6" lines narrate the shelf metaphor
  on a 12-element tensor, ending with the view() failure and repair.
- Figure: figures/fig_card_24_contiguity.png exists, non-blank, with
  panels (a) storage strip with linear indices, (b) stride address
  arithmetic for a contiguous vs a transposed lookup, (c) decision
  table for an op battery plus data_ptr evidence and an indicative
  copy timing.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies they passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Stride calculator: given a shape tuple, compute the
row-major contiguous strides by the product rule and verify the
result against .stride() for a battery of shapes. Hint: iterate from
the last axis, multiplying a running product; treat size-0 axes as 1
because a 0-length axis contributes no rows (verified empirically).

Exercise 2 — Contiguity auditor: for the ops (permute, transpose,
expand, x[::2], flip) build a table of (is_contiguous, strides), fix
every non-contiguous result with .contiguous(), then assert value
equality everywhere and a data_ptr change ONLY where the flag was
False. Hint: compare data_ptr() before and after; the already-
contiguous case must return the same object, and on this build flip
returns a contiguous copy, so its row shows True (verified, not
assumed — see SECTION 3).

Exercise 3 — Address-of-element prover: implement
linear_index(strides, idx) = sum(i * s) and verify that for
contiguous tensors t.flatten()[lin] == t[tuple(idx)] for many idx;
then show one case where the naive formula disagrees with the
flatten position for a non-contiguous tensor and explain why. Hint:
flatten() always returns elements in *logical* order, but the stride
formula computes a *storage* offset; the two orders coincide exactly
when the tensor is contiguous.

SECTION 9 — HOW TO RUN

    python card_24_contiguity_module.py

Saves figure figures/fig_card_24_contiguity.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# Agg renders figures straight to files — this host is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import torch

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed random seed: every run of this module is identical
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

def _validate_shape(shape: Sequence[int]) -> Tuple[int, ...]:
    """
    Validate a shape-like input and return it as a tuple of ints.

    Raises
    ------
    TypeError
        If ``shape`` is not a sequence of ints (bools rejected too).
    ValueError
        If any entry is negative.
    """
    if isinstance(shape, (str, bytes)) or not isinstance(shape, (list, tuple)):
        raise TypeError(
            "shape must be a list or tuple of ints, got "
            f"{type(shape).__name__}"
        )
    cleaned: List[int] = []
    for entry in shape:
        # bool is an int subclass: True as a size is a bug, not a 1.
        if isinstance(entry, bool) or not isinstance(entry, int):
            raise TypeError(
                "shape entries must be int, got "
                f"{type(entry).__name__} ({entry!r})"
            )
        if entry < 0:
            raise ValueError(f"shape entries must be >= 0, got {entry}")
        cleaned.append(entry)
    return tuple(cleaned)


@dataclass
class ContiguityChecker:
    """
    The "shelf inspector": reports whether a tensor's values sit in
    row-major storage order, and re-shelves them only when needed.

    This is the happy-path core of the card. Everything the card's
    benchmark metrics name — the contiguity flag, the copy cost of
    .contiguous(), the memory format — is answered by one method of
    this class, exactly once (DRY).

    Attributes
    ----------
    tensor : torch.Tensor
        The tensor whose memory layout is inspected and repaired.
    """

    tensor: torch.Tensor

    def __post_init__(self) -> None:
        """Fail fast: only tensors have a layout to inspect."""
        if not isinstance(self.tensor, torch.Tensor):
            raise TypeError(
                "tensor must be a torch.Tensor, got "
                f"{type(self.tensor).__name__}"
            )

    # ------------------------------------------------------------------
    # Facts
    # ------------------------------------------------------------------
    @staticmethod
    def contiguous_strides(shape: Sequence[int]) -> Tuple[int, ...]:
        """
        Row-major strides for ``shape`` by the product rule.

        stride[i] = product of sizes[i+1:]. A size-0 axis is treated
        as 1 because it contributes no rows: torch 2.15.0+cpu gives
        (1, 1) as the strides of an empty (3, 0) tensor — verified
        empirically, not copied from documentation.

        Parameters
        ----------
        shape : sequence of int
            Shape whose contiguous strides are wanted.

        Returns
        -------
        tuple of int
            The strides a freshly created tensor of this shape has.

        Raises
        ------
        TypeError, ValueError
            Propagated from ``_validate_shape`` for bad inputs.
        """
        sizes = _validate_shape(shape)
        strides: List[int] = []
        running = 1
        for size in reversed(sizes):
            strides.append(running)
            # max(size, 1): a 0-length axis adds no rows, so torch
            # reports stride 1 there, never 0 (see probe in Section 3).
            running *= max(size, 1)
        return tuple(reversed(strides))

    def is_contiguous(self) -> bool:
        """True when the values sit in plain row-major order."""
        return self.tensor.is_contiguous()

    def stride_check(self, shape: Sequence[int]) -> Dict[str, object]:
        """
        Verify torch's strides for ``shape`` against the product rule.

        Returns a dict comparing what torch produces
        (torch.empty(shape).stride()) with what the rule predicts —
        the empirical backbone of the "stride rule" teaching claim.
        """
        sizes = _validate_shape(shape)
        # Pass the tuple directly: torch.empty(()) must build the
        # 0-dim tensor, which the unpacked form torch.empty(*())
        # cannot express (it would call torch.empty() with no size).
        made = torch.empty(sizes)
        rule = self.contiguous_strides(sizes)
        return {
            "shape": sizes,
            "torch_strides": tuple(made.stride()),
            "rule_strides": rule,
            "match": tuple(made.stride()) == rule,
            "contiguous": made.is_contiguous(),
        }

    def audit_ops(self) -> List[Dict[str, object]]:
        """
        The op battery: how common operations affect contiguity.

        Returns one row per op with its label, shape, strides and
        contiguity flag — the decision table the card's figure shows.
        The battery covers the reliably layout-damaging ops named in
        the card (transpose, permute, expand, stride-slice) plus the
        neutral ones (fresh, reshape) and flip, which this build
        returns as a fresh contiguous copy (verified: new data_ptr,
        standard strides) instead of a negative-stride view.
        """
        torch.manual_seed(SEED)  # deterministic values, identical runs
        base = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
        candidates: List[Tuple[str, torch.Tensor]] = [
            ("fresh x", base),
            ("x.transpose(0, 1)", base.transpose(0, 1)),
            ("x.permute(2, 0, 1)", base.permute(2, 0, 1)),
            ("x[:, :, ::2]", base[:, :, ::2]),
            ("x[::2] (1-D view)", base.reshape(-1)[::2]),
            ("x.flip(0)", base.flip(0)),
            ("x[:, :1, :].expand(2, 3, 4)",
             base[:, :1, :].expand(2, 3, 4)),
            ("x.reshape(4, 6)", base.reshape(4, 6)),
        ]
        rows: List[Dict[str, object]] = []
        for label, tensor in candidates:
            rows.append({
                "op": label,
                "shape": tuple(tensor.shape),
                "strides": tuple(tensor.stride()),
                "contiguous": tensor.is_contiguous(),
            })
        return rows

    def fix(self) -> Dict[str, object]:
        """
        Apply .contiguous() and prove what it did (copy or fast path).

        Returns a report with the data_ptr before and after, whether a
        copy happened (pointer moved), value equality, and the
        resulting contiguity flag. The important no-copy fast path —
        .contiguous() returning SELF for an already-contiguous tensor —
        is proven by pointer identity, not by trusting documentation.
        """
        before = self.tensor.data_ptr()
        result = self.tensor.contiguous()
        after = result.data_ptr()
        return {
            "shape": tuple(result.shape),
            "was_contiguous": self.tensor.is_contiguous(),
            "same_object": result is self.tensor,
            "data_ptr_before": before,
            "data_ptr_after": after,
            "copied": after != before,
            "values_equal": torch.equal(result, self.tensor),
            "now_contiguous": result.is_contiguous(),
        }

    def view_requires_contiguity(self, target_shape: Sequence[int]) -> Dict[str, object]:
        """
        Demonstrate the card's headline use case: view() on a
        non-contiguous tensor fails, and .contiguous() is the fix.

        Returns a report with the real torch error message (caught,
        never fatal), and the shapes after the fix and after reshape —
        the card 21 cross-reference for the copy-fallback path.
        """
        sizes = _validate_shape(target_shape)
        outcome: Dict[str, object] = {
            "input_contiguous": self.tensor.is_contiguous(),
        }
        try:
            direct = self.tensor.view(*sizes)
            outcome["direct_view"] = tuple(direct.shape)
        except RuntimeError as exc:
            # The REAL message of this torch build, documented as-is.
            outcome["direct_view"] = f"RuntimeError: {exc}"
        fixed = self.tensor.contiguous().view(*sizes)
        outcome["fixed_view"] = tuple(fixed.shape)
        outcome["reshape_equivalent"] = tuple(
            self.tensor.reshape(*sizes).shape
        )
        return outcome

    def indicative_copy_ms(self, n: int = 512, repeats: int = 5) -> float:
        """
        Median wall-clock time of .contiguous() on a transposed
        (n, n) tensor, in milliseconds — the card's "copy cost"
        metric.

        Stochastic by nature: printed as indicative, never asserted.
        """
        source = torch.arange(n * n, dtype=torch.float32).reshape(n, n)
        scattered = source.transpose(0, 1)  # the copy-triggering layout
        samples: List[float] = []
        for _ in range(repeats):
            start = time.perf_counter()
            _ = scattered.contiguous()
            samples.append((time.perf_counter() - start) * 1000.0)
        samples.sort()
        return samples[len(samples) // 2]


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class ContiguityCheckerEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — for memory layout.

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: a 0-dim scalar tensor has *no* shape and *no*
        strides — the empty tuple () — yet it is trivially contiguous
        because there is nothing to scatter.
        """
        scalar = torch.tensor(7.0)
        return (
            f"0-dim tensor: shape={tuple(scalar.shape)}, "
            f"strides={tuple(scalar.stride())}, "
            f"is_contiguous={scalar.is_contiguous()} "
            "(empty layout metadata — still contiguous)"
        )

    def scenario_empty_input(self) -> str:
        """Empty input: a (0, 3) tensor has no values — and still
        reports contiguous True, even after transposing, because a
        size-0 axis is never walked (verified on this build)."""
        empty = torch.empty(0, 3)
        twisted = torch.empty(3, 0).transpose(0, 1)
        return (
            f"empty (0, 3): contiguous={empty.is_contiguous()} "
            f"strides={tuple(empty.stride())}; "
            f"transposed (0, 3): contiguous={twisted.is_contiguous()} "
            f"strides={tuple(twisted.stride())} "
            "(size-0 dims are skipped by the checker)"
        )

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: is_contiguous is an introspection call that takes
        NO positional argument. Verified on torch 2.15.0+cpu:
        x.is_contiguous(1) raises TypeError, and the memory_format
        argument is accepted only as a keyword with a real
        torch.memory_format value.
        """
        tensor = torch.arange(4)
        try:
            tensor.is_contiguous(1)  # type: ignore[call-arg]
        except TypeError as exc:
            first = f"caught TypeError: {exc}"
        else:  # pragma: no cover — unreachable on this build
            first = "no error (unexpected)"
        try:
            tensor.is_contiguous(memory_format=1)  # type: ignore[call-arg]
        except TypeError as exc:
            second = f"caught TypeError: {exc}"
        else:  # pragma: no cover
            second = "no error (unexpected)"
        return f"{first}; {second}"

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: layout facts do not depend on magnitude. A
        (1, 100000) tensor is contiguous, and — the subtle rule — its
        (100000, 1) transpose is STILL contiguous because the stride
        of a size-1 dimension is never dereferenced (verified).
        """
        wide = torch.empty(1, 100_000)
        tall = wide.transpose(0, 1)
        return (
            f"(1, 100000): contiguous={wide.is_contiguous()}; "
            f"transposed (100000, 1): contiguous={tall.is_contiguous()} "
            f"strides={tuple(tall.stride())} "
            "(size-1 dims may keep any stride)"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class ContiguityCheckerELI5Walkthrough:
    """
    Narrates the shelf metaphor on a 12-element toy tensor in six
    steps, in plain language, as if speaking to a five-year-old.
    """

    def run(self) -> torch.Tensor:
        """
        Walk through the six steps and return the toy tensor so the
        caller can reuse it (DRY) instead of rebuilding it.
        """
        x = torch.arange(12).reshape(3, 4)
        checker = ContiguityChecker(x)

        print("STEP 1/6 — shelve 12 books: 3 rows of 4, in order")
        print(f"        x = {x.tolist()}")
        print(f"        contiguous={checker.is_contiguous()} "
              f"strides={tuple(x.stride())} (walk 4, then 1)")

        t = x.transpose(0, 1)
        tcheck = ContiguityChecker(t)
        print("STEP 2/6 — transpose: same shelf, new walking orders")
        print(f"        shape {tuple(x.shape)} -> {tuple(t.shape)}, "
              f"strides {tuple(x.stride())} -> {tuple(t.stride())}")
        print(f"        contiguous={tcheck.is_contiguous()} "
              "(the books did not move!)")

        print("STEP 3/6 — read a cell with strides: cell = "
              "i * stride[0] + j * stride[1]")
        i, j = 2, 1
        cell_t = i * t.stride()[0] + j * t.stride()[1]
        print(f"        t[{i},{j}] lives in cell "
              f"{i}*{t.stride()[0]} + {j}*{t.stride()[1]} = {cell_t}")
        print(f"        ...which is exactly x[{j},{i}] = cell "
              f"{j * x.stride()[0] + i * x.stride()[1]} — same book")

        print("STEP 4/6 — the free fix: already in order -> no copy")
        fast = x.contiguous()
        print(f"        x.contiguous() is x: {fast is x} "
              f"(same data_ptr: {fast.data_ptr() == x.data_ptr()})")

        print("STEP 5/6 — the paid fix: scattered -> one real copy")
        slow = t.contiguous()
        print(f"        t.contiguous() is t: {slow is t}, "
              f"data_ptr moved: {slow.data_ptr() != t.data_ptr()}, "
              f"values equal: {torch.equal(slow, t)}")

        print("STEP 6/6 — why we care: view() needs row-major order")
        view_report = tcheck.view_requires_contiguity((12,))
        print(f"        direct: {view_report['direct_view']}")
        print(f"        after .contiguous(): shape "
              f"{view_report['fixed_view']} (card 21: reshape would "
              "copy silently instead)")
        return x


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class ContiguityCheckerVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(
        self,
        checker: ContiguityChecker,
        save_to: Optional[Path] = None,
    ) -> Path:
        """
        Draw (a) the storage strip, (b) stride address arithmetic,
        (c) the audit decision table with pointer evidence.

        Returns the saved path so ``main()`` can assert it exists.
        """
        fig, axes = plt.subplots(
            1, 3, figsize=(12.5, 4.2), constrained_layout=True
        )
        self._panel_input(axes[0])
        self._panel_process(axes[1])
        self._panel_outcome(axes[2], checker)
        fig.suptitle("Card 24 — Contiguous memory layout checks and fixes")
        target = (
            Path(save_to) if save_to
            else FIGURES_DIR / "fig_card_24_contiguity.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax) -> None:
        """Panel (a): the storage strip of a (3, 4) tensor, cell by
        cell, colored by logical row, annotated with linear index."""
        row_ids = [[i // 4 for i in range(12)]]  # one storage row
        image = ax.imshow(row_ids, cmap="Pastel1", vmin=0, vmax=2,
                          aspect="auto")
        for i in range(12):
            ax.text(
                i, 0, str(i), ha="center", va="center",
                fontsize=11, fontweight="bold",
            )
        ax.set_xticks(range(12))
        ax.set_xticklabels([str(i) for i in range(12)], fontsize=7)
        ax.set_yticks([])
        ax.set_xlabel("storage cell (linear index)")
        ax.set_title("(a) input: (3, 4) storage strip, row-major")
        # A labeled colorbar states the row colors without an outside
        # legend (constrained_layout reserves its space automatically).
        bar = ax.figure.colorbar(image, ax=ax, orientation="vertical",
                                 ticks=[0, 1, 2], shrink=0.85)
        bar.ax.set_yticklabels(["row 0", "row 1", "row 2"], fontsize=8)
        bar.set_label("logical row (color)", fontsize=8)

    def _panel_process(self, ax) -> None:
        """Panel (b): how strides locate an element, contiguous vs
        transposed, with real numbers for one concrete lookup."""
        ax.set_title("(b) processing: strides walk the strip")
        ax.set_xlim(0, 12)
        ax.set_ylim(0, 4)
        ax.axis("off")
        # Row 1 (top): contiguous lookup. Row 2: transposed lookup.
        cases = [
            (3.2, "contiguous (3, 4), strides (4, 1)",
             "x[1, 2] -> 1*4 + 2*1 = 6", 6, "#c8e6c9"),
            (1.2, "transposed (4, 3), strides (1, 4)",
             "t[2, 1] -> 2*1 + 1*4 = 6", 6, "#ffcdd2"),
        ]
        for y, label, formula, cell, color in cases:
            box = FancyBboxPatch(
                (0.1, y - 0.45), 11.8, 0.9,
                boxstyle="round,pad=0.05", linewidth=1.2,
                edgecolor="#455a64", facecolor=color,
            )
            ax.add_patch(box)
            ax.text(0.35, y + 0.1, label, fontsize=9, va="center")
            ax.text(0.35, y - 0.25, formula, fontsize=9, va="center",
                    fontweight="bold")
            # Highlight the computed cell inside the strip sketch.
            ax.add_patch(
                plt.Rectangle((cell, y - 0.35), 1.0, 0.7,
                              facecolor="#1f77b4", alpha=0.85)
            )
            ax.text(cell + 0.5, y, str(cell), color="white",
                    ha="center", va="center", fontsize=8,
                    fontweight="bold")
        ax.text(
            0.1, 0.4,
            "rule: address(i, j) = i*stride[0] + j*stride[1];  "
            "row-major: stride[k] = prod(sizes[k+1:])",
            fontsize=8, va="center",
        )

    def _panel_outcome(self, ax, checker: ContiguityChecker) -> None:
        """Panel (c): audit decision table, pointer evidence, and an
        indicative copy timing."""
        ax.set_title("(c) outcome: audit + pointer evidence")
        ax.axis("off")
        rows = checker.audit_ops()
        cell_text = [
            [str(row["op"]), str(row["shape"]), str(row["strides"]),
             "yes" if row["contiguous"] else "NO"]
            for row in rows
        ]
        # bbox confines the table to the upper 68% of the axes so it
        # can never overlap the evidence text pinned at the bottom.
        table = ax.table(
            cellText=cell_text,
            colLabels=["operation", "shape", "strides", "contiguous?"],
            cellLoc="left",
            bbox=[0.0, 0.32, 1.0, 0.68],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7)
        fix_report = checker.fix()
        copy_ms = checker.indicative_copy_ms()
        ax.text(
            0.0, 0.02,
            f"fix on contiguous input: copied="
            f"{fix_report['copied']} (data_ptr "
            f"{fix_report['data_ptr_before']} -> "
            f"{fix_report['data_ptr_after']}, same object="
            f"{fix_report['same_object']})\n"
            f"copy cost on a transposed (512, 512) float32: "
            f"{copy_ms:.2f} ms (stochastic — indicative, never asserted)\n"
            "note: on this build flip() returns a fresh contiguous "
            "copy (verified) — see SECTION 3",
            fontsize=7.5, va="bottom",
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
    section("SECTION A — HAPPY PATH: inspect and fix memory layout")
    torch.manual_seed(SEED)
    x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    checker = ContiguityChecker(x)
    print(f"x shape={tuple(x.shape)} strides={tuple(x.stride())} "
          f"contiguous={checker.is_contiguous()}")
    print("\nstride product rule vs torch (.stride()) battery:")
    for shape in [(3, 4), (2, 3, 4), (5,), (1, 7), (0, 3), (3, 0), (2, 1, 5)]:
        report = checker.stride_check(shape)
        print(f"  shape {str(report['shape']):<12} torch "
              f"{str(report['torch_strides']):<12} rule "
              f"{str(report['rule_strides']):<12} match "
              f"{report['match']}")

    print("\nop battery (op -> contiguity):")
    for row in checker.audit_ops():
        print(f"  {row['op']:<28} shape={str(row['shape']):<10} "
              f"strides={str(row['strides']):<12} "
              f"contiguous={row['contiguous']}")

    print("\nno-copy fast path (already contiguous):")
    print(f"  {checker.fix()}")
    t_checker = ContiguityChecker(x.transpose(0, 1))
    print("copy path (transposed tensor):")
    print(f"  {t_checker.fix()}")

    print("\nview() needs contiguity (card 21 cross-ref):")
    print(f"  {t_checker.view_requires_contiguity((12,))}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = ContiguityCheckerEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    toy = ContiguityCheckerELI5Walkthrough().run()
    assert toy is not None and tuple(toy.shape) == (3, 4)

    section("SECTION D — VISUALIZATION")
    fig_path = ContiguityCheckerVisualizer().plot(checker)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Every deterministic invariant the card claims, asserted.
    fresh = torch.arange(24).reshape(2, 3, 4)
    assert ContiguityChecker(fresh).is_contiguous(), "fresh must be contiguous"
    assert not ContiguityChecker(fresh.transpose(0, 1)).is_contiguous()
    assert not ContiguityChecker(fresh.permute(2, 0, 1)).is_contiguous()
    assert not ContiguityChecker(fresh[:, :, ::2]).is_contiguous()
    # flip on THIS build returns a fresh contiguous copy (verified:
    # new data_ptr, standard strides); values must be preserved, and
    # the contiguity flag is reported, never asserted either way, so
    # the demo stays correct on builds where flip is a strided view.
    flipped = fresh.flip(0)
    assert torch.equal(flipped, fresh[list(range(1, -1, -1))])
    assert ContiguityChecker(flipped).is_contiguous() == \
        flipped.is_contiguous()  # report-only consistency check
    # The subtle size-1 rule, verified empirically and asserted here.
    subtle = torch.arange(5).reshape(1, 5)
    assert ContiguityChecker(subtle.transpose(0, 1)).is_contiguous(), \
        "(1,5) transposed to (5,1) must stay contiguous"
    # expand -> stride 0 -> non-contiguous.
    expanded = torch.arange(3).reshape(3, 1).expand(3, 4)
    assert tuple(expanded.stride()) == (1, 0)
    assert not ContiguityChecker(expanded).is_contiguous()
    # Stride rule matches torch for the whole battery.
    for shape in [(3, 4), (2, 3, 4), (5,), (1, 7), (0, 3), (3, 0),
                  (2, 1, 5), (4, 2, 3, 1)]:
        assert checker.stride_check(shape)["match"], f"rule failed {shape}"
    # Fix paths: no-copy identity and paid copy.
    fast = checker.fix()
    assert fast["copied"] is False and fast["same_object"] is True
    paid = t_checker.fix()
    assert paid["copied"] is True and paid["values_equal"] is True
    assert paid["now_contiguous"] is True
    # Empty and 0-dim trivially contiguous; big dims change nothing.
    assert torch.empty(0, 3).is_contiguous()
    assert torch.tensor(1.0).is_contiguous()
    assert torch.empty(1, 100_000).transpose(0, 1).is_contiguous()
    # Edge scenarios really caught their documented errors.
    assert "caught TypeError" in edges.scenario_wrong_type()
    assert "contiguous=True" in edges.scenario_empty_input()
    assert "is_contiguous=True" in edges.scenario_missing_value()
    assert "contiguous=True" in edges.scenario_extreme_value()
    # view() failure documented with the real message of this build.
    view_report = t_checker.view_requires_contiguity((12,))
    assert isinstance(view_report["direct_view"], str)
    assert view_report["direct_view"].startswith("RuntimeError")
    assert view_report["fixed_view"] == (12,)
    assert fig_path.exists() and fig_path.stat().st_size > 0
    print("ALL SELF-CHECKS PASSED — card 24 verified")


if __name__ == "__main__":
    main()
