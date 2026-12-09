"""
====================================================================
 Module Card 21 — Reshaping tensors (view vs. reshape)
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Imagine twelve numbered sugar cubes in one long tray. Redrawing the
grid lines on that same tray — three rows of four, or two rows of six
— moves no cube at all, and that is view(): a free new shape label over
the same memory. But if the cubes were poured into their trays in an
awkward order, which is exactly what permute and transpose do behind
the scenes, no new grid lines can help, and the moving crew must pour
every cube into a fresh tray: that is the silent copy reshape() pays
whenever view() is impossible. reshape() therefore never complains —
it either reuses the tray for free or quietly pays for the move. The
-1 wildcard is the "you fill in this one" blank on the new box layout.

SECTION 2 — USE CASES

2.1 Flattening images (N, C, H, W) -> (N, C*H*W) before a linear layer

A convolutional network sees the world as a stack of four-dimensional
feature maps: one axis for the batch, one for the channels, and two for
the spatial height and width of every feature map. A linear layer,
however, reads the world as plain two-dimensional tables: one row per
sample, one column per feature. Between the two worlds sits the single
most executed line of every image classifier, the flatten that turns
(N, C, H, W) into (N, C*H*W). When the convolution output arrives
contiguous, which is the standard case, this flatten is free:
x.view(N, -1) only writes a new shape label over memory that already
lies in row-major order, and the -1 wildcard infers the product of the
remaining axes so the code survives a changed channel count without an
edit. When the tensor has first been permuted, for example because a
block swapped it into channels-last order, view refuses with a
RuntimeError and reshape performs the identical logical flatten by
paying one silent copy. Both outcomes preserve the element count, so
the assertion x.numel() == y.numel() is the cheap invariant that
catches a wrong axis order before it ever reaches the weights. Free or
copied, the reshape itself changes no values, which is exactly why the
operation can sit unnoticed inside a hot training loop for months.

2.2 Re-shaping a hidden state to feed a multi-head attention

Multi-head attention never reads the model's hidden dimension D
directly; it reads H independent heads of size d_head = D divided by
H, and the split is a pure reshape. The projection layer hands over a
(B, S, D) tensor — batch, sequence, features — and the layer must
present it as (B, S, H, d_head) or, for implementations that group
heads first, as (B, H, S, d_head) after a permute. The first hop is
free when the projection output is contiguous: view(B, S, H, d_head)
relabels the memory, and slicing the head axis is free again. The
second hop is where beginners lose an afternoon, because permute makes
the tensor non-contiguous and the follow-up view call raises a
RuntimeError about incompatible size and stride. The reliable pattern
is reshape after every permute, or one explicit contiguous call when
several views follow. The reshape preserves the element count, so the
identity B times S times H times d_head equals B times S times D holds
on both paths and makes a compact assertion. Getting the axis order
wrong is silent and far more dangerous than the crash: values stay
well-formed but every head reads another head's features, and the loss
curve simply refuses to improve. The auditor habit — checking shape,
numel, and a couple of known values after every split — converts that
silent failure into a caught one before training even starts.

2.3 Collapsing axes for broadcasting-friendly reductions

Many reductions become easier to reason about when several axes
collapse into one. A per-channel mean over an image batch is the
canonical example: given (C, H, W), the natural expression is not two
nested mean calls but one collapse to (C, H*W) followed by a single
mean(dim=1). The collapse itself is a view when the tensor is
contiguous, so the whole transformation costs one metadata write plus
one reduction kernel, and no byte moves until the arithmetic touches
it. The same idiom serves confusion matrices, attention diagnostics,
and time-frequency pipelines: fold the axes you want to keep on the
left, fold the axes you want to combine on the right, then reduce the
final axis. The -1 wildcard writes the right-hand fold without
arithmetic: features.view(C, -1) states the intent exactly — one
channel per row, everything else per column. The discipline that keeps
the idiom safe is preserving the element count, because a wrong fold
almost always changes it, and numel is the cheapest possible tripwire.
When the source tensor is non-contiguous, the collapse silently
degrades to a copy under reshape; knowing which one happened, through
the data_ptr comparison this module demonstrates, is the difference
between a free relabeling and a hidden memory allocation on every
forward pass of the model.

2.4 Zero-copy performance in hot training loops

The interesting cost difference between view and reshape is not
visible in any single call, because both finish in microseconds on toy
tensors. It appears at training scale, where the same line executes
once per layer per step per epoch, millions of times before the run
ends. view is unconditionally cheap: it allocates a small tensor
object whose storage and bytes are the input's own, so its cost is
constant no matter how large the tensor is. reshape on a
non-contiguous tensor allocates fresh memory and walks every element,
an operation that grows linearly with the tensor size. A permuted
activation reshaped inside a loop of a large model can therefore add a
measurable allocation to every step, fragment memory, and slow the
data path — all without one wrong number in the output, because the
values are always correct. The fix is not to avoid reshape but to know
when the copy is happening: comparing data_ptr before and after,
exactly as this module's audit does, turns an invisible cost into a
visible boolean. When the copy is unavoidable, hoisting one contiguous
call before the loop converts a per-iteration copy into a single
upfront one. When the layout is already contiguous, choosing view
documents for every future reader that no copy was ever needed, and
the profiler confirms it.

2.5 The -1 wildcard for batch-preserving reshapes

The -1 entry in a target shape is the one blank torch is allowed to
fill in for you, and it exists to keep reshape code robust to changed
dimensions. Writing x.view(batch, -1) instead of x.view(batch, 3136)
means the flatten keeps working when the channel count, height, or
width of the upstream layer changes, because torch recomputes the
blank as the tensor's numel divided by the product of the known
entries. The rules are strict and worth memorizing. At most one -1 may
appear: two blanks are ambiguous, and this build answers a second -1
with a RuntimeError stating 'only one dimension can be inferred',
reproduced live in the module output. The known entries must divide
the element count exactly: asking twenty elements for shape (5, -1)
fails with the invalid-for-input-size RuntimeError because no integer
fills the blank. The inferred entry may legitimately be zero when the
tensor is empty, with one exception this build enforces: when another
known entry is already zero, the blank could be any value, and
reshape refuses as ambiguous. Used with those rules in mind, the
wildcard removes whole classes of shape bugs: the batch axis is named
explicitly so it can never be folded by accident, and the feature axis
absorbs every upstream change silently. The verification trick is one
line: assert the resolved shape's product against the tensor's numel.

2.6 Debugging the 'view size is not compatible' error after permute

Every beginner meets the same wall within the first weeks: the code
calls view on a tensor that just came out of transpose or permute, and
torch refuses with a RuntimeError saying the view size is not
compatible with the input tensor's size and stride, adding that at
least one dimension spans across two contiguous subspaces and
suggesting reshape instead. The message quoted in this module is
exact, taken from a live run on torch 2.15.0+cpu. The reason behind it
is stride arithmetic: view may only relabel memory when the elements
already lie in one unbroken row-major run, and permuting axes breaks
that run, because the new axis order no longer matches the order in
which the bytes progress through memory. The three standard fixes
each teach something. Replacing view with reshape always works and
copies only when required. Calling contiguous first re-packs the bytes
into row-major order, after which view is legal again and every later
view is free too. Choosing operations that consume the permuted layout
directly, such as matmul on transposed views, avoids the repack
entirely. The trap to avoid is masking the error with a blanket
fallback and never learning which case fired; the data_ptr comparison
demonstrated here shows exactly when the silent copy happened, turning
a mystery into a measurement.

2.7 Keeping autograd flowing through shape changes

Reshapes participate in training, so the question that decides
whether an operation belongs in a differentiable pipeline is not only
what it does forward but what it propagates backward. Both view and
reshape are differentiable: the forward pass relabels or copies
elements, and the backward pass routes each incoming gradient to the
input position that produced it, which for pure relabeling is the
matching relabeling of the gradient. The consequence is that a shape
change never has to sit outside the graph. A loss computed on a
reshaped tensor flows straight through to the original leaf, and the
gradients arrive with the original, un-reshaped shape, ready for the
optimizer. The demonstration in this module is deliberately tiny: a
leaf tensor is reshaped, summed, and backpropagated, and the leaf's
gradient equals a vector of ones, proving that summing every relabeled
element credited each original element exactly once. With an actual
transformation such as a square between reshape and reduction, the
gradient becomes twice the input values, and the numbers stay exact
rather than approximately right. One practical caveat: in-place edits
through a view modify the base tensor and can invalidate other views
of it, so a copy — via clone or through reshape's fallback — is the
safe choice when data must be written during training. Keeping the
reshape inside the graph is what makes the whole pattern free.

2.8 Storage forensics: proving shares vs copies with data_ptr

When two tensors print the same values, the interesting question for
performance is whether they share the same bytes, and PyTorch answers
it with one attribute: data_ptr, the memory address of a tensor's
first element. If a reshaped tensor's data_ptr equals the source's,
no copy occurred, and writing through one is visible in the other; if
the pointers differ, the bytes were duplicated, and the tensors live
independent lives from that moment on. This module's audit method
treats the pointer as a fingerprint and reports it alongside shapes
and strides, which is exactly the forensic kit a practitioner needs
when a pipeline is slower than it should be. The battery of states is
short: a contiguous tensor, where every path shares; a permuted
tensor, where view raises and reshape copies; a stride-sliced tensor,
whose stride pattern shows the rows skipping through memory; and an
expanded tensor, whose stride of zero reveals that one physical row
backs many virtual ones. Pointer equality has one honest caveat: it
certifies a shared first byte, and an expanded tensor shares that byte
while still behaving specially under writes, so it marks sharing, not
full write-through equivalence. Used as a boolean in tests, the
comparison converts silent copy behavior into a regression-checked
contract that survives refactors.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); PyTorch >= 2.0 (validated
  on 2.15.0+cpu). The technical card is the source of truth and
  mandates PyTorch.
- The sandbox is CPU-only (torch.cuda.is_available() is False) and
  headless; view/reshape are stride/metadata operations and behave
  identically on GPU hosts, so no expected outcome below assumes
  either device.
- Every version-dependent claim below was reproduced live on this
  exact build before being documented; where a plausible expectation
  differs from the real behavior, the real behavior is shown:
  * view on a non-contiguous tensor raises RuntimeError whose exact
    text on this build is "view size is not compatible with input
    tensor's size and stride (at least one dimension spans across two
    contiguous subspaces). Use .reshape(...) instead." — this matches
    the card's warning.
  * reshape on a non-contiguous tensor succeeds and copies (data_ptr
    differs) whenever the target shape cannot be expressed as a view.
    Verified nuance beyond the card's summary: reshape to the SAME
    shape on a non-contiguous tensor returns a compatible view
    (data_ptr unchanged, still non-contiguous); the copy happens only
    when the target layout forces it.
  * A permute followed by its inverse permute (permute(1,2,0) then
    permute(2,0,1)) restores the ORIGINAL stride layout — the tensor
    stays contiguous and later views stay free. The copy only becomes
    unavoidable when the permuted layout has been re-materialized
    (e.g. through .contiguous()) or the target shape crosses a
    non-contiguous boundary — the exercise solutions demonstrate the
    honest channels-last pipeline built this way.
  * view CAN merge adjacent dims when stride[i] equals size[i+1] times
    stride[i+1] (a chainable block), even when the result is itself
    non-contiguous: a (4, 10) tensor sliced to (4, 5) with strides
    (10, 2) views legally into a flat (20,) with stride (2,). A slice
    whose rows do NOT chain, such as (4, 5) sliced to (4, 3) with
    strides (5, 1), is the case that raises. The audit battery below
    uses the non-chaining slice; this nuance was discovered live while
    building it and is documented rather than assumed.
  * A numel mismatch raises RuntimeError "shape '[3, 4]' is invalid
    for input of size 20".
  * Two -1 wildcards raise RuntimeError 'only one dimension can be
    inferred' (verified for both view and reshape).
  * A 0-dim tensor: .view(1) is legal (numel 1); .view(2) raises
    RuntimeError "shape '[2]' is invalid for input of size 1"
    (verified empirically, as the card brief requested).
  * .view("abc") and .view(2.5, 2) raise TypeError; .reshape(2.5, 2)
    also raises TypeError on this build (with a different message,
    'takes 1 positional argument but 2 were given'). A single
    sequence argument such as .view((3, 4)) or .view([3, 4]) is legal
    and is documented as a quirk, not an error.
  * An empty (0,) tensor reshapes legally to (0, 5) (view(0, 5) also
    works), but reshape(0, -1) raises RuntimeError "cannot reshape
    tensor of 0 elements into shape [0, -1] because the unspecified
    dimension size -1 can be any value and is ambiguous".
- The card claims "reshape safely falls back to a copy, so it never
  errors": CONFIRMED on this build for every numel-preserving target;
  reshape raises only when the target shape itself is impossible
  (numel mismatch, two -1s, wrong types) — demonstrated, not assumed.
- Exception handling in demos catches (RuntimeError, IndexError,
  TypeError) so the demonstrations stay correct on other torch builds
  and on GPU hosts even where a class might differ.
- Scope: single-tensor reshape semantics per the card; broadcasting
  is card 27 and contiguity internals are card 24.

SECTION 4 — SOURCE DATASETS

- No external dataset is used or claimed. The card's input_dataset is
  "a tensor and a target shape tuple", so the data of interest is the
  tensor itself.
- All tensors are synthetic and self-generated (CC0 — no license
  restrictions): torch.arange sequences and torch.rand values built
  with the fixed SEED = 42 through torch.Generator().manual_seed(SEED).
  The generation code lives in this file, and every run reproduces the
  same values bit-for-bit.
- No dataset name, URL, or license is claimed, because none is used;
  inventing one would violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12).
- torch >= 2.0 — justified by the card itself: every scenario in the
  card is a torch view/reshape call. This is the only addition to the
  usual NumPy/Matplotlib baseline.
- matplotlib >= 3.5 (Section D figure only).
- Standard library otherwise: math, dataclasses, json, pathlib,
  typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: audit() is the single source of storage facts; the walkthrough,
  the figure, and the self-checks all read the same report instead of
  re-deriving it.
- Dataclasses: ViewReshapeLab and ViewReshapeLabEdgeCases are
  dataclass types, so they stay trivially instantiable, inspectable,
  and comparable.
- Single responsibility: the core concept (Section A), failure
  demonstrations (Section B), plain-language teaching (Section C),
  and plotting (Section D) never mix in one method.
- Fail fast with actionable messages: the constructor rejects wrong
  types and double -1 wildcards before torch is reached; the numel
  check is deliberately delegated to torch so the learner sees the
  library's own RuntimeError — a documented decision, not an omission.
- Reproducibility: SEED = 42 fixes every synthetic input; this module
  prints no wall-clock timings, so every run is byte-identical.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): on a contiguous arange(12), view(3, 4) and
  reshape(2, 6) both return storage-sharing views (data_ptr equal to
  the input, values equal). On the permuted (4, 3) twin, reshape(12)
  succeeds with a different data_ptr (a copy) while view(12) raises
  RuntimeError with the exact message quoted in Section 3 — caught and
  printed, never crashing the demo. x.view(2, -1) resolves to (2, 6)
  and x.reshape(-1) to (12,), with numel preserved everywhere. The
  single-element axis move (1, 5) -> (5, 1) succeeds via view. The
  autograd demo shows leaf.reshape(3, 2).sum().backward() producing a
  gradient of ones on the leaf.
- Edge case 1, missing value: view(2, -1, -1) raises RuntimeError
  'only one dimension can be inferred'; the demo catches and prints
  it.
- Edge case 2, empty input: torch.empty(0).reshape(0, 5) is legal
  (numel 0 preserved) while reshape(0, -1) raises the verified
  ambiguity RuntimeError; the demo prints both facts.
- Edge case 3, wrong type: view("abc") and view(2.5, 2) raise
  TypeError; the demo catches and prints the real messages.
- Edge case 4, extreme value: reshape(3, 4) on 20 elements raises
  RuntimeError "shape '[3, 4]' is invalid for input of size 20"; the
  0-dim tensor allows .view(1) but refuses .view(2) with the verified
  message; the demo prints all three facts.
- ELI5 walkthrough: six "STEP k/6" lines narrate the moving-crew story
  on arange(12) and end with the -1 wildcard.
- Figure: figures/fig_card_21_view_reshape.png exists and is
  non-blank, with three titled panels — (a) the input storage strip,
  (b) the view path vs the copy path with data_ptr evidence, (c) a
  decision table for four input states computed live on this build.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies they all
  passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Image-flattening pipeline: build a contiguous (C, H, W)
image and flatten it to (C*H, W) with view; then produce the same
flattening through a permuted channels-last twin with reshape, and
assert value equality plus both storage facts. Hint: permute the twin
back to (C, H, W) order before reshaping, and compare data_ptr for the
storage facts.

Exercise 2 — View/reshape auditor: for a battery of tensors
(contiguous, permuted, stride-sliced, expanded) report which of view,
reshape, and flatten succeed and whether each result shares storage
with its source. Hint: wrap every call in try/except RuntimeError and
compare data_ptr; expanded tensors keep data_ptr while behaving
specially under writes.

Exercise 3 — -1 wildcard calculator: implement shape_infer(numel,
known_dims) that expands exactly one -1 and mirrors torch's behavior,
then verify it against torch's own reshape on a battery of cases.
Hint: the product of the known dims must divide numel; mirror the
verified ambiguity error for empty tensors that already contain a zero
entry.

SECTION 9 — HOW TO RUN

    python card_21_view_reshape_module.py

Saves figure figures/fig_card_21_view_reshape.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# The Agg backend renders figures straight to files without a display
# server — this sandbox (and most CI runners) is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import torch

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed random seed: every synthetic tensor is identical on every run
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class ViewReshapeLab:
    """
    The "moving crew" for one reshape job: relabel the same storage when
    view() is legal, or pay exactly one copy when only reshape() can do
    the job.

    The lab holds one tensor and one target shape and answers every
    benchmark metric the technical card names: element count
    preservation, whether a copy occurred (storage sharing), and output
    contiguity.

    Attributes
    ----------
    tensor : torch.Tensor
        The tensor whose shape should change (any dtype, any device).
    target_shape : tuple of int
        The requested shape; entries are non-negative ints or exactly
        one -1 wildcard. A bare int or a list is accepted and normalized
        to a tuple for x.view(12)-style ergonomics.

    Raises
    ------
    TypeError
        If ``tensor`` is not a torch.Tensor, or ``target_shape`` is not
        a tuple/list of ints.
    ValueError
        If more than one -1 appears, or an entry is smaller than -1.
        (The numel check itself is deliberately delegated to torch so
        the caller sees the library's real RuntimeError — see Section 3.)
    """

    tensor: torch.Tensor
    target_shape: Union[int, Tuple[int, ...], List[int]] = (-1,)

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast with actionable messages."""
        if not isinstance(self.tensor, torch.Tensor):
            raise TypeError(
                "tensor must be a torch.Tensor, got "
                f"{type(self.tensor).__name__}"
            )
        # Normalize: a bare int (x.view(12)) or a list are both fine as
        # Python objects — the tensor API accepts them, so the lab does too.
        if isinstance(self.target_shape, bool):
            raise TypeError("target_shape must be ints, not bool")
        if isinstance(self.target_shape, int):
            self.target_shape = (self.target_shape,)
        if not isinstance(self.target_shape, (tuple, list)):
            raise TypeError(
                "target_shape must be a tuple or list of ints, got "
                f"{type(self.target_shape).__name__}"
            )
        self.target_shape = tuple(self.target_shape)
        for entry in self.target_shape:
            # bool is a subclass of int — reject it explicitly: True is a
            # bug, not a dimension size.
            if isinstance(entry, bool) or not isinstance(entry, int):
                raise TypeError(
                    f"target_shape entries must be int, got {entry!r} "
                    f"({type(entry).__name__})"
                )
        wildcards = self.target_shape.count(-1)
        if wildcards > 1:
            raise ValueError(
                "at most one -1 wildcard may appear in target_shape, found "
                f"{wildcards} (torch itself raises 'only one dimension "
                "can be inferred')"
            )
        for entry in self.target_shape:
            if entry < -1:
                raise ValueError(
                    f"target_shape entries must be >= -1, got {entry}"
                )

    # ------------------------------------------------------------------
    # Shape resolution and the two reshaping paths
    # ------------------------------------------------------------------
    def resolved_shape(self) -> Tuple[int, ...]:
        """
        Expand the -1 wildcard into a concrete shape.

        Returns
        -------
        tuple of int
            The target shape with the wildcard filled in.

        Raises
        ------
        ValueError
            If the known entries do not divide the element count, or the
            wildcard would be ambiguous (an empty tensor that already
            contains a zero entry). torch itself answers the same two
            situations with RuntimeError; this local guard fires first
            with a clearer message, and the module output shows both.
        """
        if -1 not in self.target_shape:
            return self.target_shape
        numel = self.tensor.numel()
        known = [d for d in self.target_shape if d != -1]
        known_product = math.prod(known)
        if known_product == 0:
            if numel == 0:
                raise ValueError(
                    "cannot infer -1: the tensor is empty and a known entry "
                    "is 0, so the wildcard could be any value (torch calls "
                    "this ambiguous)"
                )
            raise ValueError(
                f"known entries multiply to 0 but the tensor holds {numel} "
                "elements — no shape with a zero entry can hold them"
            )
        if numel % known_product != 0:
            raise ValueError(
                f"cannot infer -1: {numel} elements are not divisible by the "
                f"product of known entries {tuple(known)}"
            )
        inferred = numel // known_product
        return tuple(inferred if d == -1 else d for d in self.target_shape)

    def try_view(self) -> torch.Tensor:
        """
        Re-shape via tensor.view — zero-copy, or RuntimeError.

        Returns
        -------
        torch.Tensor
            A view sharing storage whenever the stride layout permits.

        Raises
        ------
        RuntimeError
            Propagated from torch when the stride layout does not permit
            a view (e.g. after permute/transpose); on this build the
            message starts "view size is not compatible with input
            tensor's size and stride". Also raised for numel mismatches.
        """
        return self.tensor.view(*self.target_shape)

    def try_reshape(self) -> torch.Tensor:
        """
        Re-shape via tensor.reshape — a view when possible, one silent
        copy otherwise.

        Returns
        -------
        torch.Tensor
            The reshaped tensor; compare data_ptr with the input to see
            whether a copy happened.
        """
        return self.tensor.reshape(*self.target_shape)

    # ------------------------------------------------------------------
    # Storage forensics
    # ------------------------------------------------------------------
    @staticmethod
    def storage_shared(base: torch.Tensor, candidate: torch.Tensor) -> bool:
        """
        True when both tensors are backed by the same first byte.

        data_ptr is the memory address of a tensor's first element: two
        tensors with equal pointers share storage (one is a view of the
        other, or both view a common base); differing pointers prove a
        copy. Caveat: expanded tensors share the first byte while still
        behaving specially under writes, so this marks sharing, not full
        write-through equivalence.
        """
        return bool(base.data_ptr() == candidate.data_ptr())

    def audit(self) -> Dict[str, object]:
        """
        One report of everything the card's benchmark metrics name.

        Returns
        -------
        dict
            Keys: input_shape, input_strides, input_contiguous,
            target_shape, numel, numel_preserved, view_ok, view_error,
            view_shares_storage, reshape_ok, reshape_error,
            reshape_shares_storage. This is the single source of truth
            (DRY) for the walkthrough, the figure, and the self-checks.
        """
        target = self.resolved_shape()  # raises ValueError for impossible -1s
        view_ok, view_error, view_out = False, None, None
        try:
            view_out = self.try_view()
            view_ok = True
        except (RuntimeError, IndexError, TypeError) as exc:
            # IndexError/TypeError kept in the catch so this audit stays
            # correct on builds where torch routes the failure differently.
            view_error = f"{type(exc).__name__}: {exc}"
        reshape_ok, reshape_error, reshape_out = False, None, None
        try:
            reshape_out = self.try_reshape()
            reshape_ok = True
        except (RuntimeError, IndexError, TypeError) as exc:
            reshape_error = f"{type(exc).__name__}: {exc}"
        return {
            "input_shape": tuple(self.tensor.shape),
            "input_strides": tuple(self.tensor.stride()),
            "input_contiguous": bool(self.tensor.is_contiguous()),
            "target_shape": tuple(target),
            "numel": self.tensor.numel(),
            "numel_preserved": bool(
                reshape_ok and reshape_out.numel() == self.tensor.numel()
            ),
            "view_ok": view_ok,
            "view_error": view_error,
            "view_shares_storage": bool(
                view_ok and self.storage_shared(self.tensor, view_out)
            ),
            "reshape_ok": reshape_ok,
            "reshape_error": reshape_error,
            "reshape_shares_storage": bool(
                reshape_ok and self.storage_shared(self.tensor, reshape_out)
            ),
        }


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class ViewReshapeLabEdgeCases:
    """
    Demonstrates the four canonical failure shapes named in the module
    brief — missing value, empty input, wrong type, extreme value.

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure. All quoted messages were produced by live runs on torch
    2.15.0+cpu (Section 3 documents the verification).
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: the -1 wildcard stands for one unknown dimension;
        two unknowns cannot both be inferred.

        Verified live: this build raises RuntimeError('only one
        dimension can be inferred') — the same for view and reshape.
        """
        x = torch.arange(12)
        try:
            x.view(2, -1, -1)  # two blanks — ambiguous by definition
        except (RuntimeError, IndexError, TypeError) as exc:
            return f"caught {type(exc).__name__}: {exc}"
        return "no error (unexpected)"  # pragma: no cover — unreachable by design

    def scenario_empty_input(self) -> str:
        """
        Empty input: a (0,) tensor reshapes legally to (0, 5), but the
        -1 wildcard next to a zero entry is ambiguous and raises.

        Both behaviors verified live on this build.
        """
        empty = torch.empty(0)
        legal = empty.reshape(0, 5)  # verified: legal, numel 0 preserved
        try:
            empty.reshape(0, -1)  # the blank could be any value here
        except (RuntimeError, IndexError, TypeError) as exc:
            return (
                f"empty input: reshape(0, 5) -> {tuple(legal.shape)} is "
                f"legal (numel {legal.numel()}), but reshape(0, -1) raises "
                f"{type(exc).__name__}: {exc}"
            )
        return "no error (unexpected)"  # pragma: no cover

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: shape entries must be ints — strings and floats are
        rejected with TypeError (a single sequence of ints is, however,
        a legal spelling; see Section 3).
        """
        x = torch.arange(6)
        results: List[str] = []
        for label, call in (
            ("view('abc')", lambda: x.view("abc")),
            ("view(2.5, 2)", lambda: x.view(2.5, 2)),
            ("reshape(2.5, 2)", lambda: x.reshape(2.5, 2)),
        ):
            try:
                call()
                results.append(f"{label}: no error (unexpected)")
            except (TypeError, RuntimeError) as exc:
                results.append(f"{label} -> {type(exc).__name__}: {exc}")
        return "wrong type: " + "; ".join(results)

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: an impossible target for the element count, and
        the smallest possible tensor (0-dim) pushed past its count.

        Verified live: 20 elements refuse (3, 4) with the
        invalid-for-input-size RuntimeError; a 0-dim tensor accepts
        view(1) but refuses view(2).
        """
        x = torch.arange(20)  # 20 elements cannot fill (3, 4) = 12 slots
        results: List[str] = []
        try:
            x.reshape(3, 4)
            results.append("reshape(3, 4) on 20 elements: no error (unexpected)")
        except (RuntimeError, IndexError, TypeError) as exc:
            results.append(
                f"reshape(3, 4) on 20 elements -> {type(exc).__name__}: {exc}"
            )
        scalar = torch.tensor(7.0)  # 0-dim: exactly one element
        view_one = scalar.view(1)  # verified live: legal
        results.append(f"0-dim .view(1) -> {tuple(view_one.shape)} is legal")
        try:
            scalar.view(2)  # two slots for one element: impossible
        except (RuntimeError, IndexError, TypeError) as exc:
            results.append(f"0-dim .view(2) -> {type(exc).__name__}: {exc}")
        return "extreme value: " + "; ".join(results)


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class ViewReshapeLabELI5Walkthrough:
    """
    Narrates the moving-crew story in six steps, in plain language, on
    a twelve-cube toy tensor. Every fact it narrates is collected and
    returned so main() can assert the story matches reality.
    """

    def run(self) -> Dict[str, object]:
        """
        Walk the six steps on arange(12) and return the facts.

        Returns
        -------
        dict
            Narrated facts (storage sharing, the real view error, the
            wildcard shapes) for main()'s self-checks.
        """
        facts: Dict[str, object] = {}

        print("STEP 1/6 — pour 12 numbered cubes into one long tray")
        x = torch.arange(12, dtype=torch.float32)
        print(f"        shape {tuple(x.shape)}, strides {x.stride()}, "
              f"contiguous: {x.is_contiguous()}")
        facts["input_numel"] = x.numel()

        print("STEP 2/6 — view(3, 4): draw a 3x4 grid on the SAME tray")
        v = x.view(3, 4)
        shared_v = ViewReshapeLab.storage_shared(x, v)
        print(f"        shape {tuple(v.shape)}, data_ptr shared with input: "
              f"{shared_v}")
        assert shared_v and torch.equal(v.flatten(), x)
        facts["view_shares"] = shared_v

        print("STEP 3/6 — reshape(2, 6) on the contiguous tray: still free")
        r = x.reshape(2, 6)
        shared_r = ViewReshapeLab.storage_shared(x, r)
        print(f"        shape {tuple(r.shape)}, data_ptr shared (no copy): "
              f"{shared_r}")
        assert shared_r and torch.equal(r.flatten(), x)
        facts["reshape_contiguous_shares"] = shared_r

        print("STEP 4/6 — transpose the 3x4 grid: the tray order is scrambled")
        t = v.transpose(0, 1)  # (4, 3) — same bytes, new reading order
        print(f"        shape {tuple(t.shape)}, strides {t.stride()}, "
              f"contiguous: {t.is_contiguous()}")

        print("STEP 5/6 — the headline: reshape quietly copies, view refuses")
        copied = t.reshape(12)
        copy_happened = not ViewReshapeLab.storage_shared(t, copied)
        print(f"        t.reshape(12) -> {tuple(copied.shape)}, copy happened: "
              f"{copy_happened}, values preserved: {torch.equal(copied, t.flatten())}")
        try:
            t.view(12)
            view_error = "no error (unexpected)"
        except (RuntimeError, IndexError, TypeError) as exc:
            view_error = f"{type(exc).__name__}: {exc}"
        print(f"        t.view(12) raises {view_error}")
        assert copy_happened and torch.equal(copied, t.flatten())
        facts["non_contiguous_copy"] = copy_happened
        facts["view_error"] = view_error

        print("STEP 6/6 — the -1 wildcard: torch fills in this one blank")
        w1 = x.view(2, -1)
        w2 = x.reshape(-1)
        print(f"        x.view(2, -1) -> {tuple(w1.shape)}, "
              f"x.reshape(-1) -> {tuple(w2.shape)}")
        assert tuple(w1.shape) == (2, 6) and tuple(w2.shape) == (12,)
        assert w1.numel() == x.numel() and w2.numel() == x.numel()
        facts["wildcard_shapes"] = (tuple(w1.shape), tuple(w2.shape))
        return facts


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class ViewReshapeLabVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the input storage strip, (b) the view path vs the copy
        path, (c) the live decision table; save and return the path.

        Returns
        -------
        pathlib.Path
            The saved figure path so main() can assert it exists.
        """
        fig, axes = plt.subplots(
            1, 3, figsize=(12.5, 4.2), constrained_layout=True
        )
        x = torch.arange(12, dtype=torch.float32)
        self._panel_input(axes[0], x)
        self._panel_process(axes[1], x)
        self._panel_outcome(axes[2])
        fig.suptitle("Card 21 — view vs. reshape "
                     f"(torch {torch.__version__})")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_21_view_reshape.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax, x: torch.Tensor) -> None:
        """Panel (a): the linear storage strip the cubes live in."""
        values = [int(val) for val in x.tolist()]
        ax.imshow([values], cmap="viridis", aspect="auto")
        for col, val in enumerate(values):
            # dark background for low values, light for high ones
            color = "black" if val >= 6 else "white"
            ax.text(col, 0, str(val), ha="center", va="center",
                    fontsize=8, fontweight="bold", color=color)
        ax.set_xticks(range(12))
        ax.set_xticklabels([str(i) for i in range(12)], fontsize=6)
        ax.set_yticks([])
        ax.set_xlabel("storage position (row-major order)")
        ax.set_title("(a) input: (12,) contiguous storage strip")

    def _panel_process(self, ax, x: torch.Tensor) -> None:
        """Panel (b): view relabels the same storage; reshape copies."""
        ax.set_title("(b) processing: view path vs reshape path")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 8.6)
        ax.axis("off")

        t = x.view(3, 4).transpose(0, 1)  # non-contiguous twin
        copy_out = t.reshape(12)
        view_out = x.view(3, 4)
        view_ptr = view_out.data_ptr()
        copy_ptr = copy_out.data_ptr()

        # Left lane: the view path — same storage, re-boxed.
        ax.add_patch(Rectangle((0.4, 6.4), 4.2, 1.7, facecolor="#c8e6c9",
                               edgecolor="#2e7d32", linewidth=1.6))
        ax.text(2.5, 7.25, "view(3, 4) — contiguous input",
                ha="center", va="center", fontsize=9, fontweight="bold")
        ax.add_patch(Rectangle((0.4, 4.2), 4.2, 1.7, facecolor="white",
                               edgecolor="#455a64", linestyle="--"))
        ax.text(2.5, 5.05,
                f"same storage re-boxed\ndata_ptr {view_ptr % 100000:05d} "
                f"(unchanged)",
                ha="center", va="center", fontsize=8)
        ax.annotate("", xy=(2.5, 6.3), xytext=(2.5, 6.0),
                    arrowprops=dict(arrowstyle="-", linewidth=1.2,
                                    color="#455a64"))

        # Right lane: the reshape path on the permuted twin — a copy.
        ax.add_patch(Rectangle((5.4, 6.4), 4.2, 1.7, facecolor="#ffccbc",
                               edgecolor="#bf360c", linewidth=1.6))
        ax.text(7.5, 7.25, "reshape(12) — permuted input",
                ha="center", va="center", fontsize=9, fontweight="bold")
        ax.add_patch(Rectangle((5.4, 4.2), 4.2, 1.7, facecolor="white",
                               edgecolor="#455a64", linestyle="--"))
        ax.text(7.5, 5.05,
                f"copy into new storage\ndata_ptr {copy_ptr % 100000:05d} "
                f"(changed)",
                ha="center", va="center", fontsize=8)
        ax.annotate("", xy=(7.5, 6.3), xytext=(7.5, 6.0),
                    arrowprops=dict(arrowstyle="-", linewidth=1.2,
                                    color="#455a64"))

        # Evidence footer: the verdicts this build produced.
        same = ViewReshapeLab.storage_shared(x, view_out)
        copied = not ViewReshapeLab.storage_shared(t, copy_out)
        ax.text(5.0, 3.5, f"data_ptr evidence: view shares storage = {same}",
                ha="center", fontsize=9, fontweight="bold")
        ax.text(5.0, 2.9, f"reshape on permuted copied = {copied}",
                ha="center", fontsize=9, fontweight="bold")
        ax.text(5.0, 2.2, "view on the permuted twin raises RuntimeError "
                "('not compatible ... Use .reshape(...)')",
                ha="center", fontsize=8, style="italic")
        # Legend kept outside the plot area so boxes are never covered.
        handles = [
            Rectangle((0, 0), 1, 1, facecolor="#c8e6c9", edgecolor="#2e7d32"),
            Rectangle((0, 0), 1, 1, facecolor="#ffccbc", edgecolor="#bf360c"),
        ]
        ax.legend(handles, ["zero-copy path", "copying path"], loc="upper center",
                  bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=8, frameon=False)

    def _panel_outcome(self, ax) -> None:
        """Panel (c): decision table computed live on this build."""
        generator = torch.Generator().manual_seed(SEED)
        states: Dict[str, torch.Tensor] = {
            "contiguous": torch.rand(12, generator=generator).reshape(3, 4),
            "permuted": (torch.rand(12, generator=generator)
                         .reshape(3, 4).transpose(0, 1)),
            "stride-sliced": torch.rand(
                20, generator=generator).reshape(4, 5)[:, :3],
            "expanded": (torch.rand(4, generator=generator)
                         .reshape(1, 4).expand(3, 4)),
        }
        rows = list(states)
        view_values: List[float] = []
        reshape_values: List[float] = []
        view_texts: List[str] = []
        reshape_texts: List[str] = []
        for name in rows:
            tensor = states[name]
            try:
                view_out = tensor.view(-1)
                shared = ViewReshapeLab.storage_shared(tensor, view_out)
                view_values.append(1.0)
                view_texts.append("shared view" if shared else "view")
            except (RuntimeError, IndexError, TypeError):
                view_values.append(0.0)
                view_texts.append("RuntimeError")
            reshape_out = tensor.reshape(-1)
            if ViewReshapeLab.storage_shared(tensor, reshape_out):
                reshape_values.append(1.0)
                reshape_texts.append("free view")
            else:
                reshape_values.append(0.0)
                reshape_texts.append("one copy")
        grid = [view_values, reshape_values]
        ax.imshow(grid, cmap="RdYlGn", vmin=0.0, vmax=1.0, aspect="auto")
        for col in range(len(rows)):
            ax.text(col, 0, view_texts[col], ha="center", va="center",
                    fontsize=7, fontweight="bold")
            ax.text(col, 1, reshape_texts[col], ha="center", va="center",
                    fontsize=7, fontweight="bold")
        ax.set_xticks(range(len(rows)))
        ax.set_xticklabels(rows, rotation=18, ha="right", fontsize=8)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["view() works", "reshape() copies"], fontsize=8)
        ax.set_title("(c) outcome: decision table (live)")
        shapes = ", ".join(
            f"{name} {tuple(states[name].shape)}->{(states[name].reshape(-1).shape[0],)}"
            for name in rows
        )
        ax.text(0.0, -0.30, "flatten targets: " + shapes, transform=ax.transAxes,
                fontsize=7, va="top")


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
    section("SECTION A — HAPPY PATH: view vs. reshape on this exact build")
    x = torch.arange(12, dtype=torch.float32)

    # 1) On a contiguous tensor BOTH paths return storage-sharing views.
    v = x.view(3, 4)
    r = x.reshape(2, 6)
    print(f"x = arange(12): view(3,4) -> {tuple(v.shape)}, "
          f"reshape(2,6) -> {tuple(r.shape)}")
    print(f"  view shares storage:    {ViewReshapeLab.storage_shared(x, v)}")
    print(f"  reshape shares storage: {ViewReshapeLab.storage_shared(x, r)}")
    print(f"  values preserved: view {torch.equal(v.flatten(), x)}, "
          f"reshape {torch.equal(r.flatten(), x)}")

    # 2) The headline demo: a permuted (non-contiguous) tensor.
    t = x.view(3, 4).transpose(0, 1)  # (4, 3) with strides (1, 4)
    audit = ViewReshapeLab(tensor=t, target_shape=(12,)).audit()
    print(f"permuted twin {audit['input_shape']} "
          f"(strides {audit['input_strides']}, "
          f"contiguous: {audit['input_contiguous']}):")
    print(json.dumps(audit, indent=2, default=str))

    # 3) The -1 wildcard and numel preservation.
    print(f"x.view(2, -1) -> {tuple(x.view(2, -1).shape)}, "
          f"x.reshape(-1) -> {tuple(x.reshape(-1).shape)}")
    print("numel preserved everywhere: "
          f"{x.view(2, -1).numel() == x.reshape(-1).numel() == x.numel()}")

    # 4) Extreme shape move: the single 1 travels from trailing to leading.
    row = torch.arange(5).reshape(1, 5)
    col = row.view(5, 1)
    print(f"(1, 5) -> view(5, 1) -> {tuple(col.shape)}, values preserved: "
          f"{torch.equal(col.flatten(), row.flatten())}")

    # 5) Autograd: backward flows through both reshape and view.
    leaf = torch.arange(6, dtype=torch.float32, requires_grad=True)
    leaf.reshape(3, 2).sum().backward()
    print(f"backward through reshape: grad = {leaf.grad.tolist()} "
          "(all ones — every element credited once)")
    leaf_b = torch.arange(6, dtype=torch.float32, requires_grad=True)
    leaf_b.view(2, 3).pow(2).sum().backward()
    print(f"backward through view:    grad = {leaf_b.grad.tolist()} "
          "(twice the input values)")
    assert torch.equal(leaf.grad, torch.ones(6))
    assert torch.equal(leaf_b.grad, 2.0 * torch.arange(6, dtype=torch.float32))

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = ViewReshapeLabEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    facts = ViewReshapeLabELI5Walkthrough().run()

    section("SECTION D — VISUALIZATION")
    fig_path = ViewReshapeLabVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only — every claim was verified live.
    assert facts["view_shares"] and facts["reshape_contiguous_shares"]
    assert facts["non_contiguous_copy"]
    assert "not compatible" in str(facts["view_error"])
    assert facts["wildcard_shapes"] == ((2, 6), (12,))
    assert facts["input_numel"] == 12

    contig_audit = ViewReshapeLab(tensor=x, target_shape=(3, 4)).audit()
    assert (contig_audit["view_ok"] and contig_audit["reshape_ok"]
            and contig_audit["numel_preserved"])
    assert (contig_audit["view_shares_storage"]
            and contig_audit["reshape_shares_storage"])
    assert contig_audit["input_contiguous"]

    non_contig = ViewReshapeLab(
        tensor=torch.arange(12.0).reshape(3, 4).transpose(0, 1),
        target_shape=(12,),
    ).audit()
    assert not non_contig["view_ok"]
    assert "not compatible" in str(non_contig["view_error"])
    assert non_contig["reshape_ok"] and not non_contig["reshape_shares_storage"]
    assert non_contig["numel_preserved"]

    assert ViewReshapeLab(x, (2, -1)).resolved_shape() == (2, 6)
    assert ViewReshapeLab(x, (-1,)).resolved_shape() == (12,)
    assert ViewReshapeLab(torch.arange(20), (5, -1)).resolved_shape() == (5, 4)

    edge_lines = {
        "missing": edges.scenario_missing_value(),
        "empty": edges.scenario_empty_input(),
        "wrong_type": edges.scenario_wrong_type(),
        "extreme": edges.scenario_extreme_value(),
    }
    assert "only one dimension can be inferred" in edge_lines["missing"]
    assert "(0, 5)" in edge_lines["empty"] and "ambiguous" in edge_lines["empty"]
    assert "TypeError" in edge_lines["wrong_type"]
    assert "invalid for input of size 20" in edge_lines["extreme"]
    assert "invalid for input of size 1" in edge_lines["extreme"]

    assert fig_path.exists() and fig_path.stat().st_size > 0
    print("ALL SELF-CHECKS PASSED — card 21 verified")


if __name__ == "__main__":
    main()
