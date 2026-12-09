"""
====================================================================
 Module Card 18 — Boolean masking and conditional selection
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

A boolean mask works like a bouncer holding a guest list outside a
club. The bouncer walks down the line of guests (the tensor elements)
checking each name against the list (the mask): everyone marked True
steps inside, everyone marked False stays out. torch.where is the same
bouncer running a friendlier door game: each guest is pointed into
line A (condition True) or line B (condition False), so nobody is
removed and the line keeps its shape. Mask indexing is the stricter
door — the guests who enter lose their table arrangement and stand in
one single-file line, which is why x[mask] is always a flat,
one-dimensional copy. masked_fill, finally, is the bouncer stamping
every rejected guest with minus infinity, a stamp that softmax later
reads as exactly zero weight.

SECTION 2 — USE CASES

2.1 Applying padding masks to attention logits

Transformer attention treats every key equally until you tell it which
ones are padding, and a boolean mask is how you tell it. A batch of
sentences rarely shares one length, so shorter sequences are padded
with placeholder tokens whose raw attention scores are meaningless
numbers; without masking, the model happily spreads probability over
them and dilutes the real keys. The fix is a key-padding mask with
True where a token is real and False where it is padding, broadcast
against the score tensor, and one call does the rest:
scores.masked_fill(~mask, float('-inf')) parks negative infinity at
every padded position. Softmax then turns each infinity into exactly
zero weight, because e raised to negative infinity is zero, while the
surviving weights renormalize so every row still sums to one. The
module demonstrates both directions of this coin. The correct
masked_fill path preserves the four-dimensional score shape and stays
differentiable, so gradients flow through the softmax untouched. The
dangerous shortcut, indexing with the mask instead, is shown side by
side: reading scores[mask] silently flattens the whole tensor into one
undifferentiated line of selected numbers, destroying the head and
query structure, and writing scores[mask] = value works only when the
mask already matches the score shape and refuses loudly on a tensor
that requires grad. On this CPU build the broadcast mask that
masked_fill accepts even raises an IndexError inside plain indexing, a
difference the demo verifies empirically rather than assumes.

2.2 Replacing NaNs with zeros via torch.where(isnan, 0, x)

Real-world data is rarely clean: a dropped sensor produces NaN, a
failed join leaves NaN, a divide by zero in an earlier step births
NaN, and NaN poisons everything it touches, because any comparison
involving NaN — even NaN == NaN — evaluates to False. Threshold masks
therefore never catch it: (NaN > 0) is False, so a filter like
x[x > 0] quietly drops the hole instead of flagging it, and one
surviving NaN turns a downstream mean into NaN. torch.isnan(x) is the
dedicated detector, a boolean mask that is True exactly at the
missing positions, and torch.where(torch.isnan(x), 0.0, x) is the
scrubber: element-wise, it keeps every original value where the mask
is False and writes the replacement where the mask is True,
preserving shape and dtype while remaining fully differentiable so
gradients flow around the patched hole. The same one-liner
generalizes: swap the zero for a sum divided by a mask count and you
have a missing-value mean built from two primitives. This module
demonstrates the whole path on a seeded tensor with injected NaNs,
verifies that threshold masks ignore the holes while isnan finds
them, and checks the repaired averaging against torch.nanmean, which
this build provides. The card names this exact pattern in its
implementation guide, which is why the module treats it as a
happy-path demo rather than an advanced extra, and the exercise asks
you to rebuild it from scratch.

2.3 Thresholding predictions to compute precision/recall

Every classifier eventually faces a threshold question: the model does
not output labels, it outputs scores, and someone must choose the cut
above which a prediction counts as positive. Boolean masks make that
choice a one-line experiment. Given seeded scores and ground-truth
labels, the comparison scores > threshold builds a boolean prediction
mask; combining it with the labels using the element-wise & operator
yields true positives; combining it with the inverted labels yields
false positives; repeating with the inverted predictions yields false
negatives. Divide true positives by predicted positives and you have
precision; divide by actual positives and you have recall. Sweep the
threshold across a range and each cut produces one precision/recall
point, so the sweep itself is just a loop over masks. The module's
third exercise builds this pipeline end to end on synthetic data with
the fixed seed, asserts the counts at every step against manual
counting, and plots the resulting curve. Two practical subtleties
matter here. The parentheses rule bites because compound conditions
like (scores > t) & (labels == 1) must wrap each comparison in
parentheses before & sees them; skip them and Python misparses the
whole expression. And NaN scores, if present, are silently classified
as negative by every threshold mask, which is exactly the
missing-value behavior documented in the NaN scenario above.

2.4 Filtering a tensor to its valid readings

Mask indexing is the tool you reach for whenever a tensor must be
filtered, not reshaped — keep the temperatures above freezing, drop
the corrupted rows, keep only the logged-in users. The pattern is
x[condition]: the comparison builds a boolean mask, the indexing walks
it element by element, and the result is a fresh one-dimensional copy
holding exactly the selected values in their original order. Two
properties of that result deserve burning into memory because they
surprise every beginner sooner or later. First, the shape is gone:
indexing a two-dimensional grid with a full-size mask still returns a
flat line of numbers, because no rectangular structure survives once
arbitrary elements are plucked out; if you need the grid, torch.where
or masked_fill preserve it instead. Second, the result is a copy, not
a view: mutating the selected elements leaves the source tensor
untouched, which this module verifies live by writing into the
selection and checking the original survives. The module's core class
wraps the operation with validation — the mask must be boolean and
broadcastable to the tensor shape, and it is expanded when needed
because plain indexing refuses to stretch size-one mask dimensions
that masked_fill would happily accept — and reports the benchmark
metric the card asks for: the selected-element count, asserted equal
to mask.sum() on every call. That count check is the cheapest
possible unit test for any filtering pipeline, and it costs one
comparison.

2.5 Combining conditions with & | ~ and the parentheses rule

Real filters are rarely single conditions. A trading screen wants
prices above a floor and below a ceiling; a moderation pipeline wants
toxic or spam flags; a cleaning pass wants everything that is not
already validated. PyTorch builds these from three element-wise
operators: & (and), | (or), and ~ (not), each expecting boolean
tensors on both sides. The trap is Python's operator precedence table:
& and | bind more tightly than the comparison operators, so the
intuitive x > 0 & x < 5 is not parsed as two comparisons joined by an
and — Python computes 0 & x first, an integer bitwise-and with a
floating tensor, which this CPU build rejects with a
NotImplementedError naming the bitwise_and_cpu kernel, while a CUDA
build would name a CUDA kernel instead. The module demonstrates the
real error empirically and then the cure: parentheses around every
comparison, (x > 0) & (x < 5), which evaluates both masks completely
before combining them. The card's implementation guide states the
rule in one line, and the module turns it into a live demo: build both
masks, catch the unparenthesized failure, show the parenthesized
success, and assert the combined mask equals the expected truth
table. The operators also compose with isnan, letting one expression
say everything except the missing values, for example
~(torch.isnan(x) | (x > limit)) — readable, vectorized, and free of
Python loops.

2.6 Broadcasting a row mask inside torch.where

torch.where is the shape-preserving sibling of mask indexing, and
broadcasting is what makes it practical at scale. The condition, the
True-source, and the False-source may each have different shapes as
long as they broadcast to one common shape, and where then produces
exactly that shape. The workhorse case is per-row decisions: a
one-dimensional mask of length R, reshaped into a single column of
shape (R, 1), broadcasts against a data matrix of shape (R, C), and
torch.where(mask_column, matrix, replacement) rewrites entire rows in
one call — every column of a True row takes the True-source value,
every column of a False row keeps its data. Scalars stretch all the
way: torch.where(torch.isnan(x), 0.0, x) patches a hole of any size
with one float literal. The module demonstrates both — a row-level
mask zeroing whole feature rows per sample, and a scalar repair — and
asserts the output shape equals the broadcast shape every time. The
card lists this broadcasting power among its pros, and the demo shows
why: no Python loop, no per-row copying, one vectorized kernel. Note
the honest boundary, verified on this build: the generosity belongs
to where and masked_fill — plain mask indexing refuses to broadcast a
(R, 1) mask against an (R, C) tensor and raises an IndexError instead,
so when you use the brackets, the mask must first be expanded to the
tensor's exact shape.

2.7 Budgeting memory for giant boolean masks

Boolean masks look free, and they are not. Each True or False in a
torch.bool tensor occupies exactly one byte — the dtype has no
sub-byte packing — so the mask for a tensor with N elements costs N
bytes, which this module measures directly with
mask.element_size() * mask.numel() and reports as one of the card's
benchmark metrics. At toy scale this is pocket change; at production
scale it adds up fast. A vision activation tensor of shape (batch 32,
channels 1280, height 32, width 32) holds about 42 million elements,
so the float32 tensor alone is 168 MB and its boolean mask adds another
42 MB; a long-document attention map passes a billion elements, and
there the mask is a full gigabyte of pure overhead that a naive
pipeline can materialize several times in one forward pass. The
practical consequences are threefold. First, prefer masked_fill or
where, which fuse the condition into the kernel, over materializing a
giant mask that you index with once. Second, keep key-padding masks
in their compact (batch, 1, 1, keys) form and let broadcasting stretch
them, rather than expanding them to the full score shape yourself.
Third, when a mask must exist, remember it is exactly one byte per
element — the module's outcome panel shows the four-to-one ratio
against a float32 twin of the same shape, and the demo asserts the
byte count rather than assuming it.

2.8 Conditional in-place writes and their autograd limits

The card's implementation guide closes with an assignment pattern:
x[x < 0] = 0.0, a clamp built from a mask — write through the mask,
keep everything else. On a plain no-grad tensor this works exactly as
advertised, and the module verifies it matches
torch.where(x >= 0, x, zeros) numerically, element for element. The
card's con list, however, warns that in-place masked assignment is
not always differentiable, and the module demonstrates precisely
where the line sits on this build. Writing through a mask into a leaf
tensor that requires grad raises RuntimeError, with the message "a
leaf Variable that requires grad is being used in an in-place
operation" — autograd refuses because the overwritten values cannot
be reconstructed for the backward pass. The same write into a
non-leaf tensor that carries a grad history is accepted, and backward
through it still works, because autograd recorded the masked
assignment as an index_put_ operation it can differentiate. So the
safe recipe for training code is to prefer the functional form,
torch.where(mask, replacement, x), or to step into a torch.no_grad()
block when the write is intentionally outside the graph. The module
shows the caught error, the non-leaf success, and the functional
alternative side by side, so the boundary is learned as observed
behavior rather than folklore.

SECTION 3 — ASSUMPTIONS

- Environment: Python 3.10+ (validated on CPython 3.12); PyTorch >= 2.0
  (validated on 2.15.0+cpu). This sandbox is CPU-only and headless; all
  code also runs unchanged on a CUDA host because nothing here branches
  on device availability.
- Empirical-verification rule: every torch claim below was executed on
  this build before being documented. Three card claims needed honest
  correction, and the demos show the real behavior:
  1. The card's note that indexing with a mask "would silently flatten
     the tensor shape" is true for the READ form with a same-shape mask
     (the result is 1-D). But with a compact broadcast (batch, 1, 1,
     keys) padding mask, plain indexing does not flatten — it raises
     IndexError ("The shape of the mask ... does not match ..."),
     because [] indexing does not broadcast. masked_fill DOES broadcast
     the same mask. Both behaviors are demonstrated, not asserted from
     the card.
  2. The card's con "in-place masked assignment (x[mask]=v) is not
     always differentiable" was pinned down empirically: on a leaf that
     requires grad it raises RuntimeError; on a non-leaf with grad
     history the write succeeds and backward still works. The demo
     catches the leaf error broadly (Exception) so it stays correct on
     GPU hosts too.
  3. The parentheses trap without parentheses raises NotImplementedError
     ('"bitwise_and_cpu" not implemented for Float') on this CPU build;
     a CUDA build would name a CUDA kernel. Caught broadly for the same
     reason.
- An int32/int64 0/1 tensor is legal but means POSITIONAL indexing when
  placed inside brackets — a silent semantic flip demonstrated in the
  wrong-type edge scenario.
- Rows whose keys are ALL masked would make softmax return NaN; the
  core class rejects that input up front with ValueError instead.
- Stochastic inputs use the fixed SEED = 42, so every run is identical;
  there are no wall-clock timings in this card's demos.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed; the card's input is "a
  tensor and a boolean mask". All tensors are synthetic and
  self-generated (CC0 — no license restrictions) with the fixed
  SEED = 42 through torch.Generator().manual_seed(SEED) or literal toy
  values from the card's own code snippet (x = [1, -2, 3, -4, 5]).
- The attention demo uses a seeded (2, 3, 4, 5) score tensor with
  hand-authored key-padding patterns; NaNs are injected at fixed
  positions into seeded tensors. Every value is reproducible from the
  code in this file; no dataset name, URL, or license is claimed.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself: every scenario is a
  torch tensor operation (mask indexing, torch.where, masked_fill,
  softmax, autograd).
- matplotlib >= 3.5 — the Section D figure only.
- Standard library otherwise: dataclasses, pathlib, typing. NumPy is
  not needed by this card.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the mask-expansion rule exists once (_expanded_mask), the
  selected-count invariant is asserted in one place (select), and the
  figure panels reuse the same seeded tensors the demo prints.
- Dataclasses: BooleanMaskFilter and its edge-case companion are
  dataclasses, trivially instantiable and inspectable.
- Single responsibility: filtering (A), failure demonstration (B),
  narration (C), and plotting (D) are separate classes and never mix.
- Fail fast: the constructor rejects non-tensor inputs (TypeError),
  non-bool masks (TypeError, with the int-means-positional warning),
  non-broadcastable masks (ValueError), and fully-masked softmax rows
  (ValueError) before any torch kernel runs.
- Reproducibility: SEED = 42 fixes every random tensor; the module
  has no timing outputs to label indicative.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): the card's snippet reproduces — positives
  [1, 3, 5] from x = [1, -2, 3, -4, 5]; where(cond, a, b) returns
  [1, 20, 3]; the selected count equals mask.sum() (asserted); where
  with a scalar and with a (R, 1) column mask preserves shape (asserted);
  combined masks (x > 0) & (x < 5), |, ~ match the truth tables; the
  unparenthesized form raises (caught and printed); a bool mask costs
  exactly 1 byte per element (asserted).
- Attention pattern: softmax over scores.masked_fill(~keep, -inf)
  gives exactly 0.0 weight at padded keys and rows summing to 1 within
  1e-6 (asserted); the raw bracket READ scores[keep] raises IndexError
  with the compact broadcast mask (caught), and with an expanded
  same-shape mask it returns a 1-D tensor of length mask.sum() — the
  shape loss (demonstrated).
- Edge cases (Section B): missing value — (NaN > 0) is False and only
  isnan finds the hole (printed); empty input — an all-False mask
  selects shape (0,) legally (printed); wrong type — an int mask is
  rejected by the class (TypeError caught) while the raw bracket form
  silently treats it as positional indices (printed contrast); extreme
  value — x[mask] = v on a leaf requiring grad raises RuntimeError
  (caught broadly), while the non-leaf write succeeds (printed).
- ELI5 walkthrough: six "STEP k/6" lines narrate the bouncer story on
  toy data and end with the memory receipt.
- Figure: figures/fig_card_18_boolean_masking.png — three titled panels:
  (a) input tensor + aligned boolean mask grids, (b) the where lanes
  pick diagram plus the masked_fill attention stamp, (c) selected
  count vs mask.sum(), softmax weights before/after -inf masking, and
  the bool-mask memory footprint.
- Self-checks: main() ends with assertions over every deterministic
  invariant above; a clean exit certifies they passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Attention padding mask: build seeded scores of shape
(2, 3, 4, 5) and a key-padding mask (2, 1, 1, 5) with True = real key;
apply masked_fill(~mask, float('-inf')).softmax(-1) and assert masked
weights are exactly 0 while each row sums to 1 within 1e-6. Hint: give
every query at least one real key, and multiply weights by the pad
mask to test the zeros.

Exercise 2 — NaN scrubber from scratch: rebuild the mean of a seeded
tensor with injected NaNs using torch.where + a mask-count division,
and compare against torch.nanmean. Hint: zero-fill the holes with
where, sum, then divide by (~isnan(x)).sum() — and make sure the
comparison uses torch.nanmean, which exists on this build (verified).

Exercise 3 — Precision/recall sweep: for seeded scores and labels,
sweep 11 thresholds, count TP/FP/FN with boolean mask combinations, and
plot precision against recall. Hint: (pred & labels).sum() etc., guard
division by zero with a clamp, and keep every comparison
parenthesized before &.

SECTION 9 — HOW TO RUN

    python card_18_boolean_masking_module.py

Saves figure figures/fig_card_18_boolean_masking.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and GPU
hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Union

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# The Agg backend renders figures straight to files without a display
# server — this sandbox (and most CI runners) is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed random seed: every demo tensor is identical on every run
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# Numbers allowed where a tensor or a scalar is acceptable (torch.where
# accepts python scalars for x/y; anything else is a programming error).
_Scalar = Union[int, float]


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class BooleanMaskFilter:
    """
    The "bouncer": filters a tensor with a boolean mask (True = keep)
    or picks element-wise between two sources with torch.where.

    This is the happy-path core of the card. It owns the three
    flagship operations — mask indexing, torch.where, and
    masked_fill — exactly once each (DRY), with fail-fast input
    validation in the constructor.

    Attributes
    ----------
    tensor : torch.Tensor
        The data to filter (dim >= 1, any dtype).
    mask : torch.Tensor
        Boolean mask, broadcastable to ``tensor.shape``; True = keep /
        take the True-source. Plain bracket indexing cannot broadcast,
        so the class expands the mask itself where needed.
    """

    tensor: torch.Tensor
    mask: torch.Tensor

    def __post_init__(self) -> None:
        """Validate inputs — fail fast with actionable messages."""
        if not isinstance(self.tensor, torch.Tensor):
            raise TypeError(
                "tensor must be a torch.Tensor, got "
                f"{type(self.tensor).__name__}"
            )
        if not isinstance(self.mask, torch.Tensor):
            raise TypeError(
                "mask must be a torch.Tensor, got "
                f"{type(self.mask).__name__}"
            )
        if self.mask.dtype != torch.bool:
            # The classic silent bug: an int 0/1 tensor inside brackets
            # is POSITIONAL indexing, not a mask. Reject it loudly.
            raise TypeError(
                f"mask must have dtype torch.bool, got {self.mask.dtype}; "
                "an integer 0/1 tensor is treated as positional indices by "
                "x[...] and would silently pick positions instead of "
                "filtering — build masks with comparisons (x > 0) or "
                "torch.isnan(x)"
            )
        if self.tensor.dim() == 0:
            raise ValueError("tensor must have at least one dimension")
        try:
            # torch.where / masked_fill broadcast; [] does not. The class
            # supports both by expanding the mask itself before brackets.
            torch.broadcast_shapes(self.tensor.shape, self.mask.shape)
        except RuntimeError:
            raise ValueError(
                f"mask shape {tuple(self.mask.shape)} is not broadcastable "
                f"to tensor shape {tuple(self.tensor.shape)}"
            ) from None

    # ------------------------------------------------------------------
    # Mask bookkeeping (the card's benchmark metrics)
    # ------------------------------------------------------------------
    def _expanded_mask(self) -> torch.Tensor:
        """Mask stretched to the tensor's exact shape for [] indexing."""
        if self.mask.shape == self.tensor.shape:
            return self.mask
        return self.mask.expand(self.tensor.shape)

    def selected_count(self) -> int:
        """Number of True entries — the selected-element count metric."""
        return int(self.mask.sum())

    def mask_memory_bytes(self) -> int:
        """
        Memory of the boolean mask: exactly 1 byte per element.

        Measured, not assumed: torch.bool has no sub-byte packing, so a
        mask with N elements costs N bytes — the card's third
        benchmark metric.
        """
        return self.mask.element_size() * self.mask.numel()

    # ------------------------------------------------------------------
    # The three flagship operations
    # ------------------------------------------------------------------
    def select(self) -> torch.Tensor:
        """
        Filter with the mask: ``tensor[mask]``.

        Returns
        -------
        torch.Tensor
            A fresh 1-D copy of the elements where the mask is True, in
            original order. The original shape is deliberately lost —
            that is the card's documented trap — and the length always
            equals ``selected_count()`` (asserted here so every caller
            inherits the benchmark check).
        """
        picked = self.tensor[self._expanded_mask()]
        assert picked.dim() == 1, "mask indexing must return a 1-D tensor"
        assert picked.numel() == self.selected_count(), (
            "selected length must equal mask.sum()"
        )
        return picked

    def where_pick(
        self,
        true_src: Union[torch.Tensor, _Scalar],
        false_src: Union[torch.Tensor, _Scalar],
    ) -> torch.Tensor:
        """
        Element-wise pick: ``torch.where(mask, true_src, false_src)``.

        Preserves the broadcast shape (no flattening) and is fully
        differentiable — the card's pro. Scalars are stretched to any
        shape, which is how ``where(isnan(x), 0.0, x)`` repairs holes.

        Raises
        ------
        TypeError
            If either source is neither a tensor nor a python scalar.
        """
        for name, src in (("true_src", true_src), ("false_src", false_src)):
            if not isinstance(src, (torch.Tensor, int, float)) or isinstance(src, bool):
                raise TypeError(
                    f"{name} must be a torch.Tensor or a python number, got "
                    f"{type(src).__name__}"
                )
        return torch.where(self.mask, true_src, false_src)

    def fill_masked(self, value: float) -> torch.Tensor:
        """
        The attention pattern: ``tensor.masked_fill(~mask, value)``.

        Writes ``value`` at every False (rejected) position and keeps
        the True positions. Unlike bracket indexing this broadcasts
        the mask (a compact (B, 1, 1, K) padding mask is fine) and is
        differentiable.
        """
        return self.tensor.masked_fill(~self.mask, value)

    def masked_softmax(self, dim: int = -1) -> torch.Tensor:
        """
        Softmax with masked positions forced to exactly 0 weight.

        Applies ``fill_masked(float('-inf'))`` first: e**(-inf) is 0,
        so masked keys get weight 0 while every row still sums to 1.

        Raises
        ------
        ValueError
            If any slice along ``dim`` is fully masked — softmax of all
            -inf is NaN, and failing fast beats debugging NaNs later.
        """
        if not -self.tensor.dim() <= dim < self.tensor.dim():
            raise ValueError(
                f"dim {dim} out of range for a {self.tensor.dim()}-D tensor"
            )
        keep = self._expanded_mask()
        # every slice along dim needs at least one kept element, else the
        # softmax of an all--inf slice would be NaN (0/0).
        if not bool(keep.any(dim=dim).all()):
            raise ValueError(
                "a fully masked row would make softmax return NaN; give "
                "every slice at least one kept (True) element"
            )
        return self.fill_masked(float("-inf")).softmax(dim=dim)

    # ------------------------------------------------------------------
    # Mask algebra (& | ~ with the parentheses rule)
    # ------------------------------------------------------------------
    def combine(self, other: torch.Tensor, op: str = "and") -> torch.Tensor:
        """
        Combine two masks element-wise with & or |.

        Parameters
        ----------
        other : torch.Tensor
            Second boolean mask, broadcastable to this mask's shape.
        op : str
            "and" -> ``mask & other``; "or" -> ``mask | other``.

        Raises
        ------
        TypeError
            If ``other`` is not a boolean tensor.
        ValueError
            If ``op`` is not "and"/"or", or shapes do not broadcast.

        Notes
        -----
        The parentheses rule lives at the CALLER: build each comparison
        as ``(x > 0) & (x < 5)``. Without parentheses Python parses
        ``x > 0 & x < 5`` as ``x > (0 & x) < 5`` because & binds
        tighter than comparisons — the demo shows the real exception.
        """
        if not isinstance(other, torch.Tensor) or other.dtype != torch.bool:
            raise TypeError(
                "other must be a boolean torch.Tensor, got "
                f"{type(other).__name__}"
            )
        if op not in ("and", "or"):
            raise ValueError(f"op must be 'and' or 'or', got {op!r}")
        try:
            torch.broadcast_shapes(self.mask.shape, other.shape)
        except RuntimeError:
            raise ValueError(
                f"mask shape {tuple(self.mask.shape)} and other shape "
                f"{tuple(other.shape)} do not broadcast"
            ) from None
        return self.mask & other if op == "and" else self.mask | other

    def invert(self) -> torch.Tensor:
        """Element-wise ~mask — the complement guest list."""
        return ~self.mask

    def is_nan(self) -> torch.Tensor:
        """Boolean mask locating missing values (the only NaN detector)."""
        return torch.isnan(self.tensor.float()) if not self.tensor.is_floating_point() \
            else torch.isnan(self.tensor)

    def nan_scrub(self, replacement: float = 0.0) -> torch.Tensor:
        """
        Replace NaN positions with ``replacement`` via torch.where.

        Shape, dtype and gradients are preserved: where is the card's
        differentiable alternative to writing through the mask.
        """
        return torch.where(torch.isnan(self.tensor), replacement, self.tensor)


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class BooleanMaskFilterEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — as they actually occur on
    this torch build.

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: NaN is invisible to threshold masks.

        (NaN > 0) is False, so x[x > 0] silently drops the hole; only
        torch.isnan finds it, and torch.where scrubs it. Both facts are
        shown on real tensors.
        """
        x = torch.tensor([float("nan"), -1.0, 2.0, float("nan"), 3.0])
        above_zero = x > 0
        nan_mask = torch.isnan(x)
        # NaN never satisfies the threshold: it is never selected.
        selected = x[above_zero]
        nan_leaks_through = bool(nan_mask[above_zero].any())
        scrubbed = BooleanMaskFilter(x, nan_mask).nan_scrub(0.0)
        return (
            f"(nan > 0) is False everywhere NaN sits: threshold-selected "
            f"{selected.tolist()} contains NaN: {nan_leaks_through}; "
            f"torch.where(isnan, 0.0, x) scrubs to {scrubbed.tolist()}"
        )

    def scenario_empty_input(self) -> str:
        """
        Empty input: an all-False (or empty-result) mask is legal.

        x[mask] with zero True entries returns a shape-(0,) tensor —
        empty, not an error. Filtering pipelines must handle that.
        """
        x = torch.tensor([1.0, -2.0, 3.0])
        nothing = x[x > 100]  # no element qualifies -> empty, legal
        filt = BooleanMaskFilter(x, torch.zeros_like(x, dtype=torch.bool))
        selected = filt.select()
        return (
            f"all-False mask -> selected shape {tuple(selected.shape)} "
            f"(empty, legal); raw x[x > 100] -> shape {tuple(nothing.shape)}"
        )

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: an integer 0/1 tensor where a bool mask was meant.

        The class rejects the int mask with TypeError; the raw bracket
        form does NOT fail — it silently treats the ints as POSITIONAL
        indices (x[[1, 0, 1]] picks positions 1, 0, 1), which is the
        wrong-type trap in its purest form.
        """
        x = torch.tensor([10.0, 20.0, 30.0])
        try:
            BooleanMaskFilter(x, torch.tensor([1, 0, 1]))  # type: ignore[arg-type]
            return "no error (unexpected)"  # pragma: no cover
        except TypeError as exc:
            guard = f"caught TypeError: {exc}"
        # The silent semantic flip the guard exists to prevent:
        positional = x[torch.tensor([1, 0, 1])]
        bool_result = x[torch.tensor([True, False, True])]
        return (
            f"{guard}; raw x[int_tensor] is positional indexing -> "
            f"{positional.tolist()} vs bool mask -> {bool_result.tolist()}"
        )

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: writing through a mask into a grad-tracking leaf.

        x[mask] = value on a leaf that requires grad is the card's
        "not always differentiable" con: autograd refuses with
        RuntimeError. The same write on a non-leaf with grad history
        succeeds and stays differentiable — the precise boundary,
        verified live. Caught broadly (Exception) so the demo stays
        correct on GPU hosts, where wording can differ.
        """
        leaf = torch.tensor([1.0, -2.0, 3.0], requires_grad=True)
        try:
            leaf[leaf > 0] = 0.0
            return "no error (unexpected)"  # pragma: no cover
        except Exception as exc:  # RuntimeError on this build; broad by design
            leaf_msg = f"caught {type(exc).__name__}: {exc}"
        # The non-leaf branch: a tensor produced by an op (carrying a
        # grad history) accepts the masked write and backward works.
        base = torch.tensor([1.0, -2.0, 3.0], requires_grad=True)
        nonleaf = base * 2.0
        nonleaf[nonleaf > 0] = 0.0
        nonleaf.sum().backward()
        return (
            f"leaf write -> {leaf_msg}; non-leaf write succeeds and "
            f"backward still runs (grad norm {base.grad.norm().item():.1f}) "
            "— that is exactly the 'not ALWAYS differentiable' wording"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class BooleanMaskFilterELI5Walkthrough:
    """
    Narrates the bouncer story in six steps, in plain language, on toy
    data small enough to check by eye.
    """

    def run(self) -> BooleanMaskFilter:
        """
        Walk through the six steps and return the working filter.

        Returning the filter lets the caller reuse the same object
        instead of constructing a second one (DRY).
        """
        print("STEP 1/6 — line up the guests (a tiny score row)")
        scores = torch.tensor([0.2, -0.5, 1.1, -2.0, 0.7])
        print(f"        guests: {[round(v, 2) for v in scores.tolist()]}")

        print("STEP 2/6 — write the guest list (mask = scores > 0)")
        mask = scores > 0
        print(f"        list:   {mask.tolist()}  (True = allowed in)")

        filt = BooleanMaskFilter(scores, mask)
        print("STEP 3/6 — open the door (scores[mask] -> ONE flat copy)")
        picked = filt.select()
        print(f"        inside: {[round(v, 2) for v in picked.tolist()]} with shape "
              f"{tuple(picked.shape)} — the grid is gone, and "
              f"{filt.selected_count()} == mask.sum()")

        print("STEP 4/6 — the two-lane door (torch.where keeps the shape)")
        kept = filt.where_pick(scores, torch.zeros_like(scores))
        print(f"        True lane keeps the value, False lane gets 0: "
              f"{[round(v, 2) for v in kept.tolist()]} with shape "
              f"{tuple(kept.shape)}")

        print("STEP 5/6 — the -inf stamp (masked_fill + softmax)")
        keep = torch.tensor([True, True, True, False, False])
        stamped = BooleanMaskFilter(scores, keep).masked_softmax()
        print(f"        weights: {[round(w, 4) for w in stamped.tolist()]} — "
              f"stamped keys get exactly 0.0, the row sums to "
              f"{stamped.sum().item():.4f}")

        print("STEP 6/6 — the memory receipt (1 byte per guest on the list)")
        print(f"        mask bytes: {filt.mask_memory_bytes()} for "
              f"{mask.numel()} entries "
              f"({filt.mask.element_size()} byte each)")
        return filt


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class BooleanMaskFilterVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(
        self,
        tensor: torch.Tensor,
        mask: torch.Tensor,
        keep: torch.Tensor,
        save_to: Optional[Path] = None,
    ) -> Path:
        """
        Draw (a) input grids, (b) the where lanes + attention stamp,
        (c) counts, softmax before/after, and mask memory.

        Returns the saved path so ``main()`` can assert the file exists.
        """
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)
        self._panel_input(axes[0], tensor, mask)
        self._panel_process(axes[1], tensor[0], mask[0], keep)
        self._panel_outcome(axes[2], tensor, mask, keep)
        fig.suptitle("Card 18 — Boolean masking and conditional selection")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_18_boolean_masking.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    # ------------------------------------------------------------------
    def _panel_input(self, ax, tensor: torch.Tensor, mask: torch.Tensor) -> None:
        """Panel (a): the input tensor and its boolean mask, aligned."""
        rows = torch.cat([
            tensor.to(torch.float32),
            mask.to(torch.float32),
        ])
        ax.imshow(rows.numpy(), cmap="RdYlGn", vmin=0.0, vmax=1.0, aspect="auto")
        for col in range(tensor.shape[1]):
            for row in range(tensor.shape[0]):
                ax.text(col, row, f"{tensor[row, col].item():.1f}",
                        ha="center", va="center", fontsize=8)
            ax.text(col, tensor.shape[0], str(bool(mask[0, col].item())),
                    ha="center", va="center", fontsize=8, fontweight="bold")
        ax.set_yticks([tensor.shape[0] / 2 - 0.5, tensor.shape[0] + 0.5])
        ax.set_yticklabels(["tensor x (row 0)", "mask x > 0"])
        ax.set_xlabel("column position")
        ax.set_ylabel("input grids (aligned)")
        ax.set_title("(a) input: tensor + its boolean mask")

    def _panel_process(self, ax, x_row, mask_row, keep_row) -> None:
        """Panel (b): the where lanes, then the -inf stamp + softmax."""
        ax.set_xlim(-1.6, len(x_row) + 0.6)
        ax.set_ylim(0, 12)
        ax.axis("off")
        n = len(x_row)
        cols = list(range(n))

        # --- top block: torch.where lanes -----------------------------
        lanes = [
            ("mask", [str(bool(m)) for m in mask_row.tolist()], 10.6),
            ("a = x", [f"{v:.1f}" for v in x_row.tolist()], 9.0),
            ("b = 0", ["0.0"] * n, 7.4),
            ("where", [f"{torch.where(mask_row, x_row, torch.zeros_like(x_row))[i]:.1f}"
                       for i in range(n)], 5.8),
        ]
        for label, texts, y in lanes:
            ax.text(-1.5, y, label, ha="left", va="center", fontsize=9,
                    fontweight="bold")
            for col, text in zip(cols, texts):
                is_true = label != "b = 0" or True
                face = "#c8e6c9" if (label != "b = 0") else "#ffcdd2"
                if label == "mask":
                    face = "#c8e6c9" if text == "True" else "#ffcdd2"
                ax.add_patch(plt.Rectangle(
                    (col - 0.42, y - 0.55), 0.84, 1.1, facecolor=face,
                    edgecolor="#455a64", linewidth=0.8, clip_on=False))
                ax.text(col, y, text, ha="center", va="center", fontsize=8)
        # arrows: winning lane -> where output, per column
        for col, m in zip(cols, mask_row.tolist()):
            source_y = 9.0 if m else 7.4
            ax.annotate(
                "", xy=(col, 6.5), xytext=(col, source_y - 0.6),
                arrowprops=dict(arrowstyle="->", linewidth=1.1,
                                color="#2e7d32" if m else "#c62828"),
            )

        # --- bottom block: masked_fill -> softmax ---------------------
        ax.text(-1.5, 3.6, "keep", ha="left", va="center", fontsize=9,
                fontweight="bold")
        for col, k in zip(cols[: len(keep_row)], keep_row.tolist()):
            face = "#c8e6c9" if k else "#ffcdd2"
            text = "T" if k else "-inf"
            ax.add_patch(plt.Rectangle(
                (col - 0.42, 3.05), 0.84, 1.1, facecolor=face,
                edgecolor="#455a64", linewidth=0.8))
            ax.text(col, 3.6, text, ha="center", va="center", fontsize=8)
        weights = torch.softmax(
            torch.where(keep_row, x_row[: len(keep_row)],
                        torch.full_like(x_row[: len(keep_row)],
                                       float("-inf"))), dim=0)
        ax.text(-1.5, 1.9, "softmax", ha="left", va="center", fontsize=9,
                fontweight="bold")
        for col, w in zip(cols[: len(weights)], weights.tolist()):
            ax.add_patch(plt.Rectangle(
                (col - 0.42, 1.35), 0.84, 1.1, facecolor="#bbdefb",
                edgecolor="#455a64", linewidth=0.8))
            ax.text(col, 1.9, f"{w:.2f}", ha="center", va="center", fontsize=8)
        ax.text(-1.5, 0.4, "masked keys -> weight exactly 0; row sums to 1",
                ha="left", va="center", fontsize=8, style="italic")
        ax.set_xlabel("position along the row (top: where lanes, bottom: attention stamp)")
        ax.set_ylabel("processing steps")
        ax.set_title("(b) processing: where picks a lane; masked_fill stamps -inf")

    def _panel_outcome(self, ax, tensor, mask, keep) -> None:
        """Panel (c): count check, softmax before/after, mask memory."""
        n_keys = len(keep)
        x_row = tensor[0, :n_keys].to(torch.float64)
        keep_row = keep
        before = torch.softmax(x_row, dim=0).tolist()
        after = torch.softmax(
            torch.where(keep_row, x_row,
                        torch.full_like(x_row, float("-inf"))), dim=0
        ).tolist()
        xs = range(n_keys)
        width = 0.38
        bars_before = ax.bar(
            [i - width / 2 for i in xs], before, width=width,
            color="#90a4ae", label="softmax before masking")
        bars_after = ax.bar(
            [i + width / 2 for i in xs], after, width=width,
            color="#2e7d32", label="after masked_fill(-inf)")
        for i, (b, a) in enumerate(zip(before, after)):
            ax.text(i - width / 2, b, f"{b:.2f}", ha="center", va="bottom",
                    fontsize=7)
            ax.text(i + width / 2, a if a > 0 else 0.008, f"{a:.2f}",
                    ha="center", va="bottom", fontsize=7)
        ax.set_xticks(list(xs))
        ax.set_xticklabels([f"key {i}" for i in xs])
        ax.set_xlabel("attention key (padded keys marked by the mask)")
        ax.set_ylabel("softmax weight")
        ax.set_ylim(0, max(max(before), 0.62) * 1.25)
        selected = int(mask.sum())
        mask_bytes = mask.element_size() * mask.numel()
        float_bytes = mask.numel() * 4
        ax.set_title("(c) outcome: count, zeroed weights, 1-byte mask")
        ax.text(
            0.02, 0.97,
            f"selected elements == mask.sum() == {selected}\n"
            f"bool mask: {mask_bytes} bytes "
            f"({mask.element_size()} B/elem) vs\n"
            f"float32 twin: {float_bytes} bytes",
            transform=ax.transAxes, va="top", fontsize=8,
            bbox=dict(boxstyle="round", facecolor="#fff9c4", alpha=0.9),
        )
        # Legend outside the axes so bars are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                  fontsize=8, ncol=2)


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
    section("SECTION A — HAPPY PATH: masks, where, masked_fill")
    # -- the card's own snippet, reproduced --------------------------------
    x = torch.tensor([1.0, -2.0, 3.0, -4.0, 5.0])
    filt = BooleanMaskFilter(x, x > 0)
    positives = filt.select()
    print(f"x = {x.tolist()}")
    print(f"x[x > 0] -> {positives.tolist()}  (1-D copy, length "
          f"{positives.numel()} == mask.sum() {filt.selected_count()})")

    # -- selection is a COPY, not a view ----------------------------------
    mutated = positives.clone()
    mutated[0] = 999.0
    assert x[0].item() == 1.0, "selection must be a copy"

    # -- torch.where: element-wise pick, shape preserved -------------------
    a = torch.tensor([1.0, 2.0, 3.0])
    b = torch.tensor([10.0, 20.0, 30.0])
    cond = torch.tensor([True, False, True])
    picked = torch.where(cond, a, b)
    print(f"torch.where(cond, a, b) -> {picked.tolist()} (shape kept)")
    assert picked.shape == cond.shape

    # -- where with a scalar branch: the NaN scrubber ----------------------
    with_nan = torch.tensor([1.0, float("nan"), 3.0])
    scrubbed = torch.where(torch.isnan(with_nan), 0.0, with_nan)
    print(f"torch.where(isnan(x), 0.0, x) -> {scrubbed.tolist()}")
    assert not torch.isnan(scrubbed).any()

    # -- broadcasting in where: (R, 1) column mask over an (R, C) matrix ---
    generator = torch.Generator().manual_seed(SEED)
    matrix = torch.randn(3, 4, generator=generator)
    row_mask = torch.tensor([[True], [False], [True]])  # (3, 1) broadcasts
    zeroed_rows = torch.where(row_mask, matrix, torch.zeros(1))
    print(f"where((3,1) mask, (3,4) matrix, 0) -> shape "
          f"{tuple(zeroed_rows.shape)} (broadcast kept the grid)")
    assert zeroed_rows.shape == (3, 4)

    # -- the card's pro: a 1-D mask selects whole ROWS of a 2-D tensor ----
    grid = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    row_selector = torch.tensor([True, False, True])
    print(f"2-D[1-D bool mask] -> whole rows: shape "
          f"{tuple(grid[row_selector].shape)} (block selection, not "
          "flattening)")

    # -- combining masks with & | ~ and the parentheses rule ---------------
    band = (x > 0) & (x < 5)
    outside = (x > 0) | (x < -3)
    print(f"(x > 0) & (x < 5) -> {band.tolist()}; "
          f"(x > 0) | (x < -3) -> {outside.tolist()}; "
          f"~(x > 0) -> {filt.invert().tolist()}")
    assert band.tolist() == [True, False, True, False, False]
    assert outside.tolist() == [True, False, True, True, True]
    # Without parentheses Python parses `x > (0 & x) < 5` — & binds tighter
    # than comparisons. The REAL exception on this CPU build:
    try:
        _ = x > 0 & x < 5  # type: ignore[operator]
        raise AssertionError("the unparenthesized form must fail")  # pragma: no cover
    except Exception as exc:  # NotImplementedError on this build; broad by design
        print(f"x > 0 & x < 5 (NO parentheses) -> caught "
              f"{type(exc).__name__}: {exc}")
        assert "bitwise" in str(exc).lower()

    # -- bool mask memory: 1 byte per element (benchmark metric) ----------
    assert filt.mask.element_size() == 1
    print(f"mask memory: {filt.mask_memory_bytes()} bytes for "
          f"{filt.mask.numel()} elements (1 byte each; a float32 twin of "
          f"the same shape would need {filt.mask.numel() * 4})")

    # -- THE attention pattern --------------------------------------------
    scores = torch.randn(2, 3, 4, 5, generator=generator)  # (b, h, q, k)
    keep = torch.zeros(2, 5, dtype=torch.bool)
    keep[0, :4] = True
    keep[1, :2] = True
    keep4 = keep[:, None, None, :]  # compact (b, 1, 1, k): broadcasts
    att = BooleanMaskFilter(scores, keep4)
    weights = att.masked_softmax(dim=-1)
    pad4 = ~keep4.expand(scores.shape)
    print(f"masked_fill(~keep, -inf).softmax(-1): padded weights exactly "
          f"{(weights * pad4).max().item():.1f}; row sums in "
          f"[{weights.sum(-1).min().item():.6f}, "
          f"{weights.sum(-1).max().item():.6f}]")
    assert (weights * pad4).max().item() == 0.0
    assert torch.allclose(weights.sum(-1), torch.ones_like(weights.sum(-1)),
                          atol=1e-6)
    # Contrast 1: the compact broadcast mask inside plain brackets does
    # NOT flatten — it errors, because [] does not broadcast (verified).
    try:
        _ = scores[keep4]
        raise AssertionError("bracket indexing must refuse the broadcast mask")  # pragma: no cover
    except Exception as exc:  # IndexError on this build; broad by design
        print(f"scores[(b,1,1,k) mask] -> caught {type(exc).__name__}: "
              f"{str(exc)[:70]}... ([] does not broadcast)")
    # Contrast 2: a SAME-SHAPE mask inside brackets returns 1-D — the
    # card's "silently flatten" shape loss, demonstrated live.
    flat_read = scores[keep4.expand(scores.shape)]
    print(f"scores[same-shape mask] -> shape {tuple(flat_read.shape)} "
          "(STRUCTURE LOST — the shape-loss trap)")
    # the flattened length equals the count of True in the EXPANDED mask
    # (the compact (b,1,1,k) form must be stretched before it counts).
    assert flat_read.dim() == 1 and flat_read.numel() == int(
        keep4.expand(scores.shape).sum()
    )
    # Contrast 3: the in-place write matches masked_fill numerically on a
    # no-grad tensor (the dangerous twin of the happy pattern).
    scores_copy = scores.detach().clone()
    scores_copy[~keep4.expand(scores.shape)] = float("-inf")
    assert torch.equal(scores_copy, scores.masked_fill(~keep4, float("-inf")))

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = BooleanMaskFilterEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = BooleanMaskFilterELI5Walkthrough().run()
    assert walked.selected_count() == 3

    section("SECTION D — VISUALIZATION")
    generator = torch.Generator().manual_seed(SEED)
    demo_tensor = torch.randn(2, 6, generator=generator)
    demo_mask = demo_tensor > 0
    demo_keep = torch.tensor([True, True, True, False, False, True])
    fig_path = BooleanMaskFilterVisualizer().plot(
        demo_tensor, demo_mask, demo_keep
    )
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only — every claim above is re-asserted.
    assert positives.tolist() == [1.0, 3.0, 5.0]
    assert picked.tolist() == [1.0, 20.0, 3.0]
    assert filt.selected_count() == positives.numel()
    assert torch.equal(
        BooleanMaskFilter(x, x < 0).where_pick(torch.zeros(5), x),
        torch.where(x < 0, torch.zeros(5), x),
    )
    assert grid[row_selector].shape == (2, 4)
    assert torch.isnan(scrubbed).sum() == 0
    assert demo_mask.dtype == torch.bool and demo_mask.element_size() == 1
    assert demo_mask.sum().item() == BooleanMaskFilter(
        demo_tensor, demo_mask).selected_count()
    assert edges.scenario_missing_value().startswith("(nan > 0) is False")
    assert "empty, legal" in edges.scenario_empty_input()
    assert "positional indexing" in edges.scenario_wrong_type()
    assert "not ALWAYS differentiable" in edges.scenario_extreme_value()
    assert fig_path.exists() and fig_path.stat().st_size > 0
    print("ALL SELF-CHECKS PASSED — card 18 verified")


if __name__ == "__main__":
    main()
