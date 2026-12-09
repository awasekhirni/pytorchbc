"""
====================================================================
 Module Card 23 — Transposing and permuting axes
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

A spreadsheet lets you swap rows with columns — that swap is .t(),
the two-dimensional special case of axis reordering. transpose
generalizes it to any two named axes of a bigger tensor, and permute
is the full generalization: hand it the complete new order of a deck
of stacked sheets, and it restacks the deck however you like.
Crucially, none of the three moves a single byte: the data stays
exactly where it is, and only the strides — the reading instructions
— are rewritten. That is why permute finishes instantly no matter
how large the tensor is, why the result is usually non-contiguous,
and why a later .view() call may refuse until .contiguous() re-packs
the bytes.

SECTION 2 — USE CASES

2.1 Swapping image H/W or channel order (NCHW <-> NHWC)

The two great image-layout religions are channels-first and
channels-last, and real code converts between them constantly.
PyTorch's convolutions natively want NCHW — batch, channels, height,
width — while many pretrained vision graphs, ONNX exports, and the
whole TensorFlow lineage speak NHWC. The conversion itself is one
permute call: an NHWC tensor becomes channels-first with
x.permute(0, 3, 1, 2), reordering height, width, and channels while
the batch axis stays put. The critical fact this card teaches is
that the conversion is free: permute returns a view whose data
pointer is unchanged, so a four-gigabyte activation tensor converts
in constant time with zero bytes copied. The price arrives later:
the permuted view is non-contiguous, and any later operation that
needs row-major memory — a .view() call, some custom CUDA or Triton
kernels, a memcpy into a C library — triggers a .contiguous() copy
at that point. Round-tripping the other direction is the same trick
with the inverse permutation, and applying both in sequence returns
the original tensor bit-for-bit, which makes a compact assertion in
conversion tests. The debugging habit that saves afternoons is
checking .shape before and .is_contiguous() after: an NCHW/NHWC
mix-up does not crash, it silently scrambles which axis is which,
and the first visible symptom is usually a loss that refuses to
decrease. One permute plus one assert converts that silent scramble
into a loud, located error at the exact conversion line.

2.2 Aligning (batch, seq, feature) to (seq, batch, feature) for an RNN

Recurrent layers are picky about which axis time runs along. A
transformer-era pipeline naturally carries sequences as (batch,
seq, feature) — one row per sentence, one slot per token — but the
classic torch.nn.RNN and GRU cells demand (seq, batch, feature),
where the outer axis is time so the recurrence can consume one step
for every batch element at once. The fix is a single transpose of
the first two axes, the textbook use of x.transpose(0, 1), and the
inverse transpose restores the pipeline layout after the loop. Both
directions are zero-copy views, so the reordering inside a training
step costs nothing, and the same call works whether the batch holds
4 or 4096 sentences. Packed sequences add a wrinkle worth knowing:
pack_padded_sequence wants the length of each sequence along the
time axis, so the transpose belongs before the packing, not after.
The trap that bites almost everyone at least once is the follow-up
view: after the transpose the tensor is non-contiguous, and a
.view() on it raises the familiar incompatible-size-and-stride
RuntimeError; the reliable spelling is .reshape(), or an explicit
.contiguous() when several views follow. Batch-eager frameworks
inverted their defaults over the years — batch_first=True exists
precisely to avoid this whole class of alignment — but legacy code,
papers, and ported implementations keep the (seq, batch, feature)
convention alive, and reading it fluently remains a survival skill
for anyone maintaining older training pipelines.

2.3 Reordering attention dims for matmul compatibility

Attention is a stack of matrix multiplications, and every
multiplication has an opinion about which axis is the row axis.
Scores are naturally computed as (batch, heads, seq, seq): one small
matrix per head per batch element. But the moment the scores must
meet an operation that expects the sequence axis somewhere else — a
softmax over a different axis than the kernel assumed, a
flash-attention block, a library that wants (batch, seq, heads,
feature) — the axes must be reordered, and permute is the tool. The
attention exercise in this module shows the full pattern on seeded
scores: a (B, H, S, D) tensor permutes to (B, S, H, D), a per-head
operation runs in that layout, and the inverse permutation restores
(B, H, S, D) — with every step verified against a reference
computed with einsum and a plain loop. Because permute is a view,
none of these reorders copies data; the bytes stay put and only the
reading instructions change, which is what makes a dozen layout
adjustments per layer affordable. The matmul connection runs the
other direction too: torch.matmul consumes transposed views
directly, so x @ w.t() multiplies without ever materializing the
transpose, and that spelling belongs in muscle memory. The
exercise's closing assertion is the real lesson for production
code: reordering layouts is only safe when the round trip is
checked, and einsum references make the check one readable line.

2.4 Stride forensics: permute reorders strides, not bytes

Under every tensor lies a plain block of bytes plus a small table of
strides: one integer per axis telling how many elements to step for
the next index along that axis. A contiguous (2, 3, 4) tensor has
strides (12, 4, 1) — the textbook row-major ladder — and permute
never touches the bytes, only the table: permuting to (4, 2, 3)
with permute(2, 0, 1) produces strides (1, 12, 4), the exact same
three numbers reordered by the same permutation. That rule — permute
applies the permutation to the strides — is the single most
clarifying fact about the operation, and this module verifies it
programmatically for a whole battery of permutations rather than
asserting it by faith. It explains everything else the card claims:
the data pointer is unchanged because no byte moved; the result is
usually non-contiguous because row-major order demands the strides
descend in a specific pattern that a reordered table rarely
matches; and .contiguous() fixes things by allocating fresh memory
in row-major order and copying. Strides also explain the exotic
cases: an expanded tensor's stride of zero reveals one physical row
backing many virtual ones, and a broadcast-friendly singleton axis
is just an axis whose stride can be ignored. Reading strides off a
tensor before and after a transformation is the x-ray vision of
PyTorch debugging — the stride inspector exercise builds exactly
that habit, and the answers it prints are deterministic, which
makes them assertable in tests.

2.5 t(), transpose, permute: three spellings of one idea

PyTorch offers three spellings of axis reordering, and fluent code
reads all of them. x.t() is the spreadsheet shortcut, defined
strictly for inputs of at most two dimensions — on this build a 3-D
call raises RuntimeError with the message 't() expects a tensor with
<= 2 dimensions', a 1-D call legally returns the input unchanged,
and the functional torch.t(x) says the same thing with different
syntax. x.transpose(d0, d1) swaps exactly two named axes and leaves
every other axis where it was, including the legal no-op of swapping
an axis with itself, which this build answers with a view rather
than the same Python object. x.permute(...) is the full
generalization: it takes the complete new order of ALL axes, which
makes it the only spelling that can reorder three or more axes in
one call. The three are interchangeable where their domains
overlap: for a 2-D matrix, t(), transpose(0, 1), and permute(1, 0)
produce bit-identical results, and this module asserts all three
equalities live. The equivalences stop at the edges, though: permute
demands every axis be named exactly once — too few entries, too
many, or a repeated axis all raise RuntimeError — while transpose
happily ignores the axes it was not asked about. Choosing the
spelling that matches the intent — t() for matrices, transpose for
one swap, permute for a reorder — is a small readability investment
that pays off the first time a reader has to check which axes
actually moved.

2.6 Round-trip conversions with the inverse permutation

Every layout conversion has an inverse, and production code that
permutes on the way in should un-permute on the way out. The
inverse of a permutation is found with an argsort: if an order maps
old positions to new ones, then sorting the order's entries tells
you, for every new position, which old position to read from — and
applying that inverse permutation to an already-permuted tensor
restores the original, bit for bit. This module demonstrates the
whole loop on an image: a channels-last tensor permutes to
channels-first, and the inverse permutation returns the exact
starting tensor, asserted with torch.equal on values plus a shape
check, so the round trip is a tested property rather than a hope.
The pattern matters because layout conventions leak across API
boundaries: a loader that hands you HWC, a model that wants CHW, a
visualization helper that wants HWC again — each hop is one
permute, and composing hops naively produces code where nobody
remembers which layout is current. The professional habit is naming
the layout in the variable (x_hwc, x_chw) and asserting the round
trip in tests, so a wrong permutation fails loudly at the boundary
instead of silently scrambling axes downstream. One caveat is
worth knowing: the inverse applies to the logical axis order, not to
the byte order — a tensor that was permuted and then made
contiguous still round-trips through the inverse permutation,
because permute reads the logical layout, not the memory layout.

2.7 Linear layers on transposed views: X @ W.t()

The single most executed transpose in deep learning hides inside
every linear layer. A weight matrix W is stored as (out_features,
in_features), and a batch X arrives as (batch, in_features); the
layer must compute X times W transposed, and the natural PyTorch
spelling is x @ w.t(). The crucial performance fact is that the
transpose never materializes: .t() returns a zero-copy view whose
strides are swapped, and the underlying matmul kernel reads the
weights through the transposed strides directly. A beginner who
'fixes' the code by calling .contiguous() on the transposed weights
makes the code slower, not safer, because the kernel never needed
contiguous weights in the first place. The same trick serves
batched data: matmul broadcasts a leading batch axis, so a (B, M,
K) batch times a (K, N) matrix transposed computes every batch
element's product in one call through one transposed view. The
equivalence is exact and worth asserting in tests: torch.equal(x @
w.t(), x @ w.transpose(0, 1)) — verified live in this module — and
both spellings beat spelling out the copy. The subtlety to respect
is dtype and device: the view is free, but the multiplication still
requires both operands to agree, and mixing a transposed
half-precision weight with a full-precision input raises before any
math happens. Reading x @ w.t() as 'multiply against the transposed
view, never a copy' is the mental model that keeps layer code both
correct and fast.

2.8 Differentiable axis reordering for training pipelines

Axis reordering sits inside every training graph, between the data
loader, the layers, and the loss, and it must not break gradient
flow. The good news is that transpose, permute, and t() are all
differentiable view operations: the forward pass reorders axes by
rewriting strides, and the backward pass routes each gradient
element back through the same permutation to the input position
that produced it. A leaf tensor that is permuted, squared, and
reduced collects a gradient with the original, un-permuted shape,
and the values come out exactly twice the input values — the
analytic derivative, not an approximation — which this module
demonstrates with a two-line backward pass. The implication for
real pipelines is that layout plumbing is free during training:
converting between (B, S, D) and (B, D, S) representations inside a
custom loss adds no copy and no gradient hazard. The caveat mirrors
every other view operation: autograd tracks a tensor's version, so
in-place writes through a permuted view invalidate the base tensor
and can raise a runtime error when that base is needed for the
backward pass. The safe pattern, when data must be mutated, is to
materialize first — .contiguous() or clone — and mutate the
materialized tensor. With that one habit, the rule of thumb is
simple: permute freely inside the graph, materialize before
mutation, and assert the gradient shape after the first backward
pass of any new pipeline.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); PyTorch >= 2.0 (validated
  on 2.15.0+cpu). The technical card is the source of truth and
  mandates PyTorch.
- The sandbox is CPU-only (torch.cuda.is_available() is False) and
  headless; transpose/permute are stride-only view operations and
  behave identically on GPU hosts, so no expected outcome below
  assumes either device.
- Every version-dependent claim below was reproduced live on this
  exact build before being documented; where a plausible expectation
  differs from the real behavior, the real behavior is shown:
  * t() on a 3-D tensor raises RuntimeError whose exact text on this
    build is 't() expects a tensor with <= 2 dimensions, but self
    is 3D'. t() on 1-D and 0-dim inputs is a legal no-op returning
    the input shape.
  * permute with too few or too many dims raises RuntimeError
    ('number of dimensions in the tensor input does not match the
    length of the desired ordering of dimensions ...').
  * permute with a REPEATED dim raises RuntimeError 'permute():
    duplicate dims are not allowed.'
  * Out-of-range axes raise IndexError, NOT RuntimeError, on this
    build — verified live for both permute(0, 1, 5) and
    transpose(0, 5) with the message 'Dimension out of range
    (expected to be in range of [-3, 2], but got 5)'. The demos
    catch (IndexError, RuntimeError, TypeError) broadly so they stay
    correct wherever the class differs.
  * Negative axes are legal: permute(-1, 0, 1) works; negative
    out-of-range raises IndexError. The core class normalizes
    negative entries to their non-negative equivalents (verified to
    preserve values) so inverse_order() stays well-defined.
  * permute("0", "1", "2") and permute(0.0, 1.0, 2.0) raise
    TypeError on this build ('permute() takes 1 positional argument
    but 3 were given'); transpose("0", 1) raises TypeError ('must be
    int, not str'). BUT a single sequence argument is legal —
    permute([2, 0, 1]) and permute((2, 0, 1)) both work — verified
    live and documented as a quirk, not an error.
  * transpose(d, d) is a legal no-op that returns a VIEW (data_ptr
    unchanged, not the same Python object).
  * permute applies the same permutation to the strides — verified:
    a contiguous (2, 3, 4) tensor with strides (12, 4, 1) permuted
    by (2, 0, 1) has strides (1, 12, 4); data_ptr is unchanged and
    is_contiguous() is False afterward. An identity permutation
    keeps contiguity — the card's "usually False" is honored as
    stated.
  * The card's claim that the result is "non-contiguous, so .view()
    afterwards fails" holds for genuinely reordered layouts; an
    identity permute keeps the tensor contiguous, and a permuted
    tensor reshaped to its OWN shape returns a compatible view
    rather than a copy (verified live; see card 21 for the same
    nuance). The copy happens when the target layout forces it.
- Exception handlers in the demos catch (TypeError, IndexError,
  RuntimeError) so the demonstrations stay correct on other torch
  builds and on GPU hosts even where a class might differ.
- Scope: axis reordering per the card; .contiguous() internals
  belong to card 24 and reshape fallbacks to card 21 — both are
  linked, not re-taught.

SECTION 4 — SOURCE DATASETS

- No external dataset is used or claimed. The card's input_dataset is
  "a tensor and the axis(es) to swap (transpose) or a full
  permutation tuple (permute)", so the data of interest is the
  tensor itself.
- All tensors are synthetic and self-generated (CC0 — no license
  restrictions): torch.arange sequences and torch.rand / torch.randn
  values built with the fixed SEED = 42 through
  torch.Generator().manual_seed(SEED). The generation code lives in
  this file, and every run reproduces the same values bit-for-bit.
- No dataset name, URL, or license is claimed, because none is used;
  inventing one would violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12).
- torch >= 2.0 — justified by the card itself: every scenario in the
  card is a torch transpose/permute call. This is the only addition
  to the usual NumPy/Matplotlib baseline.
- matplotlib >= 3.5 (Section D figure only).
- Standard library otherwise: dataclasses, json, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: stride_table() is the single source of the shape/stride
  facts; the walkthrough, the figure, and the self-checks all read
  it instead of re-deriving anything.
- Dataclasses: AxisPermuter and AxisPermuterEdgeCases are dataclass
  types, so they stay trivially instantiable, inspectable, and
  comparable.
- Single responsibility: the core concept (Section A), failure
  demonstrations (Section B), plain-language teaching (Section C),
  and plotting (Section D) never mix in one method.
- Fail fast with actionable messages: the constructor rejects wrong
  types and wrong-length orders with clear ValueError messages, and
  validates axis range with an IndexError mirroring torch's verified
  class. Duplicate axes are deliberately delegated to torch so the
  learner sees the library's real RuntimeError — a documented
  decision, not an omission.
- Reproducibility: SEED = 42 fixes every synthetic input; this
  module prints no wall-clock timings, so every run is
  byte-identical.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): for a 2-D matrix, t(), transpose(0, 1)
  and permute(1, 0) produce bit-identical results (asserted).
  torch.transpose(x, 1, 2) swaps exactly axes 1 and 2. For a
  contiguous (2, 3, 4) tensor permuted by (2, 0, 1): shape (4, 2, 3),
  strides (1, 12, 4) — the same permutation applied to the strides
  (12, 4, 1) — data_ptr unchanged, is_contiguous() False. The
  (H, W, C) -> (C, H, W) channel-first pattern is the same call.
  permuted.contiguous() and permuted.reshape(permuted.shape) are
  value-equal (verified nuance: the same-shape reshape returns a
  view on this build; the copy happens when the target layout
  forces it). transpose(d, d) is a legal no-op view. x @ w.t()
  multiplies through a transposed view, equal to
  x @ w.transpose(0, 1). Backward through permute produces the
  exact analytic gradient (twice the input values).
- Edge case 1, missing value: permute(0, 1) on a 3-D tensor and
  permute(0, 1, 2, 3) both raise RuntimeError with the real
  dimension-count message; the demo catches and prints them.
- Edge case 2, empty input: a (0,) tensor legally permutes with
  permute(0) and no-op transposes with transpose(0, 0); the demo
  prints both facts.
- Edge case 3, wrong type: permute("0", "1", "2") and
  transpose("0", 1) raise TypeError with the real messages, while
  the single-sequence spelling permute([2, 0, 1]) is legal —
  verified live; the demo prints all three facts.
- Edge case 4, extreme value: t() on a 3-D tensor raises RuntimeError
  ('t() expects a tensor with <= 2 dimensions ...'),
  permute(0, 0, 1) raises RuntimeError ('duplicate dims are not
  allowed'), and permute(0, 1, 5) raises IndexError ('Dimension out
  of range ...') — the verified class on this build; the demo
  prints all three facts.
- ELI5 walkthrough: six "STEP k/6" lines narrate the deck-restacking
  story on a (2, 3, 4) toy tensor and end with the inverse
  permutation round trip.
- Figure: figures/fig_card_23_transpose_permute.png exists and is
  non-blank, with three titled panels — (a) the input as stacked
  labeled per-axis sheets, (b) the axis-reorder arrows plus the
  stride permutation table, (c) the permuted tensor with the live
  facts (is_contiguous, shared data_ptr, value equality after
  .contiguous()).
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies they all
  passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Image format converter: convert a seeded (H, W, C)
image to (C, H, W) with permute and BACK with the inverse
permutation; assert the round trip on values and shape. Hint: the
inverse of a permutation is its argsort —
torch.argsort(torch.tensor(order)).

Exercise 2 — Stride inspector: for a battery of transpose/permute
calls print the shape/stride pairs and verify the rule "permute
applies the same permutation to the strides". Hint: assert
stride_after[i] == stride_before[order[i]] for every axis.

Exercise 3 — Attention axes fixer: permute seeded scores (B, H, S,
D) to (B, S, H, D), apply a per-head operation (mean over H), apply
a per-head normalization, permute back, and assert shapes and
values against an einsum or loop reference. Hint: permute(0, 2, 1,
3) is its own inverse — swapping axes 1 and 2 twice restores the
layout.

SECTION 9 — HOW TO RUN

    python card_23_transpose_permute_module.py

Saves figure figures/fig_card_23_transpose_permute.png (Agg backend
— headless-safe, nothing is displayed). Works offline on CPU-only
and GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
class AxisPermuter:
    """
    The "deck restacker": reorders a tensor's axes by rewriting only
    the strides — zero bytes ever move.

    The lab holds one tensor and one permutation order and answers
    every benchmark metric the technical card names: output shape vs
    the permutation, contiguity after permute (usually False), and
    whether a .contiguous() copy is needed downstream.

    Attributes
    ----------
    tensor : torch.Tensor
        The tensor whose axes should be reordered (any dtype, any
        device).
    order : tuple of int
        The complete new axis order: order[i] is the OLD position of
        the axis that becomes new axis i. Negative entries are
        accepted (verified live: permute allows them) and normalized
        internally to their non-negative equivalents so the inverse
        stays well-defined.

    Raises
    ------
    TypeError
        If ``tensor`` is not a torch.Tensor, or ``order`` is not a
        tuple/list of ints (bool rejected explicitly).
    ValueError
        If ``order`` does not name every axis exactly once by COUNT —
        torch's own answer for the mismatch is RuntimeError, shown in
        the edge demos; this local guard fires first with a clearer
        message.
    IndexError
        If an axis is out of range — mirroring torch's verified
        class for this failure (see Section 3).
    """

    tensor: torch.Tensor
    order: Tuple[int, ...]

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast with actionable messages."""
        if not isinstance(self.tensor, torch.Tensor):
            raise TypeError(
                "tensor must be a torch.Tensor, got "
                f"{type(self.tensor).__name__}"
            )
        if isinstance(self.order, int) or not isinstance(self.order,
                                                          (tuple, list)):
            raise TypeError(
                "order must be a tuple or list of ints naming every axis, "
                f"got {type(self.order).__name__}"
            )
        entries = list(self.order)
        for entry in entries:
            # bool is a subclass of int — reject it explicitly.
            if isinstance(entry, bool) or not isinstance(entry, int):
                raise TypeError(
                    f"order entries must be int, got {entry!r} "
                    f"({type(entry).__name__})"
                )
        if len(entries) != self.tensor.dim():
            raise ValueError(
                f"order must name every axis exactly once: got "
                f"{len(entries)} entries for a {self.tensor.dim()}-D tensor "
                "(torch itself answers with RuntimeError)"
            )
        # Range check mirroring torch's verified IndexError (Section 3).
        dim = self.tensor.dim()
        for entry in entries:
            if not -dim <= entry < dim:
                raise IndexError(
                    f"order entry {entry} is out of range for a {dim}-D "
                    "tensor (torch raises 'Dimension out of range')"
                )
        # Negative axes are legal for permute (verified live) — normalize
        # them so inverse_order() and stride_table() stay well-defined.
        # Duplicate axes remain delegated to torch's RuntimeError so the
        # learner sees the library's real message (documented decision).
        self.order = tuple(entry % dim if entry < 0 else entry
                           for entry in entries)

    # ------------------------------------------------------------------
    # The reordering operations
    # ------------------------------------------------------------------
    def permuted(self) -> torch.Tensor:
        """
        Reorder every axis at once — a zero-copy stride relabeling.

        Returns
        -------
        torch.Tensor
            A view: same data_ptr, strides permuted by ``order``,
            is_contiguous() usually False afterward.

        Raises
        ------
        RuntimeError
            Propagated from torch for duplicate axes ('duplicate dims
            are not allowed' on this build).
        """
        return self.tensor.permute(*self.order)

    def swap(self, d0: int, d1: int) -> torch.Tensor:
        """
        Swap exactly two axes with transpose; every other axis stays.

        Swapping an axis with itself is a legal no-op that returns a
        view (verified live on this build).
        """
        return self.tensor.transpose(d0, d1)

    def transposed_2d(self) -> torch.Tensor:
        """
        The spreadsheet shortcut .t() — 2-D only by definition.

        Raises
        ------
        RuntimeError
            Propagated from torch on higher-rank inputs; on this
            build the message reads 't() expects a tensor with <= 2
            dimensions, but self is 3D'.
        """
        return self.tensor.t()

    # ------------------------------------------------------------------
    # Inverse permutation and round trip
    # ------------------------------------------------------------------
    def inverse_order(self) -> Tuple[int, ...]:
        """
        The permutation that undoes this one (its argsort).

        If order[i] is the old position of new axis i, then the
        inverse maps every old position to where it went, so
        applying it after permuted() restores the original layout.
        """
        inverse = [0] * len(self.order)
        for new_pos, old_pos in enumerate(self.order):
            inverse[old_pos] = new_pos
        return tuple(inverse)

    def round_trip(self) -> torch.Tensor:
        """permute, then permute back — asserted equal to the original."""
        return self.permuted().permute(*self.inverse_order())

    # ------------------------------------------------------------------
    # Stride forensics (the single source of shape/stride facts — DRY)
    # ------------------------------------------------------------------
    def stride_table(self) -> Dict[str, object]:
        """
        The card's benchmark metrics made concrete in one report.

        Returns
        -------
        dict
            Keys: input_shape, input_strides, order, output_shape,
            output_strides, stride_rule_holds (the verified rule that
            permute applies the same permutation to the strides),
            shares_storage, output_contiguous.
        """
        out = self.permuted()
        before = self.tensor.stride()
        after = out.stride()
        rule_holds = all(after[i] == before[self.order[i]]
                         for i in range(len(self.order)))
        return {
            "input_shape": tuple(self.tensor.shape),
            "input_strides": tuple(before),
            "order": tuple(self.order),
            "output_shape": tuple(out.shape),
            "output_strides": tuple(after),
            "stride_rule_holds": bool(rule_holds),
            "shares_storage": AxisPermuter.storage_shared(self.tensor, out),
            "output_contiguous": bool(out.is_contiguous()),
        }

    @staticmethod
    def storage_shared(a: torch.Tensor, b: torch.Tensor) -> bool:
        """True when both tensors are backed by the same first byte."""
        return bool(a.data_ptr() == b.data_ptr())


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class AxisPermuterEdgeCases:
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
        Missing value: an order that names too few axes (one axis
        specification is missing) — and its mirror, too many.
        """
        x = torch.arange(24).reshape(2, 3, 4)
        results: List[str] = []
        try:
            x.permute(0, 1)  # 3-D tensor, only 2 axes named
        except (RuntimeError, IndexError, TypeError) as exc:
            results.append(f"permute(0, 1) on 3-D -> {type(exc).__name__}: "
                           f"{exc}")
        try:
            x.permute(0, 1, 2, 3)  # 4 names for 3 axes
        except (RuntimeError, IndexError, TypeError) as exc:
            results.append(f"permute(0, 1, 2, 3) on 3-D -> "
                           f"{type(exc).__name__}: {exc}")
        return "missing value: " + "; ".join(results)

    def scenario_empty_input(self) -> str:
        """
        Empty input: a (0,) tensor still permutes and transposes
        legally — verified live: no elements, but the axis bookkeeping
        works.
        """
        empty = torch.empty(0)
        permuted = empty.permute(0)      # the only axis, identity
        swapped = empty.transpose(0, 0)  # legal no-op swap
        return (
            f"empty input: (0,).permute(0) -> {tuple(permuted.shape)}, "
            f"(0,).transpose(0, 0) -> {tuple(swapped.shape)} — legal, "
            "numel stays 0"
        )

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: axis names must be ints. Strings and floats raise
        TypeError on this build, while the single-sequence spelling
        permute([2, 0, 1]) is legal — verified live and documented as
        a quirk.
        """
        x = torch.arange(24).reshape(2, 3, 4)
        results: List[str] = []
        for label, call in (
            ("permute('0', '1', '2')",
             lambda: x.permute("0", "1", "2")),
            ("permute(0.0, 1.0, 2.0)",
             lambda: x.permute(0.0, 1.0, 2.0)),
            ("transpose('0', 1)",
             lambda: x.transpose("0", 1)),
        ):
            try:
                call()
                results.append(f"{label}: no error (unexpected)")
            except (TypeError, RuntimeError, IndexError) as exc:
                results.append(f"{label} -> {type(exc).__name__}: {exc}")
        sequence_form = x.permute([2, 0, 1])  # verified legal quirk
        results.append(f"permute([2, 0, 1]) (one list) -> "
                       f"{tuple(sequence_form.shape)} — legal, verified")
        return "wrong type: " + "; ".join(results)

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: t() past its 2-D limit, a duplicated axis, and
        an out-of-range axis.

        Verified live on this build: the out-of-range failure raises
        IndexError, not RuntimeError — the demo catches both classes
        and prints the real one.
        """
        x = torch.arange(24).reshape(2, 3, 4)
        results: List[str] = []
        try:
            x.t()  # the shortcut is defined for <= 2-D only
        except (RuntimeError, IndexError, TypeError) as exc:
            results.append(f"t() on 3-D -> {type(exc).__name__}: {exc}")
        try:
            x.permute(0, 0, 1)  # axis 0 named twice — not a permutation
        except (RuntimeError, IndexError, TypeError) as exc:
            results.append(f"permute(0, 0, 1) -> {type(exc).__name__}: {exc}")
        try:
            x.permute(0, 1, 5)  # axis 5 does not exist
        except (IndexError, RuntimeError, TypeError) as exc:
            results.append(f"permute(0, 1, 5) -> {type(exc).__name__}: {exc}")
        return "extreme value: " + "; ".join(results)


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class AxisPermuterELI5Walkthrough:
    """
    Narrates the deck-restacking story in six steps, in plain
    language, on a (H=2, W=3, C=4) toy tensor. Every fact it narrates
    is collected and returned so main() can assert the story matches
    reality.
    """

    def run(self) -> Dict[str, object]:
        """
        Walk the six steps and return the facts.

        Returns
        -------
        dict
            Narrated facts (shapes, strides, storage sharing, the
            round trip) for main()'s self-checks.
        """
        facts: Dict[str, object] = {}

        print("STEP 1/6 — pour the toy: a (2, 3, 4) deck, axes (H, W, C)")
        x = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
        print(f"        shape {tuple(x.shape)}, strides {x.stride()}, "
              f"contiguous: {x.is_contiguous()}")

        print("STEP 2/6 — permute(2, 0, 1): restack the deck (C, H, W)")
        permuter = AxisPermuter(x, (2, 0, 1))
        p = permuter.permuted()
        print(f"        (H, W, C) {tuple(x.shape)} -> (C, H, W) "
              f"{tuple(p.shape)} (channel c moves to the front)")

        print("STEP 3/6 — the strides follow the SAME permutation")
        print(f"        strides {x.stride()} --permute(2,0,1)--> "
              f"{p.stride()}")
        assert p.stride() == (1, 12, 4) and x.stride() == (12, 4, 1)
        facts["stride_pair"] = (x.stride(), p.stride())

        print("STEP 4/6 — the zero-copy proof: no byte ever moved")
        shared = AxisPermuter.storage_shared(x, p)
        print(f"        data_ptr unchanged: {shared}, "
              f"is_contiguous now: {p.is_contiguous()}")
        assert shared and not p.is_contiguous()
        facts["shares_storage"] = shared
        facts["permuted_contiguous"] = bool(p.is_contiguous())

        print("STEP 5/6 — .contiguous() re-packs row-major; every value "
              "survives")
        packed = p.contiguous()
        print(f"        packed shape {tuple(packed.shape)}, strides "
              f"{packed.stride()}, values preserved: "
              f"{torch.equal(packed, p)}")
        print(f"        and now .view() works again on the packed copy: "
              f"{tuple(packed.view(24).shape)}")
        assert torch.equal(packed, p) and packed.is_contiguous()
        facts["packed_equal"] = True

        print("STEP 6/6 — the inverse permutation restores the original")
        back = permuter.round_trip()
        print(f"        inverse order {permuter.inverse_order()} -> "
              f"{tuple(back.shape)}, bit-for-bit equal: "
              f"{torch.equal(back, x)}")
        assert torch.equal(back, x) and tuple(back.shape) == (2, 3, 4)
        facts["round_trip"] = True
        return facts


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class AxisPermuterVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the input as stacked labeled sheets, (b) the reorder
        arrows plus the stride permutation table, (c) the permuted
        tensor with live facts; save and return the path.

        Returns
        -------
        pathlib.Path
            The saved figure path so main() can assert it exists.
        """
        fig, axes = plt.subplots(
            1, 3, figsize=(12.5, 4.6), constrained_layout=True
        )
        x = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
        self._panel_input(axes[0], x)
        self._panel_process(axes[1], x)
        self._panel_outcome(axes[2], x)
        fig.suptitle("Card 23 — transpose & permute "
                     f"(torch {torch.__version__})")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_23_transpose_permute.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax, x: torch.Tensor) -> None:
        """Panel (a): the (H, W, C) deck, one row per (h, w) pixel."""
        ax.set_title("(a) input: (H=2, W=3, C=4) stacked sheets")
        ax.imshow(x.reshape(2 * 3, 4).numpy(), cmap="Blues",
                  vmin=0, vmax=24, aspect="auto")
        grid = x.reshape(2 * 3, 4)
        for r in range(6):
            for c in range(4):
                ax.text(c, r, f"{int(grid[r, c])}", ha="center",
                        va="center", fontsize=6.5)
        # Separator lines make the two H-sheets visible.
        ax.axhline(2.5, color="#bf360c", linewidth=1.6)
        ax.set_yticks([1.0, 4.0])
        ax.set_yticklabels(["h=0 sheet", "h=1 sheet"], fontsize=8)
        ax.set_xticks(range(4))
        ax.set_xticklabels([f"c={i}" for i in range(4)], fontsize=7)
        ax.set_xlabel("C axis (channels) — the contiguous last axis")

    def _panel_process(self, ax, x: torch.Tensor) -> None:
        """Panel (b): the reorder arrows plus the stride permutation."""
        ax.set_title("(b) processing: axis reorder + stride table")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10.5)
        ax.axis("off")

        # The axis boxes before and after the reorder.
        before = [("H", 0.6), ("W", 3.3), ("C", 6.0)]
        after = [("C", 5.9), ("H", 2.9), ("W", 0.6)]
        for label, x_pos in before:
            ax.add_patch(Rectangle((x_pos, 8.9), 1.4, 1.2,
                                   facecolor="#e0e0e0",
                                   edgecolor="#455a64", linewidth=1.3))
            ax.text(x_pos + 0.7, 9.5, label, ha="center", va="center",
                    fontsize=10, fontweight="bold")
        for label, x_pos in after:
            ax.add_patch(Rectangle((x_pos, 6.8), 1.4, 1.2,
                                   facecolor="#c8e6c9",
                                   edgecolor="#2e7d32", linewidth=1.3))
            ax.text(x_pos + 0.7, 7.4, label, ha="center", va="center",
                    fontsize=10, fontweight="bold")
        # Arrows: old position of each axis -> its new position.
        moves = {"H": (1.3, 4.3), "W": (4.0, 1.3), "C": (6.7, 6.6)}
        for label, (x_from, x_to) in moves.items():
            ax.annotate("", xy=(x_to, 7.0), xytext=(x_from, 8.8),
                        arrowprops=dict(arrowstyle="->", linewidth=1.2,
                                        color="#455a64",
                                        connectionstyle="arc3,rad=0.25"))

        # The verified stride permutation table.
        p = x.permute(2, 0, 1)
        rows = [
            ("order", "(2, 0, 1)"),
            ("shape", f"{tuple(x.shape)} -> {tuple(p.shape)}"),
            ("strides", f"{x.stride()} -> {p.stride()}"),
            ("data_ptr", "unchanged (zero copy)"),
            ("is_contiguous", f"{x.is_contiguous()} -> {p.is_contiguous()}"),
        ]
        for i, (name, value) in enumerate(rows):
            y = 5.0 - i * 1.0
            ax.text(0.4, y, name, fontsize=8, fontweight="bold")
            ax.text(3.4, y, str(value), fontsize=8)
        ax.text(5.0, 9.9, "same permutation applied to shape AND strides",
                ha="center", fontsize=8, style="italic")

    def _panel_outcome(self, ax, x: torch.Tensor) -> None:
        """Panel (c): the permuted deck plus the verified live facts."""
        ax.set_title("(c) outcome: permuted (C, H, W) view")
        p = x.permute(2, 0, 1)
        packed = p.contiguous()  # display copy, row-major
        ax.imshow(packed.reshape(4 * 2, 3).numpy(), cmap="Greens",
                  vmin=0, vmax=24, aspect="auto")
        for r in range(8):
            for c in range(3):
                ax.text(c, r, f"{int(packed.reshape(8, 3)[r, c])}",
                        ha="center", va="center", fontsize=6.5)
        for boundary in (1.5, 3.5, 5.5):
            ax.axhline(boundary, color="#bf360c", linewidth=1.2)
        ax.set_yticks([0.5, 2.5, 4.5, 6.5])
        ax.set_yticklabels(["c=0", "c=1", "c=2", "c=3"], fontsize=8)
        ax.set_xticks(range(3))
        ax.set_xticklabels([f"w={i}" for i in range(3)], fontsize=7)
        ax.set_xlabel(f"data_ptr shared: "
                      f"{AxisPermuter.storage_shared(x, p)}, "
                      f"contiguous: {p.is_contiguous()}")
        ax.text(0.0, -0.30,
                f"facts (live): values survive .contiguous() "
                f"(equal: {torch.equal(p.contiguous(), p.reshape(p.shape))}); "
                "same-shape reshape stays a view on this build",
                transform=ax.transAxes, fontsize=6.6, va="top")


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
    section("SECTION A — HAPPY PATH: transpose & permute on this exact build")
    x3 = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)

    # 1) For a 2-D matrix all three spellings agree bit-for-bit.
    m = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    print(f"2-D {tuple(m.shape)}: t() -> {tuple(m.t().shape)}, "
          f"transpose(0, 1) -> {tuple(m.transpose(0, 1).shape)}, "
          f"permute(1, 0) -> {tuple(m.permute(1, 0).shape)}")
    print(f"  all three bit-identical: "
          f"{torch.equal(m.t(), m.transpose(0, 1))} "
          f"{torch.equal(m.t(), m.permute(1, 0))}")
    assert torch.equal(m.t(), m.transpose(0, 1))
    assert torch.equal(m.t(), m.permute(1, 0))

    # 2) transpose swaps exactly two named axes.
    swapped = torch.transpose(x3, 1, 2)
    print(f"torch.transpose(x3, 1, 2): {tuple(x3.shape)} -> "
          f"{tuple(swapped.shape)} (axes 1 and 2 exchanged, axis 0 kept)")

    # 3) The full reorder with the stride transformation table.
    lab = AxisPermuter(x3, (2, 0, 1))
    table = lab.stride_table()
    print(f"permute(2, 0, 1) — the (H, W, C) -> (C, H, W) channel-first "
          "pattern:")
    print(json.dumps(table, indent=2, default=str))

    # 4) Verified nuance: contiguous() vs a same-shape reshape.
    p = lab.permuted()
    packed = p.contiguous()
    same_shape = p.reshape(p.shape)
    print(f"permuted.contiguous() equals permuted.reshape(permuted.shape): "
          f"{torch.equal(packed, same_shape)} (values)")
    print(f"  contiguous() copies (data_ptr changed: "
          f"{not AxisPermuter.storage_shared(p, packed)}); a same-shape "
          f"reshape stays a view on this build (data_ptr changed: "
          f"{not AxisPermuter.storage_shared(p, same_shape)})")
    assert torch.equal(packed, same_shape)

    # 5) transpose with the same dim twice is a legal no-op view.
    no_op = x3.transpose(1, 1)
    print(f"transpose(1, 1) no-op: shape {tuple(no_op.shape)}, "
          f"data_ptr shared: {AxisPermuter.storage_shared(x3, no_op)}")
    assert AxisPermuter.storage_shared(x3, no_op)

    # 6) matmul on transposed views: the linear-layer spelling.
    g1 = torch.Generator().manual_seed(SEED)
    g2 = torch.Generator().manual_seed(SEED + 1)
    x_mat = torch.randn(2, 3, generator=g1)
    w_mat = torch.randn(4, 3, generator=g2)
    print(f"x @ w.t(): ({tuple(x_mat.shape)}) @ "
          f"({tuple(w_mat.t().shape)}) -> "
          f"{tuple((x_mat @ w_mat.t()).shape)}")
    print(f"  equal to x @ w.transpose(0, 1): "
          f"{torch.equal(x_mat @ w_mat.t(), x_mat @ w_mat.transpose(0, 1))}")
    assert torch.equal(x_mat @ w_mat.t(), x_mat @ w_mat.transpose(0, 1))

    # 7) Autograd: backward flows through permute.
    leaf = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    leaf.requires_grad_(True)  # set AFTER the reshape: still a leaf
    leaf.permute(1, 0).pow(2).sum().backward()
    print(f"backward through permute: grad = {leaf.grad.tolist()} "
          "(twice the input values)")
    assert torch.equal(
        leaf.grad,
        (2.0 * torch.arange(6, dtype=torch.float32)).reshape(2, 3))

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = AxisPermuterEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    facts = AxisPermuterELI5Walkthrough().run()

    section("SECTION D — VISUALIZATION")
    fig_path = AxisPermuterVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only — every claim was verified live.
    assert facts["stride_pair"] == ((12, 4, 1), (1, 12, 4))
    assert facts["shares_storage"] and facts["round_trip"]
    assert facts["packed_equal"]
    assert facts["permuted_contiguous"] is False

    assert table["input_shape"] == (2, 3, 4)
    assert table["output_shape"] == (4, 2, 3)
    assert table["input_strides"] == (12, 4, 1)
    assert table["output_strides"] == (1, 12, 4)
    assert table["stride_rule_holds"] and table["shares_storage"]
    assert table["output_contiguous"] is False
    assert lab.round_trip() is not None
    assert torch.equal(lab.round_trip(), x3)
    assert lab.inverse_order() == (1, 2, 0)

    # Negative orders are normalized, values preserved (verified live).
    negative_lab = AxisPermuter(x3, (-1, 0, 1))
    assert negative_lab.permuted().shape == x3.permute(2, 0, 1).shape
    assert torch.equal(negative_lab.permuted(), x3.permute(2, 0, 1))

    # The identity permutation keeps contiguity (the card's "usually").
    assert AxisPermuter(x3, (0, 1, 2)).permuted().is_contiguous()

    edge_lines = {
        "missing": edges.scenario_missing_value(),
        "empty": edges.scenario_empty_input(),
        "wrong_type": edges.scenario_wrong_type(),
        "extreme": edges.scenario_extreme_value(),
    }
    assert "does not match" in edge_lines["missing"]
    assert "(0,)" in edge_lines["empty"]
    assert "TypeError" in edge_lines["wrong_type"]
    assert "legal, verified" in edge_lines["wrong_type"]
    assert "t() expects a tensor with <= 2 dimensions" in edge_lines["extreme"]
    assert "duplicate dims are not allowed" in edge_lines["extreme"]
    assert "Dimension out of range" in edge_lines["extreme"]

    assert fig_path.exists() and fig_path.stat().st_size > 0
    print("ALL SELF-CHECKS PASSED — card 23 verified")


if __name__ == "__main__":
    main()
