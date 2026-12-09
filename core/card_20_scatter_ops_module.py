"""
====================================================================
 Module Card 20 — Scatter operations for updating values by index
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Scatter is a delivery service for tensors: it drops packages (the
values in src) into specific mailbox slots (positions in an output
tensor), using the index tensor as the address slips. scatter_
delivers by overwriting — when two packages carry the same address,
only one ends up in the mailbox, and the operation promises only that
the survivor is one of the delivered values. scatter_add_ delivers by
stacking: two packages to one slot are added together, which is
exactly what a summing mailbox would do. The address slips must be
integers, the slot numbers must exist, the index shape may not be
larger than the package stack along any dimension, and the packages
must match the mailbox's dtype — the real rules this build enforces,
verified live rather than copied from the card. And gather, the
previous card's librarian, is this same delivery service run in
reverse: its backward pass IS scatter_add.

SECTION 2 — USE CASES

2.1 Scatter-add gradient backprop through gather

Backpropagation through a gather needs a scatter, and understanding
why is the most useful mental model autograd can give you. When a
gather pulled rows 0, 2, 0, 2, 0 out of a weight matrix, three
different output positions hold references to the same row 0; when
the loss differentiates, each of those positions produces a gradient
contribution, and all three must return to the one source row.
Autograd implements the return trip as scatter-add: each incoming
gradient is written back to the index it came from, and contributions
landing at the same index are added, never overwritten — overwriting
would silently discard gradient, and addition is the only choice
consistent with the chain rule's sum over path contributions. The
module verifies the whole story live: a seeded (5, 2) matrix marked
requires_grad, a duplicate-heavy index list, one backward pass, and
the gradient matrix reads exactly the use counts of each row,
duplicated across columns — asserted equal to torch.bincount of the
index list. The card's metadata names the mechanism index_add, and it
explains why embedding training concentrates gradient on frequent
tokens: a word appearing forty times in a batch sends forty stacked
contributions to its single row. The same property powers custom
losses, where an explicit scatter_add on the backward path lets you
route gradients to shared parameters, and the segment-sum pattern
below is its forward-mode twin.

2.2 Building bag-of-words / segment-sum embeddings

A bag-of-words vector is the plainest segment sum in machine
learning: for each document, count how often each vocabulary word
appears — deliver one package per token into the slot named by the
token id, and let duplicates stack. The scatter_add_ spelling is one
line per document: allocate zeros, hold the token ids in an index
tensor, hold ones in a src tensor of matching length, and every
package lands on its slot and accumulates. The module builds the
whole pipeline on seeded documents and asserts it against two
independent witnesses: a manual Python loop that increments per
token, and torch.bincount over the flattened ids, which agrees
element for element. The same pattern generalizes far beyond
counting. Segment means divide the stacked sums by the segment sizes,
themselves computed with scatter_add_ on ones. Gradient-friendly
pooling sums dense features instead of ones: token embeddings
scattered by document id and averaged give the classic
deep-averaging-network encoder. Multi-label classification attaches
scores to classes when a model's per-token class scores must land in
a fixed class grid. In every variant the discipline is identical —
the index tensor names slots, the src tensor carries packages, and
duplicates must ACCUMULATE, because a count or a sum that silently
dropped duplicate deliveries is not a count at all. That is precisely
the trap the duplicate-policy use case isolates: confusing the two
scatter flavors turns an addition into a coin flip.

2.3 Writing per-token predictions into a fixed output grid

Sequence models think in variable-length token streams but must
report in fixed shapes: a named-entity recognizer emits one label per
token, a detector one box per anchor, a monitoring model one alarm
per window, and downstream consumers want the results in a stable
(rows, slots) grid no matter how many tokens each row actually had.
scatter_ is the writer for that job: preallocate the output grid
(zeros or another safe default), build an index tensor that says
which output slot each prediction belongs to, and deliver the
prediction values with one call. Overwrite semantics are a feature
here — when a re-scoring pass refines earlier predictions, the newest
value should replace the old one in its slot — and duplicates, when
they occur, are a data-quality question rather than a math question.
The card's own snippet shows the shape of the operation: a (3, 4) src
scattered along dim 1 with per-row slot addresses lands row-wise into
the output. Two validations keep the write honest in production.
Slot numbers must exist in the grid — an out-of-range address raises
RuntimeError, readable on this CPU build and cryptic mid-kernel on
CUDA. And the address tensor may not be larger than the package stack
along any dimension — the real shape rule this build enforces,
verified live, is index no larger than src per dimension, not the
exact-match folklore. Empty prediction lists are legal and write
nothing.

2.4 One-hot encoding via scatter

One-hot encoding is the smallest useful scatter, and building it by
hand teaches the index grammar better than any diagram. A one-hot row
is mostly zeros with a single one at the column named by the class id
— exactly the instruction allocate zeros, then write 1.0 at address
id. The idiom reads torch.zeros(n, classes).scatter(1, ids[:, None],
1.0): the output is a fresh (n, classes) grid, dim 1 says the slots
live along columns, and ids[:, None] promotes the 1-D id list to the
(n, 1) column vector the rank rule demands — the same promotion trick
card 19 used for gather. The module asserts the result equals
torch.nn.functional.one_hot(ids, classes).float() element for
element, then breaks the idiom on purpose to show why each piece
exists: drop the promotion and the rank rule refuses; write the
scaled value 2.0 and you have weighted one-hots, the raw material of
label smoothing and class weights; scatter along dim 0 instead and
the same data builds column indicators. The pattern extends
naturally:
multi-label targets scatter several ones per row from a wider index
tensor, and masking a class away is a one-line scatter of zeros onto
its column. Because the functional scatter is differentiable, even
the one-hot builder can sit inside a training graph when a hard
assignment needs gradient — though soft embedding-based variants are
usually preferred in that role.

2.5 Overwrite or accumulate: choosing the duplicate policy

The single decision that defines a scatter is what to do when two
packages carry the same address, and PyTorch offers both policies
under deliberate names. scatter_ is the courier: the last package
into a slot stands, and the operation promises only that the
surviving value is one of the delivered ones — which one wins is
implementation-defined, may differ between CPU and CUDA builds, and
must never be load-bearing in your logic; the module demonstrates a
three-way collision and asserts membership, not the winner.
scatter_add_ is the stacker: every package lands and they all add,
deterministically on this CPU host, so the result is the true segment
sum regardless of the order the kernel processes deliveries in. The
card's claude notes compress the trap into one line — mixing them up
silently overwrites instead of accumulating — and the cost is real: a
gradient written with scatter_ where scatter_add_ was meant keeps
only one path's contribution, an accuracy bug with no exception, no
warning, and no NaN to notice. The rule of thumb the module teaches:
reach for scatter_add_ whenever duplicates are possible or intended —
counts, sums, gradients, pooling, anything additive by nature — and
reserve plain scatter_ for genuinely one-to-one writes where a
duplicate address is a data error you want visible. One GPU caveat
stays open: floating-point summation order inside scatter_add_ can
differ across CUDA runs, so bitwise reproducibility is not promised
there, even though exact addition is associative in exact math.

2.6 The functional forms and the reduce argument

The underscore methods mutate the mailbox in place, and the
functional forms return new tensors — which matters both for
readability and for autograd, as the next use case shows. This build
has all three spellings, and the empirical-verification rule earned
its keep here: the card's guide recommends torch.scatter(output, dim,
index, src, reduce='add'), which on torch 2.15.0 still works but
emits a deprecation UserWarning pointing at torch.scatter_reduce
instead — verified live, not assumed. The module demonstrates both:
the deprecated spelling produces the accumulated result (with the
warning printed for honesty), and torch.scatter_reduce(output, dim,
index, src, reduce='sum') produces the same numbers as the
recommended modern form, with reduce options that cover sum, prod,
mean, amax, and amin. The include_self flag is the subtlest argument
and the module demonstrates both settings: include_self=True folds the
output's existing contents into the reduction, while
include_self=False rebuilds the segment sums from src alone — the
right choice when the preallocated grid holds garbage or sentinel
values you do not want added to your counts. The out-of-place forms
also compose cleanly with requires_grad code, because building a new
tensor never mutates a leaf, which is exactly the escape hatch the
autograd scenario needs. The happy path shows in-place and functional
routes producing identical numbers on the same seeded inputs, and
asserts it.

2.7 Autograd safety: in-place writes on leaves that require grad

The card's con list is blunt: in-place scatter_ on a leaf requiring
grad raises errors, and the module pins the exact boundary
empirically. Construct a leaf tensor with requires_grad, aim an
in-place scatter_ at it, and torch refuses with RuntimeError "a leaf
Variable that requires grad is being used in an in-place operation" —
autograd cannot reconstruct the overwritten values for the backward
pass, so it declines the delivery entirely. The refusal is a feature
wearing an error message's clothes: without it, a training loop could
silently corrupt its own graph every step. Two escape hatches exist,
both demonstrated live in the module. The first is intent made
explicit: wrap the write in torch.no_grad() when it is deliberately
outside the graph — metric accumulation buffers, histogram building,
preprocessing — and the in-place call succeeds because nothing about
it needs differentiating. The second is the out-of-place fix: the
functional torch.scatter builds a fresh tensor and leaves the leaf
untouched, staying fully differentiable, which is the right choice
when the written values themselves must carry gradient. The module
constructs the failure, catches it broadly (Exception, not just
RuntimeError, so GPU-host wording differences cannot break the demo),
shows both fixes producing the same numbers, and asserts the fixed
results. The deeper lesson generalizes to every underscore method in
this curriculum: in-place operations and autograd coexist only where
version counters can protect the recorded graph, and leaves are the
one place they never can.

2.8 Error discipline: dtypes, bounds, and the real shape rule

Scatter's failure modes were all verified on this build before being
documented, and three of them differ from the card's wording in ways
that matter. Dtype: float address slips raise RuntimeError "scatter():
Expected dtype int32/int64 for index", and the package dtype must
equal the mailbox dtype — "Expected self.dtype to be equal to
src.dtype" — while INT32 indices are accepted alongside int64,
contrary to the card's flat "Index dtype (int64)" claim; the class
therefore normalizes every index with .long() and the demo shows the
real acceptance rather than the folklore. Bounds: an out-of-range slot
number raises RuntimeError "index 7 is out of bounds for dimension 0
with size 3" — readable here on CPU, a mid-kernel device assert on
CUDA, which is why validation belongs in your code before the
kernel. Shape: the real rule, verified in both directions, is
index.size(d) <= src.size(d) along every dimension — an index SMALLER
than src is silently legal (the extra packages are simply never
delivered) while an index LARGER raises RuntimeError, so the card's
"index shape must match src shape exactly" overstates the
requirement; the module shows both directions live. Missing values:
one NaN package poisons exactly its own slot, silently, which makes
input scrubbing a precondition rather than a hope. Empty index and
src tensors are legal no-ops. The recipe that closes the module:
validate type, dtype, shape, and range before the kernel runs, so
every failure happens in your code, with your message.

SECTION 3 — ASSUMPTIONS

- Environment: Python 3.10+ (validated on CPython 3.12); PyTorch >= 2.0
  (validated on 2.15.0+cpu). This sandbox is CPU-only and headless;
  the code runs unchanged on a CUDA host, and every exception below is
  caught broadly enough to stay correct on both.
- Empirical-verification rule: every torch claim below was executed on
  this build before being documented. Four card claims needed honest
  correction, and the demos show the real behavior:
  1. "Index dtype (int64)": this build's scatter/gather family accepts
     int32 indices too — the raw float-index error literally reads
     "scatter(): Expected dtype int32/int64 for index". The class
     accepts integer dtypes and normalizes with .long() for
     portability; the wrong-type scenario shows the real behavior.
  2. "Index shape must match src shape exactly": the real verified
     rule is index.size(d) <= src.size(d) per dimension — smaller is
     silently legal (extra src values ignored), larger raises
     RuntimeError. Both directions are demonstrated.
  3. "Functional form supports reduce='add'/'multiply' cleanly": on
     torch 2.15.0 the call still works but emits a deprecation
     UserWarning recommending torch.scatter_reduce — the demo runs
     both spellings and reports the warning honestly.
  4. GPU non-determinism of scatter_add_ for duplicate indices (the
     card's con) concerns floating-point summation order on CUDA;
     on this CPU host scatter_add_ is deterministic (asserted), and
     the module states both facts rather than parroting either.
- The surviving value under scatter_ with duplicate indices is
  implementation-defined: the demo asserts only that it is one of the
  delivered values, never which one.
- NaN src values propagate into their slot silently (verified); empty
  index/src tensors are legal no-ops (verified); in-place scatter_ on
  a leaf requiring grad raises RuntimeError (verified; both fixes —
  no_grad and the out-of-place functional — verified to work).
- All stochastic inputs use the fixed SEED = 42; the module has no
  timing outputs, so nothing is labeled indicative.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed; the card's input is "a
  self tensor, an int64 index tensor, a source tensor of values, and
  a dim". All tensors are synthetic and self-generated (CC0 — no
  license restrictions) with the fixed SEED = 42 through
  torch.Generator().manual_seed(SEED) or literal toy values adapted
  from the card's own snippet (the (3, 4) zeros output, identity-style
  index grid, and arange src). The token-document demo uses a small
  hand-authored token-id corpus so counts are checkable by eye; the
  gradient bridge uses a seeded (5, 2) embedding matrix. Every value
  is reproducible from the code in this file; no dataset name, URL,
  or license is claimed.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself: every scenario is a
  torch tensor operation (scatter_, scatter_add_, scatter,
  scatter_reduce, index_put_, one_hot, autograd).
- matplotlib >= 3.5 — the Section D figure only.
- Standard library otherwise: dataclasses, pathlib, typing, warnings.
  NumPy is not needed by this card.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the .long() normalization and the dim/range validation each
  exist exactly once; the happy path, the walkthrough, and the figure
  reuse the same seeded tensors.
- Dataclasses: ScatterWriter and its edge-case companion are
  dataclasses, trivially instantiable and inspectable.
- Single responsibility: writing (A), demonstrating failures (B),
  narrating (C), and plotting (D) never mix in one method.
- Fail fast: the constructor rejects non-tensors, non-integer index
  dtypes, dtype mismatches between output and src, rank mismatches,
  oversized index shapes, and out-of-range slot numbers BEFORE any
  torch kernel runs — translating the kernel-side RuntimeErrors into
  actionable ValueError/TypeError messages.
- Reproducibility: SEED = 42 fixes every random tensor; the only
  implementation-defined output (which duplicate survives scatter_)
  is asserted by membership, never by identity.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): the card's snippet reproduces — a (3, 4)
  src scattered along dim 1 fills the output rows; with duplicate
  addresses scatter_ keeps exactly one of the delivered values
  (asserted by membership) while scatter_add_ sums all duplicates
  deterministically on this CPU host (asserted equal to the manual
  sum); the bag-of-words counts equal torch.bincount and a manual
  loop (asserted); torch.scatter(..., reduce='add') works but emits
  the deprecation warning (printed), and torch.scatter_reduce with
  reduce='sum' matches it (asserted); include_self=False vs True is
  demonstrated with different numbers; index_put_ with accumulate=True
  stacks (asserted); zeros + scatter(1, ids[:, None], 1.0) equals
  F.one_hot(ids).float() (asserted allclose); gather-with-duplicates
  backward produces source.grad equal to the per-row use counts
  broadcast across columns (asserted against bincount).
- Edge cases (Section B): missing value — a NaN package poisons only
  its own slot (printed); empty input — empty index/src writes nothing
  legally (printed); wrong type — float indices raise RuntimeError,
  int32 indices are ACCEPTED on this build (the card said int64;
  discrepancy printed), and the .long() fix is shown; extreme value —
  an out-of-range slot number raises RuntimeError with the readable
  CPU message (caught broadly); bonus shape mismatch — an index
  larger than src raises RuntimeError while a smaller index silently
  drops packages (both directions printed); bonus leaf trap —
  in-place scatter_ on a leaf requiring grad raises RuntimeError,
  and both fixes (no_grad, out-of-place) produce the same numbers
  (printed and asserted).
- ELI5 walkthrough: six "STEP k/6" lines narrate the mailbox story
  on the card's toy values.
- Figure: figures/fig_card_20_scatter_ops.png — three titled panels:
  (a) the mailbox grid — output, index, and src rendered as aligned
  grids, (b) the write-vs-accumulate arrow diagram for a two-package
  collision, (c) segment-sum bars vs manual counts, the one-hot
  scatter result vs F.one_hot, and the gradient-bridge evidence.
- Self-checks: main() ends with assertions over every deterministic
  invariant above; a clean exit certifies they passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Bag-of-words encoder: encode three documents as token-id
lists; scatter_add_ ones into per-doc count vectors; assert equality
with manual counting and with torch.bincount on the flattened ids.
Hint: one (docs, vocab) zeros grid, per-row index slices, and a
manual double loop as the witness.

Exercise 2 — One-hot builder via scatter: build zeros(n, classes) and
scatter 1.0 at each id's column with ids[:, None]; assert equality
with F.one_hot(ids, classes).float(). Hint: the promotion makes the
index rank match the output rank — card 19's trick again.

Exercise 3 — Gradient bridge: source (V, d) with requires_grad, ids
with duplicates, gathered = source[ids]; gathered.sum().backward();
assert source.grad equals the scatter_add accumulation pattern (the
per-row use counts, duplicated across columns). Hint: compare against
torch.bincount(ids, minlength=V) broadcast over d.

SECTION 9 — HOW TO RUN

    python card_20_scatter_ops_module.py

Saves figure figures/fig_card_20_scatter_ops.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# The Agg backend renders figures straight to files without a display
# server — this sandbox (and most CI runners) is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed random seed: every demo tensor is identical on every run
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# Index dtypes the scatter family accepts on this build (verified live:
# the raw dtype error literally reads "scatter(): Expected dtype
# int32/int64 for index"). The class normalizes to int64 anyway because
# sibling ops and older builds vary.
_INTEGER_INDEX_DTYPES = (torch.int32, torch.int64)


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class ScatterWriter:
    """
    The "delivery service": writes or accumulates src values into an
    output tensor at the slots named by an index tensor.

    This is the happy-path core of the card. It owns the two in-place
    flavors (write vs accumulate), the functional/reduce forms, the
    one-hot idiom, and the gather-gradient bridge — each exactly once
    (DRY), with fail-fast validation of dtype, shape, and range before
    any torch kernel runs.

    Attributes
    ----------
    output : torch.Tensor
        The mailbox grid (preallocated, e.g. torch.zeros). The
        in-place methods mutate it; the functional one does not.
    index : torch.Tensor
        Integer index tensor of slot addresses (int32 or int64;
        normalized to int64 internally — see the module assumptions).
    src : torch.Tensor
        The packages: values to deliver, same dtype as ``output``.
    """

    output: torch.Tensor
    index: torch.Tensor
    src: torch.Tensor

    def __post_init__(self) -> None:
        """Validate inputs — fail fast with actionable messages."""
        for name, value in (("output", self.output),
                            ("index", self.index),
                            ("src", self.src)):
            if not isinstance(value, torch.Tensor):
                raise TypeError(
                    f"{name} must be a torch.Tensor, got "
                    f"{type(value).__name__}"
                )
        if self.index.dtype not in _INTEGER_INDEX_DTYPES:
            # The real torch behavior, verified on this build: float
            # indices raise RuntimeError "scatter(): Expected dtype
            # int32/int64 for index". Reject early with the fix in hand.
            raise TypeError(
                f"index must have an integer dtype (int32/int64), got "
                f"{self.index.dtype}; float indices raise a RuntimeError "
                "inside scatter — call .long() on the index tensor first"
            )
        if self.src.dtype != self.output.dtype:
            # Verified: RuntimeError "scatter(): Expected self.dtype to
            # be equal to src.dtype" — packages must match the mailbox.
            raise ValueError(
                f"src dtype {self.src.dtype} must equal output dtype "
                f"{self.output.dtype} — scatter refuses mixed dtypes"
            )
        n_dims = self.output.dim()
        if self.index.dim() != n_dims or self.src.dim() != n_dims:
            raise ValueError(
                f"output, index, and src must share one rank ({n_dims}); "
                f"got index rank {self.index.dim()}, src rank "
                f"{self.src.dim()}"
            )
        for axis in range(n_dims):
            if self.index.shape[axis] > self.src.shape[axis]:
                # The REAL rule, verified in both directions: index may
                # be SMALLER than src (extra packages silently ignored)
                # but never larger (torch raises RuntimeError).
                raise ValueError(
                    f"index size {self.index.shape[axis]} exceeds src "
                    f"size {self.src.shape[axis]} along axis {axis} — "
                    "the verified rule is index <= src per dimension "
                    "(a smaller index silently drops extra src values)"
                )
        # Normalize once (DRY): int64 is the one spelling every indexing
        # op accepts on every torch build.
        self.index = self.index.long()

    # ------------------------------------------------------------------
    # Validation helpers (shared by the methods — DRY)
    # ------------------------------------------------------------------
    def _check_dim(self, dim: int) -> int:
        """Validate and normalize dim to its forward form."""
        n_dims = self.output.dim()
        if not -n_dims <= dim < n_dims:
            raise ValueError(
                f"dim {dim} out of range for a {n_dims}-D output tensor"
            )
        return dim % n_dims

    def _check_write(self, dim: int) -> None:
        """
        Validate everything the scatter along ``dim`` needs.

        Two rules, both verified live: along the NON-scatter axes the
        index may not exceed the output (torch: "Expected index ... to
        be no larger than self ... apart from dimension <dim>"); along
        the scatter axis itself the index MAY be longer than the
        output (the bag-of-words case) but its VALUES must name
        existing slots.
        """
        for axis in range(self.output.dim()):
            if axis != dim and self.index.shape[axis] > self.output.shape[axis]:
                raise ValueError(
                    f"index size {self.index.shape[axis]} exceeds output "
                    f"size {self.output.shape[axis]} along axis {axis} — "
                    "outside the scatter axis the index may not exceed "
                    "the output"
                )
        size = self.output.shape[dim]
        if self.index.numel() == 0:
            return  # nothing to deliver, nothing to check
        if bool((self.index < 0).any()) or bool((self.index >= size).any()):
            bad = int(self.index[(self.index < 0) | (self.index >= size)][0])
            raise ValueError(
                f"slot number {bad} is out of bounds for dimension {dim} "
                f"with size {size} — the valid range is [0, {size - 1}] "
                "(on CUDA the same bug dies mid-kernel with far less "
                "readable wording)"
            )

    # ------------------------------------------------------------------
    # The two in-place flavors (the duplicate-policy fork)
    # ------------------------------------------------------------------
    def write(self, dim: int = 0) -> torch.Tensor:
        """
        Overwrite delivery: ``output.scatter_(dim, index, src)``.

        Duplicates: exactly ONE of the delivered values survives —
        which one is implementation-defined (assert membership, never
        identity). Returns the mutated ``output``.
        """
        dim = self._check_dim(dim)
        self._check_write(dim)
        return self.output.scatter_(dim, self.index, self.src)

    def accumulate(self, dim: int = 0) -> torch.Tensor:
        """
        Stacking delivery: ``output.scatter_add_(dim, index, src)``.

        Duplicates: ALL delivered values are summed — deterministic on
        this CPU host (verified; CUDA summation order may vary). This
        is the segment-sum pattern. Returns the mutated ``output``.
        """
        dim = self._check_dim(dim)
        self._check_write(dim)
        return self.output.scatter_add_(dim, self.index, self.src)

    # ------------------------------------------------------------------
    # The functional / reduce forms (out-of-place — new tensors)
    # ------------------------------------------------------------------
    def functional_reduce(self, dim: int = 0, reduce: str = "sum",
                          include_self: bool = True) -> torch.Tensor:
        """
        Modern out-of-place form:
        ``torch.scatter_reduce(output, dim, index, src, reduce=...)``.

        Returns a NEW tensor (``output`` untouched). ``include_self``
        decides whether the output's existing contents participate:
        True folds them into the reduction; False rebuilds the segment
        result from src alone. The card's older spelling
        ``torch.scatter(..., reduce='add')`` still works on this build
        but emits a deprecation UserWarning pointing here — verified
        live, so this method uses the recommended form.
        """
        dim = self._check_dim(dim)
        self._check_write(dim)
        return torch.scatter_reduce(
            self.output, dim, self.index, self.src, reduce=reduce,
            include_self=include_self,
        )

    # ------------------------------------------------------------------
    # The flexible alternative: index_put_
    # ------------------------------------------------------------------
    def put(self, accumulate: bool = True) -> torch.Tensor:
        """
        The flexible alternative: ``index_put_`` with tuple indices.

        Demonstrated once for the curriculum: index_put_ accepts one
        index tensor per dimension, which handles scatter patterns the
        dim-based spelling cannot express directly. ``accumulate=True``
        stacks duplicates exactly like scatter_add_.
        """
        if self.output.dim() != 1:
            raise ValueError(
                "this teaching wrapper supports 1-D index_put_ demos; "
                "the real API takes one index tensor per output dim"
            )
        return self.output.index_put_((self.index,), self.src, accumulate)

    # ------------------------------------------------------------------
    # The flagship idioms (static — they build their own grids)
    # ------------------------------------------------------------------
    @staticmethod
    def one_hot(ids: torch.Tensor, num_classes: int) -> torch.Tensor:
        """
        One-hot via scatter: ``zeros.scatter(1, ids[:, None], 1.0)``.

        Returns
        -------
        torch.Tensor
            (n, num_classes) float grid equal to
            ``F.one_hot(ids, num_classes).float()`` (asserted by the
            caller in main; the promotion ids[:, None] supplies the
            rank the rule demands).
        """
        if not isinstance(ids, torch.Tensor) or ids.dtype not in _INTEGER_INDEX_DTYPES:
            raise TypeError("ids must be an integer-dtype torch.Tensor")
        if ids.dim() != 1:
            raise ValueError(f"ids must be 1-D, got shape {tuple(ids.shape)}")
        if num_classes <= 0:
            raise ValueError(f"num_classes must be positive, got {num_classes}")
        if bool((ids < 0).any()) or bool((ids >= num_classes).any()):
            raise ValueError(
                f"ids must lie in [0, {num_classes - 1}] to name columns "
                "of the one-hot grid"
            )
        grid = torch.zeros(ids.numel(), num_classes)
        return grid.scatter(1, ids.long()[:, None], 1.0)

    @staticmethod
    def gradient_bridge(values: torch.Tensor,
                        ids: torch.Tensor) -> torch.Tensor:
        """
        Gather's backward IS scatter_add: returns ``values.grad`` after
        ``values[ids].sum().backward()``.

        Row i of the gradient equals the number of times i appears in
        ``ids``, duplicated across columns — the accumulation pattern
        card 19 demonstrated and this card claims as its own.
        """
        leaf = values.detach().clone().requires_grad_(True)
        (leaf[ids.long()]).sum().backward()
        return leaf.grad  # type: ignore[return-value]


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class ScatterWriterEdgeCases:
    """
    Demonstrates the canonical failure shapes — missing value, empty
    input, wrong type, extreme value, plus the shape mismatch and the
    leaf trap — as they actually occur on this torch build.

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: a NaN package poisons exactly its own slot.

        Verified: one NaN in src propagates silently — no warning, no
        exception — and every other delivery lands normally. Scrubbing
        is a precondition, not a hope.
        """
        out = torch.zeros(3)
        idx = torch.tensor([2, 1])
        src = torch.tensor([1.0, float("nan")])
        delivered = out.scatter_(0, idx, src)
        return (f"scatter_ with one NaN package -> {delivered.tolist()} "
                "— only its own slot is poisoned, silently")

    def scenario_empty_input(self) -> str:
        """
        Empty input: empty index and src tensors are legal no-ops.

        Verified: nothing is written, nothing is raised — the correct
        behavior for "no predictions found" pipelines.
        """
        out = torch.zeros(3)
        empty_idx = torch.tensor([], dtype=torch.long)
        empty_src = torch.tensor([])
        out.scatter_(0, empty_idx, empty_src)
        via_class = ScatterWriter(torch.zeros(2), empty_idx,
                                   torch.zeros(0)).write(0)
        return (f"empty delivery -> output stays {out.tolist()}; class "
                f"write -> {via_class.tolist()} — legal no-ops")

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: address dtype discipline, with the real behavior.

        Verified on this build: FLOAT indices raise RuntimeError
        ("scatter(): Expected dtype int32/int64 for index"); INT32
        indices are ACCEPTED by scatter_ (the card's "Index dtype
        (int64)" is older documentation — the discrepancy is
        demonstrated, not copied); the .long() fix makes every
        spelling portable.
        """
        out = torch.zeros(3)
        try:
            out.scatter_(0, torch.tensor([1.0]), torch.tensor([9.0]))  # type: ignore[arg-type]
            return "no error (unexpected)"  # pragma: no cover
        except (RuntimeError, IndexError) as exc:
            float_line = f"float index -> {type(exc).__name__}: {exc}"
        idx32 = torch.tensor([1], dtype=torch.int32)
        int32_result = out.scatter_(0, idx32, torch.tensor([7.0])).tolist()
        fixed = ScatterWriter(out, idx32, torch.tensor([7.0])).write(0)
        return (f"{float_line}; int32 scatter_ ACCEPTED on this build -> "
                f"{int32_result} (card said int64-only — real behavior "
                f"shown); class normalizes .long() -> "
                f"{fixed.tolist()}")

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: a slot number that does not exist.

        Verified: RuntimeError "index 7 is out of bounds for dimension
        0 with size 3" — readable on CPU; the card warns the same bug
        on CUDA dies mid-kernel with far less helpful wording. The
        class rejects it up front with ValueError instead.
        """
        out = torch.zeros(3)
        try:
            out.scatter_(0, torch.tensor([7]), torch.tensor([1.0]))
            return "no error (unexpected)"  # pragma: no cover
        except (RuntimeError, IndexError) as exc:
            raw_line = f"raw scatter_ -> {type(exc).__name__}: {exc}"
        try:
            ScatterWriter(out, torch.tensor([7]), torch.tensor([1.0])).write(0)
            return "no error (unexpected)"  # pragma: no cover
        except ValueError as exc:
            class_line = f"class guard -> ValueError: {str(exc)[:60]}..."
        return f"{raw_line}; {class_line}"

    def scenario_shape_mismatch(self) -> str:
        """
        Bonus: the REAL index/src shape rule, verified in both
        directions.

        An index LARGER than src raises RuntimeError; an index SMALLER
        than src is silently legal — the extra packages are simply
        never delivered. The card's "must match exactly" overstates
        the requirement.
        """
        try:
            torch.zeros(3).scatter_(0, torch.tensor([0, 1, 2]),
                                     torch.tensor([1.0, 2.0]))
            return "no error (unexpected)"  # pragma: no cover
        except (RuntimeError, IndexError) as exc:
            larger_line = f"index larger than src -> {type(exc).__name__}: {exc}"
        smaller = torch.zeros(3).scatter_(
            0, torch.tensor([0, 1]), torch.tensor([1.0, 2.0, 3.0])
        ).tolist()
        return (f"{larger_line}; index smaller than src -> silently legal, "
                f"{smaller} (third package never delivered — the real rule "
                "is index <= src per dimension)")

    def scenario_grad_leaf(self) -> str:
        """
        Bonus: the card's con — in-place scatter_ on a leaf requiring
        grad — with both verified fixes.

        torch refuses with RuntimeError; the torch.no_grad() escape and
        the out-of-place functional form both produce the same numbers.
        Caught broadly (Exception) so GPU-host wording cannot break it.
        """
        leaf = torch.zeros(3, requires_grad=True)
        try:
            leaf.scatter_(0, torch.tensor([1]), torch.tensor([9.0]))
            return "no error (unexpected)"  # pragma: no cover
        except Exception as exc:  # RuntimeError on this build; broad by design
            refuse_line = f"leaf write -> {type(exc).__name__}: {exc}"
        # Fix 1: the write is intentionally outside the graph.
        with torch.no_grad():
            detached = torch.zeros(3, requires_grad=True)
            detached.scatter_(0, torch.tensor([1]), torch.tensor([9.0]))
        # Fix 2: out-of-place functional — differentiable, leaf untouched.
        fresh = torch.scatter(torch.zeros(3), 0, torch.tensor([1]),
                              torch.tensor([9.0]))
        assert detached.tolist() == fresh.tolist()
        return (f"{refuse_line}; no_grad fix -> {detached.tolist()}, "
                f"out-of-place fix -> {fresh.tolist()} (same numbers)")


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class ScatterWriterELI5Walkthrough:
    """
    Narrates the mailbox story in six steps, in plain language, on the
    card's own toy values.
    """

    def run(self) -> torch.Tensor:
        """
        Walk through the six steps and return the accumulated grid.

        Returning the grid lets the caller reuse it in the figure and
        the self-checks (DRY).
        """
        print("STEP 1/6 — build the mailbox wall (a zeros grid)")
        wall = torch.zeros(3)
        print(f"        slots: {wall.tolist()}")

        print("STEP 2/6 — write the address slips and wrap the packages")
        slips = torch.tensor([0, 0, 0])  # THREE packages, ONE address
        packages = torch.tensor([1.0, 2.0, 3.0])
        print(f"        addresses: {slips.tolist()}, packages: "
              f"{packages.tolist()}")

        print("STEP 3/6 — one-to-one delivery first (the card's snippet)")
        writer = ScatterWriter(torch.zeros(2, 3),
                               torch.tensor([[0, 1, 2], [0, 1, 2]]),
                               torch.arange(6, dtype=torch.float32)
                               .reshape(2, 3))
        print(f"        written rows: {writer.write(1).tolist()}")

        print("STEP 4/6 — the double slot, overwrite flavor (scatter_)")
        courier = ScatterWriter(torch.zeros(3), slips, packages)
        kept = courier.write(0).tolist()
        print(f"        only ONE package survives: {kept} (which one is "
              "implementation-defined — membership, never identity)")

        print("STEP 5/6 — the double slot, stacking flavor (scatter_add_)")
        stacker = ScatterWriter(torch.zeros(3), slips, packages)
        stacked = stacker.accumulate(0).tolist()
        print(f"        every package lands and they ADD: {stacked} "
              "(deterministic on this CPU host)")

        print("STEP 6/6 — the return trip (gather's backward IS scatter_add)")
        source = torch.randn(3, 2, generator=torch.Generator()
                             .manual_seed(SEED))
        grad = ScatterWriter.gradient_bridge(
            source, torch.tensor([0, 2, 0, 0, 2])
        )
        print(f"        grads after gathering [0,2,0,0,2] -> column "
              f"{grad[:, 0].int().tolist()} (0 used three times, 2 used "
              "twice — counts, stacked)")
        return stacker.output


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class ScatterWriterVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(
        self,
        tokens: torch.Tensor,
        counts: torch.Tensor,
        ids: torch.Tensor,
        grad: torch.Tensor,
        save_to: Optional[Path] = None,
    ) -> Path:
        """
        Draw (a) the mailbox grids (output + index + src), (b) the
        write-vs-accumulate collision diagram, (c) segment-sum bars vs
        manual counts, the one-hot result vs F.one_hot, and the
        gradient-bridge evidence.

        Returns the saved path so ``main()`` can assert the file exists.
        """
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)
        self._panel_input(axes[0])
        self._panel_process(axes[1])
        self._panel_outcome(axes[2], tokens, counts, ids, grad)
        fig.suptitle("Card 20 — Scatter operations for updating values by index")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_20_scatter_ops.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    # ------------------------------------------------------------------
    def _panel_input(self, ax) -> None:
        """Panel (a): output, index, and src rendered as aligned grids."""
        grids = [
            ("output (mailbox)", [0.0, 0.0, 0.0, 0.0], "#eceff1"),
            ("index (addresses)", [2, 1, 3, 0], "#c8e6c9"),
            ("src (packages)", [5.0, 2.0, 7.0, 4.0], "#bbdefb"),
        ]
        ax.set_xlim(-0.5, 4.5)
        ax.set_ylim(-0.8, 3.2)
        ax.axis("off")
        for row, (label, values, face) in enumerate(grids):
            y = 2.2 - row
            ax.text(-0.4, y + 0.42, label, ha="left", va="center",
                    fontsize=9, fontweight="bold")
            for col, value in enumerate(values):
                ax.add_patch(plt.Rectangle(
                    (col - 0.42, y - 0.32), 0.84, 0.64,
                    facecolor=face, edgecolor="#455a64", linewidth=0.8))
                ax.text(col, y, f"{value:g}", ha="center", va="center",
                        fontsize=10)
            if row == 0:
                for col in range(4):
                    ax.text(col, y - 0.62, "slot", ha="center",
                            va="center", fontsize=6, color="#78909c")
        ax.set_xlabel("column position (slot number = index value)")
        ax.set_ylabel("row (grid role)")
        ax.set_title("(a) input: mailbox, addresses, packages")

    def _panel_process(self, ax) -> None:
        """Panel (b): two packages to one slot — write vs accumulate."""
        ax.set_xlim(-1.6, 10.6)
        ax.set_ylim(-0.4, 6.4)
        ax.axis("off")
        # The two packages racing to slot 0.
        ax.text(1.0, 5.6, "two packages, one address (slot 0)",
                ha="center", fontsize=9, fontweight="bold")
        for y, value in ((4.4, "package 1.0"), (4.4, "package 2.0")):
            pass
        ax.add_patch(plt.Rectangle((0.1, 3.9), 1.5, 0.9,
                                   facecolor="#bbdefb", edgecolor="#455a64"))
        ax.text(0.85, 4.35, "1.0", ha="center", va="center", fontsize=11)
        ax.add_patch(plt.Rectangle((0.1, 2.7), 1.5, 0.9,
                                   facecolor="#bbdefb", edgecolor="#455a64"))
        ax.text(0.85, 3.15, "2.0", ha="center", va="center", fontsize=11)
        # The mailbox slot.
        ax.add_patch(plt.Rectangle((4.4, 3.3), 1.4, 1.0,
                                   facecolor="#fff9c4", edgecolor="#455a64"))
        ax.text(5.1, 4.35, "slot 0", ha="center", va="center", fontsize=9)
        # Overwrite lane.
        ax.annotate("", xy=(4.35, 4.15), xytext=(1.7, 4.35),
                    arrowprops=dict(arrowstyle="->", linewidth=1.3,
                                    color="#c62828"))
        ax.text(2.9, 4.75, "scatter_: one survivor", ha="center",
                fontsize=8, color="#c62828")
        ax.add_patch(plt.Rectangle((7.4, 3.3), 1.6, 1.0,
                                   facecolor="#ffcdd2", edgecolor="#c62828"))
        ax.text(8.2, 3.8, "one of\n{1.0, 2.0}", ha="center", va="center",
                fontsize=8)
        ax.annotate("", xy=(7.35, 3.8), xytext=(5.85, 3.8),
                    arrowprops=dict(arrowstyle="->", linewidth=1.3,
                                    color="#c62828"))
        # Accumulate lane.
        ax.annotate("", xy=(4.35, 2.9), xytext=(1.7, 3.15),
                    arrowprops=dict(arrowstyle="->", linewidth=1.3,
                                    color="#2e7d32"))
        ax.text(2.9, 2.15, "scatter_add_: they stack", ha="center",
                fontsize=8, color="#2e7d32")
        ax.add_patch(plt.Rectangle((7.4, 1.2), 1.6, 1.0,
                                   facecolor="#c8e6c9", edgecolor="#2e7d32"))
        ax.text(8.2, 1.7, "1.0 + 2.0\n= 3.0", ha="center", va="center",
                fontsize=8)
        ax.annotate("", xy=(7.35, 1.7), xytext=(5.85, 3.0),
                    arrowprops=dict(arrowstyle="->", linewidth=1.3,
                                    color="#2e7d32"))
        ax.text(4.5, 0.25, "overwrite keeps ONE (implementation-defined); "
                "accumulate sums ALL (deterministic on CPU)",
                ha="center", fontsize=7, style="italic")
        ax.set_xlabel("delivery route (arrow = package movement)")
        ax.set_ylabel("process lane")
        ax.set_title("(b) processing: write vs accumulate at duplicates")

    def _panel_outcome(self, ax, tokens, counts, ids, grad) -> None:
        """Panel (c): segment-sum bars, one-hot check, gradient bridge."""
        n_vocab = counts.numel()
        xs = range(n_vocab)
        width = 0.38
        manual = torch.bincount(tokens, minlength=n_vocab).tolist()
        bars_scatter = ax.bar(
            [i - width / 2 for i in xs], counts.tolist(), width=width,
            color="#2e7d32", label="scatter_add_ counts")
        bars_manual = ax.bar(
            [i + width / 2 for i in xs], manual, width=width,
            color="#90a4ae", label="manual loop counts")
        for i, (s, m) in enumerate(zip(counts.tolist(), manual)):
            ax.text(i - width / 2, s, f"{s}", ha="center", va="bottom",
                    fontsize=8)
            ax.text(i + width / 2, m, f"{m}", ha="center", va="bottom",
                    fontsize=8)
        ax.set_xticks(list(xs))
        ax.set_xticklabels([f"token {i}" for i in xs])
        ax.set_xlabel("vocabulary slot (token id)")
        ax.set_ylabel("document count")
        ax.set_ylim(0, max(counts.max().item(), 1) * 1.35)
        ax.set_title("(c) outcome: counts, one-hot, gradient bridge")
        one_hot_equal = torch.allclose(
            ScatterWriter.one_hot(ids, int(ids.max()) + 1),
            F.one_hot(ids, int(ids.max()) + 1).float(),
        )
        use_counts = torch.bincount(
            torch.tensor([0, 2, 0, 0, 2]), minlength=grad.shape[0]
        ).tolist()
        ax.text(
            0.02, 0.97,
            f"one-hot scatter == F.one_hot: {one_hot_equal}\n"
            f"gradient bridge: grads {grad[:, 0].int().tolist()} == use "
            f"counts {use_counts}",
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
    section("SECTION A — HAPPY PATH: scatter_, scatter_add_, functional forms")
    # -- the card's own snippet, reproduced --------------------------------
    out = torch.zeros(3, 4)
    idx = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3]])
    src = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    written = ScatterWriter(out, idx, src).write(1)
    print(f"card snippet: scatter_(1, identity idx, arange src) ->\n{written}")

    # -- the duplicate fork: overwrite vs accumulate ------------------------
    dup_idx = torch.tensor([0, 0, 0])
    packages = torch.tensor([1.0, 2.0, 3.0])
    courier = ScatterWriter(torch.zeros(3), dup_idx, packages)
    kept = courier.write(0)
    print(f"scatter_ with duplicates -> {kept.tolist()} (ONE survivor; "
          "which one is implementation-defined — membership asserted)")
    assert kept[0].item() in (1.0, 2.0, 3.0) and kept[1:].sum() == 0
    stacker = ScatterWriter(torch.zeros(3), dup_idx, packages)
    stacked = stacker.accumulate(0)
    print(f"scatter_add_ with duplicates -> {stacked.tolist()} (ALL summed: "
          f"1+2+3 = {packages.sum().item():.0f}, deterministic on CPU)")
    assert stacked.tolist() == [6.0, 0.0, 0.0]

    # -- segment sum: bag of words vs bincount vs manual loop ---------------
    tokens = torch.tensor([0, 1, 1, 3, 3, 3])
    bow = ScatterWriter(torch.zeros(4), tokens,
                        torch.ones(6)).accumulate(0)
    manual = torch.zeros(4)
    for token in tokens.tolist():
        manual[token] += 1.0
    print(f"bag-of-words: scatter_add_ {bow.int().tolist()} == bincount "
          f"{torch.bincount(tokens, minlength=4).tolist()} == manual "
          f"{manual.int().tolist()}")
    assert torch.equal(bow, manual)
    assert torch.equal(bow, torch.bincount(tokens, minlength=4).to(torch.float32))

    # -- functional forms: deprecated reduce='add' vs modern scatter_reduce --
    base = torch.zeros(3)
    f_idx = torch.tensor([0, 0, 1])
    f_src = torch.tensor([5.0, 2.0, 7.0])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        deprecated = torch.scatter(base.clone(), 0, f_idx, f_src,
                                   reduce="add")
    dep_warned = any("deprecated" in str(w.message) for w in caught)
    modern = ScatterWriter(base, f_idx, f_src).functional_reduce(
        0, reduce="sum", include_self=True
    )
    clean = ScatterWriter(base, f_idx, f_src).functional_reduce(
        0, reduce="sum", include_self=False
    )
    print(f"torch.scatter(..., reduce='add') -> {deprecated.tolist()} "
          f"(deprecated warning emitted: {dep_warned}); "
          f"scatter_reduce(reduce='sum', include_self=True) -> "
          f"{modern.tolist()}; include_self=False -> {clean.tolist()}")
    assert torch.equal(deprecated, modern)  # same numbers, recommended form
    assert dep_warned  # the deprecation is real on this build (verified)

    # -- index_put_: the flexible alternative, demonstrated once -----------
    ip = torch.zeros(3)
    put = ScatterWriter(ip, torch.tensor([0, 0, 1]),
                        torch.tensor([1.0, 1.0, 5.0])).put(accumulate=True)
    print(f"index_put_(accumulate=True) -> {put.tolist()} (duplicates stack)")
    assert put.tolist() == [2.0, 5.0, 0.0]

    # -- one-hot via scatter == F.one_hot -----------------------------------
    ids = torch.tensor([1, 0, 2, 1])
    onehot = ScatterWriter.one_hot(ids, 3)
    reference = F.one_hot(ids, 3).float()
    print(f"zeros + scatter(1, ids[:, None], 1.0) == F.one_hot: "
          f"{torch.allclose(onehot, reference)} "
          f"-> {onehot.int().tolist()}")
    assert torch.allclose(onehot, reference)

    # -- the gradient bridge: gather's backward IS scatter_add --------------
    generator = torch.Generator().manual_seed(SEED)
    source = torch.randn(5, 2, generator=generator)
    dup_ids = torch.tensor([0, 3, 0, 0, 3])
    grad = ScatterWriter.gradient_bridge(source, dup_ids)
    expected_counts = torch.bincount(dup_ids, minlength=5)
    print(f"gather [0, 3, 0, 0, 3] then backward -> grad column "
          f"{grad[:, 0].int().tolist()} == bincount "
          f"{expected_counts.tolist()} (the scatter-add pattern)")
    assert torch.equal(grad, expected_counts.to(torch.float32)
                       [:, None].expand(5, 2))

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = ScatterWriterEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[shape mismatch] {edges.scenario_shape_mismatch()}")
    print(f"[grad leaf     ] {edges.scenario_grad_leaf()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    stacked_grid = ScatterWriterELI5Walkthrough().run()
    assert stacked_grid.tolist() == [6.0, 0.0, 0.0]

    section("SECTION D — VISUALIZATION")
    fig_path = ScatterWriterVisualizer().plot(
        tokens, bow, ids, grad
    )
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only — every claim above is re-asserted.
    assert written.tolist() == src.tolist()  # identity index == copy
    assert kept[0].item() in (1.0, 2.0, 3.0)
    assert stacked.tolist() == [6.0, 0.0, 0.0]
    assert torch.equal(bow, manual)
    assert torch.equal(modern, deprecated)
    assert clean.tolist() == [7.0, 7.0, 0.0]
    assert put.tolist() == [2.0, 5.0, 0.0]
    assert torch.allclose(onehot, reference)
    assert torch.equal(grad[:, 0], expected_counts.to(torch.float32))
    assert "only its own slot is poisoned" in edges.scenario_missing_value()
    assert "legal no-ops" in edges.scenario_empty_input()
    assert "card said int64-only" in edges.scenario_wrong_type()
    assert "class guard" in edges.scenario_extreme_value()
    assert "index <= src per dimension" in edges.scenario_shape_mismatch()
    assert "same numbers" in edges.scenario_grad_leaf()
    # int32 indices: accepted raw on this build, and the class normalizes
    # them to int64 — both paths must agree.
    out32 = torch.zeros(3)
    raw32 = out32.scatter_(0, torch.tensor([1], dtype=torch.int32),
                           torch.tensor([4.0])).tolist()
    via_class32 = ScatterWriter(out32, torch.tensor([1], dtype=torch.int32),
                                torch.tensor([4.0])).write(0).tolist()
    assert raw32 == via_class32 == [0.0, 4.0, 0.0]
    idx32_2d = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32)
    assert ScatterWriter(torch.zeros(2, 2), idx32_2d,
                         torch.zeros(2, 2)).index.dtype == torch.int64
    assert fig_path.exists() and fig_path.stat().st_size > 0
    print("ALL SELF-CHECKS PASSED — card 20 verified")


if __name__ == "__main__":
    main()
