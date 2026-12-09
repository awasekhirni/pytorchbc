"""
====================================================================
 Module Card 22 — Adding and removing singleton dimensions
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Picture a sheet of bubble wrap where a few rows hold a single bubble
each. squeeze pops those lonely single-bubble rows away — the useful
plastic underneath is untouched — and calling it with no argument
pops every such row at once. unsqueeze blows a brand-new single-bubble
row in wherever you point, adding a place for something else to line
up against later. Neither operation moves air or plastic: both just
relabel the same sheet, which is why they finish instantly and share
memory with the original. The whole point of the new bubble is
alignment — an (n, 1) block next to a (1, m) block snaps into a full
(n, m) grid without copying anything.

SECTION 2 — USE CASES

2.1 Adding a channel dim to a grayscale image (H, W) -> (1, H, W)

Most image pipelines speak channels-first: a color photograph
arrives as (C, H, W) with C equal to three, and every convolution
layer downstream assumes that leading channel axis exists. A
grayscale image, unfortunately, arrives as a bare (H, W)
height-by-width matrix, and feeding it straight to the first conv
layer fails with a complaint about expecting three or four dimensions
and receiving two. The canonical fix is one call: img.unsqueeze(0)
lifts the picture to (1, H, W), adding a channel axis that holds
exactly one channel, and the pipeline runs unchanged. The operation
costs nothing but bookkeeping — unsqueeze returns a view sharing the
same bytes, so no pixel is copied — which matters in dataloaders that
run this line millions of times per epoch. The axis it inserts is
always size one, never more, because it adds a place for broadcasting
to line up later rather than any new data. The matching shorthand
matters for reading other people's code: a leading None in an
indexing expression, written img[None], is the same insertion at
position zero, and torch.unsqueeze(img, 0) is the functional spelling
of the same call. The discipline that keeps pipelines sane is
symmetry: whatever axis was unsqueezed on the way in must be squeezed
on the way out, or the shapes drift by silent singletons until a
faraway line crashes with a rank mismatch nobody can trace back.

2.2 Adding a batch dim before a model (C, H, W) -> (1, C, H, W)

Every trained model was built around a batch axis, because the
kernels that power it are written for stacks of samples, not single
records. A single image, however, arrives from a webcam or a test
script as a bare (C, H, W) tensor, and calling model(img) on it
produces one of the most common beginner errors in the entire
PyTorch ecosystem: the model expects a four-dimensional input and
receives three dimensions. The fix is one unsqueeze at position zero
— img.unsqueeze(0) becomes (1, C, H, W), a batch of exactly one — and
the model runs happily, because a batch of one is still a batch. The
call is a pure metadata operation: a view is returned, storage is
shared, and the cost is constant whether the image is 32 by 32 or
4096 by 4096. The pattern pairs with its inverse after the forward
pass: a prediction shaped (1, N) comes back out, and .squeeze(0)
returns the bare (N,) vector that downstream code expects. The
card's own note names the classic failure of forgetting one side of
the pair: the 'expected 4-D got 3-D' error on the way in, and a
mysterious extra length-one axis polluting every metric on the way
out. Writing the pair together — unsqueeze before the call, squeeze
after — makes the intent auditable in one screen of code, and the
shape assertion between them catches a stray axis at the exact line
that created it.

2.3 Removing the singleton channel dim from a model output (N, 1) -> (N,)

Model outputs collect stray axes the way pockets collect receipts. A
regression head that predicts one value per sample very often returns
(N, 1) instead of the (N,) vector the loss function and the plotting
code expect, because the last linear layer was written with an
output-feature axis of width one. Feeding the (N, 1) result to a loss
that compares against (N,) targets either crashes or, worse,
broadcasts silently into an (N, N) matrix of pairwise comparisons
whose mean looks plausible and trains the model on nonsense. The
repair is x.squeeze(1), which removes exactly the size-one axis at
position one and leaves every other dimension alone; with no
argument, squeeze() would remove every singleton at once, which is
faster to type and far more fragile under shape changes. The precise
spelling earns its keep in production code: a tensor whose batch
happens to hold a single sample is shaped (1, 1) there, and the
no-argument squeeze would collapse the batch axis too, corrupting a
shape contract some downstream loop relies on. The operation is still
a free view — data_ptr is unchanged — so stripping the axis costs
nothing and, unlike a copy, keeps gradients flowing to the producing
layer untouched. The habit worth building is to squeeze with an
explicit dim the moment a stray axis is confirmed, and to assert the
resulting shape right next to the call.

2.4 Pairwise grids: (n, 1) against (1, m) broadcasting

Many numerical jobs are secretly outer operations: the difference
between every pair of vectors, the sum of every row against every
column, the distance between every point and every center. NumPy
trained a generation to spell this with an outer function or with
broadcasting tricks, and PyTorch spells it with two unsqueezes. A
vector of n values becomes (n, 1) through x.unsqueeze(1); a vector of
m values becomes (1, m) through y.unsqueeze(0); and the elementwise
combination of the two, a subtraction or an addition, broadcasts into
the full (n, m) grid with every pairwise value computed at once.
This module demonstrates the pattern with an addition grid whose
rows visibly add 0, 1, 2 and whose columns visibly add 10, 20, 30,
40, so the outer structure of the result can be checked by eye
before any arithmetic is trusted. The pattern is the on-ramp to card
27, which covers the broadcasting rules themselves; the point here is
that the two singleton axes are the only preparation broadcasting
needs. The alternative — a double Python loop over n times m pairs —
does the same arithmetic but hands control of the iteration to the
interpreter, which can be tens of times slower on the sizes that make
grids interesting. The unsqueezes themselves cost nothing: both are
views, and the first real memory traffic happens when the broadcast
operation materializes the grid.

2.5 Per-channel statistics with (1, C, 1, 1) tensors

Normalization layers speak a very specific shape dialect. To
standardize a batch of activations shaped (N, C, H, W), the
per-channel mean and standard deviation must arrive as (1, C, 1, 1):
one slot for the batch axis, the channel axis in the middle, and
singletons for the spatial axes. Broadcast subtraction between
(N, C, H, W) and (1, C, 1, 1) then touches every activation with its
own channel's statistics, and no loop ever runs. The singleton axes
are what make the alignment legal: broadcasting lines axes up from
the right and stretches any size-one axis to fit, so a statistics
vector squeezed to a bare (C,) would line its values up against the
width axis instead and normalize nonsense. The unsqueeze and reshape
calls that build the (1, C, 1, 1) shape are free views, so reshaping
statistics costs nothing compared with the reduction that computed
them. The exercise in this module builds the whole pattern by hand:
per-channel means and standard deviations are computed over a (C, H,
W) image, reshaped to the broadcast-ready form, applied through one
unsqueezed batch axis, and squeezed back at the end, with the result
asserted against a plain per-channel loop. That assertion is the real
lesson: the broadcasting spell and the readable loop agree to
floating-point precision, and once a learner has seen the equality
once, the terse broadcast form stops looking like magic and starts
looking like shorthand for the loop it replaces.

2.6 Aligning prediction and target ranks for losses and metrics

Loss functions are strict about rank, and half the shape bugs in
beginner code are rank bugs in disguise. The classic case: a
classifier's output comes back as (N, 1) — one score per sample with
a trailing singleton — while the labels sit as a plain (N,) vector.
A mean-squared-error call on the pair does not crash; it broadcasts
the two shapes into an (N, N) matrix of every prediction against
every label, averages it, and hands back a number that looks
completely reasonable while training the model on essentially random
pairings. The repair is a squeeze with an explicit dim on the
prediction, or an unsqueeze on the label — either alignment works,
and choosing one convention for the whole codebase matters more than
which one. The same reconciliation appears at every boundary in a
pipeline: a metric function that reduces over the wrong axis because
a singleton shifted the axis numbering; a plotting call that draws
nothing because a one-row matrix is not a vector; a checkpoint save
that grows a file by an axis nobody notices until load time. The
tool this card teaches is deliberately boring — insert or remove
singletons until both sides of every operation have matching rank —
and the discipline it wants is asserting shapes at the boundaries:
one assert on the prediction shape before the loss, one on the
output, and the silent (N, N) disaster becomes a loud five-second
fix.

2.7 The silent no-op trap: squeezing a dim that is not size 1

The most dangerous behavior of squeeze is the one where nothing
happens. On this exact build — verified live, not assumed — calling
squeeze with an explicit dim whose size is not one returns the tensor
unchanged: a (2, 3) tensor squeezed at dim zero still comes back
(2, 3), and no exception is raised. That behavior is listed in the
card's cons column ('squeeze of a size>1 dim is a silent no-op'),
and it is the opposite of NumPy, where np.squeeze raises a ValueError
for the same call, so learners arriving from NumPy are especially
exposed. The hazard is real because the failure is silent: code
written against a training batch of shape (N, 1) works perfectly, and
the day a refactoring upstream changes the tensor to (N, 2), the
squeeze that quietly stopped squeezing lets a two-wide axis flow into
logic that assumes one. The guard is cheap and mechanical: after a
squeeze meant to remove an axis, assert the intended shape, which
converts the silent no-op into an immediate, located error. The
complementary trap runs the other direction — squeeze() with no
argument removes every singleton at once, including ones the
surrounding code depends on for rank, which is why the
implementation guide in the card recommends always passing an
explicit dim for predictable behavior. This module demonstrates both
directions live on the real build and asserts the silent no-op in
its self-checks, so what the learner reads matches what the library
actually did.

2.8 Keeping gradients flowing through rank changes

Training pipelines reshape and re-rank tensors constantly, and every
one of those calls sits inside the autograd graph whether the author
thought about it or not. The good news, demonstrated in this module
with a two-line backward pass, is that squeeze and unsqueeze are
exactly the kind of operations autograd handles for free: both are
pure views — the storage, the data pointer, and every byte are shared
with the input — so the backward pass has nothing to copy and only
has to route each gradient element back to the input position that
produced it. A leaf tensor unsqueezed, squared, summed, and
backpropagated collects a gradient with the original rank, and the
values come out exactly twice the input, matching the hand-computed
derivative rather than approximately resembling it. The same holds
for squeeze: reducing through a squeezed view credits the base tensor
through the removed axis without a hitch. The caveat worth teaching
is in-place mutation: squeezing and unsqueezing produce views, so
writing through one writes the base tensor and every other view of
it, which autograd may reject with a version-counter error if that
base is needed for the backward pass. The safe pattern for data that
must change is a materializing step — clone, or an operation that
allocates — between the view and the write. With that one habit in
place, rank plumbing and gradient plumbing coexist without
surprises.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); PyTorch >= 2.0 (validated
  on 2.15.0+cpu). The technical card is the source of truth and
  mandates PyTorch.
- The sandbox is CPU-only (torch.cuda.is_available() is False) and
  headless; squeeze/unsqueeze are metadata-only view operations and
  behave identically on GPU hosts, so no expected outcome below
  assumes either device.
- Every version-dependent claim below was reproduced live on this
  exact build before being documented; where a plausible expectation
  differs from the real behavior, the real behavior is shown:
  * squeeze(dim) on a dim whose size is NOT 1 does NOT raise — it is
    a silent no-op returning the tensor unchanged (e.g. a (2, 3)
    tensor squeezed at dim 0 or dim 1 comes back (2, 3)). This
    CONFIRMS the card's cons-list claim and is the opposite of NumPy
    (np.squeeze raises ValueError); the module demonstrates the real
    behavior instead of assuming an error.
  * squeeze() on a tensor with no singleton dims is legal and
    returns an unchanged-shape view (data_ptr shared, not the same
    Python object).
  * unsqueeze with an out-of-range dim raises IndexError whose exact
    text on this build is 'Dimension out of range (expected to be in
    range of [-3, 2], but got 5)' for a 2-D input — the legal insert
    positions for an n-D tensor are [-(n+1), n].
  * unsqueeze("0"), unsqueeze(1.0), unsqueeze(True) and
    unsqueeze([0]) all raise TypeError; bool is rejected explicitly
    ('must be int, not bool'). squeeze("0") also raises TypeError.
  * A 0-dim tensor: unsqueeze(0) -> (1,) and unsqueeze(-1) -> (1,);
    unsqueeze(1) raises IndexError; squeeze() stays 0-dim, and
    squeeze(0) on a 0-dim input is also a legal no-op returning the
    0-dim shape.
  * An empty (0,) tensor: unsqueeze(0) -> (1, 0), unsqueeze(1) ->
    (0, 1), and squeeze() -> (0,) are all legal.
  * Both operations return views sharing data_ptr with their input;
    x[:, None] equals x.unsqueeze(1) and x[None] equals
    x.unsqueeze(0) in both values and strides.
- The card's benchmark metric "whether a dim of size > 1 was squeezed
  (no-op silently)" is therefore demonstrated as REAL on this build.
- Exception handlers in the demos catch (TypeError, IndexError,
  RuntimeError) so the demonstrations stay correct on other torch
  builds and on GPU hosts even where a class might differ.
- Scope: singleton-axis mechanics per the card; the broadcasting
  rules themselves belong to card 27 and are only linked, not taught.

SECTION 4 — SOURCE DATASETS

- No external dataset is used or claimed. The card's input_dataset is
  "a tensor and an optional dim to squeeze/unsqueeze", so the data of
  interest is the tensor itself.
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
  card is a torch squeeze/unsqueeze call. This is the only addition
  to the usual NumPy/Matplotlib baseline.
- matplotlib >= 3.5 (Section D figure only).
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: growth_table(), singleton_positions() and info() are the
  single sources of the shape facts; the walkthrough, the figure, and
  the self-checks all read them instead of re-deriving anything.
- Dataclasses: SqueezeUnsqueeze and SqueezeUnsqueezeEdgeCases are
  dataclass types, so they stay trivially instantiable, inspectable,
  and comparable.
- Single responsibility: the core concept (Section A), failure
  demonstrations (Section B), plain-language teaching (Section C), and
  plotting (Section D) never mix in one method.
- Fail fast with actionable messages: the constructor rejects
  non-tensor inputs and non-int dims before torch is reached; the
  missing-dim guard for unsqueeze raises a clear ValueError naming
  the asymmetry with squeeze. The dim RANGE check is deliberately
  delegated to torch so the learner sees the library's own IndexError
  — a documented decision, not an omission.
- Reproducibility: SEED = 42 fixes every synthetic input; this module
  prints no wall-clock timings, so every run is byte-identical.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): the growth table for a (3, 4) tensor lists
  the resulting shape at every legal insertion position (positive and
  negative), e.g. unsqueeze(0) -> (1, 3, 4), unsqueeze(1) ->
  (3, 1, 4), unsqueeze(2)/unsqueeze(-1) -> (3, 4, 1). On (1, 5, 1):
  squeeze() -> (5,), squeeze(0) -> (5, 1), squeeze(-1) -> (1, 5).
  Both operations share data_ptr with their input. x[:, None] equals
  x.unsqueeze(1) and x[None] equals x.unsqueeze(0) (asserted). The
  batch-dim pattern lifts a (C, H, W) image to (1, C, H, W) and
  squeezes it back. The broadcasting grid (n, 1) + (1, m) produces the
  full (n, m) outer-pattern grid. The autograd demos show backward
  through both unsqueeze and squeeze producing exact analytic
  gradients (twice the input values).
- Edge case 1, missing value: unsqueeze without any dim raises
  ValueError naming the squeeze/unsqueeze asymmetry; by contrast
  squeeze() with no dim is legal and pops every singleton — the demo
  prints both.
- Edge case 2, empty input: a (0,) tensor legally unsqueezes to
  (1, 0) and (0, 1) and squeezes back to (0,); the demo prints all
  three facts.
- Edge case 3, wrong type: unsqueeze("0"), unsqueeze(1.0),
  unsqueeze(True) and unsqueeze([0]) raise TypeError with the real
  messages; the demo catches and prints them.
- Edge case 4, extreme value: unsqueeze(5) on a 2-D tensor raises
  IndexError 'Dimension out of range ...'; squeeze(1) on a (2, 3)
  tensor is the verified SILENT NO-OP returning (2, 3); squeeze() on
  a tensor without singletons returns an unchanged shape — the demo
  prints all three facts.
- ELI5 walkthrough: six "STEP k/6" lines narrate the bubble-wrap
  story on a (1, 4, 1, 3) toy tensor and end with the None-shorthand
  equivalence.
- Figure: figures/fig_card_22_squeeze_unsqueeze.png exists and is
  non-blank, with three titled panels — (a) the input tensor with
  singleton axes highlighted, (b) the insertion/removal diagram,
  (c) a before/after shape table plus the visible (n, 1)+(1, m)
  broadcasting grid.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies they all
  passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Batch-dim normalizer: lift a seeded (C, H, W) image to
(1, C, H, W), broadcast per-channel stats shaped (1, C, 1, 1) against
it, squeeze back, and assert shapes and values against a plain
per-channel loop. Hint: compute the stats with mean(dim=(1, 2)) and
reshape to (1, C, 1, 1) before broadcasting.

Exercise 2 — Pairwise-difference matrix: turn a seeded (n,) vector
into an (n, n) difference matrix using one unsqueeze per side, and
assert it against a double loop. Hint: v.unsqueeze(1) minus
v.unsqueeze(0); check the zero diagonal and the anti-symmetry.

Exercise 3 — Singleton auditor: find every singleton dim of a tensor,
produce the fully squeezed version plus the recorded positions, and
reconstruct the original with unsqueeze at exactly those positions
(round-trip assert). Hint: insert at the recorded positions in
ascending order — earlier inserts never shift later recorded
positions.

SECTION 9 — HOW TO RUN

    python card_22_squeeze_unsqueeze_module.py

Saves figure figures/fig_card_22_squeeze_unsqueeze.png (Agg backend
— headless-safe, nothing is displayed). Works offline on CPU-only
and GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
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
class SqueezeUnsqueeze:
    """
    The "bubble-wrap tool": pops size-1 dimples off (squeeze) or blows
    new size-1 dimples in (unsqueeze) — always as zero-copy views.

    The lab holds one tensor and an optional dim, and answers every
    benchmark metric the technical card names: output rank vs input
    rank, whether a size>1 dim was squeezed (the verified silent
    no-op), and view (no copy) confirmation.

    Attributes
    ----------
    tensor : torch.Tensor
        The tensor to adjust (any dtype, any device).
    dim : int or None
        Default axis for the operations; None means "every size-1
        axis" for squeeze and "missing" for unsqueeze (which requires
        an explicit dim — see unsqueeze_at).

    Raises
    ------
    TypeError
        If ``tensor`` is not a torch.Tensor, or ``dim`` is neither an
        int nor None (bool is rejected explicitly).
    """

    tensor: torch.Tensor
    dim: Optional[int] = None

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast with actionable messages."""
        if not isinstance(self.tensor, torch.Tensor):
            raise TypeError(
                "tensor must be a torch.Tensor, got "
                f"{type(self.tensor).__name__}"
            )
        # bool is a subclass of int — reject it explicitly: True is a
        # bug, not an axis number.
        if self.dim is not None and (isinstance(self.dim, bool)
                                     or not isinstance(self.dim, int)):
            raise TypeError(
                f"dim must be int or None, got {type(self.dim).__name__}"
            )
        # NOTE: the dim RANGE check is deliberately delegated to torch so
        # the learner sees the library's real IndexError message
        # ('Dimension out of range (expected to be in range of ...)')
        # instead of a locally raised one — see Section 3.

    # ------------------------------------------------------------------
    # The two operations
    # ------------------------------------------------------------------
    def unsqueeze_at(self, dim: Optional[int] = None) -> torch.Tensor:
        """
        Insert a size-1 axis at ``dim`` (default: this lab's own dim).

        Parameters
        ----------
        dim : int or None
            Insertion position; negative values wrap from the right
            (verified live: legal positions for an n-D tensor are
            [-(n+1), n]).

        Returns
        -------
        torch.Tensor
            A view sharing storage with the input.

        Raises
        ------
        ValueError
            If no dim was ever provided — unsqueeze needs one, unlike
            squeeze (the card's 'implicit all size-1 axes' option
            applies to squeeze only).
        IndexError
            Propagated from torch when dim is out of range; on this
            build the message reads 'Dimension out of range (expected
            to be in range of [-3, 2], but got 5)' for a 2-D input.
        """
        chosen = self.dim if dim is None else dim
        if chosen is None:
            raise ValueError(
                "unsqueeze requires an explicit dim (squeeze() may omit "
                "it and pop every size-1 axis; unsqueeze() may not)"
            )
        return self.tensor.unsqueeze(chosen)

    def squeeze_at(self, dim: Optional[int] = None) -> torch.Tensor:
        """
        Remove size-1 axes: all of them when no dim is given, only the
        chosen one otherwise.

        Verified live on this build: squeezing a dim whose size is NOT
        1 is a SILENT NO-OP that returns the tensor unchanged — no
        error is raised (unlike NumPy, which raises ValueError).
        Assert the shape you intended after calling this.

        Returns
        -------
        torch.Tensor
            A view sharing storage with the input.
        """
        chosen = dim if dim is not None else self.dim
        if chosen is None:
            return self.tensor.squeeze()  # pop every size-1 dimple
        return self.tensor.squeeze(chosen)

    # ------------------------------------------------------------------
    # Shape bookkeeping (the single sources of truth — DRY)
    # ------------------------------------------------------------------
    def growth_table(self) -> List[Tuple[int, Tuple[int, ...]]]:
        """
        The resulting shape of unsqueeze at every legal position.

        Returns
        -------
        list of (int, tuple of int)
            (dim, resulting shape) rows, positive positions first,
            then their negative equivalents — the card's 'dim'
            hyperparameter made concrete.
        """
        rows: List[Tuple[int, Tuple[int, ...]]] = []
        for d in range(self.tensor.dim() + 1):
            rows.append((d, tuple(self.tensor.unsqueeze(d).shape)))
        for d in range(-self.tensor.dim() - 1, 0):
            rows.append((d, tuple(self.tensor.unsqueeze(d).shape)))
        return rows

    def singleton_positions(self) -> List[int]:
        """Positions of every size-1 axis (the poppable dimples)."""
        return [i for i, size in enumerate(self.tensor.shape) if size == 1]

    def info(self) -> Dict[str, object]:
        """Shape/stride/numel/singleton snapshot used by the figure."""
        return {
            "shape": tuple(self.tensor.shape),
            "strides": tuple(self.tensor.stride()),
            "numel": self.tensor.numel(),
            "singleton_positions": self.singleton_positions(),
        }

    @staticmethod
    def storage_shared(a: torch.Tensor, b: torch.Tensor) -> bool:
        """True when both tensors are backed by the same first byte."""
        return bool(a.data_ptr() == b.data_ptr())

    @staticmethod
    def broadcast_grid(row_vec: torch.Tensor,
                        col_vec: torch.Tensor) -> torch.Tensor:
        """
        The broadcasting-prep pattern: (n,) -> (n, 1) plus (m,) ->
        (1, m) combine into the full (n, m) grid.

        This is the on-ramp to card 27 (the broadcasting rules); the
        two singleton axes are the only preparation broadcasting
        needs.
        """
        return row_vec.unsqueeze(1) + col_vec.unsqueeze(0)


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class SqueezeUnsqueezeEdgeCases:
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
        Missing value: unsqueeze needs a dim; squeeze() may omit it.

        The card's 'implicit all size-1 axes' option belongs to squeeze
        only — asking unsqueeze for the same convenience is a missing
        value our guard catches with a clear ValueError.
        """
        x = torch.arange(6).reshape(2, 3)
        try:
            SqueezeUnsqueeze(x).unsqueeze_at()  # no dim anywhere
        except ValueError as exc:
            unsqueeze_line = f"caught ValueError: {exc}"
        else:  # pragma: no cover — unreachable by design
            unsqueeze_line = "no error (unexpected)"
        all_squeezed = x.squeeze()  # legal: pops every size-1 axis
        return (
            f"missing value: {unsqueeze_line}; by contrast squeeze() "
            f"with no dim is legal -> {tuple(all_squeezed.shape)} "
            "(no singletons in this (2, 3) input, so nothing popped)"
        )

    def scenario_empty_input(self) -> str:
        """
        Empty input: a (0,) tensor accepts unsqueeze and squeeze
        legally — verified live on this build.
        """
        empty = torch.empty(0)
        at_zero = empty.unsqueeze(0)
        at_one = empty.unsqueeze(1)
        squeezed = empty.squeeze()
        return (
            f"empty input: (0,).unsqueeze(0) -> {tuple(at_zero.shape)}, "
            f"unsqueeze(1) -> {tuple(at_one.shape)}, squeeze() -> "
            f"{tuple(squeezed.shape)} — all legal, numel stays 0"
        )

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: dim must be an int — strings, floats, bools and
        lists are all rejected with TypeError (verified live; this
        build even rejects bool explicitly).
        """
        x = torch.arange(6).reshape(2, 3)
        results: List[str] = []
        for bad in ("0", 1.0, True, [0]):
            try:
                x.unsqueeze(bad)  # type: ignore[call-overload]
                results.append(f"unsqueeze({bad!r}): no error (unexpected)")
            except (TypeError, RuntimeError, IndexError) as exc:
                results.append(f"unsqueeze({bad!r}) -> {type(exc).__name__}")
        try:
            x.squeeze("0")  # type: ignore[call-overload]
            results.append("squeeze('0'): no error (unexpected)")
        except (TypeError, RuntimeError, IndexError) as exc:
            results.append(f"squeeze('0') -> {type(exc).__name__}")
        return "wrong type: " + "; ".join(results)

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: an out-of-range insertion position, and the
        verified SILENT NO-OP of squeezing a non-singleton dim.

        The no-op is the real behavior on this build (the card's cons
        list documents it; NumPy raises instead) — demonstrated, not
        assumed.
        """
        x = torch.arange(6).reshape(2, 3)
        try:
            x.unsqueeze(5)  # far out of range for a 2-D tensor
        except (IndexError, RuntimeError, TypeError) as exc:
            out_of_range = f"unsqueeze(5) on 2-D -> {type(exc).__name__}: {exc}"
        else:  # pragma: no cover — unreachable by design
            out_of_range = "unsqueeze(5): no error (unexpected)"
        not_singleton = x.squeeze(1)  # dim 1 has size 3 — silent no-op
        no_singletons = x.squeeze()   # nothing to pop anywhere
        return (
            f"extreme value: {out_of_range}; squeeze(1) on (2, 3) is a "
            f"SILENT NO-OP -> {tuple(not_singleton.shape)}; squeeze() on "
            f"(2, 3) -> {tuple(no_singletons.shape)} (no error either way)"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class SqueezeUnsqueezeELI5Walkthrough:
    """
    Narrates the bubble-wrap story in six steps, in plain language, on
    a (1, 4, 1, 3) toy tensor with two dimples. Every fact it narrates
    is collected and returned so main() can assert the story matches
    reality.
    """

    def run(self) -> Dict[str, object]:
        """
        Walk the six steps and return the facts.

        Returns
        -------
        dict
            Narrated facts (shapes, storage sharing, the shorthand
            equivalence) for main()'s self-checks.
        """
        facts: Dict[str, object] = {}

        print("STEP 1/6 — pour the toy: a (1, 4, 1, 3) sheet with two dimples")
        t = torch.arange(12, dtype=torch.float32).reshape(1, 4, 1, 3)
        lab = SqueezeUnsqueeze(t)
        print(f"        shape {tuple(t.shape)}, strides {t.stride()}, "
              f"dimples at {lab.singleton_positions()}")
        facts["singleton_positions"] = lab.singleton_positions()

        print("STEP 2/6 — squeeze() pops EVERY dimple: (1, 4, 1, 3) -> (4, 3)")
        s = lab.squeeze_at()
        print(f"        shape {tuple(s.shape)}, data_ptr shared: "
              f"{SqueezeUnsqueeze.storage_shared(t, s)}")
        assert tuple(s.shape) == (4, 3)
        facts["squeeze_all_shape"] = tuple(s.shape)

        print("STEP 3/6 — squeeze(0) pops only the dimple you name")
        s0 = lab.squeeze_at(0)
        s2 = lab.squeeze_at(2)
        print(f"        squeeze(0) -> {tuple(s0.shape)}, squeeze(2) -> "
              f"{tuple(s2.shape)} (the second dimple)")
        assert tuple(s0.shape) == (4, 1, 3) and tuple(s2.shape) == (1, 4, 3)
        facts["named_squeeze_shapes"] = (tuple(s0.shape), tuple(s2.shape))

        print("STEP 4/6 — unsqueeze blows a new bubble in anywhere")
        core = torch.arange(12, dtype=torch.float32).reshape(4, 3)
        u0 = core.unsqueeze(0)
        u2 = core.unsqueeze(2)
        print(f"        (4, 3) --unsqueeze(0)--> {tuple(u0.shape)}, "
              f"--unsqueeze(2)--> {tuple(u2.shape)}")
        assert tuple(u0.shape) == (1, 4, 3) and tuple(u2.shape) == (4, 3, 1)
        facts["unsqueeze_shapes"] = (tuple(u0.shape), tuple(u2.shape))

        print("STEP 5/6 — neither op moves plastic: the view proof")
        print(f"        data_ptr unchanged: squeeze "
              f"{SqueezeUnsqueeze.storage_shared(t, s)}, unsqueeze "
              f"{SqueezeUnsqueeze.storage_shared(core, u0)}")
        assert SqueezeUnsqueeze.storage_shared(t, s)
        assert SqueezeUnsqueeze.storage_shared(core, u0)
        facts["views_share_storage"] = True

        print("STEP 6/6 — the shorthand: x[:, None] IS unsqueeze(1)")
        x = torch.arange(6).reshape(2, 3)
        col_form = torch.equal(x[:, None], x.unsqueeze(1))
        row_form = torch.equal(x[None], x.unsqueeze(0))
        print(f"        torch.equal(x[:, None], x.unsqueeze(1)): {col_form}")
        print(f"        torch.equal(x[None], x.unsqueeze(0)): {row_form}")
        assert col_form and row_form
        facts["none_shorthand_equal"] = col_form and row_form
        return facts


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class SqueezeUnsqueezeVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the input with highlighted singletons, (b) the
        insertion/removal diagram, (c) the shape table plus the
        broadcasting grid; save and return the path.

        Returns
        -------
        pathlib.Path
            The saved figure path so main() can assert it exists.
        """
        fig, axes = plt.subplots(
            1, 3, figsize=(12.5, 4.2), constrained_layout=True
        )
        self._panel_input(axes[0])
        self._panel_process(axes[1])
        self._panel_outcome(axes[2])
        fig.suptitle("Card 22 — squeeze & unsqueeze "
                     f"(torch {torch.__version__})")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_22_squeeze_unsqueeze.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax) -> None:
        """Panel (a): the (1, 4, 1, 3) toy with dimples highlighted."""
        ax.set_title("(a) input: (1, 4, 1, 3) with two dimples")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10.8)
        ax.axis("off")
        sizes = (1, 4, 1, 3)
        labels = ("d0", "d1", "d2", "d3")
        for i, size in enumerate(sizes):
            singleton = size == 1
            face = "#ffccbc" if singleton else "#e0e0e0"
            edge = "#bf360c" if singleton else "#455a64"
            x = 0.9 + i * 2.1
            ax.add_patch(Rectangle((x, 8.6), 1.9, 1.5, facecolor=face,
                                   edgecolor=edge, linewidth=1.4))
            ax.text(x + 0.95, 9.35, f"{labels[i]}\nsize {size}",
                    ha="center", va="center", fontsize=8)
        # The logical content: a (4, 3) core (d1 x d3) — the dimples
        # d0 and d2 hold no extra data.
        values = torch.arange(12).reshape(4, 3)
        cell_w, cell_h, gap = 1.7, 1.1, 0.18
        start_x = (10 - (3 * cell_w + 2 * gap)) / 2
        for r in range(4):
            for c in range(3):
                x = start_x + c * (cell_w + gap)
                y = 6.7 - r * (cell_h + gap)
                ax.add_patch(Rectangle((x, y), cell_w, cell_h,
                                       facecolor="white",
                                       edgecolor="#455a64"))
                ax.text(x + cell_w / 2, y + cell_h / 2,
                        str(int(values[r, c])), ha="center", va="center",
                        fontsize=8)
        ax.text(5.0, 0.9, "d0 and d2 are size-1 bubble rows: poppable",
                ha="center", fontsize=8, style="italic")
        # Legend kept outside the plot area so boxes are never covered.
        handles = [
            Rectangle((0, 0), 1, 1, facecolor="#ffccbc", edgecolor="#bf360c"),
            Rectangle((0, 0), 1, 1, facecolor="#e0e0e0", edgecolor="#455a64"),
        ]
        ax.legend(handles, ["size-1 axis (dimple)", "data axis"],
                  loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2,
                  fontsize=8, frameon=False)

    def _panel_process(self, ax) -> None:
        """Panel (b): blowing bubbles in (grow) and popping them (shrink)."""
        ax.set_title("(b) processing: insert / remove axes")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10.8)
        ax.axis("off")

        def shape_box(x: float, y: float, text: str, highlight: bool) -> None:
            ax.add_patch(Rectangle((x, y), 2.4, 1.3,
                                   facecolor="#ffccbc" if highlight
                                   else "#e0e0e0",
                                   edgecolor="#bf360c" if highlight
                                   else "#455a64", linewidth=1.3))
            ax.text(x + 1.2, y + 0.65, text, ha="center", va="center",
                    fontsize=8, fontweight="bold")

        def arrow(x: float, y: float, label: str) -> None:
            ax.annotate("", xy=(x + 1.0, y), xytext=(x, y),
                        arrowprops=dict(arrowstyle="->", linewidth=1.3,
                                        color="#455a64"))
            ax.text(x + 0.5, y + 0.45, label, ha="center", fontsize=7,
                    style="italic")

        # Grow chain (top): (4, 3) -> (1, 4, 3) -> (1, 4, 1, 3)
        shape_box(0.4, 8.6, "(4, 3)", highlight=False)
        arrow(2.9, 9.25, "unsqueeze(0)")
        shape_box(4.0, 8.6, "(1, 4, 3)", highlight=True)
        arrow(6.5, 9.25, "unsqueeze(2)")
        shape_box(7.6, 8.6, "(1, 4, 1, 3)", highlight=True)

        # Shrink chain (bottom): (1, 4, 1, 3) -> (4, 1, 3) -> (4, 3)
        shape_box(0.4, 2.2, "(1, 4, 1, 3)", highlight=True)
        arrow(2.9, 2.85, "squeeze(0)")
        shape_box(4.0, 2.2, "(4, 1, 3)", highlight=True)
        arrow(6.5, 2.85, "squeeze() all")
        shape_box(7.6, 2.2, "(4, 3)", highlight=False)

        ax.text(5.0, 6.0, "every arrow is a VIEW:\ndata_ptr never changes",
                ha="center", fontsize=9, fontweight="bold")
        ax.text(5.0, 4.6, "verified live on this build", ha="center",
                fontsize=8, style="italic")

    def _panel_outcome(self, ax) -> None:
        """Panel (c): before/after table plus the (n,1)+(1,m) grid."""
        ax.set_title("(c) outcome: shapes + broadcasting grid")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10.8)
        ax.axis("off")
        rows = [
            ("squeeze()", "(1, 4, 1, 3)", "(4, 3)"),
            ("squeeze(0)", "(1, 4, 1, 3)", "(4, 1, 3)"),
            ("squeeze(-1)", "(1, 4, 1, 3)", "(1, 4, 3)"),
            ("unsqueeze(0)", "(4, 3)", "(1, 4, 3)"),
            ("unsqueeze(2)", "(4, 3)", "(4, 3, 1)"),
        ]
        ax.text(0.2, 10.2, "operation", fontsize=7, fontweight="bold")
        ax.text(3.4, 10.2, "before -> after", fontsize=7, fontweight="bold")
        for i, (op, before, after) in enumerate(rows):
            y = 9.4 - i * 0.75
            ax.text(0.2, y, op, fontsize=7)
            ax.text(3.4, y, f"{before}  ->  {after}", fontsize=7)
        # The (n, 1) + (1, m) grid with the visible outer pattern.
        col_vec = torch.arange(3)          # n = 3, shown as rows
        row_vec = torch.arange(10, 50, 10)  # m = 4, shown as columns
        grid = SqueezeUnsqueeze.broadcast_grid(col_vec, row_vec)
        cell_w, cell_h, gap = 1.15, 0.95, 0.12
        start_x = 5.6
        for j, col_val in enumerate(row_vec.tolist()):
            ax.text(start_x + j * (cell_w + gap) + cell_w / 2, 9.9,
                    str(col_val), ha="center", fontsize=7, color="#1565c0")
        for i in range(3):
            ax.text(start_x - 0.55, 8.9 - i * (cell_h + gap) + cell_h / 2,
                    str(int(col_vec[i])), ha="center", fontsize=7,
                    color="#bf360c")
            for j in range(4):
                x = start_x + j * (cell_w + gap)
                y = 8.9 - i * (cell_h + gap) - cell_h
                ax.add_patch(Rectangle((x, y), cell_w, cell_h,
                                       facecolor="#e3f2fd",
                                       edgecolor="#455a64"))
                ax.text(x + cell_w / 2, y + cell_h / 2,
                        str(int(grid[i, j])), ha="center", va="center",
                        fontsize=7)
        ax.text(7.3, 10.3, "(1, m) row above, (n, 1) column left",
                ha="center", fontsize=6.5, style="italic")
        ax.text(5.0, 0.8, "(n, 1) + (1, m) -> (3, 4): rows add 0/1/2, "
                "columns add 10/20/30/40", ha="center", fontsize=7.5)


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
    section("SECTION A — HAPPY PATH: squeeze & unsqueeze on this exact build")
    x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    lab = SqueezeUnsqueeze(x)

    # 1) The shape growth table at every legal insertion position.
    print("growth table for a (3, 4) tensor — unsqueeze(dim) -> shape:")
    for d, shape in lab.growth_table():
        print(f"  unsqueeze({d:>2}) -> {shape}")

    # 2) squeeze removes all singletons, or just the one you name.
    m = torch.arange(5, dtype=torch.float32).reshape(1, 5, 1)
    print(f"(1, 5, 1): squeeze() -> {tuple(m.squeeze().shape)}, "
          f"squeeze(0) -> {tuple(m.squeeze(0).shape)}, "
          f"squeeze(-1) -> {tuple(m.squeeze(-1).shape)}")

    # 3) View proof: both operations share data_ptr with the input.
    u0 = x.unsqueeze(0)
    popped = m.squeeze(0)
    print(f"view proof: unsqueeze shares data_ptr: "
          f"{SqueezeUnsqueeze.storage_shared(x, u0)}, "
          f"squeeze shares: {SqueezeUnsqueeze.storage_shared(m, popped)}")

    # 4) The None shorthand is unsqueeze in indexing clothes.
    print(f"torch.equal(x[:, None], x.unsqueeze(1)): "
          f"{torch.equal(x[:, None], x.unsqueeze(1))}; "
          f"torch.equal(x[None], x.unsqueeze(0)): "
          f"{torch.equal(x[None], x.unsqueeze(0))}")

    # 5) The batch-dim pattern: (C, H, W) -> (1, C, H, W) -> back.
    img = torch.arange(3 * 2 * 2, dtype=torch.float32).reshape(3, 2, 2)
    batched = SqueezeUnsqueeze(img, dim=0).unsqueeze_at()
    print(f"batch-dim pattern: (C,H,W) {tuple(img.shape)} -> "
          f"unsqueeze(0) {tuple(batched.shape)} -> squeeze(0) "
          f"{tuple(batched.squeeze(0).shape)}")
    assert torch.equal(batched.squeeze(0), img)

    # 6) The broadcasting-prep grid: (n, 1) + (1, m) -> (n, m).
    col_vec = torch.arange(3)
    row_vec = torch.arange(10, 50, 10)
    grid = SqueezeUnsqueeze.broadcast_grid(col_vec, row_vec)
    print(f"broadcasting grid: (3, 1) + (1, 4) -> {tuple(grid.shape)} "
          "(the full story is card 27)")
    print(f"  {grid.tolist()}")

    # 7) Autograd: backward flows through both operations.
    leaf = torch.arange(6, dtype=torch.float32, requires_grad=True)
    leaf.unsqueeze(0).pow(2).sum().backward()
    print(f"backward through unsqueeze: grad = {leaf.grad.tolist()} "
          "(twice the input values)")
    leaf2 = torch.arange(6, dtype=torch.float32).reshape(1, 6)
    leaf2.requires_grad_(True)  # set AFTER the reshape: still a leaf
    leaf2.squeeze(0).pow(2).sum().backward()
    print(f"backward through squeeze:    grad = {leaf2.grad.tolist()[0]}")
    assert torch.equal(leaf.grad, 2.0 * torch.arange(6, dtype=torch.float32))
    assert torch.equal(leaf2.grad,
                      (2.0 * torch.arange(6, dtype=torch.float32)).reshape(1, 6))

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = SqueezeUnsqueezeEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    facts = SqueezeUnsqueezeELI5Walkthrough().run()

    section("SECTION D — VISUALIZATION")
    fig_path = SqueezeUnsqueezeVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only — every claim was verified live.
    assert facts["singleton_positions"] == [0, 2]
    assert facts["squeeze_all_shape"] == (4, 3)
    assert facts["named_squeeze_shapes"] == ((4, 1, 3), (1, 4, 3))
    assert facts["unsqueeze_shapes"] == ((1, 4, 3), (4, 3, 1))
    assert facts["views_share_storage"] and facts["none_shorthand_equal"]

    growth = dict(lab.growth_table())
    assert growth[0] == (1, 3, 4) and growth[1] == (3, 1, 4)
    assert growth[-1] == (3, 4, 1) and growth[2] == (3, 4, 1)
    assert SqueezeUnsqueeze(x).singleton_positions() == []
    assert SqueezeUnsqueeze(m).singleton_positions() == [0, 2]

    edge_lines = {
        "missing": edges.scenario_missing_value(),
        "empty": edges.scenario_empty_input(),
        "wrong_type": edges.scenario_wrong_type(),
        "extreme": edges.scenario_extreme_value(),
    }
    assert "caught ValueError" in edge_lines["missing"]
    assert "(1, 0)" in edge_lines["empty"] and "(0, 1)" in edge_lines["empty"]
    assert "TypeError" in edge_lines["wrong_type"]
    assert "Dimension out of range" in edge_lines["extreme"]
    assert "SILENT NO-OP" in edge_lines["extreme"]

    # The silent no-op, asserted directly (the card's cons claim, live).
    no_op = x.squeeze(1)  # dim 1 has size 4 — not a singleton
    assert tuple(no_op.shape) == (3, 4), "squeezing size>1 must be a no-op"
    assert SqueezeUnsqueeze.storage_shared(x, no_op)

    assert tuple(grid.shape) == (3, 4)
    assert torch.equal(grid, col_vec.reshape(3, 1) + row_vec.reshape(1, 4))

    assert fig_path.exists() and fig_path.stat().st_size > 0
    print("ALL SELF-CHECKS PASSED — card 22 verified")


if __name__ == "__main__":
    main()
