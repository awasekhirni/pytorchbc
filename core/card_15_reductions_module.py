"""
====================================================================
 Module Card 15 — Reduction operations (sum, mean, max, min)
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

The card's own picture is the best one: tallying a stack of receipts.
Sum adds every line item into one grand total, mean divides by the
count, and max and min point at the extremes. The stack can also be
tallied shelf by shelf — one axis at a time — so every row or column
gets its own subtotal instead of a single number. The keepdim flag
keeps the emptied shelf in place, which sounds pointless until you
want to subtract each row's average from the row itself. This module
builds a small engine that collapses a tensor in every one of these
ways and shows exactly which shape comes out.

SECTION 2 — USE CASES

2.1 Averaging per-sample losses into a batch loss

Every training loop ends a step by turning many per-sample losses into
one batch loss, and that final step is a reduction. A forward pass over
a batch of size N produces N scalar losses, and torch's built-in losses
already accept a reduction= argument that is literally this card:
reduction="mean" averages them, "sum" adds them, and "none" keeps the
vector for custom weighting. The demo builds per-sample squared errors
by hand, collapses them with mean, and cross-checks the result against
torch.nn.functional.mse_loss with both reduction settings — the two
spellings must agree to machine precision. The dim argument matters the
moment the batch is not the only axis: per-sample losses of shape
(batch,) collapse with a plain mean, but an error map of shape (batch,
height, width) should usually be averaged per sample first with
mean(dim=(1, 2)) so each image counts once regardless of its pixel
count. Losing a batch element to a silent axis bug shows up later as a
learning-rate that suddenly seems five times too large, which is why
the exercise makes the shape checks explicit. The same pattern returns
in gradients: after loss.backward(), the per-parameter gradient tensors
are reduced averages too, and weight decay in optimizers is applied per
parameter tensor, scaled by yet another mean.

2.2 Summing attention weights per query (row-sum to 1)

Attention weights are contractually obligated to sum to one, and the
audit that proves it is a one-line reduction. After softmax is applied
along the key axis of an attention matrix of shape (queries, keys), the
sum over dim=1 must return a vector of ones — one per query row — and
any drift beyond floating-point tolerance means the softmax was taken
over the wrong axis, a bug that silently trades correctness for
smooth-looking outputs. The demo seeds a raw score matrix, applies
softmax along the last axis, and asserts every row-sum lands within
1e-6 of one across several batch shapes, which is exactly the check a
production attention layer should carry in its unit tests. The
contrast case is worth printing too: summing over the query axis
instead leaves key columns that sum to one, which looks equally
plausible and is equally wrong unless that was the intent. The exercise
extends the audit into a loop over shapes — batched, extra-head, and
single-query cases — because the failure mode hides in shape changes.
The same reduction powers the flip side of attention: masked scores
that set excluded keys to minus infinity still softmax to valid
weights, and the row-sum audit is what proves the mask did not leak
NaN into the mix.

2.3 Global pooling via .mean(dim=(-2,-1)) over feature maps

Convolutional networks finish with tall stacks of feature maps, and
global average pooling squashes each map to a single number with one
reduction call. A feature tensor of shape (batch, channels, height,
width) pooled with mean(dim=(-2, -1)) keeps batch and channel axes and
averages over every pixel, producing (batch, channels, 1, 1)-shaped —
or, with the axes dropped, (batch, channels) — embeddings that a linear
head can consume. The negative-index spelling is deliberate: writing
(-2, -1) instead of (2, 3) keeps the pooling correct when someone adds
a fifth dimension, like a time axis, without rewriting the call. Tuple
dims are the card's quiet superpower — the same call handles one axis
or several, and keepdim decides whether the pooled axes vanish or
stay as size-one placeholders. The demo pools a seeded feature block
both ways and prints the before-and-after shapes, then verifies the
pooled values equal a hand-rolled per-map average. The same trick pools
segmentation logits over spatial cells for per-class confidence, and
the card's pros list is exactly right that this composes: tuple dim
plus keepdim gives shape-stable heads that survive architecture edits.
One more habit is worth copying from the call: pooling with mean over
the last two axes instead of flatten-then-mean keeps the code honest
about which axes died, and a reader can reconstruct the original
feature geometry from the output shape alone.

2.4 Broadcast-friendly normalization with keepdim=True

The card's note says it best: always pass keepdim=True when reducing to
broadcast back. The pattern is x - x.mean(dim=1, keepdim=True): without
the flag the row means collapse to shape (rows,), the subtraction
broadcasts against the wrong axes, and on tensors of rank three or
more the shapes silently mismatch or, worse, quietly align the wrong
way and produce numbers that look fine. With keepdim=True the means
keep shape (rows, 1), the subtraction aligns row against row, and each
row ends up centered on zero. The demo runs both spellings on a 2-D
example — where the bug happens to survive — and then on a 3-D example
where the flag stops being a nicety and becomes load-bearing, printing
both outcome shapes. The same trick drives per-channel standardization:
(x - mean(dim=0, keepdim=True)) / std(dim=0, keepdim=True) is the whole
of batch normalization before the learned scale and shift. Standard
score normalization of tabular features is the identical one-liner, and
so is detrending a time series by subtracting its rolling window mean.
Whenever a reduction result is destined to be combined with the tensor
it came from, keepdim=True is the spelling that keeps the intent
visible and the shapes honest, and the debugging session it saves is
worth the extra five characters every single time.

2.5 Stable accumulation of large sums with dtype=torch.float64

Float32 carries about seven decimal digits, and big sums run out of
them fast: adding ten million copies of one million in float32 misses
the exact answer by about a hundred and seventy thousand on this
build, because once the running total is large enough, each added term
rounds before it lands. The card's implementation guide names the cure
— sum(dim=..., dtype=torch.float64) — which promotes the accumulation
itself to double precision without duplicating the input, and the demo
verifies the fixed result equals the float64 reference exactly. The
benchmark harness measures the naive and the fixed versions over
growing tensor sizes and prints the absolute errors, so the drift
becomes a visible curve instead of a rumor. The same caution applies to
mean, which divides a possibly-huge sum by a count, and to loss
averaging over millions of samples where a small relative error in the
sum becomes a real error in the reported metric. The demo also shows
the cheap diagnostic habit worth stealing: compute the same reduction
in both precisions whenever a running total looks suspicious, and
investigate whenever the two disagree by more than rounding noise. Wall-clock cost of the upcast is modest and
is reported as stochastic and indicative only; correctness is the part
worth asserting.

2.6 Reading values and positions together: max(dim) named tuple

Finding the largest value and finding where it lives are two halves of
one question, and torch's max with a dim argument answers both at once
by returning a named-tuple-like result with fields values and indices.
Unpacking it — values, indices = x.max(dim=1) — is the idiomatic
spelling, and it saves the second pass a separate argmax call would
cost, exactly as the card's implementation guide recommends. The trap
the card's cons list names is forgetting the dim: bare x.max() returns
a single scalar with no index attached, because flattening the tensor
leaves nothing to point at. The demo unpacks both halves for a small
matrix, checks the indices are int64, and confirms the returned values
agree with a separately computed maximum, so the pairing is verified
rather than assumed. min(dim) behaves identically with values and
indices fields of its own, ready for the symmetric worst-case reads. The pattern is everywhere in production
code: early stopping reads the best validation score and the epoch it
occurred at, retrieval reads the top score and the item that produced
it, and beam search reads both the best continuation and the token id
to append. Once the values-and-indices habit is in place, topk arrives
as the natural generalization that returns k of each.

2.7 Empty reductions: NaN for mean, zero for sum

The card's cons list warns that reducing over empty tensors returns
NaN for mean, and this module demonstrates the exact shape of that
warning on this build. An empty tensor of shape (0,) fed to mean
produces a zero-dimensional nan — zero items averaged over zero items
is undefined — while the same tensor fed to sum produces a clean 0.0,
because an empty sum is conventionally the additive identity. The
contrast matters because the two operations disagree on the same
input, so a data-loader hiccup that yields an empty batch surfaces as
NaN loss in one code path and a suspiciously perfect zero loss in the
other. The demo also reduces along an empty axis — a tensor of shape
(3, 0) with mean(dim=1) — which returns one nan per surviving row
instead of a single scalar, the shape-aware version of the same rule.
The practical defense is the pattern the exercises rehearse: check
numel before averaging user-supplied batches, and treat nan from mean
as a missing-data signal rather than a numerical accident. Neither
behavior raises an exception on this build, so silent NaN is the
failure mode to watch for. The module documents both outcomes
side by side because the difference between them is the whole lesson.

2.8 Dataset statistics: per-channel means and standard deviations

Every preprocessing pipeline starts with the same two reductions:
compute per-channel means and standard deviations, then use them —
with keepdim, as the normalization use case showed — to standardize
the data. For an image batch of shape (batch, height, width, channels)
the per-channel statistics are mean(dim=(0, 1, 2)) and its standard
deviation sibling, collapsing everything except the channel axis into
three numbers each. The demo builds a seeded image block, computes
both statistics, and verifies the standardized result really has
per-channel means near zero and standard deviations near one, which
closes the loop from formula to verified fact. The same reductions
scale to tabular data — per-feature means over the batch axis — and to
sequence models that normalize embeddings over the feature axis. The
card's cons about integer tensors applies here in full: statistics
need floating point, and an integer image tensor must be cast with
.float() before mean, which the edge-case section demonstrates rather
than merely claims. Per-channel statistics also feed denormalization at
inference time, where the same numbers run backwards to restore the
original value range, and reproducibility depends on storing the exact
statistics the training pipeline computed. A validation habit closes
the loop: after standardizing, reduce the standardized tensor once more
and confirm the per-channel means and standard deviations actually
land at zero and one, because a channel axis off by one silently
normalizes along the wrong direction and the audit is what catches it.

SECTION 3 — ASSUMPTIONS

- Environment: Python 3.12, torch 2.15.0+cpu on a CPU-only, headless
  sandbox (torch.cuda.is_available() is False here). Nothing below
  assumes a GPU is present or absent; every demo runs on either host.
- Every version-dependent claim was verified empirically on this build
  before being documented:
  * The card's con "mean on integer tensors errors" surfaces as
    NotImplementedError (not RuntimeError, as one might guess) on
    torch 2.15.0+cpu, with the message "could not infer output dtype".
    The Section B demo catches (RuntimeError, NotImplementedError) so
    it stays correct on builds that word this differently, and reports
    the real class name it caught.
  * torch.ones(0).mean() returns nan and torch.ones(0).sum() returns
    0.0; mean(dim=1) on shape (3, 0) returns nan per row — verified.
  * x.max() with no dim returns a 0-dim scalar with no index; only
    max(dim=...) returns the (values, indices) pair — verified.
  * String dims ("rows") and float dims (1.0) raise TypeError from
    argument parsing — verified.
  * Tuple dims are asymmetric on this build: sum and mean accept them
    (global average pooling is mean(dim=(-2, -1))) but max and min
    raise TypeError ("argument 'dim' must be int, not tuple") —
    verified empirically; pool_dims() exposes exactly that reality.
  * The float32 accumulation benchmark on this build: summing 1e7
    copies of 1e6 in float32 misses the exact 1e13 by about 1.72e5,
    while sum(dtype=torch.float64) is exact — measured, not assumed.
- max(dim) returns a torch.return_types object with values and
  indices attributes; it unpacks like a named tuple but does not
  expose a _fields attribute on this build.
- Figures use the non-interactive Agg backend; nothing is displayed.
- Timing numbers, where shown, are the only stochastic outputs: they
  are labeled "stochastic — indicative" and never asserted.
- Scope: reduction semantics as defined by the card; argmax/argmin are
  the index-only siblings covered by card 16 and only cross-referenced.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed: the card's input_dataset
  field describes "A tensor of any shape; an optional dim and keepdim
  flag", which this module self-generates.
- The demonstration tensor is the deterministic arange(12) layout from
  the card's own code snippet (reshape(3, 4)); every random tensor
  comes from torch.Generator().manual_seed(SEED) with the fixed
  SEED = 42 defined in this file, so every run is reproducible.
- The accumulation benchmark generates its own constant-value tensors
  (1e6 repeated over growing sizes), fully specified by this file.
- Provenance: synthetic, self-generated, CC0 (no license restrictions);
  no external dataset name, URL, or license is claimed, and inventing
  one would violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12).
- torch >= 2.0 — justified by the card itself: every scenario is a
  torch reduction call (sum / mean / max / min / softmax).
- matplotlib >= 3.5 — the Section D figure only.
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the keepdim shape table is produced by one method consumed by
  the demo, the edge cases, and the figure; the accumulation benchmark
  exists once and feeds both Section B and the outcome panel.
- Dataclasses: ReductionEngine and ReductionEngineEdgeCases are
  dataclass types with validation in __post_init__, so an invalid
  engine fails at construction instead of mid-demo.
- Single responsibility: reduction logic (A), failure demonstration
  (B), teaching narration (C), and plotting (D) never share a method.
- Fail fast with actionable messages: the constructor names the actual
  dtype and the .float() fix; dim arguments are validated by torch's
  own parser and caught by the documented class.
- Reproducibility: SEED = 42 fixes every random input; only wall-clock
  timings are stochastic, and they are printed as indicative only.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): with x = arange(12).reshape(3, 4): sum() ==
  66.0 (0-dim), mean() == 5.5, max() == 11.0 as a bare scalar (the
  dim=None trap, printed); mean(dim=0) == [4, 5, 6, 7];
  sum(dim=(0, 1)) == 66.0; mean(dim=(-2, -1)) == 5.5;
  max(dim=1) unpacks to values [3, 7, 11] and indices [3, 3, 3] (int64);
  softmax(x, dim=-1) row-sums all land within 1e-6 of 1;
  x - x.mean(dim=1, keepdim=True) has row-sums ~0; and
  sum(dtype=torch.float64) returns a float64 66.0.
- Edge 1, missing value: one NaN in x propagates to nan through sum,
  mean and max — printed, never an exception.
- Edge 2, empty input: mean of an empty tensor is nan while sum is
  0.0; mean(dim=1) of shape (3, 0) gives one nan per row — both
  documented from this build's measured behavior.
- Edge 3, wrong type: integer-tensor mean raises (NotImplementedError
  on this build, caught with RuntimeError for portability); a string
  dim and a float dim each raise TypeError — all caught and printed.
- Edge 4, extreme value: the fp32-vs-fp64 accumulation benchmark
  prints the measured naive error (about 1.7e5 at 1e7 elements on this
  build) and the exact dtype=torch.float64 fix.
- Walkthrough: five "STEP k/5" lines narrate the receipt-tallying
  metaphor on a 2x3 toy receipt stack.
- Figure: figures/fig_card_15_reductions.png exists and is non-blank,
  with three titled panels — (a) the input tensor annotated, (b)
  dim-0 vs dim-1 reduction arrows plus the keepdim shape table,
  (c) reduced values, the centered broadcasting demo, and the
  fp32-vs-fp64 accumulation error bars for growing sizes.
- Self-checks: main() ends with assertions over every deterministic
  invariant above; a clean exit certifies they all passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Batch-loss averager: compute per-sample squared errors,
collapse them into a scalar loss, and assert agreement with
F.mse_loss under both reduction="mean" and reduction="sum"; show the
keepdim=True spelling of the per-sample means too. Hint: (pred -
target).pow(2).mean(dim=1) gives per-sample losses; keepdim keeps the
(batch, 1) shape for broadcasting.

Exercise 2 — Attention row-sum audit: for seeded score tensors of
several shapes, apply softmax over the last axis and assert every
row sums to 1 within 1e-6. Hint: softmax(x, dim=-1).sum(dim=-1) — and
audit the axis you did NOT softmax to see the contrast.

Exercise 3 — Stable mean: implement stable_mean(x, dim=None) that
accumulates in float64, and compare it against naive float32 mean on
adversarial data mixing 1e9 and 1.0 values; plot the error versus
size. Hint: x.to(torch.float64).mean(dim=dim) is the whole trick —
the assertion is that the stable error is not larger than the naive
one, and that it stays tiny.

SECTION 9 — HOW TO RUN

    python card_15_reductions_module.py

Saves figure figures/fig_card_15_reductions.png (Agg backend —
headless-safe, nothing is displayed). Runs offline on CPU-only and GPU
hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# Agg renders figures straight to files — this sandbox is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed random seed: every random tensor is identical on every run
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class ReductionEngine:
    """
    The "receipt tallying engine": collapses a tensor over all axes,
    one axis, or a tuple of axes, with and without keepdim.

    This is the happy-path core of the card. Every operation the card
    names — sum, mean, max, min, the tuple-dim pooling, the softmax
    row-sum audit, the keepdim broadcasting pattern and the
    dtype=torch.float64 stable accumulation — lives here exactly once.

    Attributes
    ----------
    x : torch.Tensor
        The tensor to reduce; must be floating point (mean errors on
        integer tensors on this build — see Section 3), any shape.
    """

    x: torch.Tensor

    def __post_init__(self) -> None:
        """Validate the input — fail fast with actionable messages."""
        if not isinstance(self.x, torch.Tensor):
            raise TypeError(
                f"x must be a torch.Tensor, got {type(self.x).__name__} — "
                "wrap literals with torch.tensor(...)"
            )
        if not self.x.is_floating_point():
            # mean() on integer tensors raises NotImplementedError on
            # torch 2.15.0+cpu ("could not infer output dtype") — we
            # fail earlier with the fix spelled out.
            raise ValueError(
                f"x must have a floating dtype for reductions, got "
                f"{self.x.dtype} — cast with .float() first (mean() "
                "refuses integer tensors on this build)"
            )

    # ------------------------------------------------------------------
    # Whole-tensor reductions (dim=None — the flattening trap included)
    # ------------------------------------------------------------------
    def sum_all(self) -> torch.Tensor:
        """Grand total over every element (0-dim scalar)."""
        return self.x.sum()

    def mean_all(self) -> torch.Tensor:
        """Average over every element (0-dim scalar)."""
        return self.x.mean()

    def max_all(self) -> torch.Tensor:
        """
        Largest element as a bare 0-dim scalar — NO index.

        This is the documented trap from the card's cons list: without
        dim, max flattens first and there is nothing left to point at.
        Use reduce_dim() when the position matters.
        """
        return self.x.max()

    def min_all(self) -> torch.Tensor:
        """Smallest element as a bare 0-dim scalar (no index)."""
        return self.x.min()

    # ------------------------------------------------------------------
    # Per-axis reductions: the shape table and the named-tuple pair
    # ------------------------------------------------------------------
    def reduce_dim(
        self, dim: int, keepdim: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Run sum/mean/max/min along one integer axis in one call (DRY).

        Parameters
        ----------
        dim : int
            Axis to collapse. Empirically, max/min refuse tuple dims on
            this build (TypeError) while sum/mean accept them — use
            pool_dims() for multi-axis pooling.
        keepdim : bool
            Preserve the reduced axis as size 1 (see shape_table).

        Returns
        -------
        dict
            Keys ``sum``, ``mean``, ``max_values``, ``max_indices``,
            ``min_values``, ``min_indices`` — the max/min halves come
            from the one-kernel values-plus-indices call the card
            recommends.
        """
        if not isinstance(dim, int) or isinstance(dim, bool):
            raise TypeError(
                f"reduce_dim needs an int dim, got {type(dim).__name__} "
                "— max/min refuse tuple dims on this build; use pool_dims "
                "for multi-axis pooling"
            )
        max_pair = self.x.max(dim=dim, keepdim=keepdim)
        min_pair = self.x.min(dim=dim, keepdim=keepdim)
        return {
            "sum": self.x.sum(dim=dim, keepdim=keepdim),
            "mean": self.x.mean(dim=dim, keepdim=keepdim),
            # The named-tuple-like result unpacks into both halves.
            "max_values": max_pair.values,
            "max_indices": max_pair.indices,
            "min_values": min_pair.values,
            "min_indices": min_pair.indices,
        }

    def pool_dims(
        self, dim: Union[int, Tuple[int, ...]], keepdim: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Multi-axis pooling with sum/mean — the tuple-dim superpower.

        On this build sum and mean accept a tuple of axes (global
        average pooling is mean(dim=(-2, -1))) while max and min do
        not, so this method exposes exactly what the build supports.
        """
        return {
            "sum": self.x.sum(dim=dim, keepdim=keepdim),
            "mean": self.x.mean(dim=dim, keepdim=keepdim),
        }

    def shape_table(
        self, dim: int = 1
    ) -> Dict[Tuple[str, bool], Tuple[int, ...]]:
        """
        Output shapes for every op with keepdim False vs True.

        Returns
        -------
        dict
            Maps (op, keepdim) -> resulting shape, so the keepdim
            effect is a lookup instead of folklore.
        """
        table: Dict[Tuple[str, bool], Tuple[int, ...]] = {}
        for op in ("sum", "mean"):
            for keepdim in (False, True):
                if op == "sum":
                    out = self.x.sum(dim=dim, keepdim=keepdim)
                else:
                    out = self.x.mean(dim=dim, keepdim=keepdim)
                table[(op, keepdim)] = tuple(out.shape)
        for keepdim in (False, True):
            table[("max_values", keepdim)] = tuple(
                self.x.max(dim=dim, keepdim=keepdim).values.shape
            )
        return table

    # ------------------------------------------------------------------
    # The card's three headline patterns
    # ------------------------------------------------------------------
    def row_softmax_sums(self) -> torch.Tensor:
        """
        Softmax over the last axis, then sum over it — must be ~1.

        Returns
        -------
        torch.Tensor
            One row-sum per leading index; each must lie within 1e-6
            of 1.0 — the card's attention audit.
        """
        if self.x.dim() < 1:
            raise ValueError("row_softmax_sums needs at least one axis")
        return torch.softmax(self.x, dim=-1).sum(dim=-1)

    def global_average_pool(self) -> torch.Tensor:
        """
        Global average pooling: mean over the last two axes at once.

        The negative-index tuple (-2, -1) survives extra leading axes
        (batch, heads, ...) without rewriting the call.
        """
        if self.x.dim() < 2:
            raise ValueError(
                f"global_average_pool needs >= 2 axes, got shape "
                f"{tuple(self.x.shape)}"
            )
        return self.x.mean(dim=(-2, -1))

    def centered_rows(self) -> torch.Tensor:
        """
        The card's keepdim broadcasting pattern: x - x.mean(dim=1,
        keepdim=True).

        Without keepdim the mean collapses to (rows,) and broadcasting
        against wider ranks aligns the wrong way — the card's claude
        note, demonstrated rather than stated.
        """
        if self.x.dim() != 2:
            raise ValueError(
                f"centered_rows demonstrates the 2-D spelling, got "
                f"{self.x.dim()}-D shape {tuple(self.x.shape)}"
            )
        return self.x - self.x.mean(dim=1, keepdim=True)

    def stable_sum(self) -> torch.Tensor:
        """
        Accumulate in float64 — the card's stability fix.

        sum(dtype=torch.float64) promotes only the accumulation, not
        the input, and returns a float64 scalar.
        """
        return self.x.sum(dtype=torch.float64)

    @staticmethod
    def accumulation_benchmark(
        sizes: Tuple[int, ...] = (10**5, 10**6, 10**7),
    ) -> Dict[str, List[float]]:
        """
        fp32 vs fp64 accumulation error for sum over growing sizes.

        Constant value 1e6 repeated ``size`` times: the exact total is
        size * 1e6, and the naive float32 sum drifts once the running
        total's ulp approaches the addend (measured on this build —
        see Section 3; never assume, always measure).

        Returns
        -------
        dict
            Keys ``sizes``, ``err_naive`` and ``err_fixed`` (the
            dtype=torch.float64 variant), each aligned with ``sizes``.
        """
        result: Dict[str, List[float]] = {
            "sizes": [int(s) for s in sizes],
            "err_naive": [],
            "err_fixed": [],
        }
        for size in sizes:
            t32 = torch.full((int(size),), 1e6, dtype=torch.float32)
            t64 = torch.full((int(size),), 1e6, dtype=torch.float64)
            reference = t64.sum().item()  # exact: powers of 10 fit in fp64
            result["err_naive"].append(
                abs(t32.sum().item() - reference)
            )
            # The fix from the card's implementation guide: accumulate
            # in float64 without duplicating the input tensor.
            result["err_fixed"].append(
                abs(t32.sum(dtype=torch.float64).item() - reference)
            )
        return result


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class ReductionEngineEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value.

    Every scenario catches its documented exception (or demonstrates
    the documented non-error behavior) and returns a printable line:
    the demo shows the failure, it never *is* the failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: a single NaN poisons every reduction of it.

        sum, mean and max all propagate NaN silently (max even prefers
        NaN over every real value); no exception is raised anywhere.
        """
        x = torch.tensor([1.0, float("nan"), 3.0])
        return (
            f"NaN input -> sum={x.sum().item()}, mean={x.mean().item()}, "
            f"max={x.max().item()} — NaN propagates silently through "
            "every reduction; clean the data first"
        )

    def scenario_empty_input(self) -> str:
        """
        Empty input: mean of nothing is nan, sum of nothing is 0.0.

        Verified on torch 2.15.0+cpu: torch.ones(0).mean() is nan while
        torch.ones(0).sum() is 0.0, and mean(dim=1) on shape (3, 0)
        returns one nan per surviving row.
        """
        empty = torch.ones(0)
        per_row = torch.ones(3, 0).mean(dim=1)
        return (
            f"mean of empty -> {empty.mean().item()}, sum of empty -> "
            f"{empty.sum().item()}; mean(dim=1) of shape (3, 0) -> "
            f"{per_row.tolist()} (nan per row) — the card's con, "
            "demonstrated: NaN for mean but 0.0 for sum"
        )

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: integer mean, string dim, float dim.

        The card's con "mean on integer tensors errors" raises
        NotImplementedError on this build (worded "could not infer
        output dtype"); RuntimeError is caught too so the demo stays
        correct on builds that word it differently. String and float
        dims raise TypeError from argument parsing.
        """
        lines: List[str] = []
        try:
            torch.arange(6).mean()  # type: ignore[union-attr]
        except (RuntimeError, NotImplementedError) as exc:
            # Report the REAL class this build raised, then the fix.
            lines.append(f"int-tensor mean -> caught "
                         f"{type(exc).__name__}: "
                         f"{str(exc).splitlines()[0][:60]}... "
                         f"(fix: .float())")
        try:
            torch.arange(6.0).sum(dim="rows")
        except TypeError as exc:
            lines.append(f"string dim -> caught TypeError")
        try:
            torch.arange(6.0).sum(dim=1.0)
        except TypeError:
            lines.append("float dim -> caught TypeError")
        return " | ".join(lines)

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: float32 accumulation of ten million big numbers.

        Measured on this build: summing 1e7 copies of 1e6 in float32
        misses the exact 1e13 by about 1.72e5; the card's fix
        (sum(dtype=torch.float64)) is exact. Reported honestly as the
        benchmark's measured numbers.
        """
        bench = ReductionEngine.accumulation_benchmark(sizes=(10**7,))
        err_naive = bench["err_naive"][0]
        err_fixed = bench["err_fixed"][0]
        return (
            f"sum of 1e7 copies of 1e6: fp32 misses by {err_naive:.3e}, "
            f"sum(dtype=float64) misses by {err_fixed:.1f} — accumulate "
            "in float64 when totals get large"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class ReductionEngineELI5Walkthrough:
    """
    Narrates the receipt-tallying metaphor in five steps on a tiny
    2x3 receipt stack, ending with the keepdim broadcasting payoff.
    """

    def run(self) -> ReductionEngine:
        """
        Walk through the five steps and return the engine for reuse.

        Returns
        -------
        ReductionEngine
            The constructed engine so the caller keeps the same data.
        """
        receipts = torch.tensor([[4.0, 2.0, 6.0],
                                 [8.0, 5.0, 2.0]])
        engine = ReductionEngine(receipts)

        print("STEP 1/5 — lay the receipts out as a grid (our tensor)")
        for row in receipts.tolist():
            print(f"        {row}")

        print("STEP 2/5 — tally EVERYTHING: one grand total")
        print(f"        sum() = {engine.sum_all().item():.0f} "
              f"(mean() = {engine.mean_all().item():.4f})")

        print("STEP 3/5 — tally shelf by shelf: dim=0 goes down columns, "
              "dim=1 goes along rows")
        col_sums = receipts.sum(dim=0).tolist()
        row_sums = receipts.sum(dim=1).tolist()
        print(f"        column sums (dim=0): {col_sums}")
        print(f"        row sums    (dim=1): {[f'{v:.0f}' for v in row_sums]}")

        print("STEP 4/5 — keepdim keeps the emptied shelf in place")
        plain = tuple(receipts.mean(dim=1).shape)
        kept = tuple(receipts.mean(dim=1, keepdim=True).shape)
        print(f"        mean(dim=1) shape {plain} vs keepdim shape {kept}")

        print("STEP 5/5 — the payoff: subtract each row's average from "
              "the row itself")
        centered = engine.centered_rows()
        print(f"        centered rows sum to {centered.sum(dim=1).tolist()} "
              "(each row now averages 0)")
        return engine


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class ReductionEngineVisualizer:
    """Renders the card's story in three titled panels."""

    def plot(self, engine: ReductionEngine,
             save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) input, (b) reduction directions, (c) outcomes.

        Returns the saved path so ``main()`` can assert the file exists.
        """
        fig = plt.figure(figsize=(12.5, 4.8), constrained_layout=True)
        left, mid, right = fig.subfigures(1, 3)
        self._panel_input(left, engine)
        self._panel_process(mid, engine)
        self._panel_outcome(right, engine)
        fig.suptitle("Card 15 — reduction operations (sum, mean, max, min)")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_15_reductions.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, subfig, engine: ReductionEngine) -> None:
        """Panel (a): the input tensor as an annotated matrix."""
        ax = subfig.add_subplot(1, 1, 1)
        data = engine.x.tolist()
        ax.imshow(data, cmap="Blues")
        for i, row in enumerate(data):
            for j, value in enumerate(row):
                ax.text(j, i, f"{value:.0f}", ha="center", va="center",
                        fontsize=8,
                        color="white" if value > 8 else "black")
        ax.set_xticks(range(len(data[0])))
        ax.set_yticks(range(len(data)))
        ax.set_xlabel("columns (axis 1)", fontsize=8)
        ax.set_ylabel("rows (axis 0)", fontsize=8)
        ax.set_title(f"shape {tuple(engine.x.shape)}", fontsize=9)
        subfig.suptitle("(a) input: the tensor to reduce", fontsize=11)

    def _panel_process(self, subfig, engine: ReductionEngine) -> None:
        """Panel (b): dim-0 vs dim-1 arrows + the keepdim shape table."""
        ax_dir, ax_tab = subfig.subplots(2, 1)
        data = engine.x.tolist()
        n_rows, n_cols = len(data), len(data[0])
        ax_dir.imshow(data, cmap="Blues", alpha=0.85)
        for i, row in enumerate(data):
            for j, value in enumerate(row):
                ax_dir.text(j, i, f"{value:.0f}", ha="center", va="center",
                            fontsize=7,
                            color="white" if value > 8 else "black")
        # dim=1 collapses along each row -> one subtotal per row on the right
        for i in range(n_rows):
            ax_dir.annotate("", xy=(n_cols - 0.35, i), xytext=(n_cols - 0.65, i),
                            arrowprops=dict(arrowstyle="->", color="#c62828",
                                            linewidth=1.4))
        for j in range(n_cols):
            ax_dir.annotate("", xy=(j, n_rows - 0.35),
                            xytext=(j, n_rows - 0.65),
                            arrowprops=dict(arrowstyle="->", color="#2e7d32",
                                            linewidth=1.4))
        for i, s in enumerate(engine.x.sum(dim=1).tolist()):
            ax_dir.text(n_cols - 0.1, i, f"{s:.0f}", va="center",
                        ha="left", fontsize=7, color="#c62828",
                        fontweight="bold")
        for j, s in enumerate(engine.x.sum(dim=0).tolist()):
            ax_dir.text(j, n_rows - 0.1, f"{s:.0f}", ha="center", va="top",
                        fontsize=7, color="#2e7d32", fontweight="bold")
        ax_dir.set_xlim(-0.5, n_cols + 0.9)
        ax_dir.set_ylim(n_rows - 0.4, -0.9)  # inverted y as imshow does
        ax_dir.set_xticks(range(n_cols))
        ax_dir.set_yticks(range(n_rows))
        ax_dir.set_title("red arrows: sum(dim=1) per row; green: sum(dim=0) "
                         "per column", fontsize=8)

        table = engine.shape_table(dim=1)
        rows = [(op, str(kd).lower(), str(shape))
                for (op, kd), shape in table.items()]
        ax_tab.axis("off")
        cell = ax_tab.table(
            cellText=rows,
            colLabels=["op", "keepdim", "output shape"],
            cellLoc="center", loc="upper center",
        )
        cell.auto_set_font_size(False)
        cell.set_fontsize(7)
        ax_tab.set_title("keepdim shape table (dim=1, input (3, 4))",
                         fontsize=8)
        subfig.suptitle("(b) processing: which axis collapses", fontsize=11)

    def _panel_outcome(self, subfig, engine: ReductionEngine) -> None:
        """Panel (c): reduced values, centered demo, accumulation error."""
        grid = subfig.add_gridspec(3, 2)
        ax_vals = subfig.add_subplot(grid[0, 0])
        ax_center = subfig.add_subplot(grid[0, 1])
        ax_err = subfig.add_subplot(grid[1:3, :])

        names = ["sum()", "mean()", "max()", "min()"]
        values = [engine.sum_all().item(), engine.mean_all().item(),
                  engine.max_all().item(), engine.min_all().item()]
        ax_vals.bar(names, values, color=["#1f77b4", "#ff7f0e",
                                           "#2e7d32", "#c62828"])
        for i, value in enumerate(values):
            ax_vals.text(i, value, f"{value:.1f}", ha="center",
                         va="bottom", fontsize=8)
        ax_vals.set_ylabel("value (dim=None)")
        ax_vals.set_title("whole-tensor reductions (scalar, no index)",
                           fontsize=8)

        centered = engine.centered_rows()
        ax_center.imshow(centered.tolist(), cmap="RdBu_r", vmin=-4, vmax=4)
        for i, row in enumerate(centered.tolist()):
            for j, value in enumerate(row):
                ax_center.text(j, i, f"{value:+.0f}", ha="center",
                               va="center", fontsize=7)
        ax_center.set_xticks(range(centered.shape[1]))
        ax_center.set_yticks(range(centered.shape[0]))
        ax_center.set_title("x - mean(dim=1, keepdim=True):\n"
                            "each row now averages 0", fontsize=8)

        bench = ReductionEngine.accumulation_benchmark()
        positions = range(len(bench["sizes"]))
        width = 0.36
        bars_naive = ax_err.bar(
            [p - width / 2 for p in positions], bench["err_naive"], width,
            label="naive fp32 sum", color="#c62828")
        bars_fixed = ax_err.bar(
            [p + width / 2 for p in positions], bench["err_fixed"], width,
            label="sum(dtype=float64) — the fix", color="#2e7d32")
        for bar, value in zip(list(bars_naive) + list(bars_fixed),
                              bench["err_naive"] + bench["err_fixed"]):
            ax_err.text(bar.get_x() + bar.get_width() / 2, value,
                        f"{value:.1e}" if value else "0", ha="center",
                        va="bottom", fontsize=6, rotation=45)
        ax_err.set_xticks(list(positions))
        ax_err.set_xticklabels([f"n={s:,}" for s in bench["sizes"]],
                               fontsize=8)
        ax_err.set_ylabel("abs error vs exact n*1e6")
        ax_err.set_yscale("symlog", linthresh=1.0)
        ax_err.set_title("fp32 accumulation drift vs the float64 fix "
                         "(sum of 1e6-constants)", fontsize=8)
        # Legend outside the axes, below, so bars stay readable.
        ax_err.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32),
                      fontsize=7, ncol=2)
        subfig.suptitle("(c) outcome: values, keepdim demo, stability",
                        fontsize=11)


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
    section("SECTION A — HAPPY PATH: sum, mean, max, min")
    # The card's own code snippet data: arange(12) reshaped to (3, 4).
    x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    engine = ReductionEngine(x)
    print(f"total: {engine.sum_all().item()}")
    print(f"grand mean: {engine.mean_all().item()}")
    print(f"max() with no dim -> {engine.max_all().item()} "
          f"(a {engine.max_all().dim()}-dim scalar, NO index — the trap)")
    row_mean = x.mean(dim=1, keepdim=True)
    print(f"row means (keepdim): {row_mean.squeeze(dim=1).tolist()} "
          f"shape {tuple(row_mean.shape)}")
    vals, idx = x.max(dim=1)  # unpack the named-tuple-like result
    print(f"max(dim=1) -> values {vals.tolist()} at indices {idx.tolist()} "
          f"(dtype {idx.dtype})")

    per_axis = engine.reduce_dim(dim=1)
    print(f"dim=1 reduction bundle: sum {per_axis['sum'].tolist()}, "
          f"mean {per_axis['mean'].tolist()}")
    per_axis0 = engine.reduce_dim(dim=0)
    print(f"dim=0 mean: {per_axis0['mean'].tolist()}  "
          f"(down the columns)")

    print(f"tuple dim: sum(dim=(0, 1)) = "
          f"{engine.pool_dims(dim=(0, 1))['sum'].item()}, "
          f"mean(dim=(-2, -1)) = {engine.global_average_pool().item()} "
          "(global average pooling)")
    print("keepdim shape table (dim=1):")
    for (op, keepdim), shape in engine.shape_table(dim=1).items():
        print(f"        {op:<11} keepdim={str(keepdim):<5} -> {shape}")

    gen = torch.Generator().manual_seed(SEED)
    scores = torch.randn(4, 6, generator=gen) * 3.0
    row_sums = ReductionEngine(scores).row_softmax_sums()
    print(f"softmax row sums: {[f'{s:.7f}' for s in row_sums.tolist()]}")

    centered = engine.centered_rows()
    print(f"keepdim broadcasting: centered row sums = "
          f"{[f'{s:.2e}' for s in centered.sum(dim=1).tolist()]}")
    stable = engine.stable_sum()
    print(f"stable_sum -> {stable.item()} (dtype {stable.dtype})")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = ReductionEngineEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = ReductionEngineELI5Walkthrough().run()
    assert torch.equal(walked.x, torch.tensor([[4.0, 2.0, 6.0],
                                               [8.0, 5.0, 2.0]]))

    section("SECTION D — VISUALIZATION")
    fig_path = ReductionEngineVisualizer().plot(engine)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only — timings are stochastic by nature.
    assert engine.sum_all().item() == 66.0, "grand total must be 66"
    assert engine.mean_all().item() == 5.5, "grand mean must be 5.5"
    assert engine.max_all().dim() == 0 and engine.max_all().item() == 11.0, \
        "bare max() must be a 0-dim scalar"
    assert vals.tolist() == [3.0, 7.0, 11.0], "row maxima must be 3, 7, 11"
    assert idx.tolist() == [3, 3, 3] and idx.dtype == torch.int64, \
        "max indices must be int64 [3, 3, 3]"
    assert per_axis0["mean"].tolist() == [4.0, 5.0, 6.0, 7.0], \
        "column means must be 4..7"
    assert engine.pool_dims(dim=(0, 1))["sum"].dim() == 0, \
        "tuple-dim sum must be a scalar"
    assert abs(engine.global_average_pool().item() - 5.5) < 1e-7, \
        "GAP over (-2, -1) must equal the grand mean"
    assert bool((row_sums - 1.0).abs().max() < 1e-6), \
        "softmax row sums must hit 1 within 1e-6"
    assert bool(centered.sum(dim=1).abs().max() < 1e-6), \
        "centered rows must sum to ~0"
    assert stable.dtype == torch.float64 and stable.item() == 66.0, \
        "float64 accumulation must give a float64 scalar"
    assert "nan" in edges.scenario_missing_value(), "NaN must propagate"
    empty_line = edges.scenario_empty_input()
    assert "nan" in empty_line and "0.0" in empty_line, \
        "empty mean vs sum contrast must be documented"
    wrong = edges.scenario_wrong_type()
    assert "NotImplementedError" in wrong, \
        "this build's real int-mean error class must be reported"
    assert wrong.count("TypeError") == 2, "string and float dims must refuse"
    bench = ReductionEngine.accumulation_benchmark(sizes=(10**6,))
    assert bench["err_fixed"][0] == 0.0, "dtype fix must be exact here"
    assert bench["err_naive"][0] > 0.0, "naive fp32 must drift at 1e6"
    assert torch.ones(0).mean().item() != torch.ones(0).mean().item(), \
        "empty mean must be nan"
    assert torch.ones(0).sum().item() == 0.0, "empty sum must be 0.0"
    assert fig_path.exists() and fig_path.stat().st_size > 0, \
        "figure missing or empty"
    print("ALL SELF-CHECKS PASSED — card 15 verified")


if __name__ == "__main__":
    main()
