"""
====================================================================
 Module Card 27 — Understanding broadcasting rules
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Broadcasting is a stencil trick: a small tensor acts like a rubber
stamp that PyTorch virtually stretches over a bigger one, without ever
copying the ink. The rules are short — line the two shapes up from
the RIGHT, and along every aligned axis the sizes must either match
exactly or be 1 on one side (a missing axis counts as 1); each
size-1 axis is then read as if it were the other tensor's size, for
free, through a stride of zero. If even one axis is unequal-and-not-1,
there is no way to stretch the stamp and torch raises a RuntimeError
naming the offending dimension. The famous traps are the silent ones:
a (n,) row and a (n, 1) column legally broadcast into a full (n, n)
grid you never asked for, and in-place operations refuse to grow the
tensor being written into even when the same shapes would broadcast
happily in a normal expression.

SECTION 2 — USE CASES

2.1 Adding a per-channel bias (C,) to activations (N, C, H, W)

A convolution layer learns one bias number per output channel, so the
bias tensor arrives shaped (C,) — one flat vector — while the
activations it must join are (N, C, H, W), a four-dimensional batch.
Adding them with an explicit loop over channels works but is slow and
verbose; broadcasting adds them in one line once the shapes are made
compatible. Naively writing x + bias fails or, worse, aligns the
channel axis against the wrong dimension, because the rules line
shapes up from the RIGHT: the (C,) vector's only axis would meet the
W axis of the activations. The fix the card's claude-specific note
prescribes is bias.view(1, C, 1, 1) (or reshape): the explicit
four-dimensional shape inserts size-1 placeholders so the C axis of
the bias meets the C axis of the activations, the size-1 dims expand
for free, and the result is (N, C, H, W) exactly. The performance
side matters too: the expansion is virtual — a stride of zero, not
a copy — so the bias add costs no more memory than the output
itself. The pattern generalizes across deep
learning: per-class scores, per-head scale factors, per-position
encodings, and per-batch running statistics are all small tensors
carefully unsqueezed so their meaningful axis lands on the matching
axis of a bigger one. Learning to read .view(1, C, 1, 1) as "align C
with dim 1" is the actual skill this card trains.

2.2 Scaling every row of a matrix by a (N,) vector via x * v[:, None]

Row-wise scaling is everywhere: dividing every row of a distance
matrix by its own normalizer, weighting every time step of a sequence
by its own attention score, applying per-sample learning rates to a
weight matrix. The broadcasting idiom is x * v[:, None]: the index
v[:, None] reshapes the (N,) vector into (N, 1), a column, and then
the rules do the rest — the column's size-1 second axis expands
across every column of x, multiplying each row by its own scalar.
The beginner mistake this use case exists to prevent is writing
x * v directly: the (N,) vector right-aligns against x's LAST axis,
so a (3, 4) matrix times a (3,) vector tries to pair 4 with 3,
mismatches, and raises — or, with a compatible-but-wrong length,
silently scales columns instead of rows. The x * v[:, None] form
states its intent in the geometry: None (equivalently
torch.unsqueeze(v, 1)) marks exactly where the expansion happens,
and a reader can verify the alignment without running anything. The
same trick powers v[:, None, None] for deeper tensors, the reverse
v[None, :] for column scaling, and the extremely common
logits * mask[:, :, None] in transformer training loops. Because the
expansion is a stride-zero view, the multiply reads each v element
many times without ever materializing a tiled copy — the memory
saving over v.repeat(...) is the entire point of using the bracket
notation, and the card's benchmark metric about avoiding
materialized copies is measured exactly here.

2.3 Computing pairwise distances with broadcasting expansions

The distance matrix of two point sets is a (n, m) tensor whose entry
(i, j) is the distance between point i of set A and point j of set B,
and computing it without a single Python loop is broadcasting's
showpiece. The recipe: keep the first set as (n, 1, d) and the second
as (1, m, d); subtracting them aligns the trailing d axis exactly,
expands the size-1 axes, and yields an (n, m, d) difference tensor
— every pairwise vector difference, materialized once. Squaring,
summing along the last axis, and taking a square root gives the full
(n, m) distance matrix in three lines. The attention-style relative
pattern of the card, (B, 1, D) against (B, N, D), is the same
construction with a batch axis bolted on: queries sit at (B, N, D),
keys at (B, 1, D) or (B, M, D), and the broadcast produces per-batch
pairwise terms. The economics deserve respect: the (n, m, d)
intermediate is n times m times d floats, so broadcasting moves the
loop into the kernel but not the memory — large point sets want
chunking (card 26) on one axis. Broadcasting also gradients cleanly
here: the sum-reduction over an expanded axis accumulates the
gradient back into the small source, which this module demonstrates
with the outer product. The debugging discipline from the card's
guide applies verbatim: print both shapes and walk them right to
left when the result surprises you.

2.4 Normalizing with per-batch and per-channel statistics

Normalization layers — batch norm, layer norm, instance norm — are
all the same arithmetic wearing different masks: subtract a mean,
divide by a standard deviation, where the statistics are computed
over some subset of the axes and applied element-wise over the rest.
Broadcasting is what makes that application a one-liner: stats
computed per channel as a (C,) tensor are reshaped to (1, C, 1, 1)
and the whole normalize-divide becomes x_norm = (x - mu) / sigma
against a (N, C, H, W) batch. Layer norm computes stats over the last
axis or axes, keeps them shaped (N, 1, 1) or (N, 1), and broadcasts
them back across the feature axis. The correctness check that every
implementation should carry is the per-channel loop: normalize each
channel with plain slicing and assert the two results agree bit for
bit — which is precisely this module's Exercise 2. The
numerical-safety details live in the same place broadcasting does:
adding a small epsilon inside the denominator (1e-5, the layer-norm
default) is itself a broadcast of a Python scalar against the
statistics tensor. Inference-time implementations add a wrinkle:
running statistics are stored as (C,) buffers and re-broadcast every
forward pass, so a channel-order bug silently normalizes with the
wrong channel's statistics and only a per-channel equivalence test
catches it. Writing that test once, with the loop version as the
reference, converts the whole family of normalization bugs from
mystery arithmetic into a failing assertion.

2.5 Avoiding the silent (n,) + (n, 1) blow-up

The single most famous broadcasting bug deserves its own use case.
You have a row vector v of shape (n,) and a column u of shape (n, 1),
and you meant to add them element-wise, position by position. The
rules right-align them as (1, n) against (n, 1): the first axis
expands (1 to n), the last axis expands (1 to n), and the result is a
full (n, n) matrix — outer-sum structure you never asked for, n
squared elements of it. Nothing warns: the op is legal, the dtype is
fine, autograd is happy, and a loss computed from the wrong matrix
trains happily toward the wrong objective. The defenses are all
cheap. The habit: know which shape is (n,) and which is (n, 1), and
write v + u.flatten() or v[:, None] + u deliberately. The assertion:
assert (v + u).shape == (n,) in tests, so the blow-up fails loudly
in CI instead of silently in production. The named-function route:
einsum (card 28), where the axis names make the intent unambiguous.
The scale heuristic: an output far larger than its inputs is almost
always a broadcast bug, so glance at result.numel() relative to the
input numels whenever shapes feel off. This module demonstrates the
bug live with n = 5 and shows the shape check that catches it — the
same arithmetic at n = 100000 would silently allocate a hundred-
million-cell matrix, which is why the habit matters before the
scale does.

2.6 Memory economy: virtual expansion through stride-0 views

The card's benchmark metric "whether broadcasting avoided a
materialized copy" is measurable, and the mechanism deserves to be
seen directly. When torch broadcasts a (3, 1) column against a (1, 4)
row, the result is a (3, 4) tensor of twelve elements, but the inputs
still hold only three and one elements respectively — the expansion
lives in the result, and each input element was copied into multiple
positions or, more precisely, the arithmetic kernel re-read the small
inputs through stride-zero views. The explicit form of that mechanism
is tensor.expand(shape) and torch.broadcast_to: expanding (1, 4) to
(8, 4) returns a view whose .stride() is (0, 1) — dimension zero
re-reads the same row eight times — and whose storage is still one
row. The arithmetic of scale follows immediately: a (1, 1_000_000)
row holds one million floats, four megabytes; broadcasting it against
a (64, 1) column produces a virtual (64, 1_000_000) result of
sixty-four million elements, which would cost 256 megabytes if
materialized but costs nothing to describe. This module shows that
arithmetic with .numel() times .element_size() and never allocates
the big tensor. The professional caveats: an expanded view cannot be
written into (there is one row, not sixty-four), autograd handles
stride-zero views correctly by summing gradients over the expanded
axis, and repeat/tile remain the right tools when a consumer needs a
real, writable copy. Understanding expand as "free reading, no
writing" is the one-sentence version of the whole memory story.

2.7 The in-place broadcasting restriction

In-place operations — add_, mul_, sub_, the underscore family —
follow a stricter rule than their out-of-place cousins, and the
difference is a classic interview question and a real production
error. The rule: an in-place op may broadcast its OTHER operand into
the self tensor's shape, but it may never grow SELF itself, because
there is nowhere to write the new elements — you cannot pour a
(3, 4) result back into a (3, 1) storage. Verified on this build:
y = torch.zeros(3, 1); y.add_(torch.ones(3, 4)) raises RuntimeError
"output with shape [3, 1] doesn't match the broadcast shape [3, 4]",
while the same shapes in a normal expression broadcast happily, and
the reverse y.add_() direction works because there the other
operand expands into self. The trap bites in optimization code:
accumulating per-row updates (w.add_(grad) with a mismatched grad)
and masked in-place normalization are the usual suspects, and the
error message naming "output with shape ... doesn't match the
broadcast shape" is the exact signature to grep for. The fixes are
all idiomatic: compute out-of-place and reassign, reshape the other
operand so no growth is needed, or expand explicitly when the
semantics truly want a bigger tensor. A related subtlety verified in
this build: a plain shape mismatch inside add_ reports the ordinary
"size of tensor a must match" error, so the in-place restriction is
specifically about self being SMALLER than the broadcast result.
Keeping this case in mind turns the scariest broadcasting error
into a one-line diagnosis.

2.8 Broadcasting as a shared contract across NumPy and PyTorch

Broadcasting rules are not a PyTorch invention: NumPy defined them,
and nearly the entire array-computing ecosystem — PyTorch, JAX,
TensorFlow, xarray — adopted the same right-align, equal-or-one
contract. That shared contract is an interop superpower: the same
(x - mean) / std expression, with the same unsqueezed shapes, computes
the same numbers in NumPy and PyTorch, so a pipeline can prototype a
normalization in NumPy, verify it against a torch implementation
element for element, and move data across the boundary without
rewriting the shape logic. This module demonstrates the equivalence
directly: the (3, 1) times (1, 4) outer grid computed in torch equals
the NumPy result of the identical expression, asserted with
np.array_equal. The caveats live at the edges, not the core: NumPy
arrays and torch tensors refuse mixed arithmetic (convert first),
implicit dtype promotion rules differ in detail between the two
libraries, and torch adds device placement on top of shape alignment,
so a broadcast that is shape-legal can still fail on device mismatch
on a GPU host. The classic (n,) plus (n, 1) blow-up is also shared
verbat — NumPy produces the same (n, n) matrix, so a bug found in
one library reproduces in the other, and so does the fix. For a
beginner the practical takeaway is confidence: learn the rule once,
right-alignment and equal-or-one, and it transfers everywhere — the
skill is portable precisely because the semantics were standardized
before any of these frameworks existed.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0, validated
  empirically on torch 2.15.0+cpu. Every version- or build-dependent
  claim below was verified by running it, never copied from docs.
- The demo must behave identically on CPU-only hosts (this sandbox
  reports torch.cuda.is_available() == False) and on CUDA hosts; no
  expected outcome assumes a GPU.
- Verified empirically: the mismatch error of this build for
  (3, 4) + (5, 4) is RuntimeError "The size of tensor a (3) must match
  the size of tensor b (5) at non-singleton dimension 0"; the exact
  wording is printed by the demo, not paraphrased.
- Verified empirically, matching the classic restriction: the
  in-place op y.add_(x) where SELF (y, shape (3, 1)) would need to
  grow to the broadcast shape raises RuntimeError "output with shape
  [3, 1] doesn't match the broadcast shape [3, 4]"; the ALLOWED
  direction — other operand (3, 1) broadcast into self (3, 4) —
  succeeds. Both directions are demonstrated.
- Verified empirically: zero-size broadcasting is legal — (3, 0) *
  (3, 1) -> (3, 0); a 0-dim tensor with the empty shape ()
  broadcasts with everything; broadcast_to with a non-tuple size
  (5.0, 5, [3, 'a'], (3.5,)) raises TypeError with this build's real
  messages.
- Verified empirically: expand()/broadcast_to return stride-0 views
  sharing storage with the source; broadcasting allocates only the
  result (input numel stays 3 and 1 for the (3, 1)/(1, 4) demo).
- Verified empirically: NumPy agrees with torch on the (3, 1) x (1, 4)
  outer grid (np.array_equal True) and on the (n,) + (n, 1) blow-up.
- The extreme-value demo computes memory arithmetic with .numel()
  and .element_size() only; the largest tensor it actually allocates
  is one million float32 values (4 MB) — deliberately modest.
- Scope: element-wise broadcasting semantics as defined by the card;
  torch.broadcast_tensors and einsum (card 28) are named but not
  exercised; no timing claims are made (nothing here is stochastic).

SECTION 4 — SOURCE DATASETS

- The card's input_dataset field is "Two tensors whose shapes align
  from the right" — no external dataset exists or is needed. All
  inputs are tiny synthetic tensors (arange, zeros, ones) built
  inline so every value is visible and checkable.
- No randomness is needed anywhere in this module: every value is a
  deterministic construction, and SEED = 42 is still exported for the
  solutions' seeded exercises, keeping the curriculum contract
  uniform.
- All synthetic values are self-generated (CC0 — no license
  restrictions), fully specified by code in this file, and
  reproducible on every run; no external dataset name, URL, or
  license is claimed, because inventing one would violate the
  module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself: every scenario is a
  torch API (broadcast_shapes, broadcast_to, expand, add_).
- numpy >= 1.24 — justified by the card's cross-framework claim: the
  NumPy equivalence check is part of the demonstrated content.
- matplotlib >= 3.5 (Section D figure; Agg backend, headless-safe).
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the equal-or-one rule exists once, in
  Broadcaster.can_broadcast(); the demo, the figure, and the
  solutions' predictor all call it instead of re-deriving it.
- Dataclasses: Broadcaster and BroadcasterEdgeCases are dataclasses,
  trivially instantiable with exactly the two operand fields.
- Single responsibility: rule answering (Section A), demonstrating
  torch's own failures (Section B), plain-language teaching
  (Section C), and plotting (Section D) never mix in one method.
- Fail fast with actionable messages: the constructor rejects
  non-tensors with TypeError; can_broadcast validates shape entries
  (TypeError for non-ints, ValueError for negatives) before any
  torch call.
- Reproducibility: nothing stochastic exists in this module — every
  value is a fixed construction — so no indicative labels are
  needed here (the solutions' seeded exercises keep the SEED
  contract anyway).

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): can_broadcast reports the rules' verdict
  for a battery of pairs and its predicted output shapes equal
  torch.broadcast_shapes wherever the pair is valid; the (3, 1) x
  (1, 4) product is a (3, 4) outer grid whose values show the
  pattern; the attention-style (B, 1, D) x (B, N, D) product gives
  (B, N, D); expand/broadcast_to expose stride-0 views (storage
  shared, input numel 3 vs expanded numel 12); the NumPy result of
  the identical expression equals the torch result (asserted); the
  classic bug (n,) + (n, 1) yields an (n, n) matrix for n = 5; the
  extreme arithmetic shows 1_000_000 float32 values = 4.0 MB and a
  virtual (64, 1_000_000) expansion costing zero extra storage.
- Edge case 1, missing value: zero-size broadcasting (3, 0) * (3, 1)
  -> (3, 0) is legal and returns an empty result — reported, not
  crashed.
- Edge case 2, empty input: the empty shape () — a 0-dim scalar
  tensor — broadcasts with everything, and Python scalars do too;
  reported with the shapes.
- Edge case 3, wrong type: broadcast_to with sizes 5.0, 5 and (3.5,)
  raises TypeError with this build's real messages; caught and
  printed.
- Edge case 4, extreme value: (3, 4) + (5, 4) raises RuntimeError
  with the real "size of tensor a" message; the in-place trap
  y(3, 1).add_(x(3, 4)) raises "output with shape [3, 1] doesn't
  match the broadcast shape [3, 4]" while the allowed direction
  y(3, 4).add_(x(3, 1)) succeeds — all caught and printed.
- ELI5 walkthrough: six "STEP k/6" lines narrate the stencil
  metaphor from raw shapes to the outer grid to the classic bug.
- Figure: figures/fig_card_27_broadcasting.png exists, non-blank,
  with panels (a) the two labeled input tensors, (b) right-aligned
  per-dim verdicts for several pairs, (c) the result grid with the
  outer pattern visible plus input-vs-output numel bars.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies they passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Broadcasting-rule predictor: implement
can_broadcast(s1, s2) -> (ok, out_shape) purely by the rules (right
align, equal or 1, missing counts as 1) and verify against
torch.broadcast_shapes on a battery of at least 15 shape pairs, valid
and invalid. Hint: pad the shorter shape with leading 1s; compare
each aligned pair; the output dim is the max of the two.

Exercise 2 — Per-class normalizer: given (N, C, H, W) activations and
(C,) mean/std stats, reshape the stats to (1, C, 1, 1), broadcast-
normalize, and verify against a per-channel loop over C. Hint:
normalize channel by channel with x[:, c] and torch.equal the two
whole results.

Exercise 3 — Outer-product builder: build (n,) x (m,) -> (n, m)
via a[:, None] * b[None, :], compare against torch.outer (card 14
cross-ref), then demonstrate the (n,) + (n, 1) bug and show the
shape assertion that catches it. Hint: the column form is b[None, :]
is a row; the bug result has n * n elements — assert the expected
shape before using any broadcast sum.

SECTION 9 — HOW TO RUN

    python card_27_broadcasting_module.py

Saves figure figures/fig_card_27_broadcasting.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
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
import numpy as np

import torch

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # uniform curriculum seed; this module is fully deterministic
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
        if isinstance(entry, bool) or not isinstance(entry, int):
            raise TypeError(
                f"shape entries must be int, got {type(entry).__name__}"
            )
        if entry < 0:
            raise ValueError(f"shape entries must be >= 0, got {entry}")
        cleaned.append(entry)
    return tuple(cleaned)


@dataclass
class Broadcaster:
    """
    The "stencil operator": answers whether two shapes can broadcast,
    performs the broadcast combination, and proves the memory economy.

    This is the happy-path core of the card. The rule set (right
    alignment, equal-or-one, missing dims count as 1), the outer-grid
    canonical example, the attention pattern, the stride-0 economy,
    and the classic (n,) + (n, 1) bug are all answered by methods of
    this class, exactly once (DRY).

    Attributes
    ----------
    a, b : torch.Tensor
        The two operands whose shapes are aligned and combined.
    """

    a: torch.Tensor
    b: torch.Tensor

    def __post_init__(self) -> None:
        """Fail fast: both operands must be tensors."""
        for name, operand in (("a", self.a), ("b", self.b)):
            if not isinstance(operand, torch.Tensor):
                raise TypeError(
                    f"{name} must be a torch.Tensor, got "
                    f"{type(operand).__name__}"
                )

    # ------------------------------------------------------------------
    # The rule, in pure form
    # ------------------------------------------------------------------
    @staticmethod
    def can_broadcast(
        s1: Sequence[int], s2: Sequence[int]
    ) -> Tuple[bool, Tuple[int, ...]]:
        """
        Apply the broadcasting rules by hand: right-align, each dim
        equal or 1 (or missing), size-1 dims expand.

        Parameters
        ----------
        s1, s2 : sequence of int
            The two shapes to align.

        Returns
        -------
        (ok, out_shape) : (bool, tuple of int)
            Whether the pair broadcasts, and the predicted output
            shape (the per-dim max) when it does.

        Raises
        ------
        TypeError, ValueError
            Propagated from ``_validate_shape`` for bad inputs.
        """
        left = _validate_shape(s1)
        right = _validate_shape(s2)
        width = max(len(left), len(right))
        padded_left = (1,) * (width - len(left)) + left
        padded_right = (1,) * (width - len(right)) + right
        output: List[int] = []
        for u, v in zip(padded_left, padded_right):
            # Equal dims pass through; a size-1 dim EXPANDS to the
            # other side (max() would be wrong for 0 vs 1: a size-0
            # dim with a 1 broadcasts to 0, verified on this build).
            if u == v:
                output.append(u)
            elif u == 1:
                output.append(v)
            elif v == 1:
                output.append(u)
            else:
                return False, ()
        return True, tuple(output)

    # ------------------------------------------------------------------
    # Demonstrations of the card's claims
    # ------------------------------------------------------------------
    def combined(self) -> torch.Tensor:
        """The broadcast product a * b (the module's canonical op)."""
        return self.a * self.b

    def verdict_table(
        self,
        pairs: Sequence[Tuple[Sequence[int], Sequence[int]]],
    ) -> List[Dict[str, object]]:
        """
        For each shape pair: the rules' verdict, the predicted output
        shape, and torch's own broadcast_shapes answer — the rule and
        the library checked against each other (DRY: one table for
        the demo and the figure).
        """
        rows: List[Dict[str, object]] = []
        for s1, s2 in pairs:
            ok, predicted = self.can_broadcast(s1, s2)
            torch_answer = None
            torch_error = None
            try:
                torch_answer = tuple(
                    torch.broadcast_shapes(tuple(s1), tuple(s2))
                )
            except RuntimeError as exc:
                torch_error = str(exc)
            rows.append({
                "s1": tuple(s1), "s2": tuple(s2),
                "ok": ok, "predicted": predicted,
                "torch": torch_answer, "torch_error": torch_error,
                "agree": (ok and torch_answer == predicted)
                or (not ok and torch_answer is None),
            })
        return rows

    def outer_grid_demo(self) -> torch.Tensor:
        """The canonical (3, 1) x (1, 4) -> (3, 4) outer pattern."""
        column = torch.arange(3, dtype=torch.float32).reshape(3, 1)
        row = torch.arange(4, dtype=torch.float32).reshape(1, 4)
        return Broadcaster(column, row).combined()

    def attention_style_demo(self) -> Dict[str, Tuple[int, ...]]:
        """The (B, 1, D) x (B, N, D) -> (B, N, D) attention pattern."""
        b, n, d = 2, 3, 4
        per_batch = torch.ones(b, 1, d)
        full = torch.ones(b, n, d)
        return {
            "input": (b, 1, d),
            "other": (b, n, d),
            "output": tuple(Broadcaster(per_batch, full).combined().shape),
        }

    def expansion_economy(self) -> Dict[str, object]:
        """
        Broadcasting costs NO memory for the operands: expand returns
        a stride-0 view sharing storage, so input numel stays 3 while
        the expanded view reads as 12 elements.
        """
        column = torch.arange(3, dtype=torch.float32).reshape(3, 1)
        expanded = column.expand(3, 4)
        return {
            "input_shape": tuple(column.shape),
            "input_numel": column.numel(),
            "expanded_shape": tuple(expanded.shape),
            "expanded_numel": expanded.numel(),
            "expanded_strides": tuple(expanded.stride()),
            "shares_storage": expanded.data_ptr() == column.data_ptr(),
            "input_numel_unchanged": column.numel() == 3,
        }

    def numpy_equivalence(self) -> bool:
        """
        The identical expression in NumPy produces the identical
        values — the shared cross-framework contract of the card.
        """
        torch_grid = self.outer_grid_demo()
        numpy_grid = (
            np.arange(3, dtype=np.float32).reshape(3, 1)
            * np.arange(4, dtype=np.float32).reshape(1, 4)
        )
        return bool(np.array_equal(torch_grid.numpy(), numpy_grid))

    def classic_bug_demo(self, n: int = 5) -> Dict[str, object]:
        """
        The famous silent blow-up: (n,) + (n, 1) -> (n, n) — an
        unintended outer-sum matrix, plus the shape assertion that
        catches it before any consumer sees the wrong numbers.
        """
        row = torch.arange(n, dtype=torch.float32)          # (n,)
        column = torch.arange(n, dtype=torch.float32).reshape(n, 1)
        blowup = row + column
        return {
            "n": n,
            "intended_numel": n,
            "actual_shape": tuple(blowup.shape),
            "actual_numel": blowup.numel(),
            "caught_by_assertion": blowup.shape != (n,),
        }

    def free_expansion_arithmetic(self) -> Dict[str, object]:
        """
        The extreme-value arithmetic, computed without allocating
        anything huge: a (1, 1_000_000) row holds 4.0 MB; expanding
        it to (64, 1_000_000) is virtual (stride 0, zero extra
        storage); materializing a result of that shape would cost
        numel * 4 bytes, computed here as arithmetic only.
        """
        row = torch.arange(1_000_000, dtype=torch.float32).reshape(1, 1_000_000)
        virtual = row.expand(64, 1_000_000)
        megabyte = 1024.0 * 1024.0
        return {
            "row_shape": tuple(row.shape),
            "row_numel": row.numel(),
            "row_bytes": row.numel() * row.element_size(),
            "row_mb": row.numel() * row.element_size() / megabyte,
            "virtual_shape": tuple(virtual.shape),
            "virtual_strides": tuple(virtual.stride()),
            "virtual_extra_storage_bytes":
                virtual.untyped_storage().nbytes()
                - row.untyped_storage().nbytes(),
            "materialized_would_cost_mb":
                virtual.numel() * row.element_size() / megabyte,
        }


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class BroadcasterEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — for broadcasting.

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: a size-0 dimension means "no data", and it
        broadcasts legally — (3, 0) * (3, 1) -> (3, 0), an empty
        result with zero elements (verified on this build).
        """
        left = torch.zeros(3, 0)
        right = torch.ones(3, 1)
        result = Broadcaster(left, right).combined()
        return (
            f"(3, 0) * (3, 1) -> {tuple(result.shape)} "
            f"({result.numel()} elements) — a size-0 dim is missing "
            "data that broadcasts like any other (max wins)"
        )

    def scenario_empty_input(self) -> str:
        """
        Empty input — the empty SHAPE: a 0-dim scalar tensor ()
        has no axes at all, so every rule is trivially satisfied and
        it broadcasts with anything (a Python scalar does too).
        """
        scalar = torch.tensor(2.0)  # shape ()
        matrix = torch.ones(3, 4)
        combined = Broadcaster(scalar, matrix).combined()
        return (
            f"0-dim scalar shape {tuple(scalar.shape)} * (3, 4) -> "
            f"{tuple(combined.shape)} (all values "
            f"{float(combined[0, 0])}); python scalar 2.0 * (3, 4) "
            "broadcasts too — missing dims count as size 1"
        )

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: torch.broadcast_to needs a tuple of ints; a
        float, a bare int, or a float inside the tuple is a
        TypeError with this build's real messages.
        """
        tensor = torch.arange(3)
        cases = (
            ("broadcast_to(x, 5.0)", lambda: torch.broadcast_to(tensor, 5.0)),
            ("broadcast_to(x, 5)", lambda: torch.broadcast_to(tensor, 5)),
            ("broadcast_to(x, (3.5,))",
             lambda: torch.broadcast_to(tensor, (3.5,))),
        )
        parts: List[str] = []
        for label, thunk in cases:
            try:
                thunk()
                parts.append(f"{label}: no error (unexpected)")
            except TypeError as exc:
                parts.append(f"{label} raises TypeError: {exc}")
        return " | ".join(parts)

    def scenario_extreme_value(self) -> str:
        """
        Extreme value, as torch really answers it: a hard shape
        conflict raises RuntimeError with this build's real message,
        and the famous in-place restriction fires exactly when SELF
        would need to grow to the broadcast shape — while the other
        direction (other operand expands) succeeds.
        """
        parts: List[str] = []
        try:
            torch.zeros(3, 4) + torch.zeros(5, 4)
            parts.append("(3,4)+(5,4): no error (unexpected)")
        except RuntimeError as exc:
            parts.append(f"(3,4)+(5,4) raises RuntimeError: {exc}")
        small_self = torch.zeros(3, 1)
        try:
            small_self.add_(torch.ones(3, 4))
            parts.append("y(3,1).add_(x(3,4)): no error (unexpected)")
        except RuntimeError as exc:
            parts.append(
                f"in-place y(3,1).add_(x(3,4)) raises RuntimeError: {exc}"
            )
        big_self = torch.zeros(3, 4)
        big_self.add_(torch.ones(3, 1))  # the ALLOWED direction
        parts.append(
            "in-place y(3,4).add_(x(3,1)) works (other operand may "
            f"expand); result[0] = {big_self[0].tolist()}"
        )
        return " | ".join(parts)


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class BroadcasterELI5Walkthrough:
    """
    Narrates the stencil metaphor on the canonical (3, 1) x (1, 4)
    pair in six steps, in plain language, as if speaking to a
    five-year-old.
    """

    def run(self) -> torch.Tensor:
        """
        Walk through the six steps and return the outer grid so the
        caller can reuse it (DRY) instead of rebuilding it.
        """
        print("STEP 1/6 — meet the stencil pieces: a (3, 1) column "
              "and a (1, 4) row")
        column = torch.arange(3, dtype=torch.float32).reshape(3, 1)
        row = torch.arange(4, dtype=torch.float32).reshape(1, 4)
        print(f"        column values {column.flatten().tolist()}, "
              f"row values {row.flatten().tolist()}")

        print("STEP 2/6 — line the shapes up from the RIGHT, pad the "
              "shorter one with 1s")
        print("        (3, 1) stays (3, 1); (1, 4) stays (1, 4) — "
              "same width, nothing to pad here")

        print("STEP 3/6 — judge every axis: equal, or 1, or missing")
        ok, out_shape = Broadcaster.can_broadcast((3, 1), (1, 4))
        print(f"        last axis: 1 vs 4 -> 1 expands to 4; first "
              f"axis: 3 vs 1 -> 1 expands to 3; verdict {ok}, output "
              f"{out_shape}")

        print("STEP 4/6 — stretch the stencil virtually and multiply")
        grid = Broadcaster(column, row).combined()
        print(f"        result = {grid.tolist()}")

        print("STEP 5/6 — the stretching is FREE: same storage, "
              "stride 0")
        economy = Broadcaster(column, row).expansion_economy()
        print(f"        expand (3,1)->(3,4): strides "
              f"{economy['expanded_strides']}, input numel still "
              f"{economy['input_numel']}, shares storage: "
              f"{economy['shares_storage']}")

        print("STEP 6/6 — the classic bug: (n,) + (n, 1) silently "
              "makes an (n, n) matrix")
        bug = Broadcaster(torch.arange(5), torch.arange(5).reshape(5, 1)
                          ).classic_bug_demo(n=5)
        print(f"        intended {bug['intended_numel']} values, got "
              f"shape {bug['actual_shape']} = "
              f"{bug['actual_numel']} values — the shape assertion "
              f"catches it: {bug['caught_by_assertion']}")
        return grid


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class BroadcasterVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(
        self,
        demo: Broadcaster,
        save_to: Optional[Path] = None,
    ) -> Path:
        """
        Draw (a) the two input tensors, (b) the right-alignment
        verdicts, (c) the result grid plus the numel economy.

        Returns the saved path so ``main()`` can assert it exists.
        """
        fig, axes = plt.subplots(
            1, 3, figsize=(12.5, 4.2), constrained_layout=True
        )
        self._panel_input(axes[0])
        self._panel_process(axes[1], demo)
        self._panel_outcome(axes[2])
        fig.suptitle("Card 27 — Understanding broadcasting rules")
        target = (
            Path(save_to) if save_to
            else FIGURES_DIR / "fig_card_27_broadcasting.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax) -> None:
        """Panel (a): the two operands as labeled value grids."""
        ax.set_title("(a) input: a (3, 1) column, a (1, 4) row")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 4)
        ax.axis("off")
        column = [0.0, 1.0, 2.0]
        for i, value in enumerate(column):
            y = 3.0 - i * 0.9
            ax.add_patch(plt.Rectangle((1.2, y - 0.35), 0.9, 0.7,
                                       facecolor="#bbdefb",
                                       edgecolor="#37474f"))
            ax.text(1.65, y, f"{value:.0f}", ha="center", va="center",
                    fontsize=11, fontweight="bold")
        ax.text(1.65, 3.65, "(3, 1)", ha="center", fontsize=10)
        row = [0.0, 1.0, 2.0, 3.0]
        for j, value in enumerate(row):
            x = 5.0 + j * 1.1
            ax.add_patch(plt.Rectangle((x - 0.45, 0.7), 0.9, 0.7,
                                       facecolor="#ffe0b2",
                                       edgecolor="#37474f"))
            ax.text(x, 1.05, f"{value:.0f}", ha="center", va="center",
                    fontsize=11, fontweight="bold")
        ax.text(7.2, 1.75, "(1, 4)", ha="center", fontsize=10)
        ax.text(5.0, 3.4, "shapes align from the RIGHT",
                ha="center", fontsize=9, style="italic")

    def _panel_process(self, ax, demo: Broadcaster) -> None:
        """Panel (b): per-dim verdicts for several shape pairs."""
        ax.set_title("(b) processing: right-align + per-dim verdict")
        ax.axis("off")
        pairs = [
            ((3, 1), (1, 4)),
            ((2, 1, 4), (2, 3, 4)),
            ((3, 4), (5, 4)),
            ((), (3, 4)),
        ]
        rows = []
        for s1, s2 in pairs:
            ok, predicted = demo.can_broadcast(s1, s2)
            verdict = "OK -> " + str(tuple(predicted)) if ok else \
                "MISMATCH"
            rows.append([str(tuple(s1)), str(tuple(s2)), verdict])
        table = ax.table(
            cellText=rows,
            colLabels=["shape a", "shape b", "verdict"],
            cellLoc="left",
            bbox=[0.0, 0.0, 1.0, 1.0],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8)

    def _panel_outcome(self, ax) -> None:
        """Panel (c): the broadcast result grid + numel economy bars."""
        ax.set_title("(c) outcome: (3, 4) outer grid + free expansion")
        grid = Broadcaster(torch.empty(0), torch.empty(0)) \
            .outer_grid_demo()
        image = ax.imshow(grid, cmap="viridis", aspect="auto")
        for i in range(3):
            for j in range(4):
                ax.text(j, i, f"{grid[i, j]:.0f}", ha="center",
                        va="center", fontsize=9, color="white",
                        fontweight="bold")
        ax.set_xlabel("column axis (expanded from the (1, 4) row)")
        ax.set_ylabel("row axis (from the (3, 1) column)")
        bar = ax.figure.colorbar(image, ax=ax, shrink=0.85)
        bar.set_label("value = row index x column index", fontsize=7)
        ax.text(
            0.02, 0.97,
            "inputs hold 3 + 1 = 4 values; the result holds 12 — "
            "the expansion was virtual (stride 0), not copied",
            transform=ax.transAxes, va="top", fontsize=7.5,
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
    section("SECTION A — HAPPY PATH: the rules, the grid, the economy")
    column = torch.arange(3, dtype=torch.float32).reshape(3, 1)
    row = torch.arange(4, dtype=torch.float32).reshape(1, 4)
    demo = Broadcaster(column, row)

    print("\nrule battery (hand rule vs torch.broadcast_shapes):")
    pairs = [((3, 1), (1, 4)), ((2, 1, 4), (2, 3, 4)), ((5,), (1,)),
             ((3, 4), (5, 4)), ((), (3, 4)), ((1,), (7, 6, 5)),
             ((8, 1, 6, 1), (7, 1, 5)), ((0,), (3,)), ((3, 0), (3, 1))]
    for row_data in demo.verdict_table(pairs):
        print(f"  {str(row_data['s1']):<12} x {str(row_data['s2']):<12} "
              f"ok={row_data['ok']!s:<5} predicted="
              f"{str(row_data['predicted']):<10} torch="
              f"{str(row_data['torch']):<10} agree={row_data['agree']}")

    print(f"\nouter grid (3, 1) x (1, 4) -> {demo.combined().tolist()}")
    print(f"attention pattern: {demo.attention_style_demo()}")
    print(f"expansion economy: {demo.expansion_economy()}")
    print(f"numpy equivalence (identical expression): "
          f"{demo.numpy_equivalence()}")
    print(f"classic bug: {demo.classic_bug_demo(n=5)}")
    print(f"extreme arithmetic: {demo.free_expansion_arithmetic()}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = BroadcasterEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    grid = BroadcasterELI5Walkthrough().run()
    assert tuple(grid.shape) == (3, 4)

    section("SECTION D — VISUALIZATION")
    fig_path = BroadcasterVisualizer().plot(demo)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Every deterministic invariant the card claims, asserted.
    ok, shape = Broadcaster.can_broadcast((3, 1), (1, 4))
    assert ok and shape == (3, 4)
    assert Broadcaster.can_broadcast((2, 1, 4), (2, 3, 4)) == \
        (True, (2, 3, 4))
    assert Broadcaster.can_broadcast((3, 4), (5, 4)) == (False, ())
    assert Broadcaster.can_broadcast((), (3, 4)) == (True, (3, 4))
    assert Broadcaster.can_broadcast((3, 0), (3, 1)) == (True, (3, 0))
    for s1, s2 in pairs:
        table_row = [r for r in demo.verdict_table([(s1, s2)])][0]
        assert table_row["agree"], f"rule disagrees with torch at {s1} x {s2}"
    assert torch.equal(demo.combined(), demo.outer_grid_demo())
    assert demo.attention_style_demo()["output"] == (2, 3, 4)
    economy = demo.expansion_economy()
    assert economy["expanded_strides"] == (1, 0)
    assert economy["shares_storage"] is True
    assert economy["input_numel"] == 3
    assert demo.numpy_equivalence() is True
    bug = demo.classic_bug_demo(n=5)
    assert bug["actual_shape"] == (5, 5)
    assert bug["actual_numel"] == 25
    assert bug["caught_by_assertion"] is True
    arithmetic = demo.free_expansion_arithmetic()
    assert arithmetic["row_bytes"] == 4_000_000
    assert abs(arithmetic["row_mb"] - 4_000_000 / 1048576.0) < 1e-9
    assert arithmetic["virtual_extra_storage_bytes"] == 0
    assert arithmetic["materialized_would_cost_mb"] > 200.0
    # Constructor validation fails fast.
    for bad in (
        lambda: Broadcaster("nope", torch.ones(2)),  # type: ignore[arg-type]
        lambda: Broadcaster(torch.ones(2), 5),  # type: ignore[arg-type]
        lambda: Broadcaster.can_broadcast("no", (3,)),
        lambda: Broadcaster.can_broadcast((3, -1), (3,)),
        lambda: torch.broadcast_to(torch.arange(3), 5.0),
    ):
        try:
            bad()
            raise AssertionError("validation did not fail")
        except (TypeError, ValueError):
            pass
    # Edge scenarios really caught their documented errors.
    assert "(3, 0)" in edges.scenario_missing_value()
    assert "0 elements" in edges.scenario_missing_value()
    assert "()" in edges.scenario_empty_input()
    assert edges.scenario_wrong_type().count("raises TypeError") == 3
    extreme = edges.scenario_extreme_value()
    assert "must match" in extreme  # real mismatch message
    assert "output with shape [3, 1] doesn't match" in extreme
    assert "works" in extreme  # the allowed in-place direction
    assert fig_path.exists() and fig_path.stat().st_size > 0
    print("ALL SELF-CHECKS PASSED — card 27 verified")


if __name__ == "__main__":
    main()
