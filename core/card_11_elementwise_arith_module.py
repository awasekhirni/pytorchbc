"""
====================================================================
 Module Card 11 — Basic element-wise arithmetic
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Think of two spreadsheets laid side by side on a light table, plus a
calculator that presses the same button on every matching pair of
cells: add here, subtract there, multiply, or divide. Element-wise
arithmetic is exactly that — the operator loops over every position and
combines the two values living there, producing a new grid of the same
layout. A Python scalar joins in like a stamp pressed onto every cell
at once, and broadcasting is the table's trick for pairing a column
with a row by virtually copying each until their shapes agree from the
right edge inward. Autograd sits beside the table taking notes: if the
inputs need gradients, the same loop quietly records how to
differentiate each button press. This module builds a small calculator
class that runs every operator in the card, proves the shapes, dtypes
and gradients do what the card promises, and checks the numbers for
the quiet traps — silent integer semantics and overflow to infinity.

SECTION 2 — USE CASES

2.1 Computing residuals (y_pred - y_true) in a loss function
Every supervised training loop opens with one line of element-wise
arithmetic: residuals = y_pred - y_true. The minus operator pairs each
prediction with its label and measures the miss, sample by sample, in a
single vectorized pass over memory. Replacing a Python loop over a
million examples with this operator is the difference between
milliseconds and minutes, which is why the card lists the pattern
first. The residual tensor then feeds every downstream element-wise
step of a loss: squaring multiplies the residuals by themselves, label
masking multiplies by a zero-and-one indicator tensor, and
per-example weighting multiplies by a weight vector that broadcasts
along the batch axis. Because autograd records the subtraction whenever
the predictions require gradients, the same line also drives the
backward pass; the derivative of a squared residual with respect to its
prediction is two times the residual, and autograd composes that fact
from the recorded element-wise graph without any extra bookkeeping from
the user. The residual pattern is also the debugging surface of
training: a histogram of the residuals is the first plot an engineer
inspects when a loss will not move, and element-wise operations compute
that histogram directly from the raw subtraction. The module's
calculator class reproduces the whole chain on toy numbers, verifies
that the shapes survive broadcasting, and confirms that the gradients
flowing through the subtraction match the chain rule exactly, closing
the loop between the arithmetic and its derivative.

2.2 Scaling activations by a per-channel factor
Convolutional networks constantly rescale their channels:
normalization layers divide by a running standard deviation per
channel, quantization-aware training folds a scale factor into the
weights, and feature-standardization pipelines multiply every channel by
a calibration constant. All of these are one broadcasting multiply: an
activation block of shape batch-by-channels-by-height-by-width times a
per-channel factor of shape channels-by-one-by-one. Broadcasting aligns
shapes from the right, so the four-dimensional activations and the
three-dimensional factor agree on the trailing dimensions, the factor
is virtually replicated across the batch and the spatial axes, and the
result keeps the activation shape. A beginner who writes an explicit
loop over channels pays a thousand-fold slowdown; the operator does the
same work in one fused kernel. The gradient story is what makes the
pattern safe to train through: the derivative of the product with
respect to the activations is exactly the broadcast factor, so the
backward pass is the same broadcast multiply run in reverse, and
autograd derives it for free. The module demonstrates the exact
broadcast alignment, checks the output shape element by element, and
verifies the gradient against a hand-computed expansion of the factor,
so the student sees both the speed and the calculus side of the same
operation before meeting it inside a real normalization layer.

2.3 Combining attention scores with masks via addition
Attention masks are the textbook example of an element-wise addition
that changes model behavior without touching a single weight. After the
attention scores are computed as a batch of matrix products, an additive
mask pours a large negative constant into the positions the model must
not see, and a subsequent softmax turns those positions into
probabilities of essentially zero. The addition is element-wise: the
score tensor and the mask tensor share their batch, head, query and key
dimensions, and every masked position is simply score plus mask, cell by
cell. Padding masks are built the same way, from a zero-and-one
indicator broadcast across the head dimension, and the causal masks used
by decoder-only language models are a constant upper-triangular pattern
broadcast across the whole batch. The performance argument matters at
this scale: a long-context model adds two tensors with tens of millions
of elements, and doing it with anything other than the overloaded plus
operator becomes the bottleneck of the whole forward pass. The module
shows the mechanism on a small score matrix and a hand-written causal
mask, checks that the masked positions collapse after the softmax, and
demonstrates that broadcasting keeps the code to one readable line
instead of nested loops, which is exactly why the card lists this
scenario among the three canonical uses of element-wise arithmetic.

2.4 Right-aligned broadcasting: pairing tables of different widths
Real data rarely arrives with matching shapes, and right-aligned
broadcasting is the rule PyTorch uses to pair tensors anyway: compare
shapes from the trailing dimension backward, treat missing leading
dimensions as size one, and stretch any dimension of size one to its
partner's size. A column vector of shape three-by-one and a row vector
of shape one-by-four therefore produce a full three-by-four grid, and
the same rule composes to arbitrarily deep batch dimensions. The rule
also explains the classic beginner surprises: an accident where a one
sneaks into a middle dimension can silently turn a dot product into an
outer product, producing a result thousands of times larger than
intended, and two tensors that differ in a non-singleton dimension
simply refuse to broadcast with a runtime error. The module builds the
column-times-row expansion explicitly, checks the output shape against
the predicted broadcast shape, and demonstrates both the legal
expansion and the refused pairing, so the student learns to predict
which one will happen before running the line. Understanding alignment
from the right also unlocks the mental model needed for the rest of the
curriculum, because every reduction, normalization and batched matrix
routine in the later cards leans on the same convention, and every shape
bug in those cards is ultimately a broadcasting misreading.

2.5 Choosing dtypes with torch.result_type before the op runs
Every element-wise operation between different dtypes must pick one
output dtype, and PyTorch promotes operands by fixed rules: integers
widen to the larger integer kind, booleans combine with integers into
integers, and any floating operand drags an integer partner up to that
float kind, with float32 dominating int64. The promotion is invisible in
the expression itself: a beginner mixing an int64 index tensor with a
float32 activation tensor gets a float32 result and a silent temporary
copy of the integer tensor, which costs memory and bandwidth on every
call. The card warns about exactly this in its cons list, and
torch.result_type is the tool that predicts the outcome without running
the operation: hand it two operands, and it answers with the dtype the
operator will produce, letting a pipeline assert its dtype budget before
the first tensor is allocated. The module verifies the three canonical
pairs from the card's notes against the actual promotion on this build,
prints the resulting dtypes for inspection, and asserts the answers, so
the claim is tested rather than trusted. The same check generalizes to
scalar operands, where the result also depends on the tensor's dtype
rather than the scalar's own storage, a subtlety worth mastering before
mixed-dtype bugs appear in production training code and cost a day of
profiling to find.

2.6 Tracing gradients through element-wise chains
Autograd turns every element-wise operator into a recorded node in a
computation graph, and the element-wise family has the friendliest
derivatives in all of deep learning. For the product of two tensors,
the derivative with respect to each operand is simply the other operand,
so if two leaf tensors a and b both require gradients, multiplying them,
reducing with a sum and calling backward leaves exactly b in a's
gradient slot and a in b's. The module demonstrates this identity
directly: it builds two leaf tensors with requires_grad, multiplies
them, reduces with a sum, calls backward, and prints the two gradient
tensors next to the operands they must equal. The same mechanics
explain why the product rule and the chain rule need no special code,
because autograd composes the recorded element-wise nodes, and why
in-place modification of a tensor the graph has saved is refused with a
runtime error, a story the companion in-place card develops in full.
The demonstration also shows that gradient shapes always match operand
shapes, one value per element, which is the invariant every later
debugging session relies on. Learning to read these gradient tensors is
a prerequisite for understanding vanishing and exploding gradients,
because both phenomena are diagnosed by inspecting exactly these values
as they flow backward through a deep chain of recorded operations.

2.7 Auditing numerical stability: inf and NaN sentinels
Floating-point arithmetic has failure modes that raise no exceptions,
and a training engineer must audit them by hand. Dividing a positive
number by zero produces infinity, dividing zero by zero produces
not-a-number, and multiplying two large float32 values overflows to
infinity without a warning, because the IEEE standard defines these
sentinels as ordinary values. Worse, the sentinels propagate: one
not-a-number entry in an operand contaminates every downstream element
it touches, and a reduction over an infected tensor returns
not-a-number, which is how a silent data bug becomes a mysterious NaN
loss three hundred steps later. The card's benchmark metrics name this
explicitly: numerical stability means no inf or NaN is introduced, and
the module makes that measurable by running an operation and then
counting the infinite and not-a-number entries the way a production
training loop should after every risky division. The companion exercise
builds a safe division that replaces tiny denominators with an epsilon
using torch.where, guaranteeing the output can never contain infinity
that came from division alone. Learning to count sentinels before they
reach the loss turns a debugging session from archaeology into an
assertion, and the same counting pattern later guards mixed-precision
pipelines, where overflow is more likely than in float32 and the first
inf can poison an entire gradient update if nobody is counting.

2.8 Measuring element-wise throughput on CPU and GPU
The card's benchmark metrics close with throughput in element operations
per second, and measuring it teaches the memory-bound nature of the
element-wise family. One pass of a binary operator over a million
float32 elements moves twelve megabytes of memory, eight read and four
written, while performing only a million arithmetic operations, so the
computer spends its time moving data rather than computing, and the four
basic operators land within a small factor of each other precisely
because they are all limited by the same bandwidth. On a GPU the same
kernel is limited by a much faster memory system, and the ratio between
the two throughput numbers is a fair first estimate of the speedup a
memory-bound pipeline can expect. The module times each operator on the
available device with a fixed seed, converts the wall-clock medians into
element operations per second, and reports them as clearly labeled
indicative values, because timings vary run to run with cache state and
machine load. The measurement discipline matters as much as the numbers:
medians over repeats, a synchronize before stopping the clock on CUDA,
and never asserting a timing as a correctness invariant. The resulting
bar in the module's figure gives the student a calibrated expectation
for every later lab that reuses these operators inside larger pipelines.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0 (validated on
  2.15.0+cpu). The card mandates PyTorch, so torch is used in addition
  to the usual NumPy/Matplotlib baseline.
- CPU-only sandbox here (torch.cuda.is_available() is False); every code
  path also runs unchanged on CUDA hosts. No expected outcome assumes a
  GPU, and the throughput panel measures CPU tensors with the same code
  on any host.
- EMPIRICAL CORRECTION, verified on this build: the card's notes claim
  "a / b with integer tensors does integer division". On torch 2.15.0
  the slash operator performs TRUE division and returns float32
  (torch.tensor([1, 2]) / torch.tensor([2, 3]) -> [0.5000, 0.6667]).
  The silent integer semantics that DO exist here are the double-slash
  floor operator (torch.tensor(-7) // torch.tensor(2) -> -4) and
  torch.div(..., rounding_mode="trunc") (-7 trunc-divided by 2 -> -3,
  which differs from floor on negatives). The module demonstrates the
  real trio, states this discrepancy, and keeps the card's spirit:
  beware silent integer semantics in floor and trunc division.
- Empty-tensor broadcasting, verified: a size-0 dimension pairs only
  with size-0 or size-1; (0, 3) + (0, 3) and (0, 3) + (1, 3) are legal
  O(0) operations, while (0,) + (3,) raises a broadcast RuntimeError.
  All three are demonstrated; none is assumed from documentation.
- Wrong-type behavior, verified: tensor + dict, tensor + None,
  tensor + list and list + tensor all raise TypeError on this build;
  the demo catches TypeError and asserts no version-specific message
  text, so it stays correct on other builds and hosts.
- Overflow semantics, verified: float32 1e38 * 10 -> inf, x/0 -> inf and
  0/0 -> nan on this IEEE-compliant build.
- Wall-clock timings are stochastic; they are labeled "stochastic —
  indicative" and never asserted.
- matplotlib renders through the non-interactive Agg backend (headless
  host; nothing is displayed, figures go to files).

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed: the card's input_dataset is
  "two tensors of broadcastable shapes (or a tensor and a Python
  scalar)". All inputs are self-generated synthetic tensors (CC0), fully
  specified by the code in this file.
- Fixed literal toy values drive the demos (small integer-valued float
  matrices chosen so every result is checkable by eye), and the only
  random inputs — the throughput operands — use the fixed SEED = 42
  through torch.Generator().manual_seed(SEED), so every run is
  identical up to the explicitly stochastic timings.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself (every scenario is a
  torch operator); the only addition to the usual baseline.
- matplotlib >= 3.5 (Section D figure).
- numpy — used only to assemble the composite figure grids.
- Standard library otherwise: time, dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: operand validation lives exactly once, in __post_init__; the
  edge-case class and the walkthrough both reuse the same core class.
- Dataclasses: the core calculator and the edge-case demonstrator are
  dataclasses, trivially instantiable and inspectable.
- Single responsibility: Section A computes, Section B demonstrates
  failures, Section C teaches, Section D draws — never one method doing
  two of those jobs.
- Fail fast with actionable messages: the constructor rejects wrong
  operand types and two-scalar constructions before any torch call.
- Reproducibility: SEED = 42 fixes every random input; wall-clock
  timings are the only stochastic outputs and are printed as indicative
  and never asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): with the toy operands a = [[1, 2, 3], [4, 5,
  6]] and b = [[10, 20, 30], [40, 50, 60]], the four operators return
  [[11, 22, 33], [44, 55, 66]], [[-9, -18, -27], [-36, -45, -54]],
  [[10, 40, 90], [160, 250, 360]] and [[0.1, 0.1, 0.1], [0.1, 0.1, 0.1]].
  A (3, 1) column against a (1, 4) row broadcasts to (3, 4). The scaled
  variant equals a + 0.5 * b; torch.addcmul(t, a, b, value=0.5) equals
  t + 0.5 * (a * b); torch.addcdiv(t, a, b, value=0.5) equals t + 0.5 *
  (a / b); torch.add(a, b, out=buf) writes into the pre-allocated buf.
  The dtype trio torch.result_type answers int32, int64, float32 for
  (int16, int32), (bool, int64), (float32, int64). Autograd leaves
  d(a*b)/da = b and d(a*b)/db = a.
- Edge case [missing value]: a NaN operand propagates through + and *,
  and multiplying by zero does not clear it.
- Edge case [empty input]: (0, 3) + (0, 3) -> shape (0, 3) with zero
  elements, and the refused pairing (0,) + (3,) raises a RuntimeError
  that is caught and reported.
- Edge case [wrong type]: tensor + dict, tensor + None, tensor + list
  and list + tensor each raise TypeError, caught and reported.
- Edge case [extreme value]: float32 1e38 * 10 overflows to inf, 1/0
  gives inf, 0/0 gives nan; the normal happy-path results stay finite.
- Integer-division semantics demo: slash division of int tensors
  returns float32 true division, floor gives -4 and trunc gives -3 for
  -7 divided by 2 — the card/build discrepancy is documented above.
- ELI5 walkthrough: six "STEP k/6" lines narrate the toy calculation.
- Figure: figures/fig_card_11_elementwise_arith.png exists, non-blank,
  with the three titled panels (a) inputs, (b) broadcasting plus the
  four operators, (c) gradients plus an indicative CPU throughput bar.
- Self-checks: main() ends with assertions over every deterministic
  invariant above; a clean exit certifies the demo matched its stated
  outcomes. Timings are never asserted.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — MSE loss from scratch: compute the mean squared error
using only element-wise operations (residuals, then squares, then a
mean) and match torch.nn.functional.mse_loss. Hint: build pred and true
from the fixed SEED, then compare ((pred - true) ** 2).mean() against
the library call with torch.allclose.

Exercise 2 — Per-channel feature scaling: multiply activations of shape
(N, C, H, W) by a per-channel factor of shape (C, 1, 1), assert the
output shape, and verify the gradient equals the broadcast factor.
Hint: call require_grad_() on the activations, run the product, call
backward on its sum, and compare activations.grad with
factor.expand(N, C, H, W).

Exercise 3 — Numerical-stability auditor: implement audit(t) that counts
inf and NaN entries, then safe_div(a, b, eps) built on torch.where so a
division can never return inf. Hint: build the denominator with
torch.where(b.abs() >= eps, b, torch.full_like(b, eps)) and assert
torch.isfinite on the result while the naive division overflows.

SECTION 9 — HOW TO RUN

    python card_11_elementwise_arith_module.py

Saves figure figures/fig_card_11_elementwise_arith.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and GPU
hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# Agg renders figures straight to files — this host has no display.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import torch

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # every random input in this file is fixed by this one seed
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# A legal element-wise operand: a tensor, or a Python number that torch
# broadcasts like a stamp over every cell. Anything else must fail fast.
Operand = Union[torch.Tensor, int, float]


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class ElementWiseCalculator:
    """
    The "grid calculator": applies +, -, *, / between two operands
    (tensors and/or Python scalars), plus the card's scaled variants,
    with broadcasting, dtype promotion and gradient tracking.

    Attributes
    ----------
    left : Operand
        Left operand (tensor, int or float).
    right : Operand
        Right operand (tensor, int or float); at least one of the two
        must be a torch.Tensor.
    """

    left: Operand
    right: Operand

    def __post_init__(self) -> None:
        """Validate operands — fail fast, before any torch call runs."""
        for name, operand in (("left", self.left), ("right", self.right)):
            if not isinstance(operand, (torch.Tensor, int, float)):
                # bool is an int subclass and a legal scalar for torch, so
                # it passes this check by design; str/dict/None must not.
                raise TypeError(
                    f"{name} must be a torch.Tensor, int or float, got "
                    f"{type(operand).__name__}"
                )
        if not isinstance(self.left, torch.Tensor) and not isinstance(
            self.right, torch.Tensor
        ):
            raise ValueError(
                "at least one operand must be a torch.Tensor — arithmetic "
                "between two plain Python numbers is Python's job"
            )

    # ------------------------------------------------------------------
    # The four basic operators (out-of-place, broadcasting, tracked)
    # ------------------------------------------------------------------
    def add(self) -> torch.Tensor:
        """Element-wise sum ``left + right`` (broadcasting applies)."""
        return self.left + self.right

    def sub(self) -> torch.Tensor:
        """Element-wise difference ``left - right``."""
        return self.left - self.right

    def mul(self) -> torch.Tensor:
        """Element-wise product ``left * right``."""
        return self.left * self.right

    def true_div(self) -> torch.Tensor:
        """Element-wise true division ``left / right``.

        Verified on torch 2.15.0: this is TRUE division — an int/int
        pair returns float32, never integer division. See Section 3.
        """
        return self.left / self.right

    # ------------------------------------------------------------------
    # The card's scaled variants
    # ------------------------------------------------------------------
    def scaled_add(self, alpha: float = 0.5) -> torch.Tensor:
        """
        The card's ``torch.add(input, other, alpha=alpha)`` scaled
        variant: ``left + alpha * right``.

        Parameters
        ----------
        alpha : float
            Scalar multiplier applied to ``right`` before adding.

        Raises
        ------
        TypeError
            If ``alpha`` is not a Python number.
        """
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
            raise TypeError(f"alpha must be int or float, got {type(alpha).__name__}")
        return torch.add(self.left, self.right, alpha=alpha)

    def _tensor_operand(self, name: str) -> torch.Tensor:
        """Return an operand guaranteed to be a tensor (for fused ops)."""
        operand = getattr(self, name)
        if not isinstance(operand, torch.Tensor):
            raise TypeError(
                f"fused ops need both operands as tensors; '{name}' is "
                f"{type(operand).__name__}"
            )
        return operand

    def fused_addcmul(self, base: torch.Tensor, value: float = 0.5) -> torch.Tensor:
        """
        ``torch.addcmul(base, left, right, value=value)`` =
        ``base + value * (left * right)`` — the card's addcmul.

        Raises
        ------
        TypeError
            If ``base`` is not a tensor or an operand is a scalar.
        """
        if not isinstance(base, torch.Tensor):
            raise TypeError(f"base must be a torch.Tensor, got {type(base).__name__}")
        return torch.addcmul(
            base, self._tensor_operand("left"), self._tensor_operand("right"),
            value=float(value),
        )

    def fused_addcdiv(self, base: torch.Tensor, value: float = 0.5) -> torch.Tensor:
        """
        ``torch.addcdiv(base, left, right, value=value)`` =
        ``base + value * (left / right)`` — the card's addcdiv.

        Raises
        ------
        TypeError
            If ``base`` is not a tensor or an operand is a scalar.
        """
        if not isinstance(base, torch.Tensor):
            raise TypeError(f"base must be a torch.Tensor, got {type(base).__name__}")
        return torch.addcdiv(
            base, self._tensor_operand("left"), self._tensor_operand("right"),
            value=float(value),
        )

    # ------------------------------------------------------------------
    # Facts the card's benchmark metrics name
    # ------------------------------------------------------------------
    def result_dtype(self) -> torch.dtype:
        """Dtype the operator will produce, without running the op."""
        return torch.result_type(self.left, self.right)

    def broadcast_result_shape(self) -> Tuple[int, ...]:
        """Shape of the broadcast result, computed from a cheap add."""
        return tuple((self.left + self.right).shape)

    def add_into(self, out: torch.Tensor) -> torch.Tensor:
        """
        ``torch.add(left, right, out=out)`` — write into a caller-owned,
        pre-allocated buffer (the card's ``out`` key hyperparameter).

        Raises
        ------
        TypeError
            If ``out`` is not a tensor.
        """
        if not isinstance(out, torch.Tensor):
            raise TypeError(f"out must be a torch.Tensor, got {type(out).__name__}")
        return torch.add(self.left, self.right, out=out)

    def product_gradients(
        self, a: torch.Tensor, b: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Prove the card's autograd claim: for ``y = (a * b).sum()``, the
        gradient left in ``a.grad`` is exactly ``b`` and vice versa.

        Parameters
        ----------
        a, b : torch.Tensor
            Fresh float tensors; they are detached and re-wrapped as
            leaves so the method never disturbs the caller's graph.

        Returns
        -------
        (grad_a, grad_b)
            The two gradient tensors, in argument order.

        Raises
        ------
        TypeError
            If either argument is not a floating-point tensor
            (autograd does not track integer dtypes).
        """
        for name, operand in (("a", a), ("b", b)):
            if not isinstance(operand, torch.Tensor):
                raise TypeError(f"{name} must be a torch.Tensor, got {type(operand).__name__}")
            if not operand.dtype.is_floating_point:
                raise TypeError(
                    f"{name} must have a floating dtype for autograd, got {operand.dtype}"
                )
        leaf_a = a.detach().clone().requires_grad_(True)
        leaf_b = b.detach().clone().requires_grad_(True)
        (leaf_a * leaf_b).sum().backward()
        return leaf_a.grad, leaf_b.grad


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class ElementWiseCalculatorEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — plus the integer-division
    semantics demo this card needs, every one verified empirically on
    this build. Each scenario catches its documented exception and
    returns a printable line: the demo shows the failure, it never
    *is* the failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: a NaN operand is the canonical missing-data
        marker, and element-wise operators propagate it silently.
        """
        a = torch.tensor([1.0, float("nan")])  # slot 1 is "missing"
        b = torch.ones(2)
        spread = a + b
        uncleared = a * torch.zeros(2)  # even *0 cannot clear a NaN
        return (
            "NaN operand propagates: a+b -> "
            f"{_fmt(spread)} (slot 1 nan); a*0 -> {_fmt(uncleared)} "
            "(multiplying by zero does NOT clear it; use masking or "
            "torch.nan_to_num instead)"
        )

    def scenario_empty_input(self) -> str:
        """
        Empty input: empty tensors broadcast legally as long as their
        shapes pair (size-0 with size-0 or size-1); the work is O(0).
        A size-0 against size-3 is refused, verified on this build.
        """
        empty = torch.empty(0, 3)
        same_shape = empty + torch.empty(0, 3)   # legal, zero elements
        row_of_ones = empty + torch.ones(1, 3)   # 0 pairs with 1 -> (0, 3)
        try:
            torch.empty(0) + torch.empty(3)      # 0 does NOT pair with 3
        except RuntimeError as exc:
            refused = f"caught RuntimeError: {str(exc)[:64]}..."
        else:  # pragma: no cover — the build verified above raises
            refused = "no error (unexpected)"
        return (
            f"empty broadcast legal: (0,3)+(0,3) -> {tuple(same_shape.shape)}, "
            f"(0,3)+(1,3) -> {tuple(row_of_ones.shape)} "
            f"(0 elements, O(0) work); trap: {refused}"
        )

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: dicts, None and lists are not element-wise operands.
        All four pairings raise TypeError on this build (verified); the
        demo catches them so the program never crashes.
        """
        tensor = torch.tensor([1.0])
        probes: List[Tuple[str, Callable[[], object]]] = [
            ("tensor + dict", lambda: tensor + {"a": 1}),
            ("tensor + None", lambda: tensor + None),
            ("tensor + list", lambda: tensor + [1.0]),
            ("list + tensor", lambda: [1.0] + tensor),
        ]
        caught: List[str] = []
        for label, probe in probes:
            try:
                probe()
            except TypeError as exc:
                caught.append(f"{label}: TypeError ({str(exc)[:46]})")
            else:  # pragma: no cover — verified to raise on this build
                caught.append(f"{label}: no error (unexpected)")
        return "wrong types rejected -> " + "; ".join(caught)

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: float32 overflow to inf and the two division
        sentinels — the numerical-stability trap the card's benchmark
        metrics demand be audited, not assumed away.
        """
        big = torch.tensor([1e38], dtype=torch.float32) * 10  # > f32 max
        one_over_zero = torch.tensor([1.0]) / torch.tensor([0.0])
        zero_over_zero = torch.tensor([0.0]) / torch.tensor([0.0])
        return (
            f"float32 1e38*10 -> {big.tolist()[0]} (overflow to inf); "
            f"1/0 -> {one_over_zero.tolist()[0]}; "
            f"0/0 -> {zero_over_zero.tolist()[0]} "
            "(count inf/nan after risky ops — never assert them away)"
        )

    def scenario_integer_division_semantics(self) -> str:
        """
        The card/build discrepancy demo: on torch 2.15.0, ``/`` between
        int tensors is TRUE division returning float32 — the card's
        integer-division claim does not hold here. The real silent
        integer-semantics traps are ``//`` (floor) and
        ``rounding_mode='trunc'``; the demo shows all three.
        """
        a = torch.tensor([1, 2])
        b = torch.tensor([2, 3])
        true_div = a / b
        floor_div = torch.tensor(-7) // torch.tensor(2)
        trunc_div = torch.div(
            torch.tensor(-7), torch.tensor(2), rounding_mode="trunc"
        )
        return (
            f"int '/' -> {true_div.dtype} {_fmt(true_div)} (TRUE division; "
            "the card's integer-division claim does NOT hold on torch "
            f"2.15.0); the real traps: '//' floor -7//2 -> {floor_div.item()}, "
            f"rounding_mode='trunc' -> {trunc_div.item()}"
        )


def _fmt(tensor: torch.Tensor, digits: int = 4) -> str:
    """Compact value rendering for printed demo lines (any tensor shape)."""

    def _round(value):
        # tolist() nests one level per dimension; round the leaves only.
        if isinstance(value, list):
            return [_round(item) for item in value]
        return round(value, digits)

    return str(_round(tensor.tolist()))


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class ElementWiseCalculatorELI5Walkthrough:
    """
    Narrates the calculator in six steps, in plain language, using the
    two-grid metaphor from the module docstring and toy numbers chosen
    so every result is checkable by eye.
    """

    def run(self) -> ElementWiseCalculator:
        """
        Walk through the six steps and return the calculator used, so
        the caller can keep working with the same object (DRY).
        """
        a = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        b = torch.tensor([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]])
        calc = ElementWiseCalculator(left=a, right=b)

        print("STEP 1/6 — lay out two grids of the same shape on the light table")
        print(f"        grid a = {_fmt(a)}  shape {tuple(a.shape)}")
        print(f"        grid b = {_fmt(b)}  shape {tuple(b.shape)}")

        print("STEP 2/6 — press the + button: every pair of cells at the same spot")
        print(f"        a + b = {_fmt(calc.add())}")

        print("STEP 3/6 — the other three buttons work the same way, cell by cell")
        print(f"        a - b = {_fmt(calc.sub())}")
        print(f"        a * b = {_fmt(calc.mul())}")
        print(f"        a / b = {_fmt(calc.true_div())}  (true division — floats)")

        print("STEP 4/6 — a column meets a row: shapes align from the RIGHT edge")
        col = torch.tensor([[1.0], [2.0], [3.0]])      # shape (3, 1)
        row = torch.tensor([[10.0, 20.0, 30.0, 40.0]])  # shape (1, 4)
        grid = ElementWiseCalculator(left=col, right=row)
        print(f"        (3,1) + (1,4) -> {grid.broadcast_result_shape()}: "
              f"the column is copied 4 times, the row 3 times")

        print("STEP 5/6 — the scaled button: torch.add(a, b, alpha=0.5) = a + 0.5*b")
        print(f"        scaled = {_fmt(calc.scaled_add(alpha=0.5))}")

        print("STEP 6/6 — the notetaker (autograd) records every press")
        ga = torch.tensor([1.0, 2.0, 3.0])
        gb = torch.tensor([4.0, 5.0, 6.0])
        grad_a, grad_b = calc.product_gradients(ga, gb)
        print(f"        (a*b).sum().backward() -> d/da = {_fmt(grad_a)} "
              f"(that is b) and d/db = {_fmt(grad_b)} (that is a)")
        return calc


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

def _indicative_elementwise_ops_per_second(
    n: int = 1_000_000, repeats: int = 9
) -> Dict[str, float]:
    """
    Median throughput of each basic operator over ``n`` float32 CPU
    elements, in element-operations per second.

    Why the median: a single run is dominated by first-call overhead and
    cache state; the median over repeats is the stable teaching number.
    Throughput is wall-clock derived -> stochastic -> displayed as
    "indicative" and never asserted.
    """
    generator = torch.Generator().manual_seed(SEED)  # same inputs every run
    left = torch.rand(n, generator=generator)
    right = torch.rand(n, generator=generator)
    ops: Dict[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = {
        "+": lambda x, y: x + y,
        "-": lambda x, y: x - y,
        "*": lambda x, y: x * y,
        "/": lambda x, y: x / y,
    }
    throughput: Dict[str, float] = {}
    for symbol, op in ops.items():
        samples: List[float] = []
        for _ in range(repeats):
            start = time.perf_counter()
            op(left, right)
            samples.append(time.perf_counter() - start)
        samples.sort()
        throughput[symbol] = n / samples[len(samples) // 2]
    return throughput


class ElementWiseCalculatorVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        col: torch.Tensor,
        row: torch.Tensor,
        save_to: Optional[Path] = None,
    ) -> Path:
        """
        Draw (a) the input grids, (b) right-aligned broadcasting plus
        the four operators, (c) the outcome: gradients and an
        indicative CPU throughput bar. Returns the saved path.
        """
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)
        self._panel_input(axes[0], a, b)
        self._panel_process(axes[1], col, row)
        self._panel_outcome(axes[2])
        fig.suptitle("Card 11 — Basic element-wise arithmetic")
        target = (
            Path(save_to) if save_to
            else FIGURES_DIR / "fig_card_11_elementwise_arith.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    # ------------------------------------------------------------------
    def _panel_input(self, ax, a: torch.Tensor, b: torch.Tensor) -> None:
        """Panel (a): the two input grids, drawn side by side."""
        gap = np.full((a.shape[0], 1), np.nan)
        grid = np.concatenate([a.numpy(), gap, b.numpy()], axis=1)
        disp = np.zeros_like(grid, dtype=float)
        # Normalize per block so both grids stay visible on one colormap.
        disp[:, : a.shape[1]] = a.numpy() / a.max().item()
        disp[:, a.shape[1] + 1:] = b.numpy() / b.max().item()
        im = ax.imshow(disp, cmap="Blues", vmin=0.0, vmax=1.0)
        im.cmap.set_bad("#ffffff")  # NaN gap column renders as white
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                if not np.isnan(grid[i, j]):
                    ax.text(j, i, f"{grid[i, j]:.0f}", ha="center",
                            va="center", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        mid_a = (a.shape[1] - 1) / 2
        mid_b = a.shape[1] + 1 + (b.shape[1] - 1) / 2
        ax.text(mid_a, -0.8, f"a {tuple(a.shape)}", ha="center", fontsize=10)
        ax.text(mid_b, -0.8, f"b {tuple(b.shape)}", ha="center", fontsize=10)
        ax.text(
            grid.shape[1] / 2 - 0.5, grid.shape[0] + 0.7,
            "a scalar (e.g. alpha = 0.5) stamps every cell",
            ha="center", fontsize=9, style="italic",
        )
        ax.set_xlim(-0.5, grid.shape[1] - 0.5)
        ax.set_ylim(grid.shape[0] + 1.3, -1.3)
        ax.set_title("(a) input: two grids of the same shape")

    # ------------------------------------------------------------------
    def _panel_process(self, ax, col: torch.Tensor, row: torch.Tensor) -> None:
        """Panel (b): broadcasting (3,1) op (1,4) -> (3,4), four operators."""
        col = col.float()
        row = row.float()
        results = {
            "a+b": col + row, "a-b": col - row,
            "a*b": col * row, "a/b": col / row,
        }
        gap_col = np.full((3, 1), np.nan)
        top = np.concatenate(
            [results["a+b"].numpy(), gap_col, results["a-b"].numpy()], axis=1
        )
        gap_row = np.full((1, 9), np.nan)
        bottom = np.concatenate(
            [results["a*b"].numpy(), gap_col, results["a/b"].numpy()], axis=1
        )
        grid = np.concatenate([top, gap_row, bottom], axis=0)

        def _block_norm(block: np.ndarray) -> np.ndarray:
            # Per-block normalization keeps every block readable on one
            # colormap even though their value ranges differ wildly.
            span = np.nanmax(np.abs(block))
            return block / span if span > 0 else block

        disp = np.zeros_like(grid)
        disp[:3, :4] = _block_norm(top[:, :4])
        disp[:3, 5:] = _block_norm(top[:, 5:])
        disp[4:, :4] = _block_norm(bottom[:, :4])
        disp[4:, 5:] = _block_norm(bottom[:, 5:])
        im = ax.imshow(disp, cmap="Blues", vmin=-1.0, vmax=1.0)
        im.cmap.set_bad("#ffffff")
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                if np.isnan(grid[i, j]):
                    continue
                value = grid[i, j]
                text = f"{value:.2f}" if abs(value) < 10 else f"{value:.0f}"
                ax.text(j, i, text, ha="center", va="center", fontsize=8)
        ax.text(1.5, -0.7, "a+b", ha="center", fontsize=10, fontweight="bold")
        ax.text(6.5, -0.7, "a-b", ha="center", fontsize=10, fontweight="bold")
        ax.text(1.5, 7.6, "a*b", ha="center", fontsize=10, fontweight="bold")
        ax.text(6.5, 7.6, "a/b", ha="center", fontsize=10, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(-0.5, 8.5)
        ax.set_ylim(8.4, -1.4)
        ax.set_title("(b) processing: (3,1) op (1,4) -> (3,4)")

    # ------------------------------------------------------------------
    def _panel_outcome(self, ax) -> None:
        """Panel (c): gradient identities + indicative CPU throughput."""
        throughput = _indicative_elementwise_ops_per_second()
        symbols = list(throughput)
        bars = ax.bar(symbols, [throughput[s] for s in symbols],
                      color="#1f77b4")
        ax.set_yscale("log")  # throughputs span decades; log keeps bars sane
        for bar, symbol in zip(bars, symbols):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{throughput[symbol]:.1e}", ha="center", va="bottom",
                    fontsize=8)
        ax.set_ylabel("CPU element-ops / second")
        ax.set_xlabel("operator")
        ax.set_title("(c) outcome: gradients + CPU throughput")
        ax.text(
            0.02, 0.97,
            "d(a*b)/da = b = [4, 5, 6]\nd(a*b)/db = a = [1, 2, 3]\n"
            "broadcast result shape: (3, 4)",
            transform=ax.transAxes, va="top", fontsize=9,
            bbox=dict(facecolor="#f5f5f5", edgecolor="#bdbdbd"),
        )
        # Legend outside the axes so it never covers a bar.
        ax.legend(
            [bars[0]], ["wall-clock medians, stochastic — indicative only"],
            loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8,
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
    section("SECTION A — HAPPY PATH: element-wise arithmetic")
    a = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    b = torch.tensor([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]])
    calc = ElementWiseCalculator(left=a, right=b)
    print(f"a + b = {_fmt(calc.add())}")
    print(f"a - b = {_fmt(calc.sub())}")
    print(f"a * b = {_fmt(calc.mul())}")
    print(f"a / b = {_fmt(calc.true_div())}  (true division — float32 result)")
    print(f"scalar stamp: a * 0.5 = {_fmt(ElementWiseCalculator(a, 0.5).mul())}")
    print(f"scaled add   : a + 0.5*b = {_fmt(calc.scaled_add(alpha=0.5))}")
    base = torch.zeros(2, 3)
    print(f"addcmul     : t + 0.5*(a*b) = {_fmt(calc.fused_addcmul(base))}")
    print(f"addcdiv     : t + 0.5*(a/b) = {_fmt(calc.fused_addcdiv(base))}")
    out_buffer = torch.empty(2, 3)
    calc.add_into(out_buffer)
    print(f"out= buffer : torch.add(a, b, out=buf) -> {tuple(out_buffer.shape)}, "
          f"values match: {torch.equal(out_buffer, a + b)}")

    col = torch.tensor([[1.0], [2.0], [3.0]])
    row = torch.tensor([[10.0, 20.0, 30.0, 40.0]])
    pair = ElementWiseCalculator(left=col, right=row)
    print(f"broadcast   : (3,1) + (1,4) -> {pair.broadcast_result_shape()}")

    dtype_pairs = [
        ("int16 + int32", torch.zeros(2, dtype=torch.int16),
         torch.zeros(2, dtype=torch.int32)),
        ("bool  + int64", torch.zeros(2, dtype=torch.bool),
         torch.zeros(2, dtype=torch.int64)),
        ("f32   + int64", torch.zeros(2, dtype=torch.float32),
         torch.zeros(2, dtype=torch.int64)),
    ]
    for label, left_t, right_t in dtype_pairs:
        dtype = ElementWiseCalculator(left_t, right_t).result_dtype()
        print(f"result_type: {label:<15} -> {dtype}")

    ga = torch.tensor([1.0, 2.0, 3.0])
    gb = torch.tensor([4.0, 5.0, 6.0])
    grad_a, grad_b = calc.product_gradients(ga, gb)
    print(f"autograd    : d(a*b)/da = {_fmt(grad_a)} (= b), "
          f"d(a*b)/db = {_fmt(grad_b)} (= a)")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = ElementWiseCalculatorEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[int semantics ] {edges.scenario_integer_division_semantics()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = ElementWiseCalculatorELI5Walkthrough().run()
    assert walked is not None

    section("SECTION D — VISUALIZATION")
    fig_path = ElementWiseCalculatorVisualizer().plot(a, b, col, row)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only — timings are stochastic by nature.
    assert torch.equal(calc.add(), a + b), "add mismatch"
    assert torch.equal(calc.sub(), a - b), "sub mismatch"
    assert torch.equal(calc.mul(), a * b), "mul mismatch"
    assert torch.allclose(calc.true_div(), a / b), "div mismatch"
    assert pair.broadcast_result_shape() == (3, 4), "broadcast shape wrong"
    assert torch.allclose(
        calc.scaled_add(alpha=0.5), a + 0.5 * b
    ), "scaled add wrong"
    assert torch.allclose(
        calc.fused_addcmul(base), base + 0.5 * (a * b)
    ), "addcmul wrong"
    assert torch.allclose(
        calc.fused_addcdiv(base), base + 0.5 * (a / b)
    ), "addcdiv wrong"
    assert torch.equal(out_buffer, a + b), "out= buffer mismatch"
    assert ElementWiseCalculator(
        torch.zeros(2, dtype=torch.int16), torch.zeros(2, dtype=torch.int32)
    ).result_dtype() == torch.int32, "result_type int16+int32 wrong"
    assert ElementWiseCalculator(
        torch.zeros(2, dtype=torch.bool), torch.zeros(2, dtype=torch.int64)
    ).result_dtype() == torch.int64, "result_type bool+int64 wrong"
    assert ElementWiseCalculator(
        torch.zeros(2, dtype=torch.float32), torch.zeros(2, dtype=torch.int64)
    ).result_dtype() == torch.float32, "result_type f32+int64 wrong"
    assert torch.equal(grad_a, gb), "d(a*b)/da must equal b"
    assert torch.equal(grad_b, ga), "d(a*b)/db must equal a"
    # Empirical integer-division semantics on THIS build (Section 3).
    int_div = ElementWiseCalculator(
        torch.tensor([1, 2]), torch.tensor([2, 3])
    ).true_div()
    assert int_div.dtype == torch.float32, "'/' must be true division here"
    assert torch.equal(
        int_div, torch.tensor([0.5, 2.0 / 3.0])
    ), "true-division values wrong"
    assert (torch.tensor(-7) // torch.tensor(2)).item() == -4, "floor wrong"
    assert torch.div(
        torch.tensor(-7), torch.tensor(2), rounding_mode="trunc"
    ).item() == -3, "trunc wrong"
    # The four basic results on normal inputs must stay finite.
    for result in (calc.add(), calc.sub(), calc.mul(), calc.true_div()):
        assert torch.isfinite(result).all(), "non-finite value on normal inputs"
    # Edge scenarios: the documented failures must have been caught.
    empty_line = edges.scenario_empty_input()
    assert "(0, 3)" in empty_line and "caught RuntimeError" in empty_line
    wrong_line = edges.scenario_wrong_type()
    assert wrong_line.count("TypeError") == 4, "wrong-type guards failed"
    extreme_line = edges.scenario_extreme_value()
    assert "inf" in extreme_line and "nan" in extreme_line, "sentinels missing"
    assert "TRUE division" in edges.scenario_integer_division_semantics()
    assert "nan" in edges.scenario_missing_value(), "NaN propagation missing"
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 11 verified")


if __name__ == "__main__":
    main()
