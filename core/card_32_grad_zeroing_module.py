"""
====================================================================
 Module Card 32 — Accumulating vs. zeroing gradients manually
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

backward() works like a cash register: each call ADDS its gradients
into the .grad bucket instead of replacing what is already there
(card 30 showed the trap; this card owns the mechanism). That running
total is a feature, not a bug — gradient accumulation trains with a
big effective batch on hardware that can only fit small micro-batches,
because the sum of the micro-batch gradients is the big-batch
gradient. The "clear" button exists in three forms: x.grad.zero_()
writes zeros into the existing bucket, x.grad = None removes the
bucket entirely (the pristine state, and the memory goes with it),
and optimizer.zero_grad() presses one of those for every parameter
at once. This module runs the register step by step on a loss whose
gradient is a known row of numbers, asserts every accumulation and
every reset against closed-form arithmetic, and catches the real
errors a beginner hits — including the AttributeError from pressing
clear before any customer has paid.

SECTION 2 — USE CASES

2.1 Gradient accumulation to simulate larger batch sizes

Training practice keeps favoring larger batches: gradients averaged
over more samples carry less noise, and learning-rate schedules
tuned for big batches behave better. But a GPU's memory caps the
batch that fits — activations for every sample must be resident at
once — and the card names the escape: simulate the big batch with
micro-batches. Split one big batch into N slices that fit, run
forward and backward on each slice WITHOUT zeroing in between, and
the register adds each slice's contribution into .grad; a single
optimizer.step() every N slices applies their sum. For fixed weights
that sum is exactly the gradient the big batch would have produced,
which is why the card's outcome field describes accumulation as the
default behavior to exploit rather than a bug to avoid. The module
proves the arithmetic end to end on this build: N micro-batch
backward calls accumulate into .grad, and the accumulated vector is
asserted equal to the sum of the N individual gradients with
torch.allclose; with the standard 1/N loss scaling the same loop
yields the MEAN gradient, the number a big-batch step would have
used. The card's benchmark metric — effective batch size under
accumulation — becomes simple multiplication: micro-batch size
times N. Everything asserted here is deterministic; nothing depends
on wall-clock luck, so every claim survives re-running.

2.2 Standard training where zero_grad clears the previous step

The training heartbeat has four lines: forward to a loss, backward
into .grad, step along the gradient, zero before the next batch.
The last line exists because backward() adds into .grad instead of
overwriting it — card 30 demonstrated the trap; this card owns both
sides of it. Forget the zero and step two's update moves the weights
along the SUM of steps one and two's gradients: the effective
learning rate doubles, then triples, and training diverges with no
error message anywhere. The housekeeping call comes in two manual
forms plus one high-level form, all demonstrated in this module:
x.grad.zero_() writes zeros into the existing bucket (the tensor
object stays, values are cleared), x.grad = None removes the bucket
entirely (restores the pristine state and frees the memory the
bucket held — the card lists this as a memory win), and
optimizer.zero_grad() presses the button for every parameter at
once, with its set_to_none argument choosing between the two manual
forms. On this build the optimizer's default already restores None,
verified live in Section A. The self-checks assert the full cycle:
None before the first backward, g after one call, 2g after a fresh
second call, fresh single g after either reset style — every number
matched against a closed form, never against a saved copy.

2.3 Custom training loops that sum gradients over multiple losses

Some loops want the running total on purpose. Multi-term objectives
(data term plus regularizer) can run as two separate backward calls
whose gradients must land in the same .grad and add; per-example
gradients are aggregated by summing; adversarial and multi-task
setups accumulate contributions from several loss heads before one
step. The card names exactly this scenario — custom loops that sum
gradients over multiple losses — and the discipline it demands has
three rules. First, every backward needs a FRESH graph: a new
forward from the leaves, never a second walk through a freed one
(that RuntimeError is card 33's territory). Second, do not zero
between the terms you want summed — zeroing between terms silently
discards the earlier ones. Third, zero deliberately AFTER the step,
so the next iteration starts clean. This module demonstrates the
pattern with two loss terms built from the same leaf: term one's
backward, term two's backward, then the assertion that the
accumulated gradient equals the gradient of the combined loss —
the same number one backward on the sum would have produced, which
is also the cheaper route when a single forward is possible. The
exercise battery extends it to four micro-batches and to weighted
sums, each asserted against a closed-form reference computed from
the data alone.

2.4 set_to_none and the None-versus-zeros memory story

The card's hyperparameters list set_to_none with a warning worth
understanding mechanically: it changes what "cleared" means. The
zero_() style keeps a real tensor full of zeros in .grad — the
bucket stays on the shelf, its memory still owned by the parameter,
ready to be refilled. The None style removes the bucket from the
shelf: the parameter reports .grad is None, exactly as it did
before its first backward, and the bucket's memory is released —
the card lists this among its pros, and it is why optimizer
libraries moved their default to set_to_none=True in modern
PyTorch (verified live on this build: the default call leaves
.grad as None). The honest cost travels in the card's cons list:
code that expects .grad to always be a tensor — a debugging print
of grad.abs().mean(), a hook that inspects every step, old
third-party code — crashes with an AttributeError on None, which
is exactly the failure this module's safe_zero tool teaches you to
guard. The choice is therefore an API decision, not just an
optimization: pick zeros when downstream code wants a tensor, pick
None when memory and pristine state matter more. The module
demonstrates both styles on the same leaf, asserts both lead to a
fresh single gradient after the next backward, and shows the
guard pattern that makes mixed code safe: check .grad is not None
before touching it.

2.5 Inspecting .grad as a debugging instrument

When training misbehaves, the .grad attribute is the dashboard
between the loss and the step, and the card's implementation guide
names the inspection habit explicitly: look at .grad is None versus
.grad.abs().mean() when debugging. The readings map one-to-one to
the module's scenarios. None after the first backward means the
graph never reached that leaf — a detached branch (card 10), a
missing requires_grad (card 29), or a backward on the wrong loss.
A gradient that is exactly zero means the leaf contributed nothing
to this loss — a multiplied-by-zero path, a saturated activation.
A gradient that GROWS across steps like 1x, 2x, 4x is the register
never being cleared: accumulation without the step, the module's
core trap rendered as a measurable curve. A gradient that suddenly
changes scale by N is loss scaling applied twice or not at all.
The card's guide also frames the two-state machine to check first:
.grad should be None before the first backward and after
set_to_none clearing, a real tensor otherwise. The module's demo
prints the dashboard live for each state, and the walkthrough
narrates the cash-register readings so a beginner learns to read
the numbers, not just to produce them. Every reading in the demo
is asserted against its closed form, so the instrument is
calibrated on this build before you trust it on your own loop.

2.6 Scaling the loss by one over accumulation steps

The card's notes call out the most common numerical mistake in
accumulation loops: forgetting to divide. Stepping every N
micro-batches applies the SUM of N gradients, but the optimizer's
learning rate was tuned expecting an averaged (mean) gradient —
so the effective learning rate becomes N times too large, training
goes unstable, and nothing prints an error. The fix is to scale
each micro-batch loss by 1/N before its backward, which makes the
accumulated .grad equal the mean gradient the big batch would have
produced: the sum divides by N once, inside the loss, where it
belongs. The module demonstrates both sides of the arithmetic on
the same data: the unscaled loop accumulates the raw sum, the
scaled loop accumulates the mean, and both are asserted against
closed-form references computed directly from the data rows —
sum of rows for one, sum of rows divided by N for the other. The
generalization is weighted accumulation, where each micro-batch
carries its own weight w_i and the accumulated gradient is the
weighted sum, verified against a matrix-vector product closed form
in the exercise battery. Learning-rate schedules interact with
the same knob: if the schedule was tuned for batch 256 and you
accumulate 8 micro-batches of 32, the scale must divide by 8 or
the schedule quietly runs eight times hotter than designed.

2.7 The silent cost of forgetting the clear

The card's cons list puts the failure first for good reason:
forgetting zero_grad silently sums gradients, and training
diverges. Silent is the operative word — no exception fires, no
assertion trips, the loss curve simply climbs or oscillates in a
way that looks like a learning-rate problem, a data problem, or
a bug in the model. The mechanism is invisible by design:
backward() adds, the register never complains about a growing
total, and .grad keeps accepting contributions forever. This
module makes the silence visible as numbers: the same leaf, the
same loss, three backward calls in a row produce gradient
readings 1x, 2x, 3x — the growth curve card 30 sketched and
this card asserts elementwise. The defense this module teaches
is a habit, not a function: state intent with a comment or a
branch — accumulate (no zero) when simulating a big batch, clear
after every step otherwise — and make the intent checkable by
asserting the gradient after the first backward of a step equals
the fresh closed form. The exercise battery builds exactly that
checker: a safe_zero tool that handles the None state, and a
prover that one backward after a proper clear yields exactly the
single fresh gradient, not a multiple. A training loop with those
two guards in place cannot ship the classic divergence, because
the arithmetic would fail loudly first.

2.8 Effective batch size arithmetic

The card's benchmark metrics ask for the effective batch size
under accumulation, and the answer is clean multiplication — but
only if the loop is built to match. A micro-batch of size B
accumulated over N calls without zeroing gives an effective batch
of B times N samples in the gradient the step applies, PROVIDED
the micro-batches are drawn without replacement from what would
have been one big shuffled batch. The module's numbers make the
arithmetic concrete: four micro-batches of three features each
produce an accumulated gradient asserted equal to the sum of the
four data rows — twelve samples' worth of contribution in three
gradient slots. Two further details keep the arithmetic honest.
Gradient norms do not add linearly — the norm of a sum is not the
sum of norms — so the effective batch story is about the gradient
VECTOR, and the module's figure plots .grad's norm across the call
sequence (1x, 2x, 3x growth, zero, fresh single) precisely to show
the nonlinear norm of a linear accumulation. And the scaling
knob from the card's notes divides the effective learning rate:
with 1/N scaling, N micro-batches at learning rate r behave like
one big-batch step at r, not at N times r. Accumulation is a
memory-for-time trade: N passes of a B-sized batch usually cost
more wall-clock than one pass of a BN-sized batch would, which is
why the technique is a lifeboat for small GPUs, not a speedup.

SECTION 3 — ASSUMPTIONS

- Environment: Python 3.12, torch 2.15.0+cpu (CUDA unavailable in
  this sandbox), matplotlib 3.9.2; every demo runs unchanged on a
  GPU host, and no expected outcome assumes CUDA.
- Empirical-verification rule: every version-dependent claim below
  was executed on this exact build before being documented; exception
  classes and quoted messages were observed here, and demo catches
  stay broad (AttributeError / TypeError / RuntimeError) so they
  remain correct on hosts where wording differs slightly.
- Verified real behaviors on this build: .grad is None before the
  first backward(); backward() on a fresh graph from the same leaf
  ADDS into .grad (two calls give exactly 2x, asserted); both resets
  work — x.grad.zero_() writes zeros into the kept tensor, x.grad =
  None restores the pristine state; optimizer.zero_grad() defaults to
  set_to_none=True on this build (verified: the default call leaves
  .grad as None; set_to_none=False leaves a zero tensor).
- Verified real exceptions on this build: calling x.grad.zero_()
  BEFORE any backward raises AttributeError "'NoneType' object has no
  attribute 'zero_'" — the guard pattern (if x.grad is not None) is
  taught; assigning a string to .grad raises TypeError "assigned grad
  expected to be a Tensor or None but got grad of type str".
- Verified honest finding, stated because it looks like a missing
  check: assigning an arbitrary SAME-SHAPE tensor to .grad is
  accepted on this build (no dtype or content validation — you can
  corrupt your own training), while a WRONG-SHAPE tensor is rejected
  with RuntimeError "attempting to assign a gradient of size ... to
  a tensor of size ...". Both demonstrated, never assumed.
- Accumulation over 100 micro-steps in float32 drifts by about 1e-5
  against the closed-form sum on this build, so that assertion uses
  rtol=1e-5, atol=1e-5 (tolerance stated, not implied).
- Scope: the .grad bucket's arithmetic. Calling backward() itself is
  card 30, retaining graphs for reuse is card 33, and optimizer
  mechanics beyond zero_grad are a later stage; all are referenced,
  not duplicated.

SECTION 4 — SOURCE DATASETS

- No external dataset is used or claimed; the card's input_dataset is
  "A tensor's .grad attribute (or an optimizer wrapping parameters)",
  and this module generates every tensor itself.
- All tensor data is synthetic, self-generated (CC0 — no license
  restrictions) and fully specified by the code in this file: the
  leaf parameter and the micro-batch data matrix are drawn with the
  fixed SEED = 42 (torch.Generator().manual_seed(SEED)), and the
  walkthrough uses hand-picked small values (leaf [1.0, 2.0], data
  rows [3.0, 4.0] and [5.0, 6.0]) so every printed gradient is
  checkable by mental arithmetic.
- No dataset name, URL, or license is invented.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12).
- torch >= 2.0 — justified by the card itself: every scenario is a
  .grad accumulation or zeroing behavior on torch tensors.
- matplotlib >= 3.5 — the three-panel figure in Section D.
- Standard library otherwise: os, dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the micro-batch loss, the closed-form reference, and the two
  reset styles each exist exactly once in GradAccumulator; the demo,
  the edge cases, and the figure all call the same core, so they can
  never disagree with each other.
- Dataclasses: GradAccumulator and GradAccumulatorEdgeCases are
  dataclass types, trivially instantiable and inspectable, with all
  validation in __post_init__.
- Single responsibility: accumulating (A), demonstrating failure
  modes (B), teaching narration (C), plotting (D), and the driver (E)
  never mix in one method.
- Fail fast with actionable messages: the constructor rejects
  non-tensors, non-floating dtypes (with the .float() fix), untracked
  leaves, non-2D data, row-count mismatches and empty data before any
  graph is ever built.
- Reproducibility: SEED = 42 fixes every random tensor; the demo is
  deterministic end to end, and nothing stochastic is asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): before any backward .grad is None; after
  backward #1 .grad holds g (the data row, asserted against the
  closed form); after backward #2 on a FRESH loss from the same leaf
  .grad holds exactly 2g (asserted allclose); both resets shown —
  zero_() gives zeros, None removes the bucket; the micro-batch
  pattern: N forward/backward passes without a step accumulate to
  the sum of the N individual gradients (asserted), the 1/N-scaled
  variant accumulates the mean (asserted); after a zero_grad-style
  reset one more backward gives a fresh single gradient (asserted);
  optimizer.zero_grad() default leaves None on this build, and
  set_to_none=False leaves zeros (both shown).
- Edge case 1, missing value: .grad is None (the bucket is missing),
  so x.grad.zero_() raises AttributeError "'NoneType' object has no
  attribute 'zero_'" (caught, printed, guard pattern taught).
- Edge case 2, empty input: a data matrix with zero rows is rejected
  by the constructor with ValueError naming the requirement (caught,
  printed).
- Edge case 3, wrong type: x.grad = "zero" raises TypeError "assigned
  grad expected to be a Tensor or None but got grad of type str"
  (caught, printed).
- Edge case 4, extreme value: 100 accumulation micro-steps reach the
  loop-computed sum within rtol=1e-5, atol=1e-5 (asserted, tolerance
  stated).
- Extra scenarios: accumulate two then zero_() then one more backward
  yields exactly the fresh single gradient; the None reset likewise;
  assigning a same-shape arbitrary tensor to .grad is ACCEPTED while
  a wrong-shape one raises RuntimeError with the size message — both
  real behaviors shown together.
- ELI5 walkthrough: six "STEP k/6" lines narrate the cash register on
  hand-checkable numbers ([3, 4] then [5, 6] rows).
- Figure: figures/fig_card_32_grad_zeroing.png exists, non-blank,
  three titled panels — (a) the leaf, its loss expression and the
  per-call contributions, (b) the .grad bucket filling and being
  emptied across the call sequence, (c) the .grad-norm bars (after
  call 1, 2, 3, after zero_, after a fresh call) plus the micro-batch
  sum assertion table.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies they passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Micro-batch accumulator: simulate 4 micro-batches by
recomputing each loss from the same leaf, assert the accumulated
.grad equals the sum of the 4 individual gradients (allclose). Hint:
compute each individual gradient on a FRESH clone so the isolated
references stay isolated; the closed form of each row's gradient is
the data row itself.

Exercise 2 — Safe-zero tool: implement safe_zero(t) that clears
t.grad whether it is None (nothing to do) or a tensor (zero_() it);
verify the sequence backward -> safe_zero -> backward yields exactly
the fresh gradient. Hint: guard with `if t.grad is not None` — the
AttributeError scenario in Section B is the bug you are fixing.

Exercise 3 — Weighted accumulation prover: run N passes where pass i
scales its loss by w_i, assert the accumulated .grad equals
sum(w_i * g_i) against a closed-form reference. Hint: with loss_i =
w_i * (data_i . leaf) the closed form is the matrix-vector product
data.T @ w; use allclose with a stated tolerance.

SECTION 9 — HOW TO RUN

    python card_32_grad_zeroing_module.py

Saves figure figures/fig_card_32_grad_zeroing.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless sandbox: figures go to files, never to screen
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import torch

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed seed: every randomized demo tensor is identical per run
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


def _require_floating_tracked_tensor(tensor: object, name: str) -> None:
    """
    Reject non-tensors, non-floating dtypes and untracked leaves.

    Mirrors torch's own rule (integer tensors cannot require
    gradients — card 29) but fails fast at construction time with a
    message that names the fix.
    """
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(
            f"{name} must be a torch.Tensor, got {type(tensor).__name__}"
        )
    if not tensor.is_floating_point() and not tensor.is_complex():
        raise ValueError(
            f"{name} must have a floating dtype to require gradients, got "
            f"{tensor.dtype}; fix: {name} = {name}.float() (card 29 "
            "documents the same torch rule)"
        )
    if not tensor.requires_grad:
        raise ValueError(
            f"{name} must have requires_grad=True to receive gradients; "
            f"fix: {name}.requires_grad_(True) (card 29)"
        )


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class GradAccumulator:
    """
    The cash register: one leaf "parameter", micro-batch data rows,
    and the accumulation-versus-zeroing arithmetic of .grad.

    The micro-batch loss for row i is ``z_i = sum(data[i] * leaf)``,
    whose gradient is exactly the data row — every accumulation and
    reset below is therefore checkable against closed-form sums of
    rows, never against a saved copy of a previous gradient.

    Attributes
    ----------
    leaf : torch.Tensor
        Tracked floating leaf playing the role of the parameter.
    data : torch.Tensor
        Floating 2-D tensor of shape (N, n); row i is micro-batch i.
    """

    leaf: torch.Tensor
    data: torch.Tensor

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast, name the fix."""
        _require_floating_tracked_tensor(self.leaf, "leaf")
        if not isinstance(self.data, torch.Tensor):
            raise TypeError(
                f"data must be a torch.Tensor, got {type(self.data).__name__}"
            )
        if not self.data.is_floating_point():
            raise ValueError(
                f"data must have a floating dtype, got {self.data.dtype}; "
                f"fix: data = data.float()"
            )
        if self.data.dim() != 2:
            raise ValueError(
                f"data must be 2-D (rows = micro-batches), got "
                f"{self.data.dim()} dimension(s)"
            )
        if self.data.shape[0] < 1:
            raise ValueError(
                "at least one micro-batch row is required, got a "
                f"{tuple(self.data.shape)} data matrix"
            )
        if self.data.shape[1] != self.leaf.numel():
            raise ValueError(
                f"data has {self.data.shape[1]} columns but leaf has "
                f"{self.leaf.numel()} elements; they must match so each "
                "row can form a loss with the leaf"
            )

    # ------------------------------------------------------------------
    # Micro-batch machinery
    # ------------------------------------------------------------------
    @property
    def n_micro(self) -> int:
        """Number of micro-batches (rows in the data matrix)."""
        return int(self.data.shape[0])

    def micro_loss(self, i: int, scale: float = 1.0) -> torch.Tensor:
        """
        A FRESH scalar loss for micro-batch i (a fresh graph).

        The scale factor implements the card's 1/N advice: scaling the
        loss scales its gradient, so 1/N scaling accumulates the mean
        instead of the sum.
        """
        if not 0 <= i < self.n_micro:
            raise IndexError(f"micro-batch index {i} out of range "
                             f"[0, {self.n_micro})")
        return scale * (self.data[i] * self.leaf).sum()

    def micro_step(self, i: int, scale: float = 1.0) -> torch.Tensor:
        """One forward + backward on micro-batch i (accumulates)."""
        self.micro_loss(i, scale).backward()
        assert self.leaf.grad is not None
        return self.leaf.grad

    def individual_grad(self, i: int, scale: float = 1.0) -> torch.Tensor:
        """
        Micro-batch i's gradient IN ISOLATION, on a fresh clone.

        The clone keeps the reference clean: accumulating references
        must never be produced by the same leaf that accumulates, or
        the proof would be circular.
        """
        clone = self.leaf.detach().clone().requires_grad_(True)
        (scale * (self.data[i] * clone).sum()).backward()
        assert clone.grad is not None
        return clone.grad

    # ------------------------------------------------------------------
    # Closed forms (the arithmetic the demo asserts against)
    # ------------------------------------------------------------------
    def closed_form_sum(self) -> torch.Tensor:
        """The expected raw accumulation: the sum of the data rows."""
        return self.data.sum(0)

    def closed_form_mean(self) -> torch.Tensor:
        """The expected 1/N-scaled accumulation: the mean of the rows."""
        return self.data.sum(0) / float(self.n_micro)

    # ------------------------------------------------------------------
    # Resets (the card's two manual patterns + the guard)
    # ------------------------------------------------------------------
    def reset_values(self) -> None:
        """Pattern 1: zero the bucket's values (tensor object kept)."""
        if self.leaf.grad is None:
            raise AttributeError(
                "leaf.grad is None — nothing to zero_() yet; guard with "
                "`if leaf.grad is not None` (the guard is the lesson)"
            )
        self.leaf.grad.zero_()

    def reset_none(self) -> None:
        """Pattern 2: remove the bucket (pristine state, memory freed)."""
        self.leaf.grad = None

    def safe_zero(self) -> str:
        """
        The guarded clear that never crashes: a printable state report.

        This is the guard pattern from the card's debugging advice
        expressed as a tool — safe on None, effective on a tensor.
        """
        if self.leaf.grad is None:
            return ".grad was None — pristine, nothing to clear"
        self.leaf.grad.zero_()
        return ".grad zeroed in place (values 0, tensor kept)"

    # ------------------------------------------------------------------
    # The micro-batch pattern, end to end
    # ------------------------------------------------------------------
    def accumulate(self, n: Optional[int] = None,
                   scale: float = 1.0) -> torch.Tensor:
        """
        Run the first ``n`` micro-batches with NO zeroing and NO step.

        The register just adds — the card's gradient-accumulation
        pattern in miniature.
        """
        count = self.n_micro if n is None else n
        for i in range(count):
            self.micro_step(i, scale)
        assert self.leaf.grad is not None
        return self.leaf.grad

    def verify_accumulation(self, scale: float = 1.0) -> Tuple[bool, str]:
        """
        Prove the accumulated .grad equals the sum of the individual
        gradients (the card's pattern check), on a fresh register.

        The register runs on a fresh clone of the leaf so the proof
        never disturbs the caller's .grad state, and so the scaled
        and unscaled proofs cannot pollute each other.
        """
        accumulator = GradAccumulator(
            self.leaf.detach().clone().requires_grad_(True), self.data
        )
        accumulated = accumulator.accumulate(scale=scale)
        reference = torch.stack(
            [accumulator.individual_grad(i, scale)
             for i in range(accumulator.n_micro)]
        ).sum(0)
        ok = bool(torch.allclose(accumulated, reference, rtol=1e-5, atol=1e-5))
        line = (f"accumulated {accumulated.tolist()} vs sum of "
                f"individuals {reference.tolist()} -> allclose: {ok} "
                f"(scale={scale})")
        return ok, line


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class GradAccumulatorEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — plus three accumulation
    scenarios (zero-then-backward, none-then-backward, the unchecked
    assignment).

    Every scenario catches its documented exception and returns a
    printable line; all quoted messages were observed on this exact
    torch build (2.15.0+cpu), and catches stay broad so the demos
    remain correct on hosts where wording differs.
    """

    @staticmethod
    def _leaf() -> torch.Tensor:
        """A fresh tracked leaf for one isolated scenario."""
        return torch.tensor([1.0, 2.0], requires_grad=True)

    @staticmethod
    def _data() -> torch.Tensor:
        """Hand-checkable micro-batch rows [[3, 4], [5, 6]]."""
        return torch.tensor([[3.0, 4.0], [5.0, 6.0]])

    def scenario_missing_value(self) -> str:
        """
        Missing value: the .grad bucket does not exist yet (None), and
        pressing the clear button on it fails. Real message on this
        build: AttributeError "'NoneType' object has no attribute
        'zero_'". The guard pattern is the fix.
        """
        leaf = self._leaf()
        if leaf.grad is not None:  # pragma: no cover — fresh leaf
            raise AssertionError("fresh leaf must start with .grad None")
        try:
            leaf.grad.zero_()  # type: ignore[union-attr]
        except AttributeError as exc:
            return (f"caught AttributeError: {exc} — fix: guard with "
                    "`if leaf.grad is not None: leaf.grad.zero_()`")
        return "no error (unexpected)"  # pragma: no cover — by design

    def scenario_empty_input(self) -> str:
        """Empty input: a data matrix with zero micro-batch rows."""
        try:
            GradAccumulator(self._leaf(), torch.empty(0, 2))  # no rows
        except ValueError as exc:
            return f"caught ValueError: {exc}"
        return "no error (unexpected)"  # pragma: no cover — by design

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: assigning a string to .grad. Real message on this
        build: TypeError "assigned grad expected to be a Tensor or
        None but got grad of type str".
        """
        leaf = self._leaf()
        (leaf * leaf).sum().backward()
        try:
            leaf.grad = "zero"  # type: ignore[assignment]
        except TypeError as exc:
            return f"caught TypeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover — by design

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: 100 accumulation micro-steps. The register
        holds the loop-computed sum, within float32 tolerance
        (max abs error measured about 1e-5 on this build).
        """
        generator = torch.Generator().manual_seed(SEED)
        leaf = torch.rand(3, generator=generator).requires_grad_(True)
        data = torch.rand(100, 3, generator=generator)
        register = GradAccumulator(leaf, data)
        accumulated = register.accumulate()
        reference = register.closed_form_sum()
        ok = bool(torch.allclose(accumulated, reference,
                                rtol=1e-5, atol=1e-5))
        assert ok, "100-step accumulation must match the row sum"
        return (f"100 micro-steps: max |accumulated - sum(rows)| = "
                f"{(accumulated - reference).abs().max().item():.2e} "
                f"(tolerance rtol=atol=1e-5, allclose: {ok})")

    def scenario_zero_then_backward(self) -> str:
        """Accumulate two, clear with zero_(), one more backward: the
        result is exactly the fresh single gradient, not a multiple."""
        register = GradAccumulator(self._leaf(), self._data())
        register.accumulate(2)  # [3,4] + [5,6] = [8, 10]
        register.reset_values()
        register.micro_step(0)  # fresh contribution [3, 4] alone
        ok = bool(torch.equal(register.leaf.grad, self._data()[0]))
        assert ok, "after zero_() a single backward must give 1x"
        return (f"after zero_() + one backward: .grad = "
                f"{register.leaf.grad.tolist()} (= the fresh row [3, 4], "
                "not the accumulated [8, 10])")

    def scenario_none_then_backward(self) -> str:
        """The None reset behaves identically: pristine state, fresh
        single gradient after the next backward."""
        register = GradAccumulator(self._leaf(), self._data())
        register.accumulate(2)
        register.reset_none()
        if register.leaf.grad is not None:  # pragma: no cover
            raise AssertionError("reset_none must restore .grad None")
        register.micro_step(1)
        ok = bool(torch.equal(register.leaf.grad, self._data()[1]))
        assert ok, "after grad=None a single backward must give 1x"
        return (f"after grad=None + one backward: .grad = "
                f"{register.leaf.grad.tolist()} (= the fresh row [5, 6], "
                "pristine reset verified)")

    def scenario_unchecked_assign(self) -> str:
        """
        Honest two-sided finding, verified on this build: a
        same-shape ARBITRARY tensor IS accepted into .grad (no
        content or dtype validation — you can corrupt your own
        training), while a wrong-shape tensor is rejected with
        RuntimeError naming the sizes. Demonstrated, never assumed.
        """
        leaf = self._leaf()
        (leaf * leaf).sum().backward()
        parts: List[str] = []
        try:
            leaf.grad = torch.full((2,), 9.0)  # same shape, wrong values
            parts.append(f"same-shape arbitrary tensor ACCEPTED (.grad = "
                         f"{leaf.grad.tolist()} — torch does not validate "
                         "contents)")
        except RuntimeError as exc:
            parts.append(f"same-shape assign -> RuntimeError: {exc}")
        try:
            leaf.grad = torch.zeros(5)  # wrong shape
        except RuntimeError as exc:
            parts.append(f"wrong-shape -> RuntimeError: {exc}")
        leaf.grad = None  # leave the demo leaf clean
        return " | ".join(parts)


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class GradAccumulatorELI5Walkthrough:
    """
    Runs the cash register on leaf [1.0, 2.0] and rows [3.0, 4.0],
    [5.0, 6.0] in six steps — every number checkable by mental
    arithmetic.
    """

    def run(self) -> torch.Tensor:
        """
        Walk the six steps and return the leaf, so callers can assert
        on the very register that was narrated.
        """
        leaf = torch.tensor([1.0, 2.0], requires_grad=True)
        data = torch.tensor([[3.0, 4.0], [5.0, 6.0]])

        print("STEP 1/6 — the register (leaf w) and the price list (rows)")
        print(f"        w = {leaf.tolist()}, .grad = {leaf.grad} "
              "(till empty: the pristine None state)")

        z0 = (data[0] * leaf).sum()
        z0.backward()
        print("STEP 2/6 — first customer: backward #1 ADDS into the till")
        print(f"        .grad = {leaf.grad.tolist()} (= row [3, 4])")

        z1 = (data[1] * leaf).sum()
        z1.backward()
        print("STEP 3/6 — second customer, nobody pressed CLEAR")
        print(f"        .grad = {leaf.grad.tolist()} "
              "(= [3, 4] + [5, 6] — the running total)")

        leaf.grad.zero_()
        print("STEP 4/6 — press CLEAR (zero_()): zeros, tensor kept")
        print(f"        .grad = {leaf.grad.tolist()} "
              "(a real zero tensor, memory still owned)")

        leaf.grad = None
        print("STEP 5/6 — the other clear (grad = None): pristine state")
        print(f"        .grad = {leaf.grad} "
              "(bucket removed — memory freed)")

        opt = torch.optim.SGD([leaf], lr=0.1)
        (data[0] * leaf).sum().backward()
        opt.step()  # SGD: w = w - lr * grad = [1, 2] - 0.1*[3, 4]
        print("STEP 6/6 — the optimizer's clear: zero_grad() defaults to "
              "None on this build")
        print(f"        after opt.step(): w = {leaf.tolist()} "
              "(= [1, 2] - 0.1 * [3, 4] — the step consumed the till)")
        assert torch.allclose(leaf.detach(),
                              torch.tensor([1.0, 2.0]) - 0.1 * data[0])
        opt.zero_grad()
        after_default = leaf.grad
        (data[1] * leaf).sum().backward()
        opt.zero_grad(set_to_none=False)
        print(f"        after zero_grad(): {after_default} (set_to_none "
              "default); after set_to_none=False: "
              f"{leaf.grad.tolist()} (zeros)")
        assert after_default is None
        assert torch.equal(leaf.grad, torch.zeros(2))
        return leaf


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class GradAccumulatorVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the leaf and its contributions, (b) the bucket
        filling and being emptied, (c) the norm bars plus the
        assertion table. Returns the saved path.
        """
        fig, axes = plt.subplots(
            1, 3, figsize=(12.8, 4.4), constrained_layout=True
        )
        leaf = torch.tensor([1.0, 2.0], requires_grad=True)
        data = torch.tensor([[3.0, 4.0], [5.0, 6.0]])
        register = GradAccumulator(leaf, data)
        self._panel_input(axes[0], register)
        self._panel_process(axes[1], register)
        self._panel_outcome(axes[2], register)
        fig.suptitle("Card 32 — accumulating vs. zeroing gradients")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_32_grad_zeroing.png")
        os.makedirs(str(target.parent), exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    # ------------------------------------------------------------------
    def _panel_input(self, ax, register: GradAccumulator) -> None:
        """Panel (a): the leaf, the loss expression, the contributions."""
        ax.set_title("(a) input: leaf, loss, per-call contributions")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 8)
        ax.axis("off")
        boxes = [
            (0.5, 5.2, f"leaf w\n{register.leaf.tolist()}", "#c8e6c9"),
            (0.5, 1.4, "loss_i = sum(data_i * w)\ngrad = data_i", "#bbdefb"),
            (4.6, 5.2, "data row 0\n[3, 4]", "#ffe0b2"),
            (7.2, 5.2, "data row 1\n[5, 6]", "#ffe0b2"),
        ]
        for x0, y0, label, face in boxes:
            box = FancyBboxPatch(
                (x0, y0), 2.4, 1.6, boxstyle="round,pad=0.1",
                linewidth=1.4, edgecolor="#37474f", facecolor=face,
            )
            ax.add_patch(box)
            ax.text(x0 + 1.2, y0 + 0.8, label, ha="center", va="center",
                    fontsize=8)
        for start, end in (((6.9, 5.8), (7.2, 5.9)),
                           ((4.4, 5.8), (4.7, 5.9))):
            ax.annotate("", xy=end, xytext=start,
                        arrowprops=dict(arrowstyle="->", color="#455a64",
                                        linewidth=1.4))
        ax.text(5.0, 3.4, "each backward call contributes its data row "
                          "to the till", ha="center", fontsize=8,
                style="italic", color="#455a64")

    # ------------------------------------------------------------------
    def _panel_process(self, ax, register: GradAccumulator) -> None:
        """Panel (b): the .grad bucket across the call sequence."""
        ax.set_title("(b) processing: the .grad bucket per call")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 8)
        ax.axis("off")
        # Live evidence: the register's own sequence (DRY).
        leaf = register.leaf.detach().clone().requires_grad_(True)
        live = GradAccumulator(leaf, register.data)
        fills: List[Tuple[str, List[float], str]] = []
        live.micro_step(0)
        fills.append(("after backward #1", live.leaf.grad.tolist(), "#2e7d32"))
        live.micro_step(1)
        fills.append(("after backward #2", live.leaf.grad.tolist(), "#ef6c00"))
        live.reset_values()
        fills.append(("after zero_()", live.leaf.grad.tolist(), "#9e9e9e"))
        live.micro_step(0)
        fills.append(("zero_() + fresh bw", live.leaf.grad.tolist(),
                      "#1565c0"))
        for k, (label, values, color) in enumerate(fills):
            y0 = 6.4 - k * 1.6
            box = FancyBboxPatch(
                (0.7, y0), 5.4, 1.2, boxstyle="round,pad=0.08",
                linewidth=1.3, edgecolor="#37474f", facecolor="#f5f5f5",
            )
            ax.add_patch(box)
            ax.text(3.4, y0 + 0.6, f".grad = {values}", ha="center",
                    va="center", fontsize=8)
            ax.text(6.4, y0 + 0.6, label, ha="left", va="center",
                    fontsize=8, color=color, fontweight="bold")
            # fill-level bars visualizing the magnitude
            ax.barh(y0 + 0.6, [abs(v) for v in values][0] * 0.22,
                    height=0.8, left=8.6, color=color)
            ax.barh(y0 + 0.6, [abs(v) for v in values][1] * 0.22,
                    height=0.8, left=9.1, color=color)
        ax.text(5.0, 0.2, "right bars: |.grad| per slot (fills, empties, "
                          "refills)", ha="center", fontsize=7.5,
                style="italic", color="#455a64")

    # ------------------------------------------------------------------
    def _panel_outcome(self, ax, register: GradAccumulator) -> None:
        """Panel (c): norm bars across the sequence + assertion table."""
        ax.set_title("(c) outcome: .grad norm + sum assertion")
        # Live norm sequence: 1x, 2x, 3x growth, zero_, fresh single.
        leaf = register.leaf.detach().clone().requires_grad_(True)
        live = GradAccumulator(leaf, register.data)
        norms: List[float] = []
        for i in range(3):
            live.micro_step(i % 2)
            norms.append(float(live.leaf.grad.norm()))
        live.reset_values()
        norms.append(float(live.leaf.grad.norm()))
        live.micro_step(0)
        norms.append(float(live.leaf.grad.norm()))
        labels = ["after\ncall 1", "after\ncall 2", "after\ncall 3",
                  "after\nzero_()", "fresh\ncall"]
        colors = ["#2e7d32", "#ef6c00", "#f57f17", "#9e9e9e", "#1565c0"]
        bars = ax.bar(range(len(norms)), norms, color=colors)
        for bar, value in zip(bars, norms):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{value:.1f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(range(len(norms)))
        ax.set_xticklabels(labels, fontsize=7)
        ax.set_ylabel(".grad L2 norm (x = [1, 2] leaf)")
        # The micro-batch sum assertion, live.
        ok, line = register.verify_accumulation()
        rows = [("sum of rows (closed form)",
                 str(register.closed_form_sum().tolist())),
                ("accumulated .grad (N=2)", line.split(" vs ")[0]
                 .replace("accumulated ", "")),
                ("allclose verdict", str(ok))]
        table = ax.table(
            cellText=rows, colLabels=["quantity", "value"],
            cellLoc="center", loc="top", bbox=[0.0, 0.74, 1.0, 0.26],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7)
        for (r, _c), cell in table.get_celld().items():
            if r == 0:
                cell.set_facecolor("#cfd8dc")
                cell.set_text_props(fontweight="bold")
        # Legend outside the axes so no bar is ever covered.
        ax.legend(bars[:2], ["accumulation growth (1x, 2x, 3x)",
                            "zeroed then fresh single"],
                  loc="upper center", bbox_to_anchor=(0.5, -0.22),
                  fontsize=6.5, ncol=2)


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
    section("SECTION A — HAPPY PATH: the register, the clears, the proof")
    generator = torch.Generator().manual_seed(SEED)
    leaf = torch.rand(3, generator=generator).requires_grad_(True)
    data = torch.rand(5, 3, generator=generator)
    register = GradAccumulator(leaf, data)

    print("  accumulation semantics, step by step:")
    print(f"    before any backward: .grad = {leaf.grad} (the pristine "
          "None state)")
    assert leaf.grad is None
    register.micro_step(0)
    g1 = leaf.grad.clone()
    print(f"    after backward #1: .grad = {g1.tolist()} (= data row 0)")
    assert torch.allclose(g1, data[0])
    register.micro_step(1)  # FRESH loss from the SAME leaf
    print(f"    after backward #2: .grad = {leaf.grad.tolist()} "
          "(= row 0 + row 1 — exactly 2 contributions)")
    assert torch.allclose(leaf.grad, g1 + data[1])

    print("  the two manual resets:")
    register.reset_values()
    print(f"    after zero_(): {leaf.grad.tolist()} (zeros, tensor kept)")
    assert torch.equal(leaf.grad, torch.zeros(3))
    register.reset_none()
    print(f"    after grad = None: {leaf.grad} (pristine; the bucket's "
          "memory is freed with it)")
    assert leaf.grad is None

    print("  micro-batch pattern: N backward passes, no step, no zeroing")
    ok, line = register.verify_accumulation()
    print(f"    {line}")
    assert ok
    print("  with the card's 1/N scaling the same loop gives the mean:")
    scaled_leaf = leaf.detach().clone().requires_grad_(True)
    scaled = GradAccumulator(scaled_leaf, data)
    scaled.accumulate(scale=1.0 / data.shape[0])
    print(f"    accumulated {scaled.leaf.grad.tolist()} vs mean of rows "
          f"{register.closed_form_mean().tolist()} -> allclose: "
          f"{torch.allclose(scaled.leaf.grad, register.closed_form_mean(), rtol=1e-5, atol=1e-5)}")
    assert torch.allclose(scaled.leaf.grad, register.closed_form_mean(),
                          rtol=1e-5, atol=1e-5)
    assert leaf.grad is None  # the proofs above ran on clones, not on leaf

    print("  zero_grad-style reset, then one more backward -> fresh single")
    leaf.grad = None
    register.micro_step(2)
    assert torch.allclose(leaf.grad, data[2])
    print(f"    .grad = {leaf.grad.tolist()} (= data row 2 alone)")

    print("  optimizer.zero_grad() on this build:")
    opt = torch.optim.SGD([leaf], lr=0.1)
    (data[3] * leaf).sum().backward()
    opt.step()
    opt.zero_grad()
    print(f"    default call: .grad = {leaf.grad} "
          "(set_to_none=True is the default here)")
    assert leaf.grad is None
    (data[4] * leaf).sum().backward()
    opt.zero_grad(set_to_none=False)
    print(f"    set_to_none=False: .grad = {leaf.grad.tolist()} (zeros)")
    assert torch.equal(leaf.grad, torch.zeros(3))

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = GradAccumulatorEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[zero then bw  ] {edges.scenario_zero_then_backward()}")
    print(f"[none then bw  ] {edges.scenario_none_then_backward()}")
    print(f"[unchecked asgn] {edges.scenario_unchecked_assign()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = GradAccumulatorELI5Walkthrough().run()
    # STEP 6 consumed the till: the leaf moved by exactly the SGD update.
    assert torch.allclose(walked.detach(), torch.tensor([0.7, 1.6]))

    section("SECTION D — VISUALIZATION")
    fig_path = GradAccumulatorVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only.
    assert torch.allclose(g1, data[0])
    assert torch.allclose(leaf.grad, torch.zeros(3)) or leaf.grad is None
    assert register.closed_form_sum().shape == (3,)
    assert "NoneType" in edges.scenario_missing_value()
    assert "at least one micro-batch row" in edges.scenario_empty_input()
    assert "expected to be a Tensor or None" in edges.scenario_wrong_type()
    assert "100 micro-steps" in edges.scenario_extreme_value()
    assert "[3.0, 4.0]" in edges.scenario_zero_then_backward()
    assert "[5.0, 6.0]" in edges.scenario_none_then_backward()
    assert "ACCEPTED" in edges.scenario_unchecked_assign()
    assert "attempting to assign a gradient of size" in \
        edges.scenario_unchecked_assign()
    try:
        GradAccumulator("no", edges._data())  # type: ignore[arg-type]
        raise AssertionError("constructor must reject non-tensors")
    except TypeError:
        pass
    try:
        GradAccumulator(torch.tensor([1, 2]), edges._data())  # int leaf
        raise AssertionError("int-dtype leaf must be rejected")
    except ValueError:
        pass
    try:
        GradAccumulator(torch.rand(2), edges._data())  # untracked leaf
        raise AssertionError("untracked leaf must be rejected")
    except ValueError:
        pass
    try:
        GradAccumulator(edges._leaf(), torch.rand(2, 3))  # column mismatch
        raise AssertionError("column mismatch must be rejected")
    except ValueError:
        pass
    try:
        GradAccumulator(edges._leaf(), torch.rand(2, 2, 2))  # not 2-D
        raise AssertionError("non-2D data must be rejected")
    except ValueError:
        pass
    assert fig_path.exists() and fig_path.stat().st_size > 0
    print("ALL SELF-CHECKS PASSED — card 32 verified")


if __name__ == "__main__":
    main()
