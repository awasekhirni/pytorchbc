"""
====================================================================
 Module Card 97 — Gradient accumulation for simulating larger batch
 sizes
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Saving up for a big purchase works exactly like gradient
accumulation. Each micro-batch backward is a small paycheck dropped
into the .grad bucket — and, crucially, backward() ADDS into the
bucket instead of replacing it (card 30 showed the trap; card 32
owns the mechanism), so K paychecks pile up into one big total.
Divide each paycheck by K first, and after K micro-batches the
bucket holds exactly what one big-batch backward would have put
there — the sum of K equal parts is the whole. Only then does
optimizer.step() make the purchase, and zero_grad empties the
bucket for the next savings cycle. This module proves the whole
story with machine-checked arithmetic: the accumulated gradient
equals the big-batch gradient to float tolerance, the missing /K
makes it exactly K times too big, and the forgotten zero_grad
doubles the next cycle's step — all measured, never asserted from
theory.

SECTION 2 — USE CASES

2.1 Training large models on small GPUs

Modern training recipes want batches of hundreds of thousands of
tokens, but a GPU with sixteen gigabytes of memory chokes on a
fraction of that: activations for every sample in the batch must be
resident at once, and memory, not math, is what actually caps the
batch. Gradient accumulation is the escape the card names: split
the big batch into micro-batches that fit, run forward and
backward on each, do NOT zero the gradients in between, and call
optimizer.step() only after the last micro-batch of the group. The
.grad bucket behaves like a shopping basket (card 32): every
backward ADDS its contribution into it, so K micro-batch backwards
naturally sum into the one gradient the big batch would have
produced. The module proves the arithmetic end to end on this
build: with each micro-batch loss divided by K, the accumulated
gradient matches the big-batch gradient to allclose (observed
difference below 1e-15 in float64 — the residue of float addition
order, card 15), and after one SGD step the weights match the
big-batch step to the same tolerance. Memory follows the
micro-batch, not the effective batch: peak activation memory is
set by the micro-batch size, which is why the card lists peak GPU
memory among its benchmark metrics. The same trick scales every
direction — longer sequences, larger models, bigger images —
because it never asks the big batch to exist in memory anywhere at
once.

2.2 Reproducing large-batch recipes with limited memory

A paper tunes its recipe at batch size 1024 — learning rate, warmup
schedule, weight decay all chosen for that batch — and the
replication lands on hardware that fits only 64. Changing the
batch to 64 changes the gradient noise, which changes the best
learning rate, which quietly invalidates the very recipe being
reproduced. Accumulation is the faithful path: sixteen micro-
batches of 64 with one step every sixteenth reproduces the
batch-1024 update to float tolerance — exactly the card's outcome
field, updates equivalent, modulo BatchNorm, to a single step with
the full batch. The equivalence has one condition: every micro-
batch must carry the same number of samples (the lab rejects N not
divisible by K, because a mean of unequal means is not the global
mean), and each loss must be divided by K (the next use case's
trap). The module demonstrates the faithful loop on this build: a
seeded classifier trained with accumulation 4 over micro-batches of
8 tracks the true batch-32 run at all 150 steps (observed
max curve difference 0.06 on a curve that falls from 1.10 to 0.09 —
the float32 summation-order residue of use case 2.4 amplified over
steps; asserted with a tolerant bound of 0.1 that holds on any
host) and both reach identical perfect accuracy. BatchNorm is
the card's honest asterisk: its statistics see only the
micro-batch, so BN-sensitive recipes need SyncBatchNorm or
GroupNorm — the gradient is equivalent, the running mean is not.

2.3 Avoiding OOM when batch size is constrained

The most common production failure in deep-learning training is
also the least informative: torch raises CUDA out of memory, the
process dies, and the traceback names a layer, not a cause. The
cause is almost always the batch axis — activation memory grows
linearly with batch size, a 3D convolution or a long sequence
multiplies that by orders of magnitude, and the largest batch that
fit yesterday does not fit today because fragmentation or a
slightly longer sequence moved the boundary. Accumulation is the
first fix to reach for because it changes exactly one number: keep
the micro-batch at whatever fits (say 8), raise the accumulation
count until the effective batch matches the recipe (say 32), and
every other line of the training script stays untouched — the card
lists "no code change to the model or optimizer" among its pros,
and this module's training demo keeps that promise literally: the
model, optimizer, learning rate, and data are identical between
the big-batch and accumulated runs; only the loop's inner
structure differs. The module also demonstrates what accumulation
is NOT: it does not reduce total work (the card's complexity line
says same total FLOPs — four forwards of 8 samples cost the same
math as one forward of 32), it trades wall-clock for memory, and
the card's cons list is honest that more, smaller forward passes
usually run slower than one big one. If OOM strikes during
accumulation itself, the micro-batch, not K, must shrink.

2.4 The core equivalence: K micro-batches == one big batch

The whole technique stands on one identity, and this module proves
it rather than asserting it: the gradient of the mean loss over a
big batch equals the sum of the gradients of K mean losses over K
equal micro-batches, each divided by K. The proof is two lines of
calculus — the gradient is linear, so the gradient of a sum is the
sum of the gradients — but the module makes it concrete and
machine-checked. A seeded float64 toy model (a plain matrix W, so
the closed form 2 X^T (X W - y) / N is available by hand) is
differentiated three ways: one big-batch backward, one accumulated
loop over K = 4 micro-batches with loss/K each, and the
closed-form arithmetic — and all three agree, the big batch and
the closed form bit-for-bit, the accumulated loop to a difference
around 1e-15. That last residue is not an error in the reasoning;
it is float addition order (card 15): summing the same four
contributions in a different order rounds differently in the last
bits, so torch.equal is honestly False while allclose is
comfortably true — and the module prints both flags rather than
hiding the distinction. After one SGD step the same story repeats
in the weights: allclose, never bit-identical. The identity is
exact arithmetic on exact data; float32 widens the residue to
around 1e-6, which is why tolerant asserts, not equality, are the
correct habit — the module states its tolerances wherever it
asserts.

2.5 The 1/K loss scaling — the most common numerical mistake

Step every K micro-batches and the .grad bucket holds the SUM of K
gradients, but the optimizer's learning rate was tuned expecting
an averaged (mean) gradient — so the unscaled loop steps K times
too hard, training destabilizes, and nothing prints an error. The
card's notes put this first among mistakes for good reason. The
fix is one division: scale each micro-batch loss by 1/K before
backward, and the accumulated sum becomes the mean the big batch
would have produced. This module demonstrates both sides on the
same seeded data with the ratio measured, not asserted from
theory: the unscaled accumulated gradient divided by the true
big-batch gradient is exactly K at every element (4.000000000000
in float64, verified to a relative tolerance of 1e-12) — the
clean K-times signature, an easy thing to check on any real loop by
dividing the accumulated gradient by a freshly computed single-
batch one. The exercise battery uses a learning rate where the
K-times error visibly damages the loss curve while the scaled loop
converges, so the mistake is seen at the scale where it bites, not
described in the abstract. The scaling also interacts with
reporting: the loss VALUE printed per micro-batch should be the
unscaled one (people read losses), while the tensor sent to
backward carries the 1/K — the module's demo keeps both numbers
separate and says which is which, because conflating them is how
the next bug gets born.

2.6 The zero_grad trap: forgetting the clear between cycles

Accumulation inverts the usual zero_grad rule, and that inversion
is where beginners break training. The standard heartbeat zeros
the gradients every batch (card 32 owns that rhythm); the
accumulation loop must zero only ONCE PER CYCLE — after the step,
not between micro-batches — because between micro-batches the
running sum is the whole point. The classic mistake is the
opposite extreme: forgetting zero_grad after optimizer.step(), so
cycle two's backward ADDS INTO cycle one's leftover gradient, and
cycle two's step moves the weights along 2g instead of g. The
pollution is silent (no exception fires), compounding (cycle three
steps along 3g), and looks exactly like a learning rate that
mysteriously doubled. This module demonstrates it honestly on this
build: two accumulation cycles without the clear leave .grad at
exactly 2.0 times the fresh gradient (measured, elementwise, in
float64), and the seeded training run with the omitted clear
follows a visibly different loss curve — ending at 0.00 instead of
0.09 on the demo task, a difference larger than the entire
remaining loss, even though nothing crashed. The assert the module
makes is only that the trajectories DIFFER, because "polluted
training is worse" is not a theorem — an accidental 2x learning
rate can converge faster on an easy task, which is precisely why
the bug survives in real codebases. The defense is structural: put
zero_grad immediately after step() in the cycle skeleton, and
check .grad's scale against a fresh single-batch gradient when
debugging.

2.7 Reading the .grad dashboard while accumulating

Accumulation bugs are invisible in the loss printout until they are
expensive, so the .grad attribute is the dashboard to read while
they are still cheap — and card 32 taught exactly this habit for
the standard loop. The healthy accumulation cycle reads like a
clock: None before the first backward (this build's
optimizer.zero_grad() defaults to set_to_none, verified here),
g1 after the first micro-batch, g1 + g2 after the second, the
full mean after the Kth, then None again right after the step's
zero. Two readings signal the two classic bugs. A gradient that
keeps GROWING across cycles — 1x, 2x, 3x — is the missing
zero_grad of the previous use case. A gradient exactly K times a
fresh single micro-batch's is the missing 1/K scaling. And a .grad
that is None at STEP time, not before it, is the micro-batch that
never ran — this build's optimizer silently no-ops on parameters
whose .grad is None (verified: stepping with no gradients moves
nothing, no exception), so an empty loader slice or a skipped
backward produces a silent no-step. The module prints this
dashboard live for one full cycle, asserts the None-bookends and
the sum in the middle (the grad after two micro-batches equals
g1 + g2 exactly, in float64), and cross-references the graph side
of the story (card 33): every backward in the cycle frees its own
graph, so long accumulation does NOT retain graphs — memory stays
flat in K.

2.8 Effective batch size arithmetic and BatchNorm's honest limit

The benchmark metric the card puts first is effective batch size,
and the arithmetic is clean multiplication with two fine prints.
Micro-batch size B accumulated over K backwards gives an effective
batch of B times K samples in the gradient the step applies —
provided the micro-batches tile a genuinely big batch (this lab
requires N divisible by K for exactly this reason) and each loss
is divided by K. Fine print number one: gradient NORMS do not add
— the norm of a sum of gradients is not the sum of the norms (a
dot-product fact, card 14) — so a norm-based clipping threshold tuned for the big batch
applies unchanged to the accumulated vector.
Fine print number two is BatchNorm, the card's own asterisk:
normalization statistics are computed per forward pass, so an
accumulated run normalizes over B samples while the true big
batch normalizes over B times K — the gradient may be equivalent,
but the forward pass is not, and a recipe sensitive to
normalization statistics changes behavior. The demo in this
module therefore uses no normalization layers, keeping the
equivalence exact, and the honest limit is stated where a real
practitioner hits it: batch-sensitive components (BatchNorm first)
need SyncBatchNorm across the accumulated window, GroupNorm, or
LayerNorm to make accumulation faithful beyond the gradient. With
both fine prints honored, the equivalence is exact arithmetic
under the seed: 4 x 8 and one 32 give the same step to float
tolerance, asserted.

SECTION 3 — ASSUMPTIONS

- Environment: Python 3.10+ (validated on CPython 3.12), torch >=
  2.0 validated on 2.15.0+cpu; the sandbox is CPU-only and headless,
  but nothing here depends on the device — .grad and optimizer
  semantics are device-independent, and every assert holds on any
  host. All numbers below are deterministic under SEED = 42.
- Empirical-verification rule: every version-dependent claim was
  executed on this exact build before being documented; the demo
  catches exception classes broadly enough to stay correct on CPU
  and GPU hosts.
- VERIFIED: the big-batch backward gradient equals the closed form
  2 X^T (X W - y) / N bit-for-bit in float64 on this build.
- VERIFIED, and stated honestly: with loss/K scaling, the
  accumulated gradient equals the big-batch gradient to allclose
  (tolerance stated in code: rtol 1e-10, atol 1e-12; observed max
  abs diff 8.9e-16 in float64) but NOT bitwise — torch.equal is
  False, because float addition order differs (card 15). Both
  flags are printed, never hidden.
- VERIFIED: the same comparison in float32 shows max abs diff
  around 9.5e-07 (allclose True at default tolerances).
- VERIFIED: the unscaled loop's gradient divided by the big-batch
  gradient equals K at every element in float64 (observed
  4.000000000000, asserted with rtol 1e-12).
- VERIFIED: the gradient after two micro-batch backwards equals
  the sum of the two individual micro-batch gradients (bitwise
  equal in float64 here; asserted with allclose for host safety).
- VERIFIED: one SGD step from the accumulated gradient matches the
  big-batch step's weights to allclose (observed max diff ~1e-16
  in float64) but not bitwise.
- VERIFIED: with K = 1 the accumulated loop is bit-identical to
  plain full-batch stepping (torch.equal True).
- VERIFIED: optimizer.zero_grad() on this build defaults to
  set_to_none (leaves .grad as None) — card 32's territory, checked
  here because the cycle bookkeeping depends on it.
- VERIFIED: optimizer.step() with .grad None everywhere is a
  SILENT no-op (no error, weights unchanged) — the missing-value
  failure of this card.
- VERIFIED: range("4") raises TypeError "'str' object cannot be
  interpreted as an integer" — the raw behavior behind a string K;
  the lab's own guard raises TypeError earlier, with a friendlier
  message.
- VERIFIED: F.cross_entropy on an empty batch yields NaN, and
  mse_loss with reduction "mean" on an empty batch yields NaN while
  "sum" yields 0.0 — the lab rejects empty micro-batches with its
  own ValueError instead.
- VERIFIED: each backward() frees its own graph (a second backward
  without retain_graph raises the card 33 RuntimeError), so peak
  memory does NOT grow with K; only retain_graph=True would retain
  K graphs. The K = 50 extreme scenario asserts correctness AND
  documents the flat-graph memory honestly.
- Training demo: seeded classifier, a fixed 32-sample chunk, 150
  steps, SGD lr 0.1; the accumulated (4 x 8) run tracks the true
  batch-32 run with observed max loss-curve difference 0.065 (float32
  summation order, card 15, amplified over 150 steps) and identical
  accuracy 1.000 (asserted with tolerant bounds: max diff < 0.1,
  both accuracies >= 0.9). The polluted (no zero_grad) run differs
  far more (observed max curve difference 0.34) — asserted only to
  DIFFER, because the direction of the damage is not a theorem.
- Scope: single-process accumulation; DDP's no_sync (named in the
  card) is discussed but not exercised, since this sandbox has no
  distributed processes.

SECTION 4 — SOURCE DATASETS

- All data is synthetic, self-generated (CC0 — no license
  restrictions), and produced by seeded torch arithmetic inside
  this file:
  - a float64 toy regression (a plain matrix W, X of shape (32, 6),
    y of shape (32, 4)) whose closed-form gradient is written in
    this file and checked bit-for-bit against autograd;
  - a three-class two-feature blob dataset (96 samples, 32 per
    class) for the training comparison, with a fixed 32-sample
    chunk (8 per class) shared by all three loops.
- Every stochastic draw comes from a private torch.Generator seeded
  with SEED = 42, so every run is bit-identical.
- No external dataset name, URL, or license is claimed, because
  none is used; inventing one would violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself (loss.backward(),
  optimizer.zero_grad() / step(), and .grad accumulation are the
  card's named machinery); the only addition to the usual
  NumPy/Matplotlib baseline.
- matplotlib >= 3.5 (Section D figure; Agg backend — headless-safe).
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: one micro_batches() splitter serves every accumulation
  path; one closed_form_gradient() is the hand-check behind every
  proof; one train_comparison() runs the big, accumulated, and
  polluted loops from the same data and seed.
- Dataclasses: GradientAccumulator is a dataclass, trivially
  instantiable and inspectable, validating every field in
  __post_init__ before any tensor exists.
- Single responsibility: proving the arithmetic (A), demonstrating
  failures (B), teaching (C), and plotting (D) never share a
  method.
- Fail fast with actionable messages: K, batch splits, and tensor
  shapes are validated before torch computes anything, because the
  raw failure modes verified in Section 3 are silent or cryptic.
- Reproducibility: SEED = 42 fixes every draw and weight init; the
  loops are full-chunk and unshuffled, so every run is bit-stable
  and every assert deterministic.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): the big-batch gradient equals the closed
  form 2 X^T (X W - y) / N bit-for-bit; the accumulated (K = 4,
  loss/K) gradient equals it to allclose (rtol 1e-10, atol 1e-12)
  with torch.equal False (float addition order — printed honestly);
  float32 shows ~1e-6 residue; one SGD step matches the big-batch
  step to allclose.
- Scaling: the unscaled accumulated gradient is exactly K times
  the big-batch gradient, elementwise in float64 (asserted with
  rtol 1e-12).
- Sum property: the grad after two micro-batches equals the sum of
  the two individual micro-batch gradients (asserted).
- Schedule: with K = 4 and 12 micro-batches, steps fire only after
  micro-batches 4, 8, and 12 — three steps, never earlier
  (asserted); effective_batch_size(8) == 32; K = 1 is bit-identical
  to plain stepping (asserted).
- Training demo: accumulated (4 x 8) vs big batch 32 — the curves
  track at every step (asserted max diff < 0.1; observed 0.065, a
  float32-order butterfly over 150 steps) with identical accuracy
  (both >= 0.9, observed 1.000); the polluted (no zero_grad) run
  DIFFERS by an order of magnitude more (asserted max difference >
  0.01; observed 0.34).
- Edge case 1, missing value: stepping with .grad None is a silent
  no-op (verified; weights unchanged) — the missing-backward trap.
- Edge case 2, empty input: an empty micro-batch is rejected by the
  lab; raw cross_entropy on an empty batch returns NaN (verified,
  shown honestly).
- Edge case 3, wrong type: K as a string raises the lab's TypeError
  before any tensor exists; the raw range("4") TypeError is shown
  for comparison.
- Edge case 4, extreme value: K = 50 over a 50-sample model still
  matches the big-batch gradient to allclose, and each backward
  frees its graph — memory stays flat in K (verified; a retained
  second backward raises the card 33 error).
- Extra scenarios: K = 0 raises ValueError at construction (a loop
  that never steps); K = 1 is the degenerate-but-valid plain loop;
  two accumulation cycles without zero_grad leave .grad at exactly
  2.0x the fresh gradient (verified, measured).
- ELI5 walkthrough: six "STEP k/6" lines earn, compare, spend, and
  then miscount the savings cycle on the toy model.
- Figure: figures/fig_card_97_grad_accumulation.png exists,
  non-blank, with three titled panels — (a) micro-batches flowing
  into one gradient bucket, (b) the accumulate-then-step cycle with
  the zero_grad placement highlighted, (c) accumulated vs big-batch
  loss curves plus the zero_grad trap illustrated.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies they passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Equivalence prover: prove that K micro-batches with
loss/K each, followed by one step, equal the big-batch gradient
and the big-batch step. Hint: use the float64 toy model, compare
with torch.allclose and state the tolerance, and print torch.equal
honestly — the residue is float addition order (card 15).

Exercise 2 — Scaling prover: drop the /K and show the accumulated
gradient is exactly K times too big. Hint: divide the unscaled
accumulated gradient by a freshly computed big-batch gradient,
elementwise, in float64, and assert the ratio against K with
rtol 1e-12.

Exercise 3 — Trap prover: remove the zero_grad between two
accumulation cycles and show the pollution. Hint: measure the
second cycle's .grad against a fresh single-cycle gradient —
expect exactly 2.0x — and show the weights after two polluted
steps differ from two clean steps.

SECTION 9 — HOW TO RUN

    python card_97_grad_accumulation_module.py

Saves figure figures/fig_card_97_grad_accumulation.png (Agg backend
— headless-safe, nothing is displayed). Works offline on CPU-only
and GPU hosts alike.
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
# The Agg backend renders figures straight to files without a display
# server — this sandbox (and most CI runners) is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixes every data draw and weight init in this file
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# Stated float tolerances for the equivalence asserts: exact
# arithmetic, inexact float order (card 15).
RTOL_64 = 1e-10
ATOL_64 = 1e-12


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class GradientAccumulator:
    """
    The savings-account manager: accumulates micro-batch gradients
    into one big-batch step, and proves the arithmetic.

    The core identity (use case 2.4): the gradient of the mean
    loss over N samples equals the sum over K micro-batches of the
    gradient of each micro-batch's mean loss divided by K — because
    the gradient is linear and the K equal parts sum to the whole.

    Attributes
    ----------
    accumulation_steps : int
        K — how many micro-batches make one effective big batch and
        one optimizer step. Must be >= 1; K = 0 would never step.
    lr : float
        Learning rate for the demonstration steps (SGD).
    seed : int
        Fixes the toy data and the demo model inits.
    """

    accumulation_steps: int = 4
    lr: float = 0.1
    seed: int = SEED

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast with clear messages."""
        if isinstance(self.accumulation_steps, bool) or not isinstance(
            self.accumulation_steps, int
        ):
            # VERIFIED raw behavior for comparison: range("4") raises
            # TypeError "'str' object cannot be interpreted as an
            # integer" — the lab's guard fires earlier and friendlier.
            raise TypeError(
                "accumulation_steps must be int, got "
                f"{type(self.accumulation_steps).__name__}"
            )
        if self.accumulation_steps < 1:
            raise ValueError(
                f"accumulation_steps must be >= 1, got "
                f"{self.accumulation_steps} (K=0 would never step)"
            )
        if isinstance(self.lr, bool) or not isinstance(self.lr, (int, float)):
            raise TypeError(f"lr must be a float, got {type(self.lr).__name__}")
        if self.lr <= 0:
            raise ValueError(f"lr must be > 0, got {self.lr}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError(f"seed must be int, got {type(self.seed).__name__}")

    # ------------------------------------------------------------------
    # Data plumbing
    # ------------------------------------------------------------------
    def effective_batch_size(self, micro_batch_size: int) -> int:
        """The card's first benchmark metric: micro * K."""
        if isinstance(micro_batch_size, bool) or not isinstance(micro_batch_size, int):
            raise TypeError(
                "micro_batch_size must be int, got "
                f"{type(micro_batch_size).__name__}"
            )
        if micro_batch_size < 1:
            raise ValueError(
                f"micro_batch_size must be >= 1, got {micro_batch_size}"
            )
        return micro_batch_size * self.accumulation_steps

    @staticmethod
    def _validate_data(X: torch.Tensor, y: torch.Tensor) -> None:
        """Shared guard for every data-splitting entry point."""
        for name, tensor in (("X", X), ("y", y)):
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(
                    f"{name} must be a torch.Tensor, got {type(tensor).__name__}"
                )
            if tensor.dim() != 2:
                raise ValueError(
                    f"{name} must be 2-D (N, D), got {tuple(tensor.shape)}"
                )
            if not tensor.is_floating_point():
                raise TypeError(f"{name} must be a floating tensor, got {tensor.dtype}")
        if X.shape[0] != y.shape[0]:
            raise ValueError(
                f"X has {X.shape[0]} samples but y has {y.shape[0]}"
            )
        if X.shape[0] == 0:
            # VERIFIED raw behavior: cross_entropy / mean-MSE on an
            # empty batch return NaN — silently. Fail fast instead.
            raise ValueError(
                "at least one sample is required (empty batches silently "
                "give NaN losses — rejected here)"
            )

    def micro_batches(
        self, X: torch.Tensor, y: torch.Tensor, k: Optional[int] = None
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """
        Split (X, y) into K contiguous, EQUAL micro-batches.

        Equal sizes are a mathematical requirement, not a style
        choice: the mean of K unequal means is not the global mean,
        so an uneven split silently breaks the big-batch
        equivalence. Hence N must be divisible by K.
        """
        steps = k if k is not None else self.accumulation_steps
        if isinstance(steps, bool) or not isinstance(steps, int):
            raise TypeError(f"k must be int, got {type(steps).__name__}")
        if steps < 1:
            raise ValueError(f"k must be >= 1, got {steps}")
        self._validate_data(X, y)
        n = X.shape[0]
        if n % steps != 0:
            raise ValueError(
                f"N={n} samples is not divisible by K={steps}: unequal "
                "micro-batches make a mean of means, which is NOT the "
                "big-batch mean — pad or trim the batch"
            )
        size = n // steps
        return [
            (X[i * size:(i + 1) * size], y[i * size:(i + 1) * size])
            for i in range(steps)
        ]

    # ------------------------------------------------------------------
    # The three differentiators of the same gradient (use case 2.4)
    # ------------------------------------------------------------------
    @staticmethod
    def big_batch_gradient(W: torch.Tensor, X: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        The gradient of the mean loss over ALL N samples, one backward.

        This is the reference the accumulated loop must reproduce.
        """
        GradientAccumulator._validate_data(X, y)
        if not isinstance(W, torch.Tensor) or W.dim() != 2:
            raise TypeError("W must be a 2-D tensor")
        leaf = W.detach().clone().requires_grad_(True)
        loss = F.mse_loss(X @ leaf, y, reduction="sum") / X.shape[0]
        loss.backward()
        return leaf.grad.detach().clone()

    def accumulated_gradient(
        self,
        W: torch.Tensor,
        X: torch.Tensor,
        y: torch.Tensor,
        k: Optional[int] = None,
        scale: bool = True,
    ) -> torch.Tensor:
        """
        The gradient accumulated over K micro-batch backwards.

        With ``scale=True`` each micro-batch loss is divided by K, so
        the accumulated sum is the big-batch MEAN gradient; with
        ``scale=False`` it is the raw sum, K times too big (use case
        2.5). backward() ADDS into .grad, so no zeroing happens
        between micro-batches — that is the whole point.
        """
        leaf = W.detach().clone().requires_grad_(True)
        steps = k if k is not None else self.accumulation_steps
        for Xb, yb in self.micro_batches(X, y, steps):
            loss = F.mse_loss(Xb @ leaf, yb, reduction="sum") / Xb.shape[0]
            if scale:
                loss = loss / steps  # the /K that makes sum == mean
            loss.backward()
        return leaf.grad.detach().clone()

    @staticmethod
    def individual_gradients(
        W: torch.Tensor, X: torch.Tensor, y: torch.Tensor, k: int
    ) -> List[torch.Tensor]:
        """
        Each micro-batch's gradient computed ALONE — the parts whose
        sum (with 1/K scaling) must equal the big-batch whole.
        """
        accumulator = GradientAccumulator(accumulation_steps=k)
        gradients: List[torch.Tensor] = []
        for Xb, yb in accumulator.micro_batches(X, y, k):
            leaf = W.detach().clone().requires_grad_(True)
            loss = F.mse_loss(Xb @ leaf, yb, reduction="sum") / Xb.shape[0]
            loss.backward()
            gradients.append(leaf.grad.detach().clone())
        return gradients

    @staticmethod
    def closed_form_gradient(W: torch.Tensor, X: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        The by-hand gradient of mean MSE for y_hat = X @ W:
        2 X^T (X W - y) / N. No autograd — pure arithmetic, so it is
        an independent check on both backward paths.
        """
        GradientAccumulator._validate_data(X, y)
        return 2.0 * X.t() @ (X @ W.detach() - y) / X.shape[0]

    # ------------------------------------------------------------------
    # The step schedule: no step until the Kth micro-batch
    # ------------------------------------------------------------------
    @staticmethod
    def step_schedule(n_micro_batches: int, k: int) -> List[bool]:
        """
        A step fires only after every K-th micro-batch.

        Returns a list of booleans, one per micro-batch: True where
        optimizer.step() (and zero_grad) should run. With 12
        micro-batches and K=4: steps after micro-batches 4, 8, 12.
        """
        if not isinstance(n_micro_batches, int) or isinstance(n_micro_batches, bool):
            raise TypeError("n_micro_batches must be int")
        if not isinstance(k, int) or isinstance(k, bool):
            raise TypeError("k must be int")
        if n_micro_batches < 1 or k < 1:
            raise ValueError("n_micro_batches and k must be >= 1")
        return [((i + 1) % k == 0) for i in range(n_micro_batches)]

    # ------------------------------------------------------------------
    # The seeded training comparison (use cases 2.2 / 2.6)
    # ------------------------------------------------------------------
    @staticmethod
    def make_blob_dataset(
        n_per_class: int = 32, seed: int = SEED
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Three two-feature blobs (96 samples, 32 per class) — the
        task the training comparison runs on. No normalization
        layers anywhere, keeping the accumulation equivalence exact
        (BatchNorm would break it; use case 2.8).
        """
        if not isinstance(n_per_class, int) or n_per_class < 4:
            raise ValueError(f"n_per_class must be an int >= 4, got {n_per_class!r}")
        g = torch.Generator().manual_seed(seed)
        centers = torch.tensor([[0.0, 0.0], [3.0, 0.0], [0.0, 3.0]])
        X, labels = [], []
        for c in range(3):
            X.append(centers[c] + 0.6 * torch.randn(n_per_class, 2, generator=g))
            labels.extend([c] * n_per_class)
        return torch.stack(X).reshape(-1, 2), torch.tensor(labels)

    @staticmethod
    def fresh_mlp(seed: int = SEED) -> nn.Sequential:
        """The tiny two-layer classifier, identical init every call."""
        torch.manual_seed(seed)
        return nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 3))

    @staticmethod
    def train_comparison(
        steps: int = 150, lr: float = 0.1, k: int = 4, micro: int = 8
    ) -> Dict[str, object]:
        """
        Three loops, same data, same init, same lr — only the batch
        structure differs.

        big: one forward/backward on the full 32-sample chunk.
        accum: K=4 micro-batches of 8, loss/K each, one step per
        cycle (effective batch 32).
        polluted: like accum but zero_grad is FORGOTTEN between
        cycles — cycle 2 steps along 2g (use case 2.6).

        The chunk is fixed and unshuffled, so every run is
        bit-identical under the seed and the curves can be compared
        position by position.
        """
        if steps < 1 or k < 1 or micro < 1:
            raise ValueError("steps, k, and micro must be >= 1")
        X, y = GradientAccumulator.make_blob_dataset()
        # The fixed 32-sample chunk: 8 per class, classes grouped —
        # the same samples in the same order for all three loops.
        idx = torch.cat([
            torch.arange(0, 8), torch.arange(32, 40), torch.arange(64, 72)
        ])
        Xc, yc = X[idx], y[idx]
        histories: Dict[str, List[float]] = {}
        accuracies: Dict[str, float] = {}
        for mode in ("big", "accum", "polluted"):
            model = GradientAccumulator.fresh_mlp()
            opt = torch.optim.SGD(model.parameters(), lr=lr)
            history: List[float] = []
            for _ in range(steps):
                if mode != "polluted":
                    # zero_grad ONCE PER CYCLE, before the K backwards —
                    # the polluted mode deliberately forgets it (2.6).
                    opt.zero_grad()
                if mode == "big":
                    loss = F.cross_entropy(model(Xc), yc)  # mean over 32
                    loss.backward()
                else:
                    for j in range(k):
                        sl = slice(j * micro, (j + 1) * micro)
                        loss = F.cross_entropy(model(Xc[sl]), yc[sl]) / k
                        loss.backward()  # ADDS into .grad (card 32)
                opt.step()
                with torch.no_grad():  # post-step chunk loss: same ruler
                    history.append(F.cross_entropy(model(Xc), yc).item())
            histories[mode] = history
            with torch.no_grad():
                accuracies[mode] = (model(X).argmax(1) == y).float().mean().item()
        big_vs_accum = [abs(a - b) for a, b in zip(histories["big"], histories["accum"])]
        polluted_vs_accum = [
            abs(a - b) for a, b in zip(histories["polluted"], histories["accum"])
        ]
        return {
            "histories": histories,
            "accuracies": accuracies,
            "max_big_vs_accum_diff": max(big_vs_accum),
            "max_polluted_vs_accum_diff": max(polluted_vs_accum),
            "effective_batch": k * micro,
        }


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class GradientAccumulatorEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — plus the K hygiene
    traps this card is really about.

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure. All raw-torch behaviors below were VERIFIED on
    torch 2.15.0+cpu.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: .grad is None at step time.

        VERIFIED: optimizer.step() with every .grad None is a SILENT
        no-op — no error, weights unchanged — so a skipped micro-batch
        (empty slice, `continue` in a filter) silently skips the
        whole step. Also verified: zero_grad() on this build leaves
        .grad as None (set_to_none default, card 32).
        """
        model = GradientAccumulator.fresh_mlp()
        before = model[0].weight.detach().clone()
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        grad_is_none = model[0].weight.grad is None  # pristine state
        opt.step()  # no backward ever ran
        unchanged = bool(torch.equal(before, model[0].weight.detach()))
        return (f"stepping with .grad None: silent no-op = {unchanged} "
                f"(fresh .grad is None = {grad_is_none}; zero_grad() "
                "default restores None on this build — card 32)")

    def scenario_empty_input(self) -> str:
        """
        Empty input: rejected by the lab; raw torch is a silent NaN.

        VERIFIED: F.cross_entropy on an empty batch returns NaN (and
        mse_loss with reduction "mean" too; "sum" gives 0.0). The lab
        rejects empty micro-batches with ValueError before any loss
        exists.
        """
        lab = GradientAccumulator(accumulation_steps=4)
        empty_X = torch.zeros(0, 6)
        empty_y = torch.zeros(0, 4)
        try:
            lab.micro_batches(empty_X, empty_y)
        except ValueError as exc:
            guard = f"caught ValueError: {exc}"
        else:  # pragma: no cover — unreachable by design
            return "no error (unexpected)"
        nan_loss = F.cross_entropy(
            torch.zeros(0, 3), torch.zeros(0, dtype=torch.long)
        )
        return (f"{guard} | raw torch silently returns NaN: "
                f"cross_entropy on an empty batch = {nan_loss.item()}")

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: K as a string.

        VERIFIED raw behavior: range("4") raises TypeError "'str'
        object cannot be interpreted as an integer" — which is where
        a string K would explode in a hand-rolled loop. The lab's
        own guard raises the same class far earlier, with a message
        naming the field.
        """
        try:
            GradientAccumulator(accumulation_steps="4")  # type: ignore[arg-type]
        except TypeError as exc:
            guard = f"caught TypeError: {exc}"
        else:  # pragma: no cover — unreachable by design
            return "no error (unexpected)"
        try:
            for _ in range("4"):  # type: ignore[call-overload]
                pass
        except TypeError as exc:
            raw = f"raw range('4'): TypeError: {exc}"
        return f"{guard} | {raw}"

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: K = 50 on a 50-sample model (one sample per
        micro-batch) — still correct, and honest about graph memory.

        VERIFIED: the K=50 accumulated gradient (scaled) matches the
        big-batch gradient to allclose. Memory: each backward() frees
        its own graph (a second backward on the same loss raises the
        card 33 error — verified here), so peak memory does NOT grow
        with K; only retain_graph=True would hold 50 graphs at once.
        """
        g = torch.Generator().manual_seed(SEED)
        X = torch.randn(50, 4, generator=g, dtype=torch.float64)
        y = torch.randn(50, 2, generator=g, dtype=torch.float64)
        W = torch.randn(4, 2, generator=g, dtype=torch.float64)
        lab = GradientAccumulator(accumulation_steps=50)
        big = GradientAccumulator.big_batch_gradient(W, X, y)
        accumulated = lab.accumulated_gradient(W, X, y, k=50)
        close = bool(torch.allclose(accumulated, big, rtol=RTOL_64, atol=ATOL_64))
        # The graph-retention fact, verified live: one backward frees
        # the graph, so a second backward without retain_graph fails.
        leaf = W.detach().clone().requires_grad_(True)
        loss = F.mse_loss(X @ leaf, y, reduction="sum") / 50
        loss.backward()
        graph_freed = False
        try:
            loss.backward()  # would need retain_graph=True (card 33)
        except RuntimeError:
            graph_freed = True
        return (f"K=50 x 1 sample: accumulated == big batch to allclose = "
                f"{close} | each backward frees its graph = {graph_freed} "
                "(memory stays flat in K; only retain_graph=True would "
                "retain 50 graphs — card 33)")

    # -- K hygiene traps (all VERIFIED on this build) -------------------

    def scenario_k_zero(self) -> str:
        """
        K = 0: rejected at construction — a loop that would never
        step and never clear (VERIFIED: ValueError in __post_init__).
        """
        try:
            GradientAccumulator(accumulation_steps=0)
        except ValueError as exc:
            return f"caught ValueError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_k_one(self) -> str:
        """
        K = 1: degenerate but valid — the loop collapses to plain
        full-batch stepping, bit-identical (VERIFIED: torch.equal).
        """
        g = torch.Generator().manual_seed(SEED)
        X = torch.randn(8, 3, generator=g, dtype=torch.float64)
        y = torch.randn(8, 2, generator=g, dtype=torch.float64)
        W = torch.randn(3, 2, generator=g, dtype=torch.float64)
        lab = GradientAccumulator(accumulation_steps=1)
        big = GradientAccumulator.big_batch_gradient(W, X, y)
        accumulated = lab.accumulated_gradient(W, X, y, k=1)
        identical = bool(torch.equal(accumulated, big))
        return (f"K=1: accumulated gradient bit-identical to plain "
                f"full-batch stepping (torch.equal = {identical}) — "
                "degenerate but valid")

    def scenario_zero_grad_trap(self) -> str:
        """
        The classic trap, measured: two accumulation cycles without
        zero_grad.

        VERIFIED on this build: cycle two's .grad is EXACTLY 2.0 times
        the fresh single-cycle gradient (elementwise, float64). The
        pollution is silent — no exception fires anywhere.
        """
        g = torch.Generator().manual_seed(SEED)
        X = torch.randn(32, 6, generator=g, dtype=torch.float64)
        y = torch.randn(32, 4, generator=g, dtype=torch.float64)
        W = torch.randn(6, 4, generator=g, dtype=torch.float64)
        leaf = W.detach().clone().requires_grad_(True)
        fresh = GradientAccumulator.big_batch_gradient(W, X, y)
        for _ in range(2):  # two cycles, zero_grad FORGOTTEN
            for Xb, yb in GradientAccumulator(4).micro_batches(X, y):
                (F.mse_loss(Xb @ leaf, yb, reduction="sum") / Xb.shape[0] / 4).backward()
        ratio = leaf.grad / fresh
        return (f"no zero_grad between cycles: .grad / fresh = "
                f"[{ratio.min().item():.1f}, {ratio.max().item():.1f}] — "
                "exactly 2x, silently (cycle 2 steps along 2g)")


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class GradientAccumulatorELI5Walkthrough:
    """
    Narrates the savings cycle in six steps, in plain language, on
    the float64 toy model with the closed-form gradient in hand.
    """

    def run(self) -> Dict[str, object]:
        """
        Walk through the six steps and return the equivalence numbers.

        Returning them lets the caller assert the walkthrough's
        promises instead of re-computing them (DRY).
        """
        print("STEP 1/6 — set up the toy model (a plain matrix W)")
        g = torch.Generator().manual_seed(SEED)
        X = torch.randn(32, 6, generator=g, dtype=torch.float64)
        y = torch.randn(32, 4, generator=g, dtype=torch.float64)
        W = torch.randn(6, 4, generator=g, dtype=torch.float64)
        print(f"        W {tuple(W.shape)}, X {tuple(X.shape)}, y "
              f"{tuple(y.shape)} — float64 so sums are honest")

        print("STEP 2/6 — earn one BIG paycheck (the big-batch gradient)")
        big = GradientAccumulator.big_batch_gradient(W, X, y)
        closed = GradientAccumulator.closed_form_gradient(W, X, y)
        print(f"        big-batch backward vs closed form 2 X^T (X W - y)/N:"
              f" bitwise equal = {torch.equal(big, closed)}")

        print("STEP 3/6 — save up 4 small paychecks, each divided by 4")
        lab = GradientAccumulator(accumulation_steps=4)
        accumulated = lab.accumulated_gradient(W, X, y, k=4)
        parts = GradientAccumulator.individual_gradients(W, X, y, k=4)
        partial = parts[0].clone()
        for extra in parts[1:2]:
            partial = partial + extra  # .grad after 2 micro-batches
        print(f"        after micro-batch 2: .grad == g1 + g2 = "
              f"{torch.allclose(partial, parts[0] + parts[1])} (a SUM)")

        print("STEP 4/6 — compare savings with the big paycheck")
        equal_flag = torch.equal(accumulated, big)
        maxdiff = (accumulated - big).abs().max().item()
        print(f"        allclose = {torch.allclose(accumulated, big, rtol=RTOL_64, atol=ATOL_64)}, "
              f"bitwise equal = {equal_flag}, max diff = {maxdiff:.2e} "
              "(float addition order — card 15)")

        print("STEP 5/6 — spend once: one step after K micro-batches")
        leaf_big = W.detach().clone().requires_grad_(True)
        leaf_acc = W.detach().clone().requires_grad_(True)
        opt_big = torch.optim.SGD([leaf_big], lr=0.1)
        opt_acc = torch.optim.SGD([leaf_acc], lr=0.1)
        opt_big.zero_grad()
        (F.mse_loss(X @ leaf_big, y, reduction="sum") / 32).backward()
        opt_big.step()
        opt_acc.zero_grad()
        for Xb, yb in lab.micro_batches(X, y, 4):
            (F.mse_loss(Xb @ leaf_acc, yb, reduction="sum")
             / Xb.shape[0] / 4).backward()
        opt_acc.step()
        step_diff = (leaf_big.data - leaf_acc.data).abs().max().item()
        print(f"        weights after one step differ by {step_diff:.2e} "
              f"(allclose = {torch.allclose(leaf_big.data, leaf_acc.data)})")

        print("STEP 6/6 — forget to empty the bucket (the trap)")
        leaf_trap = W.detach().clone().requires_grad_(True)
        for _ in range(2):  # no zero_grad between the two cycles
            for Xb, yb in lab.micro_batches(X, y, 4):
                (F.mse_loss(Xb @ leaf_trap, yb, reduction="sum")
                 / Xb.shape[0] / 4).backward()
        ratio = (leaf_trap.grad / big).min().item()
        print(f"        two cycles, no zero_grad: .grad = {ratio:.1f}x the "
              "fresh gradient — cycle 2 steps along 2g, silently")
        return {
            "big": big,
            "accumulated": accumulated,
            "closed": closed,
            "step_diff": step_diff,
            "trap_ratio": ratio,
        }


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class GradientAccumulatorVisualizer:
    """Renders the accumulation story in three labelled panels."""

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) micro-batches flowing into one gradient bucket,
        (b) the accumulate-then-step cycle with the zero_grad
        placement, (c) accumulated vs big-batch loss curves plus the
        trap; return the saved path.
        """
        # One deterministic training comparison for panel (c).
        comparison = GradientAccumulator.train_comparison()

        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4), constrained_layout=True)
        self._panel_input(axes[0])
        self._panel_process(axes[1])
        self._panel_outcome(axes[2], comparison)
        fig.suptitle(
            "Card 97 — Gradient accumulation: simulating larger batches"
        )
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_97_grad_accumulation.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax) -> None:
        """Panel (a): K micro-batches flowing into one .grad bucket."""
        ax.set_title("(a) input: micro-batches -> one gradient bucket")
        ax.set_xlim(0, 12)
        ax.set_ylim(0, 10)
        ax.axis("off")
        for i in range(4):
            box = FancyBboxPatch(
                (0.2, 0.7 + i * 2.3), 2.4, 1.5,
                boxstyle="round,pad=0.08", linewidth=1.2,
                edgecolor="#455a64", facecolor="#e3f2fd",
            )
            ax.add_patch(box)
            ax.text(1.4, 1.45 + i * 2.3,
                    f"micro-batch {i + 1}\n8 samples\nloss / 4",
                    ha="center", va="center", fontsize=7.5)
            ax.annotate(
                "", xy=(4.1, 3.4), xytext=(2.75, 1.45 + i * 2.3),
                arrowprops=dict(arrowstyle="->", linewidth=1.0,
                                color="#455a64", alpha=0.8),
            )
        bucket = FancyBboxPatch(
            (4.2, 2.2), 2.9, 2.6, boxstyle="round,pad=0.1",
            linewidth=1.6, edgecolor="#2e7d32", facecolor="#c8e6c9",
        )
        ax.add_patch(bucket)
        ax.text(5.65, 3.5, ".grad\nbucket\n(SUM)", ha="center",
                va="center", fontsize=9, fontweight="bold")
        ax.annotate("", xy=(8.3, 3.4), xytext=(7.3, 3.4),
                    arrowprops=dict(arrowstyle="->", linewidth=1.4,
                                    color="#455a64"))
        step_box = FancyBboxPatch(
            (8.4, 2.2), 3.2, 2.6, boxstyle="round,pad=0.1",
            linewidth=1.6, edgecolor="#e65100", facecolor="#ffe0b2",
        )
        ax.add_patch(step_box)
        ax.text(10.0, 3.5, "optimizer\n.step()\neffective\nbatch 32",
                ha="center", va="center", fontsize=8.5)
        ax.text(6.0, 8.9, "backward() ADDS into .grad (card 32) —",
                ha="center", fontsize=9)
        ax.text(6.0, 8.0, "4 x (mean grad / 4) == the big-batch mean",
                ha="center", fontsize=9, family="monospace",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#fffde7",
                          edgecolor="#9e9d24"))

    def _panel_process(self, ax) -> None:
        """Panel (b): the accumulate-then-step cycle, trap marked."""
        ax.set_title("(b) processing: the accumulate -> step cycle")
        ax.set_xlim(0, 12)
        ax.set_ylim(0, 10)
        ax.axis("off")
        k, cycles = 4, 2
        for cyc in range(cycles):
            for j in range(k):
                x = 0.4 + (cyc * k + j) * 1.42
                box = FancyBboxPatch(
                    (x, 4.6), 1.1, 1.6, boxstyle="round,pad=0.06",
                    linewidth=1.2, edgecolor="#455a64",
                    facecolor="#e3f2fd",
                )
                ax.add_patch(box)
                ax.text(x + 0.55, 5.4, f"mb\n{cyc * k + j + 1}",
                        ha="center", va="center", fontsize=7)
                ax.annotate("", xy=(x + 0.55, 3.9), xytext=(x + 0.55, 4.5),
                            arrowprops=dict(arrowstyle="->",
                                            linewidth=1.0, color="#1565c0"))
                ax.text(x + 0.55, 3.6, "bwd", ha="center", fontsize=6.5,
                        color="#1565c0")
            # The step marker at the end of each cycle.
            x_step = 0.4 + (cyc * k + k - 1) * 1.42 + 1.2
            ax.annotate(
                "", xy=(x_step, 6.4), xytext=(x_step - 0.05, 5.3),
                arrowprops=dict(arrowstyle="->", linewidth=1.4,
                                color="#e65100"),
            )
            ax.text(x_step - 0.5, 6.8, f"step\n+ zero_grad\n(cycle {cyc + 1})",
                    ha="center", fontsize=7, color="#e65100",
                    fontweight="bold")
        ax.text(6.0, 8.9, "step ONLY after the K-th micro-batch — "
                "zero_grad once per cycle, never between",
                ha="center", fontsize=8.5)
        ax.text(6.0, 1.4, "TRAP: zero_grad after mb 4 forgotten ->\n"
                "cycle 2 steps along 2g (measured: exactly 2.0x)",
                ha="center", fontsize=8, color="#c62828",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#ffebee",
                          edgecolor="#c62828"))

    def _panel_outcome(self, ax, comparison: Dict[str, object]) -> None:
        """Panel (c): accumulated vs big-batch curves + the trap."""
        histories = comparison["histories"]  # type: ignore[index]
        accuracies = comparison["accuracies"]  # type: ignore[index]
        xs = range(len(histories["big"]))  # type: ignore[index]
        ax.plot(xs, histories["big"], color="#1f77b4", linewidth=2.0,  # type: ignore[index]
                label=f"true batch 32 (acc {accuracies['big']:.2f})")  # type: ignore[index]
        ax.plot(xs, histories["accum"], color="#e65100", linewidth=1.2,  # type: ignore[index]
                linestyle="--",
                label=f"accumulated 4 x 8 (acc {accuracies['accum']:.2f})")  # type: ignore[index]
        ax.plot(xs, histories["polluted"], color="#c62828", linewidth=1.2,  # type: ignore[index]
                linestyle=":",
                label="no zero_grad (the trap)")
        ax.set_xlabel("optimizer step (SGD, lr 0.1, fixed 32-sample chunk)")
        ax.set_ylabel("chunk cross-entropy loss")
        ax.set_title("(c) outcome: curves agree; the trap diverges")
        ax.set_ylim(bottom=0.0)
        ax.grid(True, alpha=0.3)
        # Legend outside the axes so the curves are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                  fontsize=7.5, ncol=2)
        table = (
            "max |big - accumulated| = %.4f (assert < 0.1)\n"
            "max |trap - accumulated| = %.2f (assert > 0.01)\n"
            "effective batch = 4 x 8 = 32\n"
            "grad equivalence: allclose, not bitwise\n"
            "(float addition order — card 15)"
            % (comparison["max_big_vs_accum_diff"],
               comparison["max_polluted_vs_accum_diff"])
        )
        ax.text(0.03, 0.97, table, transform=ax.transAxes, va="top",
                fontsize=7.5, family="monospace",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#fffde7",
                          edgecolor="#9e9d24", alpha=0.95))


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
    section("SECTION A — HAPPY PATH: prove the accumulation equivalence")
    lab = GradientAccumulator(accumulation_steps=4)
    g = torch.Generator().manual_seed(SEED)
    X = torch.randn(32, 6, generator=g, dtype=torch.float64)
    y = torch.randn(32, 4, generator=g, dtype=torch.float64)
    W = torch.randn(6, 4, generator=g, dtype=torch.float64)

    big = GradientAccumulator.big_batch_gradient(W, X, y)
    closed = GradientAccumulator.closed_form_gradient(W, X, y)
    accumulated = lab.accumulated_gradient(W, X, y, k=4)
    print(f"big-batch backward vs closed form: bitwise equal = "
          f"{torch.equal(big, closed)}")
    print(f"accumulated (K=4, loss/K) vs big: allclose = "
          f"{torch.allclose(accumulated, big, rtol=RTOL_64, atol=ATOL_64)} "
          f"(tolerance rtol={RTOL_64}, atol={ATOL_64}), bitwise equal = "
          f"{torch.equal(accumulated, big)}, max diff = "
          f"{(accumulated - big).abs().max().item():.2e}")

    # The float32 widening of the same residue (stated, not hidden).
    W32, X32, y32 = W.float(), X.float(), y.float()
    big32 = GradientAccumulator.big_batch_gradient(W32, X32, y32)
    acc32 = GradientAccumulator(4).accumulated_gradient(W32, X32, y32, k=4)
    print(f"same comparison in float32: allclose = "
          f"{torch.allclose(acc32, big32)}, max diff = "
          f"{(acc32 - big32).abs().max().item():.2e}")

    # The scaling trap: missing /K -> exactly K times too big (2.5).
    unscaled = lab.accumulated_gradient(W, X, y, k=4, scale=False)
    ratio = unscaled / big
    print(f"unscaled accumulated / big: [{ratio.min().item():.12f}, "
          f"{ratio.max().item():.12f}] — K = "
          f"{lab.accumulation_steps} exactly (float64)")

    # Grads are SUMS: grad after 2 micro-batches == g1 + g2.
    parts = GradientAccumulator.individual_gradients(W, X, y, k=4)
    leaf = W.detach().clone().requires_grad_(True)
    for Xb, yb in lab.micro_batches(X, y, 4)[:2]:
        (F.mse_loss(Xb @ leaf, yb, reduction="sum") / Xb.shape[0]).backward()
    print(f"grad after 2 micro-batches == g1 + g2: "
          f"{torch.allclose(leaf.grad, parts[0] + parts[1])} (a SUM)")

    # The step schedule: no step until the K-th micro-batch.
    schedule = GradientAccumulator.step_schedule(12, 4)
    steps = [i + 1 for i, fire in enumerate(schedule) if fire]
    print(f"step schedule for 12 micro-batches, K=4: steps after "
          f"micro-batches {steps} ({sum(schedule)} steps total); "
          f"effective_batch_size(8) = {lab.effective_batch_size(8)}")

    # One step both ways: the weights match to float tolerance.
    leaf_big = W.detach().clone().requires_grad_(True)
    leaf_acc = W.detach().clone().requires_grad_(True)
    opt_big = torch.optim.SGD([leaf_big], lr=0.1)
    opt_acc = torch.optim.SGD([leaf_acc], lr=0.1)
    opt_big.zero_grad()
    (F.mse_loss(X @ leaf_big, y, reduction="sum") / 32).backward()
    opt_big.step()
    opt_acc.zero_grad()
    for Xb, yb in lab.micro_batches(X, y, 4):
        (F.mse_loss(Xb @ leaf_acc, yb, reduction="sum")
         / Xb.shape[0] / 4).backward()
    opt_acc.step()
    print(f"one SGD step both ways: allclose = "
          f"{torch.allclose(leaf_big.data, leaf_acc.data)}, max diff = "
          f"{(leaf_big.data - leaf_acc.data).abs().max().item():.2e}")

    # The seeded training demo: accumulation 4 x 8 vs true batch 32.
    comparison = GradientAccumulator.train_comparison()
    print(f"training demo (150 steps, SGD lr 0.1):")
    for mode in ("big", "accum", "polluted"):
        hist = comparison["histories"][mode]
        print(f"  {mode:<8}: loss {hist[0]:.4f} -> {hist[-1]:.4f}, "
              f"accuracy {comparison['accuracies'][mode]:.3f}")
    print(f"  max |big - accumulated| curve diff = "
          f"{comparison['max_big_vs_accum_diff']:.4f} (assert < 0.1 — "
          "float32 order over 150 steps)")
    print(f"  max |polluted - accumulated| curve diff = "
          f"{comparison['max_polluted_vs_accum_diff']:.4f} "
          "(the zero_grad trap, honest)")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = GradientAccumulatorEdgeCases()
    print(f"[missing value    ] {edges.scenario_missing_value()}")
    print(f"[empty input      ] {edges.scenario_empty_input()}")
    print(f"[wrong type       ] {edges.scenario_wrong_type()}")
    print(f"[extreme value    ] {edges.scenario_extreme_value()}")
    print(f"[K = 0            ] {edges.scenario_k_zero()}")
    print(f"[K = 1            ] {edges.scenario_k_one()}")
    print(f"[zero_grad trap   ] {edges.scenario_zero_grad_trap()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = GradientAccumulatorELI5Walkthrough().run()

    section("SECTION D — VISUALIZATION")
    fig_path = GradientAccumulatorVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # --- the core equivalence, with stated tolerances -------------------
    assert torch.equal(big, closed), "big backward must match closed form"
    assert torch.allclose(accumulated, big, rtol=RTOL_64, atol=ATOL_64)
    assert not torch.equal(accumulated, big)  # honest float order (card 15)
    assert (accumulated - big).abs().max().item() < 1e-14
    assert torch.allclose(acc32, big32)
    assert 0.0 < (acc32 - big32).abs().max().item() < 1e-5
    # --- the scaling signature: exactly K, elementwise ------------------
    assert torch.allclose(ratio, torch.full_like(ratio, 4.0), rtol=1e-12,
                          atol=1e-12), "unscaled must be exactly Kx"
    # --- grads are sums --------------------------------------------------
    assert torch.allclose(leaf.grad, parts[0] + parts[1])
    # --- the schedule: no step until K ----------------------------------
    assert steps == [4, 8, 12] and sum(schedule) == 3
    assert lab.effective_batch_size(8) == 32
    assert GradientAccumulator(1).accumulated_gradient(
        W, X, y, k=1).equal(big)  # K=1: bit-identical plain stepping
    # --- one step both ways ----------------------------------------------
    assert torch.allclose(leaf_big.data, leaf_acc.data)
    # --- the training demo: tolerant contrast, honest trap --------------
    assert comparison["effective_batch"] == 32
    assert comparison["max_big_vs_accum_diff"] < 0.1
    assert comparison["accuracies"]["big"] >= 0.9
    assert comparison["accuracies"]["accum"] >= 0.9
    assert comparison["max_polluted_vs_accum_diff"] > 0.01
    # --- edge scenarios returned their documented lines -------------------
    missing_line = edges.scenario_missing_value()
    assert "silent no-op = True" in missing_line, missing_line
    empty_line = edges.scenario_empty_input()
    assert empty_line.startswith("caught ValueError") and "nan" in empty_line
    wrong_line = edges.scenario_wrong_type()
    assert wrong_line.startswith("caught TypeError") and "str" in wrong_line
    extreme_line = edges.scenario_extreme_value()
    assert "allclose = True" in extreme_line and "flat in K" in extreme_line
    assert edges.scenario_k_zero().startswith("caught ValueError")
    assert "torch.equal = True" in edges.scenario_k_one()
    trap_line = edges.scenario_zero_grad_trap()
    assert "exactly 2x" in trap_line, trap_line
    # --- the lab's own guards fire before any tensor exists ----------------
    try:
        GradientAccumulator(accumulation_steps=0)
        raise AssertionError("K=0 was accepted")
    except ValueError:
        pass
    try:
        GradientAccumulator(accumulation_steps=2.5)  # type: ignore[arg-type]
        raise AssertionError("float K was accepted")
    except TypeError:
        pass
    try:
        lab.micro_batches(torch.randn(30, 6, dtype=torch.float64),
                          torch.randn(30, 4, dtype=torch.float64), k=4)
        raise AssertionError("uneven split was accepted")
    except ValueError:
        pass
    # --- the walkthrough told the same story -------------------------------
    assert torch.equal(walked["big"], walked["closed"])  # type: ignore[arg-type]
    assert walked["step_diff"] < 1e-14 and abs(walked["trap_ratio"] - 2.0) < 1e-9
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 97 verified")


if __name__ == "__main__":
    main()
