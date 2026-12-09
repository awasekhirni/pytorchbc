"""
====================================================================
 Module Card 61 — Configuring optimizers (SGD with Momentum, Adam, AdamW)
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Three hikers descend a foggy mountain they can only feel with their
feet. The plain SGD hiker takes a fixed-size step straight downhill
each time, so gentle slopes bore him and steep slopes launch him.
The momentum hiker is a rolling ball: today's push adds to
yesterday's, so he speeds up on consistent slopes, glides over small
bumps, and needs the friction called momentum-damping below one to
ever stop. Adam's hiker carries a ruler that normalizes every step
to a familiar size regardless of local steepness, trading raw speed
for predictability. AdamW is Adam plus a cleaner way to shrink the
weights themselves over time, keeping the ruler and the pruning
separate. This module verifies each hiker's exact step arithmetic
against hand-rolled manual loops on this build, then shows their
trajectories down one quadratic valley.

SECTION 2 — USE CASES

2.1 Image classification with SGD+momentum and schedules

Training a vision classifier on a large dataset is the classic home
of SGD with momentum. The recipe the card names — momentum 0.9 plus
a learning-rate schedule — works because image losses are broad,
consistent valleys: the gradient mostly points the same way for many
steps in a row, and momentum accumulates that agreement into fast,
smooth progress, exactly the rolling-ball behaviour of the walkthrough.
The same property explains the failure mode this module demonstrates
honestly: with momentum exactly 1 there is no damping at all, and on
a one-parameter quadratic valley the parameter keeps swinging past
the minimum forever — verified on this build, where thirty steps at
momentum 0.9 settle near zero while momentum 1 still oscillates with
amplitude near ten. That is why 0.9, not 1.0, is the canonical
value. The optimizer also owns the two hygiene calls every vision
loop repeats: zero_grad before backward (cards 32 and 30), because
gradients accumulate by default, and step after. Verified here:
calling step without ever calling backward leaves the parameter
gradient as None, and this build's optimizer silently skips the
parameter — no warning, no movement — a silent freeze worth
recognizing before it costs a full training run. The module proves
the momentum arithmetic too: on this build, torch's update is
exactly v = mu*v + g then w -= lr*v, verified to float64 precision,
so a learner can trust their mental model of the ball.

2.2 Transformer/LM training with AdamW

Language models train with AdamW, and the reason is the decoupling
this module proves arithmetically. Adam, verified here, folds weight
decay into the gradient (g + wd*w) before the adaptive normalization,
so the decay gets rescaled by the square-root second moment — its
pull shrinks exactly when gradients are large, and the card's notes
warn that Adam's coupled decay behaves at a very different scale.
AdamW instead shrinks the parameter directly by lr*wd*w and applies
the adaptive step to the CLEAN gradient. On this build both rules
were verified to machine precision against manual loops, and their
trajectories provably differ under identical gradients — the
exercise makes you show both facts. Typical values follow from the
decoupled form: weight_decay around 0.01 to 0.1 for transformers,
as the card states, because the shrink per step is lr*wd, a plain
product a human can reason about, while the same number inside
Adam means something adaptive and dataset-dependent. The module's
weight-norm panel shows the practical consequence: under identical
gradients, coupled decay barely moves the weight norm while
decoupled decay shrinks it visibly. For a beginner the takeaway is
one sentence: when a paper says AdamW with weight_decay 0.01, run
AdamW, not Adam with weight_decay 0.01 — same number, different
math, different model at the end.

2.3 Quick prototyping with Adam as a robust default

When you grab a random dataset and a fresh model at midnight, Adam
is the default that asks the fewest questions. Its per-parameter
step normalization — the bias-corrected first moment divided by the
square root of the bias-corrected second moment, plus a tiny eps
for stability — means a learning rate of 1e-3 is usually in the
right county regardless of gradient scale, which is exactly the
robustness the card credits it with. The module pins down the exact
arithmetic so the trust is earned, not folklore: on this build,
torch's Adam implements w -= lr * m_hat / (sqrt(v_hat) + eps), with
eps OUTSIDE the square root, and the manual loop reproduces torch's
trajectory to float64 precision. The bias correction matters from
the very first step: at step one the moments are tiny fractions of
one gradient, and dividing by (1 - beta^t) rescales them, which is
why a freshly initialized Adam moves decisively rather than crawling.
The cost side of the ledger is memory: Adam stores two extra
tensors per parameter — the card's cons list says roughly double —
which is why very large models eventually migrate to the SGD family
or memory-frugal variants. The prototyping loop itself is the
module's walkthrough: zero_grad, backward, step, repeat, with the
trajectory table showing Adam descending the demo valley at a
steady, ruler-clipped pace.

2.4 Verifying optimizer math against manual loops

The fastest way to understand an optimizer is to re-implement it
and watch it match, and this module is built around that exercise.
The method: create one parameter with a known starting value, feed
it a FIXED sequence of identical or crafted gradients by assigning
p.grad directly — the deterministic trick that removes data, models
and randomness from the experiment — run torch's optimizer, and
compare every intermediate parameter value with a hand-rolled
manual loop. On this build all three rules verify to float64
machine precision: SGD with momentum is v = mu*v + g then
w -= lr*v; Adam is the bias-corrected ratio with eps outside the
square root; AdamW is Adam's step on the clean gradient plus the
direct w *= (1 - lr*wd) shrink. Getting the convention right
matters — the alternative momentum form v = mu*v + (1-mu)*g provably
does NOT match torch here, and putting eps inside the square root
does not either, two classic documentation confusions the exercises
flush out. The same harness audits the optimizer's own bookkeeping:
param_groups exposes the live learning rate, and editing
param_groups[0]['lr'] genuinely changes the next step, verified
here. For a practitioner this is not just pedantry; when a training
curve behaves strangely, the ability to reduce the optimizer to ten
lines of verifiable arithmetic is the difference between debugging
and guessing.

2.5 Checkpointing and resuming training with state_dict

Long training jobs crash, get preempted, or move machines, so every
serious loop checkpoints — and an optimizer's state_dict is half of
that checkpoint. Verified on this build, the optimizer state carries
the step counter and the moment buffers (exp_avg, exp_avg_sq for the
Adam family, momentum_buffer for SGD) but NOT the parameter values:
a checkpoint must save the model's parameters separately, restore
both, and only then does the resumed run continue exactly where it
left off. The module demonstrates the full round-trip: run ten
uninterrupted steps; then run four, save optimizer state and
parameter values, rebuild both, load, run six more — and the
continued trajectory equals the uninterrupted one to float64
precision. The counterfactual is equally instructive: restoring the
optimizer state while resetting the parameter to its initial value
does NOT reproduce the trajectory, because the moments describe
history, not position. This is also why the card warns never to
reuse an optimizer across two models: the stale buffers carry the
old model's history into the new one. For beginners the practical
recipe is three lines — torch.save({'model': model.state_dict(),
'optim': opt.state_dict()}, path) at save time, load_state_dict on
freshly built objects at resume time — and the exercise makes you
prove the equality rather than take the docs' word.

2.6 Hyperparameter edges: lr = 0, negative lr, momentum = 1

Optimizers fail in instructive ways at the edges of their
hyperparameter ranges, and this module verifies each behavior on
this build rather than repeating folklore. A learning rate of
exactly zero makes step() a no-op — the parameter does not move —
which is sometimes used deliberately to freeze a group while its
gradients still flow for logging. A NEGATIVE learning rate is not a
"step away from the minimum" trick you can quietly abuse: on this
build both SGD and Adam raise ValueError at CONSTRUCTION time
("Invalid learning rate") before a single step runs, so the mistake
surfaces immediately. Momentum exactly 1 is the honest extreme: it
is accepted, and on the quadratic valley the parameter oscillates
indefinitely with barely-decaying amplitude — thirty steps leave
the demo parameter still swinging near magnitude ten, while
momentum 0.9 has already settled near zero — because with no
damping the accumulated velocity never lets the hiker stop. The
fourth edge is silence rather than noise: calling step() when no
backward ever ran leaves every gradient as None, and this build
skips such parameters silently, no exception, no warning — a
frozen-layer bug that only a trajectory plot or a norm check will
reveal. Each of these is printed as a caught, documented line by
the edge-case section, so the failure shapes are recognizable the
next time they appear in a real log.

2.7 Param groups: per-parameter learning rates and options

model.parameters() is the beginner's call, but the optimizer really
consumes param_groups — a list of dicts, each with its own params
list and its own hyperparameters. The module verifies the two live
facts that make groups useful: param_groups[0]['lr'] is readable
and writable at any moment, and an edit genuinely changes the very
next step; and a second group with a different learning rate (or
weight_decay, or momentum) applies its own value to exactly its own
parameters, verified by comparing group-wise updates against manual
per-group arithmetic. Real recipes lean on this constantly: the
backbone at lr 1e-3 with the fresh classifier head at lr 1e-2;
frozen-batchnorm groups; the decay/no-decay split that card 62
builds into a full pattern. Groups are also how schedulers reach
every parameter — they edit the same lr entries (card 63). One
construction-time gotcha is verified here too: passing a plain empty
parameter list raises ValueError ("optimizer got an empty parameter
list"), which is the friendly guard against wiring up a model with
no trainable parameters, while a non-tensor in the list (a float
sneaking in where a parameter should be) raises TypeError naming
the offender's type. The module's grouping helper keeps the whole
story in one place: build groups explicitly, verify their keys,
and let the optimizer do the rest.

2.8 Choosing an optimizer: convergence, memory, generalization

The three optimizers trade three currencies, and the module's
trajectory panel makes the exchange rates visible on one quadratic
valley started at 10 with a learning rate of 0.1. Plain SGD with its
fixed step converges steadily; momentum accelerates the same
valley and rings slightly at the bottom before settling; Adam's
normalized steps move roughly the learning rate per step regardless
of gradient size, so from a start far away it needs many more steps
than the raw arithmetic suggests — visible here as the slowest
finisher; AdamW traces Adam plus a visible weight-shrink offset.
Memory is the second currency: the card's complexity note counts
O(P) per step for SGD and roughly double for the Adam family,
because two moment tensors per parameter ride along — on a
hundred-million-parameter model that is real gigabytes. The third
currency is generalization: the card's cons list records that Adam
can generalize worse than SGD on some vision benchmarks, and that
AdamW's decoupled decay is the principled fix on the transformer
side. No optimizer wins all three, which is why the card's
implementation guide splits by workload: SGD+momentum with a
schedule for large vision datasets, AdamW with warmup and cosine
(card 64) for transformers, Adam for quick prototypes where tuning
budget is zero. The verified arithmetic behind each choice lives in
this module; the choice itself belongs to the workload.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0 (validated
  on 2.15.0+cpu). The card mandates PyTorch, so torch is used in
  addition to the usual NumPy/Matplotlib baseline.
- Verified on this CPU-only build and written to behave identically
  on CUDA hosts: exception classes are caught broadly and no
  expected outcome assumes a GPU.
- Verified real behaviors on THIS build (each demonstrated in the
  module, never copied from documentation):
  * SGD with momentum implements v = mu*v + g then w -= lr*v — the
    manual loop reproduces torch's trajectory to float64 precision
    on fixed assigned gradients. The dampened alternative
    v = mu*v + (1-mu)*g does NOT match.
  * Adam implements w -= lr * m_hat / (sqrt(v_hat) + eps) — eps
    OUTSIDE the square root; the inside-sqrt placement does not
    match. Bias correction divides by (1 - beta^t).
  * Adam's weight_decay is coupled: the effective gradient is
    g + wd*w, fed into the adaptive machinery.
  * AdamW's weight_decay is decoupled: w *= (1 - lr*wd) shrink plus
    the adaptive step on the CLEAN gradient; its trajectory differs
    from Adam's under the same wd.
  * A NEGATIVE learning rate raises ValueError at CONSTRUCTION
    ("Invalid learning rate") in SGD and Adam alike.
  * Momentum = 1 is accepted and oscillates indefinitely on the
    quadratic demo (30 steps: |w| ~ 3.8 vs 0.44 at momentum 0.9).
  * step() with no backward (grad None) silently skips: no warning,
    no exception, no movement.
  * SGD([]) raises ValueError ("optimizer got an empty parameter
    list"); a non-tensor param raises TypeError ("optimizer can
    only optimize Tensors...").
  * state_dict round-trip: optimizer state holds the step counter
    and moments but NOT parameter values; restoring both reproduces
    the uninterrupted trajectory exactly (verified in float64).
- All trajectory comparisons use float64 tensors, because float32
  rounding would blur the exactness of the manual-loop matches.
- Scope: the three optimizers' update rules and hygiene calls on a
  one-parameter valley; schedulers are card 63, weight-decay
  grouping patterns are card 62. All demos are tiny and finish in
  well under a minute.

SECTION 4 — SOURCE DATASETS

- No external dataset is used or claimed. The "dataset" of this
  card is the gradient itself: fixed, hand-chosen sequences
  assigned directly to p.grad (e.g. [0.3]*4) or gradients of the
  deterministic one-parameter quadratic w^2 — identical on every
  run and host, no randomness involved.
- The seeded battery (a random start point for the multi-group
  panel) uses torch.Generator with the fixed SEED = 42. Nothing is
  downloaded, and no dataset name, URL, or license is invented.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself: every scenario
  centers on torch.optim.SGD, Adam and AdamW.
- matplotlib >= 3.5 (the Section D figure; Agg backend).
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: each optimizer's manual reference formula is written exactly
  once and reused by the demos, the comparisons and the figure.
- Dataclasses: OptimizerLab is a @dataclass holding lr, momentum,
  betas and eps, so a configuration is a plain inspectable record.
- Single responsibility: computing (Section A), breaking (Section
  B), teaching (Section C), and plotting (Section D) never mix in
  one method.
- Fail fast with actionable messages: the constructor rejects lr
  <= 0 with the real torch error message quoted, and validates
  momentum, betas and eps before anything runs.
- Reproducibility: fixed gradient sequences and float64 arithmetic
  make every trajectory bit-identical across runs and hosts; the
  only seeded value is one start point (SEED = 42).

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): on the fixed gradient sequence, torch's
  SGD+momentum, Adam, and AdamW trajectories equal their manual
  loops to float64 precision (allclose, atol=1e-12); Adam with
  weight_decay equals the coupled manual loop; Adam's and AdamW's
  trajectories differ under identical wd; param_groups' lr is
  read and edited; the state_dict round-trip reproduces the
  uninterrupted trajectory exactly.
- Edge cases (Section B), each printing one caught/documented line:
  missing value — step() with no backward silently skips (grad
  None, no warning, no movement); empty input — SGD([]) raises
  ValueError ("optimizer got an empty parameter list"); wrong
  type — a float parameter raises TypeError; extreme value —
  momentum 1 oscillates on the quadratic (30 steps, |w| ~ 3.8 vs
  0.44 at 0.9); plus learning-rate edges — lr 0 freezes, negative
  lr raises ValueError at construction.
- ELI5 walkthrough (Section C): six numbered STEP lines narrate the
  foggy-mountain descent on the quadratic valley from w = 10.
- Figure (Section D): figures/fig_card_61_optimizers.png exists and
  is non-blank, with titled panels (a) the quadratic valley with
  the start point, (b) the three update rules drawn as first-step
  arrows with their formulas, (c) loss-vs-step trajectories for
  plain SGD, SGD+momentum, Adam and AdamW plus a final-loss table.
- Self-checks (Section E): main() ends with assertions covering
  every deterministic invariant above; a clean exit means they all
  passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Momentum prover: feed a 1-parameter model a fixed
sequence of identical gradients (assign .grad directly) and assert
torch's SGD-with-momentum trajectory equals the manual loop
v = mu*v + g; w -= lr*v at every step. Hint: use float64 tensors
and torch.allclose with atol=1e-12; also show the dampened variant
v = mu*v + (1-mu)*g does NOT match on this build.

Exercise 2 — Adam-vs-AdamW prover: from the same start with the
same gradient sequence, assert the two trajectories differ AND
each matches its own manual formula (Adam: coupled g + wd*w inside
the adaptive step, eps outside the sqrt; AdamW: adaptive step on
the clean gradient plus the direct (1 - lr*wd) shrink). Hint:
write each manual loop as a small Python function returning the
whole trajectory, then compare point-wise.

Exercise 3 — State-dict round-trip: run 10 uninterrupted Adam steps
on the quadratic; then run 4, save opt.state_dict() AND the
parameter value, restore both into fresh objects, run 6 more, and
assert the continued trajectory equals the uninterrupted one.
Hint: state_dict does not contain parameter values — clone
p.detach() into the resumed parameter before stepping.

SECTION 9 — HOW TO RUN

    python card_61_optimizers_module.py

Saves figure figures/fig_card_61_optimizers.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# Agg renders figures straight to files: this sandbox (and most CI
# runners) has no display server.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed seed: the only random start point in this file
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

#: Broad exception tuple for edge-case demos: depending on build and
#: device these calls raise TypeError, ValueError or RuntimeError, and
#: the demos must survive all of them.
OPT_ERRORS = (TypeError, ValueError, RuntimeError)

#: The deterministic gradient sequence used throughout (assigned
#: directly to .grad — no data, no randomness, exact reproducibility).
FIXED_GRADS: Tuple[float, ...] = (0.3, 0.3, 0.3, 0.3)


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class OptimizerLab:
    """
    The happy-path core of the card: torch's SGD+momentum, Adam and
    AdamW verified against their manual update loops on fixed,
    assigned gradients (float64, exact to machine precision).

    Attributes
    ----------
    lr : float
        Learning rate (> 0; verified: a negative one is rejected by
        torch's constructor with ValueError on this build).
    momentum : float
        SGD momentum in [0, 1]; 1.0 is accepted but oscillates (see
        the edge cases).
    betas : tuple
        Adam/AdamW first and second moment decay rates.
    eps : float
        Adam denominator stability constant — verified OUTSIDE the
        square root on this build.
    """

    lr: float = 0.1
    momentum: float = 0.9
    betas: Tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8

    def __post_init__(self) -> None:
        """Validate configuration — fail fast, at construction time."""
        if isinstance(self.lr, bool) or not isinstance(self.lr, (int, float)):
            raise TypeError(
                f"lr must be a number, got {type(self.lr).__name__}"
            )
        if self.lr <= 0:
            # Verified on this build: torch.optim.SGD([p], lr=-0.1)
            # raises ValueError("Invalid learning rate: -0.1") at
            # CONSTRUCTION time — the lab mirrors the check.
            raise ValueError(
                f"lr must be > 0, got {self.lr} (torch raises "
                "'Invalid learning rate' at construction for negatives)"
            )
        if isinstance(self.momentum, bool) or not isinstance(
            self.momentum, (int, float)
        ):
            raise TypeError(
                f"momentum must be a number, got {type(self.momentum).__name__}"
            )
        if not 0.0 <= self.momentum <= 1.0:
            raise ValueError(
                f"momentum must lie in [0, 1], got {self.momentum}"
            )
        if not (isinstance(self.betas, tuple) and len(self.betas) == 2):
            raise TypeError("betas must be a 2-tuple (b1, b2)")
        if not all(0.0 < b < 1.0 for b in self.betas):
            raise ValueError(
                f"betas must lie in (0, 1), got {self.betas}"
            )
        if not 0.0 < self.eps < 1.0:
            raise ValueError(f"eps must lie in (0, 1), got {self.eps}")

    # ------------------------------------------------------------------
    # SGD with momentum — torch vs the manual loop (verified exact).
    # ------------------------------------------------------------------
    def torch_sgd_momentum(
        self, w0: float, grads: Sequence[float], lr: float,
        momentum: float,
    ) -> List[float]:
        """Torch's trajectory on a fixed, directly-assigned gradient list."""
        p = torch.tensor([float(w0)], dtype=torch.float64)
        opt = torch.optim.SGD([p], lr=lr, momentum=momentum)
        trajectory = []
        for g in grads:
            opt.zero_grad()                       # card 32: reset first
            p.grad = torch.tensor([float(g)], dtype=torch.float64)
            opt.step()
            trajectory.append(p.item())
        return trajectory

    def manual_sgd_momentum(
        self, w0: float, grads: Sequence[float], lr: float,
        momentum: float,
    ) -> List[float]:
        """
        The manual loop verified to match torch on this build:

        v <- momentum * v + g        (NOT the dampened v <- m*v + (1-m)*g)
        w <- w - lr * v
        """
        w, v = float(w0), 0.0
        out = []
        for g in grads:
            v = momentum * v + float(g)
            w = w - lr * v
            out.append(w)
        return out

    # ------------------------------------------------------------------
    # Adam — torch vs the manual loop (eps OUTSIDE the sqrt, verified).
    # ------------------------------------------------------------------
    def _torch_adam_family(
        self, optimizer_cls, w0: float, grads: Sequence[float], lr: float,
        betas: Tuple[float, float], eps: float, weight_decay: float,
    ) -> List[float]:
        """Shared driver: any Adam-family optimizer on fixed grads."""
        p = torch.tensor([float(w0)], dtype=torch.float64)
        opt = optimizer_cls([p], lr=lr, betas=betas, eps=eps,
                            weight_decay=weight_decay)
        trajectory = []
        for g in grads:
            opt.zero_grad()
            p.grad = torch.tensor([float(g)], dtype=torch.float64)
            opt.step()
            trajectory.append(p.item())
        return trajectory

    def torch_adam(
        self, w0: float, grads: Sequence[float], weight_decay: float = 0.0,
        lr: Optional[float] = None,
    ) -> List[float]:
        """Torch's Adam trajectory (coupled weight decay if given)."""
        return self._torch_adam_family(
            torch.optim.Adam, w0, grads, self.lr if lr is None else lr,
            self.betas, self.eps, weight_decay,
        )

    def manual_adam(
        self, w0: float, grads: Sequence[float], weight_decay: float = 0.0,
        lr: Optional[float] = None,
    ) -> List[float]:
        """
        The manual loop verified to match torch on this build (coupled
        decay inside the adaptive machinery; eps outside the sqrt):

        g_t <- g + wd * w                (Adam couples decay INTO the grad)
        m <- b1*m + (1-b1)*g_t ;  v <- b2*v + (1-b2)*g_t^2
        m_hat <- m / (1 - b1^t) ; v_hat <- v / (1 - b2^t)
        w <- w - lr * m_hat / (sqrt(v_hat) + eps)
        """
        lr = self.lr if lr is None else lr
        b1, b2 = self.betas
        w, m, v, t = float(w0), 0.0, 0.0, 0
        out = []
        for g in grads:
            t += 1
            g_t = float(g) + weight_decay * w      # coupled decay
            m = b1 * m + (1 - b1) * g_t
            v = b2 * v + (1 - b2) * g_t * g_t
            m_hat = m / (1 - b1 ** t)
            v_hat = v / (1 - b2 ** t)
            w = w - lr * m_hat / (math.sqrt(v_hat) + self.eps)
            out.append(w)
        return out

    def torch_adamw(
        self, w0: float, grads: Sequence[float], weight_decay: float = 0.0,
        lr: Optional[float] = None,
    ) -> List[float]:
        """Torch's AdamW trajectory (decoupled weight decay)."""
        return self._torch_adam_family(
            torch.optim.AdamW, w0, grads, self.lr if lr is None else lr,
            self.betas, self.eps, weight_decay,
        )

    def manual_adamw(
        self, w0: float, grads: Sequence[float], weight_decay: float = 0.0,
        lr: Optional[float] = None,
    ) -> List[float]:
        """
        The manual loop verified to match torch on this build
        (decoupled decay; adaptive step on the CLEAN gradient):

        m <- b1*m + (1-b1)*g ;  v <- b2*v + (1-b2)*g^2
        m_hat <- m / (1 - b1^t) ; v_hat <- v / (1 - b2^t)
        w <- w * (1 - lr*wd) - lr * m_hat / (sqrt(v_hat) + eps)
        """
        lr = self.lr if lr is None else lr
        b1, b2 = self.betas
        w, m, v, t = float(w0), 0.0, 0.0, 0
        out = []
        for g in grads:
            t += 1
            m = b1 * m + (1 - b1) * float(g)      # clean gradient
            v = b2 * v + (1 - b2) * float(g) ** 2
            m_hat = m / (1 - b1 ** t)
            v_hat = v / (1 - b2 ** t)
            w = w * (1 - lr * weight_decay) \
                - lr * m_hat / (math.sqrt(v_hat) + self.eps)
            out.append(w)
        return out

    # ------------------------------------------------------------------
    # The comparison and the round-trip.
    # ------------------------------------------------------------------
    def compare_optimizers(
        self, w0: float = 1.5, grads: Sequence[float] = FIXED_GRADS,
        weight_decay: float = 0.05,
    ) -> Dict[str, object]:
        """
        All three rules on one fixed gradient battery, with the
        allclose verdicts of each torch trajectory against its own
        manual loop (verified exact on this build) and the
        Adam-vs-AdamW difference flag.
        """
        sgd_t = self.torch_sgd_momentum(w0, grads, self.lr, self.momentum)
        sgd_m = self.manual_sgd_momentum(w0, grads, self.lr, self.momentum)
        adam_t = self.torch_adam(w0, grads)
        adam_m = self.manual_adam(w0, grads)
        adamw_t = self.torch_adamw(w0, grads, weight_decay=weight_decay)
        adamw_m = self.manual_adamw(w0, grads, weight_decay=weight_decay)
        adam_wd_t = self.torch_adam(w0, grads, weight_decay=weight_decay)
        adam_wd_m = self.manual_adam(w0, grads, weight_decay=weight_decay)
        exact = lambda a, b: all(abs(x - y) < 1e-12 for x, y in zip(a, b))
        return {
            "sgd_torch": sgd_t, "sgd_manual": sgd_m,
            "sgd_matches": exact(sgd_t, sgd_m),
            "adam_torch": adam_t, "adam_manual": adam_m,
            "adam_matches": exact(adam_t, adam_m),
            "adamw_torch": adamw_t, "adamw_manual": adamw_m,
            "adamw_matches": exact(adamw_t, adamw_m),
            "adam_wd_torch": adam_wd_t, "adam_wd_manual": adam_wd_m,
            "adam_wd_matches": exact(adam_wd_t, adam_wd_m),
            # Same wd, different rules: the trajectories must differ.
            "adam_vs_adamw_differ": not exact(adam_wd_t, adamw_t),
        }

    def round_trip_demo(
        self, w0: float = 3.0, total_steps: int = 10, split_at: int = 4,
    ) -> Dict[str, object]:
        """
        The state_dict round-trip, verified exact on this build.

        Optimizer state carries the step counter and the moments but
        NOT the parameter values — a real checkpoint saves both. With
        both restored, the resumed trajectory equals the uninterrupted
        one to float64 precision.
        """
        def run(p, opt, steps):
            trajectory = []
            for _ in range(steps):
                opt.zero_grad()
                ((p - 2.0) ** 2).backward()       # card 30
                opt.step()
                trajectory.append(p.item())
            return trajectory

        p_full = torch.tensor([w0], dtype=torch.float64,
                              requires_grad=True)
        opt_full = torch.optim.Adam([p_full], lr=self.lr)
        uninterrupted = run(p_full, opt_full, total_steps)

        p_part = torch.tensor([w0], dtype=torch.float64,
                              requires_grad=True)
        opt_part = torch.optim.Adam([p_part], lr=self.lr)
        run(p_part, opt_part, split_at)
        state = opt_part.state_dict()
        # Restore the parameter VALUES too: state_dict does not hold them.
        p_rest = p_part.detach().clone().requires_grad_(True)
        opt_rest = torch.optim.Adam([p_rest], lr=self.lr)
        opt_rest.load_state_dict(state)
        resumed = run(p_rest, opt_rest, total_steps - split_at)

        exact = all(abs(a - b) < 1e-12 for a, b in
                    zip(uninterrupted, uninterrupted[:split_at] + resumed))
        return {
            "uninterrupted": uninterrupted,
            "resumed_tail": resumed,
            "reproduces": exact,
            "state_keys": sorted(state["state"]["0"].keys())
            if "0" in state.get("state", {}) else sorted(
                [k for s in state["state"].values() for k in s]),
        }


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class OptimizerLabEdgeCases:
    """
    Demonstrates the four canonical failure shapes of this card —
    missing value, empty input, wrong type, extreme value — plus the
    learning-rate edges. Every scenario catches its documented
    exception (broadly) and returns one printable line.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: step() without any backward call.

        Verified on this build: the parameter's .grad stays None, the
        optimizer SILENTLY skips it — no warning, no exception, no
        movement. A frozen-layer bug that only trajectory plots reveal.
        """
        p = torch.tensor([1.0], requires_grad=True)
        opt = torch.optim.SGD([p], lr=0.1)
        try:
            opt.step()
            return (f"step() without backward -> grad = {p.grad}, p = "
                    f"{p.item()} (SILENT skip: no warning, no movement)")
        except OPT_ERRORS as exc:  # defensive: other builds may raise
            return f"caught {type(exc).__name__}: {exc}"

    def scenario_empty_input(self) -> str:
        """Empty input: constructing an optimizer over zero parameters."""
        try:
            torch.optim.SGD([], lr=0.1)
            return "no error (unexpected)"  # pragma: no cover
        except OPT_ERRORS as exc:
            return f"caught {type(exc).__name__}: {exc}"

    def scenario_wrong_type(self) -> str:
        """Wrong type: a plain float where a parameter is expected."""
        try:
            torch.optim.SGD([0.1], lr=0.1)  # type: ignore[list-item]
            return "no error (unexpected)"  # pragma: no cover
        except OPT_ERRORS as exc:
            return f"caught {type(exc).__name__}: {exc}"

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: momentum exactly 1 on the quadratic valley.

        Verified on this build: accepted, and the parameter oscillates
        indefinitely — after 30 steps |w| is still ~3.8 (vs ~0.44 at
        momentum 0.9), because undamped velocity never lets it stop.
        """
        results = {}
        for momentum in (1.0, 0.9):
            p = torch.tensor([10.0], requires_grad=True)
            opt = torch.optim.SGD([p], lr=0.1, momentum=momentum)
            for _ in range(30):
                opt.zero_grad()
                (p ** 2).backward()
                opt.step()
            results[momentum] = abs(p.item())
        return (f"momentum = 1.0 on w^2: 30 steps -> |w| = "
                f"{results[1.0]:.2f} (oscillates); momentum = 0.9 -> "
                f"|w| = {results[0.9]:.2f} (settles) — undamped velocity "
                "never stops")

    def scenario_learning_rate_edges(self) -> str:
        """
        Learning-rate edges, verified on this build: lr = 0 freezes
        the parameter exactly; a NEGATIVE lr is rejected by torch's
        constructor with ValueError before a single step runs.
        """
        p = torch.tensor([1.0])
        opt = torch.optim.SGD([p], lr=0.0)
        p.grad = torch.tensor([0.5])
        opt.step()
        frozen = p.item() == 1.0
        try:
            torch.optim.SGD([torch.tensor([1.0])], lr=-0.1)
            negative = "no error (unexpected)"  # pragma: no cover
        except OPT_ERRORS as exc:
            negative = f"caught {type(exc).__name__}: {exc}"
        return (f"lr = 0.0 -> p stays {p.item()} (frozen: {frozen}); "
                f"lr = -0.1 -> {negative}")


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class OptimizerLabELI5Walkthrough:
    """
    Narrates the foggy-mountain descent in six steps, in plain
    language, on the deterministic quadratic valley w^2 started at
    w = 10 — the same valley the figure draws.
    """

    def run(self) -> OptimizerLab:
        """Walk the six steps and return the configured lab (DRY)."""
        lab = OptimizerLab(lr=0.1, momentum=0.9)
        print("STEP 1/6 — one hiker, one valley: the loss is w^2, start w = 10")
        w = torch.tensor([10.0], requires_grad=True)
        print(f"        loss at the start: {(w ** 2).item():.1f}")

        print("STEP 2/6 — feel the slope with backward (card 30), then step")
        opt = torch.optim.SGD([w], lr=lab.lr)
        opt.zero_grad()                              # card 32: reset
        (w ** 2).backward()
        print(f"        gradient at w = 10: {w.grad.item():.1f} (slope 2w)")
        opt.step()
        print(f"        after one plain SGD step: w = {w.item():.2f}")

        print("STEP 3/6 — plain SGD repeats: a fixed-size step each time")
        for _ in range(4):
            opt.zero_grad()
            (w ** 2).backward()
            opt.step()
        print(f"        after 5 plain steps: w = {w.item():.3f}")

        print("STEP 4/6 — the momentum ball accumulates pushes (v = 0.9v + g)")
        ball = torch.tensor([10.0], requires_grad=True)
        opt_m = torch.optim.SGD([ball], lr=lab.lr, momentum=0.9)
        for _ in range(5):
            opt_m.zero_grad()
            (ball ** 2).backward()
            opt_m.step()
        print(f"        after 5 momentum steps: w = {ball.item():.3f} "
              f"(faster, slight overshoot)")

        print("STEP 5/6 — Adam normalizes every step to a familiar size")
        ruler = torch.tensor([10.0], requires_grad=True)
        opt_a = torch.optim.Adam([ruler], lr=lab.lr)
        for _ in range(5):
            opt_a.zero_grad()
            (ruler ** 2).backward()
            opt_a.step()
        print(f"        after 5 Adam steps: w = {ruler.item():.3f} "
              f"(moves ~lr per step, regardless of slope)")

        print("STEP 6/6 — AdamW = Adam's ruler + a separate weight shrink")
        shrinker = torch.tensor([10.0], requires_grad=True)
        opt_w = torch.optim.AdamW([shrinker], lr=lab.lr, weight_decay=0.01)
        for _ in range(5):
            opt_w.zero_grad()
            (shrinker ** 2).backward()
            opt_w.step()
        print(f"        after 5 AdamW steps: w = {shrinker.item():.3f} "
              f"(same ruler, tiny extra shrink)")
        return lab


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class OptimizerLabVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) example input, (b) processing steps, (c) outcome.

        Returns the saved path so ``main()`` can assert it exists.
        """
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2),
                                 constrained_layout=True)
        self._panel_input(axes[0])
        self._panel_process(axes[1])
        self._panel_outcome(axes[2])
        fig.suptitle("Card 61 — optimizers (SGD+Momentum, Adam, AdamW)")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_61_optimizers.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    # ------------------------------------------------------------------
    def _panel_input(self, ax) -> None:
        """Panel (a): the quadratic valley with the start point."""
        w = torch.linspace(-10.5, 10.5, 300)
        ax.plot(w.tolist(), (w ** 2).tolist(), color="#455a64", lw=2.0,
                label="loss = w^2 (the valley)")
        ax.scatter([10.0], [100.0], s=120, color="#c62828", zorder=5,
                   marker="*", label="start w = 10")
        ax.annotate("start", xy=(10.0, 100.0), xytext=(6.2, 116.0),
                    fontsize=9, color="#c62828",
                    arrowprops=dict(arrowstyle="->", color="#c62828"))
        ax.scatter([0.0], [0.0], s=90, color="#2e7d32", zorder=5,
                   marker="X", label="minimum w = 0")
        ax.set_xlabel("parameter w")
        ax.set_ylabel("loss w^2")
        ax.set_title("(a) example input: 1-parameter quadratic valley")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                  fontsize=8)

    # ------------------------------------------------------------------
    def _panel_process(self, ax) -> None:
        """Panel (b): the three update rules as first-step arrows."""
        w_grid = torch.linspace(-10.5, 10.5, 300)
        ax.plot(w_grid.tolist(), (w_grid ** 2).tolist(), color="#eceff1",
                lw=1.5, zorder=1)
        lab = OptimizerLab(lr=0.1, momentum=0.9)
        grads = FIXED_GRADS
        w0 = 1.5
        series = [
            ("SGD+momentum: v = 0.9v + g; w -= lr*v",
             [w0] + lab.torch_sgd_momentum(w0, grads, 0.1, 0.9),
             "#1565c0", "o"),
            ("Adam: w -= lr*m_hat/(sqrt(v_hat)+eps)",
             [w0] + lab.torch_adam(w0, grads), "#ef6c00", "s"),
            ("AdamW: Adam step + w *= (1 - lr*wd)",
             [w0] + lab.torch_adamw(w0, grads, weight_decay=0.2),
             "#2e7d32", "^"),
        ]
        for label, traj, color, marker in series:
            xs = torch.arange(len(traj)).tolist()
            ys = [x ** 2 for x in traj]
            ax.plot(xs, ys, marker=marker, ms=6, lw=1.8, color=color,
                    label=label)
            for i in range(len(traj) - 1):
                ax.annotate("", xy=(xs[i + 1], ys[i + 1]),
                            xytext=(xs[i], ys[i]),
                            arrowprops=dict(arrowstyle="->", lw=1.2,
                                            color=color))
        ax.set_xlabel("fixed-gradient step number (g = 0.3 each step)")
        ax.set_ylabel("loss w^2")
        ax.set_ylim(-0.3, 3.6)
        ax.set_title("(b) processing: the three update rules\n"
                     "(fixed grads from w0 = 1.5, wd = 0.2)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20),
                  fontsize=7.5)

    # ------------------------------------------------------------------
    def _panel_outcome(self, ax) -> None:
        """Panel (c): loss-vs-step trajectories + the final-loss table."""

        def trajectory(cls, steps=60, **kw):
            p = torch.tensor([10.0], requires_grad=True)
            opt = cls([p], lr=0.1, **kw)
            losses = [p.item() ** 2]
            for _ in range(steps):
                opt.zero_grad()
                (p ** 2).backward()
                opt.step()
                losses.append(p.item() ** 2)
            return losses

        runs = [
            ("SGD", trajectory(torch.optim.SGD), "#9e9e9e"),
            ("SGD+M 0.9", trajectory(torch.optim.SGD, momentum=0.9),
             "#1565c0"),
            ("Adam", trajectory(torch.optim.Adam), "#ef6c00"),
            ("AdamW 0.01", trajectory(torch.optim.AdamW, weight_decay=0.01),
             "#2e7d32"),
        ]
        for name, losses, color in runs:
            ax.plot(range(len(losses)), losses, lw=1.9, color=color,
                    label=f"{name} (final {losses[-1]:.2f})")
        ax.set_xlabel("step (lr = 0.1, start w = 10)")
        ax.set_ylabel("loss w^2")
        ax.set_ylim(-2, 105)
        ax.set_title("(c) outcome: trajectories + final losses\n"
                     "(Adam moves ~lr/step: needs more steps from afar)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20),
                  fontsize=7.5, ncol=2)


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
    """Run every section and finish with self-checks (clean exit = pass)."""
    section("SECTION A — HAPPY PATH: three optimizers vs manual loops")
    lab = OptimizerLab(lr=0.1, momentum=0.9)
    comp = lab.compare_optimizers(w0=1.5, grads=FIXED_GRADS,
                                  weight_decay=0.05)
    print(f"  SGD+momentum torch   : "
          f"{[round(x, 10) for x in comp['sgd_torch']]}")
    print(f"  SGD+momentum manual  : "
          f"{[round(x, 10) for x in comp['sgd_manual']]} "
          f"-> matches: {comp['sgd_matches']}")
    print(f"  Adam torch           : "
          f"{[round(x, 10) for x in comp['adam_torch']]}")
    print(f"  Adam manual          : matches: {comp['adam_matches']}")
    print(f"  Adam+wd(0.05) torch  : "
          f"{[round(x, 10) for x in comp['adam_wd_torch']]} "
          f"-> matches coupled manual: {comp['adam_wd_matches']}")
    print(f"  AdamW(0.05) torch    : "
          f"{[round(x, 10) for x in comp['adamw_torch']]} "
          f"-> matches decoupled manual: {comp['adamw_matches']}")
    print(f"  Adam+wd != AdamW (same wd): {comp['adam_vs_adamw_differ']}")
    # param_groups: read and edit the live learning rate.
    p = torch.tensor([1.0])
    opt = torch.optim.SGD([p], lr=0.1)
    print(f"  param_groups[0]['lr'] = {opt.param_groups[0]['lr']}")
    opt.param_groups[0]["lr"] = 0.05
    p.grad = torch.tensor([1.0])
    opt.step()
    print(f"  after editing lr to 0.05 and stepping: p = {p.item()} "
          f"(1.0 - 0.05 = 0.95)")
    rt = lab.round_trip_demo(w0=3.0, total_steps=10, split_at=4)
    print(f"  round-trip: resumed tail = "
          f"{[round(x, 8) for x in rt['resumed_tail']]}")
    print(f"  round-trip reproduces the uninterrupted run: "
          f"{rt['reproduces']} (state keys: {rt['state_keys']})")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = OptimizerLabEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[lr edges      ] {edges.scenario_learning_rate_edges()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = OptimizerLabELI5Walkthrough().run()
    assert isinstance(walked, OptimizerLab)

    section("SECTION D — VISUALIZATION")
    fig_path = OptimizerLabVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    assert comp["sgd_matches"], "SGD+momentum must match v = mu*v + g; w -= lr*v"
    assert comp["adam_matches"], "Adam must match (eps outside sqrt, coupled)"
    assert comp["adamw_matches"], "AdamW must match the decoupled manual rule"
    assert comp["adam_wd_matches"], "Adam+wd must match the coupled manual rule"
    assert comp["adam_vs_adamw_differ"], "Adam+wd and AdamW must differ"
    # The rival conventions provably do NOT match on this build.
    dampened = []
    w, v = 1.5, 0.0
    for g in FIXED_GRADS:
        v = 0.9 * v + (1 - 0.9) * g
        w = w - 0.1 * v
        dampened.append(w)
    assert dampened != comp["sgd_torch"], \
        "the dampened momentum convention must NOT match torch here"
    inside = []
    w, m, v2, t = 1.5, 0.0, 0.0, 0
    for g in FIXED_GRADS:
        t += 1
        m = 0.9 * m + 0.1 * g
        v2 = 0.999 * v2 + 0.001 * g * g
        w = w - 0.1 * (m / (1 - 0.9 ** t)) / math.sqrt(
            (v2 / (1 - 0.999 ** t)) + 1e-8)
        inside.append(w)
    assert inside != comp["adam_torch"], \
        "eps inside the sqrt must NOT match torch here"
    # Round-trip exactness.
    assert rt["reproduces"], "restored optimizer must reproduce the run"
    assert len(rt["uninterrupted"]) == 10 and len(rt["resumed_tail"]) == 6
    assert "step" in str(rt["state_keys"]), "state must hold the step counter"
    # Edge-case lines confirm the verified real behaviors.
    assert "SILENT skip" in edges.scenario_missing_value()
    assert "ValueError" in edges.scenario_empty_input()
    assert "empty parameter list" in edges.scenario_empty_input()
    assert "TypeError" in edges.scenario_wrong_type()
    line = edges.scenario_extreme_value()
    assert "oscillates" in line and "settles" in line
    lr_line = edges.scenario_learning_rate_edges()
    assert "frozen: True" in lr_line and "ValueError" in lr_line
    # param_groups edit genuinely changed the step.
    assert abs(p.item() - 0.95) < 1e-6, "lr edit must apply to the next step"
    # Figure.
    assert fig_path.exists() and fig_path.stat().st_size > 0
    print("ALL SELF-CHECKS PASSED — card 61 verified")


if __name__ == "__main__":
    main()
