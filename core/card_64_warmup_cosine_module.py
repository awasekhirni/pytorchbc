"""
====================================================================
 Module Card 64 — Implementing learning rate warmup + cosine decay
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Merging onto a highway at full speed causes crashes, so you ease the
gas pedal up on the ramp first. Warmup is that ramp: for the first
`warmup_steps` steps the learning rate rises linearly from zero to
the base rate, letting an adaptive optimizer like AdamW calibrate its
moment estimates while the steps are still small. Once you reach
cruising speed, cosine decay is the smooth exit ramp: the rate glides
down a cosine wave from the base rate to `eta_min` exactly when the
run's `total_steps` are spent. PyTorch composes both phases with
LambdaLR, a scheduler that asks one Python function — your lambda —
for a multiplier each step and writes base_lr times that multiplier
into the optimizer's param_group. This module builds the standard
transformer schedule, asserts every scheduled rate equals the manual
formula, demonstrates per-STEP stepping (the counter counts batches,
not epochs), and catches what this build really does when the lambda
goes wrong.

SECTION 2 — USE CASES

2.1 Transformer pretraining (standard warmup + cosine)

Every large transformer trained in recent years — GPT-style decoders,
BERT-style encoders, and their descendants — defaults to essentially
this card's schedule: a linear warmup of a few thousand steps, then a
cosine decay to a small floor over the whole run. The card names
transformer pretraining as its first use case scenario because
warmup is not a luxury there, it is load-bearing. Two reasons are
standard. First, attention and layer-norm stacks are sensitive to
the very first weight updates: with randomly initialized weights the
early gradients are large and noisy, and a full-size learning rate
applied to them can spike the loss irrecoverably. Second, AdamW's
second-moment (variance) estimates start uninitialized, so the first
adaptive steps divide by nearly-zero running averages and come out
far too large; a small early learning rate keeps those first steps
harmless while the estimates calibrate. This module implements the
recipe with LambdaLR exactly as a pretraining script would: one
Python lambda returns the multiplier for each step, the warmup branch
rises linearly, the cosine branch decays to eta_min at total_steps,
and every scheduled rate is asserted equal to the manual formula. The
module also demonstrates the two facts an implementer must know:
step zero uses a rate of exactly zero (verified — the very first
batch is a genuine no-op), and the schedule is stepped per BATCH, one
scheduler.step() per optimizer.step(), because total_steps counts
batches. Getting that counting wrong, covered in a later use case, is
the classic silent bug of this recipe.

2.2 Fine-tuning large models on small datasets

Fine-tuning a pretrained model on a small dataset multiplies every
instability of training: the dataset is small, so each batch is a
noisy sample of a narrow distribution; the model is large, so its
early gradients on the new task are large and poorly conditioned;
and the budget is short, so there are few steps left to recover from
a bad start. The card names this as its second use case scenario,
and the standard answer is the same schedule as pretraining, scaled
down: compute total_steps as epochs times steps-per-epoch (the card's
implementation guide says exactly this), spend five to ten percent of
them on warmup, and decay the rest along a cosine to a small eta_min.
The warmup ramp absorbs the mismatch between the pretrained weights
and the new task's loss surface during the most dangerous steps, and
the cosine tail squeezes out the last accuracy from a short run —
the card's pros list calls this out directly. This module's
per-step audit is the fine-tuning script's core loop in miniature:
two epochs of five batches each, one scheduler.step() after every
optimizer.step(), the counter advancing across epoch boundaries. The
assertion that the measured sequence equals the formula with the
global step index is the check that keeps a fine-tuning script honest
— because with a small dataset, one silent off-by-one in the step
count wastes a measurable fraction of the entire run.

2.3 Any training prone to early instability

Some training runs never reach their final accuracy because they die
in the first dozen steps: the loss explodes, overflows to inf or
NaN, and the weights are gone. The card's third use case scenario
names these runs, and its purpose field states the cure — stabilize
early training with a linear warmup before following the cosine. The
mechanism this module demonstrates is deliberately concrete and
deterministic: with warmup, the learning rate at step zero is exactly
zero, verified by reading param_groups right after constructing
LambdaLR, so the first batch cannot move a single weight; by step
warmup_steps the rate has risen linearly to the base rate, verified
against the formula; the decay then proceeds by the cosine branch.
The standard reason warmup works belongs in words rather than a
demonstration: early gradients on freshly initialized (or freshly
re-tasked) weights are large and noisy, adaptive optimizers divide
by uncalibrated moment estimates, and a large rate applied to a
large noisy step overshoots. Any loss-spike comparison on one toy
problem is indicative only — it depends on the problem, the seed,
and the optimizer — so this module asserts the schedule itself, the
part that is a mathematical fact, and states the motivation as the
standard reason. When your own run spikes at step twelve, the
deterministic check this module teaches — print the actual rate at
the actual steps — is the first diagnostic to run.

2.4 Per-step scheduling and the epoch-counter semantics

LambdaLR's internal counter is named last_epoch, and that name is
the single most misleading detail in the whole API, because nothing
about it is intrinsically epochal: the counter simply increments by
one every time scheduler.step() runs, and the lambda is called with
that number. Call the scheduler once per epoch (as card 63 did) and
the counter counts epochs; call it once per batch and it counts
batches — the schedule shape is identical, only the unit of time
changes. This matters because the warmup-plus-cosine recipe is
defined per batch: total_steps is epochs times steps_per_epoch, and
warmup_steps is a fraction of that. Stepping per epoch while
planning per batch silently stretches the schedule by a factor of
steps_per_epoch — warmup takes that many times longer, and the
cosine never lands. This module demonstrates the correct pattern:
one scheduler.step() immediately after every optimizer.step(),
inside the batch loop, with the counter verified to continue
straight across epoch boundaries — two epochs of five steps produce
the sequence for t = 0..10 with no reset between epochs, asserted
against the manual formula. The audit is printed as a table the
learner can read against the lambda. The walkthrough narrates the
same counting in plain words, and the figure's panel (c) plots the
measured per-step curve — reading the x-axis in steps, never in
epochs, is the whole discipline of this use case.

2.5 Reproducing HuggingFace schedules natively

Most practitioners first meet this schedule as a one-liner from
HuggingFace transformers — get_cosine_schedule_with_warmup — which
hides the formula in a library dependency. The card's related-
algorithms list names that helper, and its claude-specific notes
recommend this module's native route precisely when you cannot or
will not take the dependency: implementing the identical schedule
with torch.optim.lr_scheduler.LambdaLR. The native implementation is
small enough to own completely, which this module demonstrates line
by line: a warmup branch returning t over warmup_steps, a cosine
branch returning the closed-form decay divided by the base rate
(LambdaLR multiplies base_lr by the lambda's output, so an absolute
eta_min must be converted to a multiplier), and a construction that
reads back the step-zero rate of exactly zero. Owning the formula
also enables verification a wrapped helper resists: this module
asserts every measured rate equals the manual formula to 1e-12, at
every step from zero to total_steps, including the landing on
eta_min. A schedule reproduced natively can be unit-tested, plotted,
and audited against a paper's stated hyperparameters without
trusting any library's changelog — and the module's no-warmup
comparison curve (warmup_steps = 0 collapses the schedule to a pure
cosine, asserted against its own closed form) is exactly the kind of
sanity check a reimplementation makes cheap.

2.6 Planning and auditing the effective LR curve

A learning rate schedule is a promise: the training plan says the
rate will follow a specific curve, and every downstream decision —
when to snapshot checkpoints, how long warmup needs, what final
rate the run settles into — is made against that promised curve.
The card's benchmark metric "effective LR curve matches plan" makes
auditing the promise a first-class task, and its pros list calls the
schedule predictable. This module's workflow is the audit in
miniature: compute the planned curve from the manual formula, run
the real LambdaLR over the same steps, overlay the two (the
figure's panel (c) does exactly this), and assert pointwise
equality. Any mismatch means the implementation disagrees with the
plan — a warmup off by one, a total_steps miscounted, a lambda with
the wrong branch condition. The module's edge demonstrations are
the audit's most valuable cases: warmup_steps larger than
total_steps makes the rate rise forever and never decay (asserted
strictly increasing), and warmup_steps of zero collapses the curve
to a pure cosine (asserted against the cosine closed form). Both
degenerate shapes are easy to see in a plot and easy to miss in
logs. The same audit table doubles as documentation: pasting the
step, the planned rate, and the measured rate side by side into a
pull request turns "the schedule looks right" into a reviewable
claim.

2.7 Checkpointing and resuming a warmup schedule mid-run

Long pretraining runs are interrupted constantly — preemption,
hardware failure, human decisions — and a warmup schedule adds its
own resume subtlety: the run's position in the ramp or the cosine
must survive the restart, or the resumed run replays rates the first
half already used. This module demonstrates the correct, verified
round-trip: save scheduler.state_dict() mid-schedule, load it into
a fresh LambdaLR built with the SAME lambda, continue stepping, and
the continued sequence is asserted equal to the uninterrupted run,
value for value. The contrast with card 63 is the instructive part:
StepLR computes its next rate by multiplying the optimizer's
current rate, so its state_dict alone resumes wrong, while LambdaLR
recomputes the rate from base_lrs and the lambda — a closed form —
so the scheduler state alone resumes exactly. Two operational notes
come with the demo, both verified on this build: plain functions
are not serialized into the state (the lambda must be re-supplied at
load time; it lives in your code, not your checkpoint), and
last_epoch is restored by the state, so the resumed schedule knows
precisely where it is on the highway ramp. The exercise hands this
pattern over as a ready-made checkpoint recipe — state_dict plus
lambda, load and continue — which is the same pair of steps a
production trainer performs with a torch.save of everything.

2.8 Guarding against broken lambdas in production code

The lambda is user code that the scheduler calls every step, and
that makes it a production risk surface: a schedule that misbehaves
does not crash loudly at construction, it quietly poisons training.
This module demonstrates the two real failure shapes on this build,
both verified empirically rather than assumed. First, a lambda that
returns a negative value: this build accepts it silently — the
learning rate becomes negative with no exception and no warning, an
optimizer stepping "backwards" along the gradient at every step;
the demo prints the negative rate actually written into
param_groups so the silent failure is seen, not imagined. Second, a
lambda that raises: the exception propagates out of
scheduler.step() unchanged — the demo catches the original
RuntimeError raised inside the lambda — so per-step training dies
at the exact step the lambda first goes wrong, which is at least a
loud failure. The defense this module models is fail-fast
validation around the schedule: the core dataclass validates its
fields (warmup_steps a non-negative int, total_steps at least one,
eta_min in range) so construction-time typos die at construction
time, and the assertion suite — every scheduled rate equal to the
formula — converts any silent lambda bug into a test failure.
Written as guard clauses in your own trainer, this is the
difference between a schedule you monitor and a schedule you hope
about.

SECTION 3 — ASSUMPTIONS

- Verified on Python 3.12, torch 2.15.0+cpu, numpy 2.1.3,
  matplotlib 3.9.2 in a CPU-only sandbox; code branches on CUDA
  availability and runs identically on GPU hosts.
- LambdaLR semantics (all verified on this build): construction
  applies the lambda at t = 0 (so a warmup schedule starts at a rate
  of exactly 0.0); each scheduler.step() advances the counter by
  one and applies the lambda at the new t; the counter is a plain
  step counter that never resets across epochs — the name
  "last_epoch" is historical, and per-epoch vs per-step use differs
  only in what one step counts. Demo and figure step per BATCH.
- The card's framework list mentions LinearLR + SequentialLR as the
  composition route; this module implements the identical schedule
  via a single LambdaLR (also card-listed via its cons/notes and
  the standard pretraining recipe) so the formula is one auditable
  Python function.
- Mis-stated task expectation, corrected empirically: a lambda
  returning a negative value is accepted SILENTLY on this build —
  the rate becomes negative with no error and no warning
  (demonstrated, not asserted as an error). A lambda raising an
  exception propagates the original exception out of scheduler.step()
  (demonstrated).
- LambdaLR state_dict round-trip works from the scheduler state
  ALONE on this build (closed-form recomputation from base_lrs,
  contrast with card 63's StepLR); plain-function lambdas are not
  serialized — the same lambda must be re-supplied at load (both
  verified).
- warmup_steps = 0 collapses to a pure cosine (asserted against the
  cosine closed form); warmup_steps > total_steps makes the rate
  strictly rise forever without reaching base_lr (asserted).
- The warmup motivation (early AdamW moment-estimation noise plus
  large early gradients) is stated as the standard reason, not
  demonstrated; only deterministic schedule facts are asserted.
- SEED = 42 formality; all schedule values are deterministic float
  arithmetic, asserted with 1e-12 tolerances.

SECTION 4 — SOURCE DATASETS

- No dataset: the card's input is "an optimizer and the total number
  of training steps". The optimizer wraps one synthetic
  nn.Parameter (torch.zeros(1), CC0, created in this file); scheduler
  math never touches data.
- No external dataset name, URL, or license is claimed or used.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — the card's subject is torch.optim.lr_scheduler
  (LambdaLR and friends).
- matplotlib >= 3.5 (Section D figure; Agg backend, headless-safe).
- Standard library only otherwise: math, dataclasses, pathlib,
  typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the manual formula (lr_formula / multiplier) exists once;
  every assertion, print, and plot reads the same two functions.
- Dataclasses: WarmupCosineLab carries all schedule parameters as
  validated fields; one object schedules, audits, and plots.
- Single responsibility: happy path (A), failure demos (B), ELI5
  narration (C), and plotting (D) are separate classes.
- Fail fast: the constructor rejects wrong types (TypeError) and
  empty/out-of-range values (ValueError) up front — the edge class
  then shows what raw torch does without such guards.
- Reproducibility: SEED = 42 and pure float arithmetic; nothing
  stochastic is asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (A): scheduled_lrs() returns total_steps + 1 rates
  (t = 0..total_steps) equal to the manual formula at 1e-12; with
  the defaults: rate 0.0 at t = 0, 0.1 at t = warmup_steps, landing
  exactly on eta_min = 0.005 at t = total_steps.
- Per-step audit (A): two epochs x five steps yield the t = 0..10
  sequence with the counter continuing across the epoch boundary,
  equal to the formula at global t (asserted).
- Round-trip (A): saving scheduler.state_dict() at t = 6 and
  loading into a fresh LambdaLR (same lambda) continues with a
  sequence identical to the uninterrupted run (asserted, exact).
- Edge cases (B): [missing value] warmup_steps=0 -> pure cosine,
  matches the cosine closed form; [empty input] total_steps=0 ->
  ValueError; [wrong type] warmup_steps="4" -> TypeError;
  [extreme value] warmup_steps=20 > total 12 -> the rate strictly
  rises at every step, never reaching base_lr, never decaying;
  [negative lambda] silently accepted, rate = -0.05, no error or
  warning; [raising lambda] the original RuntimeError propagates
  out of scheduler.step().
- Walkthrough (C): six "STEP k/6" lines narrate the highway ramp:
  build, construct (rate 0.0 at t=0), warmup, cruise, decay,
  read-back.
- Figure: figures/fig_card_64_warmup_cosine.png — (a) the schedule
  shape with shaded warmup/decay regions, (b) the lambda mechanism
  diagram, (c) the measured curve with formula overlay plus the
  no-warmup comparison curve.
- Self-checks: main() asserts every deterministic invariant above
  and prints "ALL SELF-CHECKS PASSED — card 64 verified".

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Formula prover: assert that every step's scheduled rate
equals the manual warmup/cosine formula for a battery of (base_lr,
warmup_steps, total_steps, eta_min) configurations. Hint: one fresh
optimizer and LambdaLR per configuration; optimizer.step() before
scheduler.step() each step; compare with math.isclose(..., rel_tol=1e-12).

Exercise 2 — Pure-cosine prover: show that warmup_steps = 0 reduces
the schedule to the plain cosine closed form and assert it. Hint:
the warmup branch must never trigger; check t = 0 (rate = base_lr
immediately) and the eta_min landing at total_steps.

Exercise 3 — Step-mode auditor: run 2 epochs x 5 steps with one
scheduler.step() per batch and assert the measured sequence equals
the per-step formula with the counter continuing across epochs.
Hint: verify this build's counter semantics first (construct ->
t=0; each step() -> t+1; no reset at epoch boundaries), then assert
the t = 0..10 sequence.

SECTION 9 — HOW TO RUN

    python card_64_warmup_cosine_module.py

Saves figure figures/fig_card_64_warmup_cosine.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # BEFORE pyplot: this sandbox is headless
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import torch
from torch import nn
from torch.optim import SGD
from torch.optim.lr_scheduler import LambdaLR

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed seed: every run of this module is identical
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class WarmupCosineLab:
    """
    The "highway ramp" lab: builds the standard transformer schedule
    — linear warmup to base_lr, then cosine decay to eta_min — as a
    single LambdaLR lambda, and proves every scheduled rate equals
    the manual formula.

    Attributes
    ----------
    base_lr : float
        Peak (cruising) learning rate reached at t = warmup_steps.
    warmup_steps : int
        Length of the linear ramp (0 = pure cosine; > total_steps
        means the rate never stops rising — both shown in Section B).
    total_steps : int
        Total scheduled steps; the cosine lands on eta_min at
        t = total_steps.
    eta_min : float
        Cosine floor (>= 0, < base_lr).
    """

    base_lr: float = 0.1
    warmup_steps: int = 4
    total_steps: int = 16
    eta_min: float = 0.005

    def __post_init__(self) -> None:
        """Validate every field — fail fast with actionable messages."""
        if isinstance(self.base_lr, bool) or not isinstance(self.base_lr, (int, float)):
            raise TypeError(f"base_lr must be a real number, got {type(self.base_lr).__name__}")
        if self.base_lr <= 0:
            raise ValueError(f"base_lr must be > 0, got {self.base_lr}")
        if isinstance(self.warmup_steps, bool) or not isinstance(self.warmup_steps, int):
            raise TypeError(
                f"warmup_steps must be int, got {type(self.warmup_steps).__name__}"
            )
        if self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {self.warmup_steps}")
        if isinstance(self.total_steps, bool) or not isinstance(self.total_steps, int):
            raise TypeError(
                f"total_steps must be int, got {type(self.total_steps).__name__}"
            )
        if self.total_steps < 1:
            raise ValueError(f"total_steps must be >= 1 (an empty schedule), got {self.total_steps}")
        if isinstance(self.eta_min, bool) or not isinstance(self.eta_min, (int, float)):
            raise TypeError(f"eta_min must be a real number, got {type(self.eta_min).__name__}")
        if self.eta_min < 0:
            raise ValueError(f"eta_min must be >= 0, got {self.eta_min}")
        if self.eta_min >= self.base_lr:
            raise ValueError(
                f"eta_min must be < base_lr ({self.base_lr}), got {self.eta_min}"
            )

    # ------------------------------------------------------------------
    # The schedule (manual formula — single source of truth, DRY)
    # ------------------------------------------------------------------
    def multiplier(self, t: int) -> float:
        """
        The LambdaLR lambda: multiplier applied to base_lr at step t.

        Warmup branch (t < warmup_steps): t / warmup_steps.
        Cosine branch: the closed-form decay converted to a multiplier
        by dividing the absolute rate by base_lr (LambdaLR multiplies).
        """
        if t < self.warmup_steps:
            return t / self.warmup_steps
        progress = (t - self.warmup_steps) / (self.total_steps - self.warmup_steps)
        absolute = self.eta_min + 0.5 * (self.base_lr - self.eta_min) * (
            1 + math.cos(math.pi * progress)
        )
        return absolute / self.base_lr

    def lr_formula(self, t: int) -> float:
        """Manual closed form for the ABSOLUTE rate at step t."""
        return self.base_lr * self.multiplier(t)

    def make_lambda(self) -> Callable[[int], float]:
        """Return the lambda a real training script would hand to LambdaLR."""
        return self.multiplier

    # ------------------------------------------------------------------
    # Measured schedule (a real LambdaLR on a real optimizer)
    # ------------------------------------------------------------------
    @staticmethod
    def _pot(lr: float) -> torch.optim.Optimizer:
        """One synthetic parameter on a fresh SGD — the 'engine'."""
        # No grads ever flow: the demo stays about the schedule.
        return SGD([nn.Parameter(torch.zeros(1))], lr=lr)

    def scheduled_lrs(self) -> List[float]:
        """
        Measured rates for t = 0..total_steps (length total_steps + 1).

        Steps per BATCH with the documented order: optimizer.step()
        first, then scheduler.step() — the standard per-step recipe.
        """
        opt = self._pot(self.base_lr)
        sch = LambdaLR(opt, self.make_lambda())
        lrs: List[float] = [opt.param_groups[0]["lr"]]  # t = 0 (the ramp's base)
        for _ in range(self.total_steps):
            opt.step()
            sch.step()
            lrs.append(opt.param_groups[0]["lr"])
        return lrs

    # ------------------------------------------------------------------
    # Per-step audit: the counter continues across epoch boundaries
    # ------------------------------------------------------------------
    def per_step_audit(self, epochs: int = 2, steps_per_epoch: int = 5) -> Dict[str, List[float]]:
        """
        Step the scheduler per BATCH across `epochs` epochs and record
        the schedule value after every step (plus the t=0 construction
        value) — the sequence the next batch of each position sees.

        Verified semantics on this build: construction applies the
        lambda at t=0; each step() advances the global counter; the
        counter NEVER resets at epoch boundaries — so the sequence is
        the formula evaluated at the global t = 0..epochs*steps.
        """
        opt = self._pot(self.base_lr)
        sch = LambdaLR(opt, self.make_lambda())
        sequence: List[float] = [opt.param_groups[0]["lr"]]
        for _epoch in range(epochs):
            for _step in range(steps_per_epoch):
                opt.step()  # train one batch at the CURRENT rate...
                sch.step()  # ...then advance the schedule (documented order)
                sequence.append(opt.param_groups[0]["lr"])
        formula = [self.lr_formula(t) for t in range(epochs * steps_per_epoch + 1)]
        return {"measured": sequence, "formula": formula}

    # ------------------------------------------------------------------
    # Mid-schedule checkpoint round-trip
    # ------------------------------------------------------------------
    def round_trip(self, save_at: int = 6, continue_for: int = 4) -> Dict[str, List[float]]:
        """
        Save scheduler.state_dict() at step `save_at`, restore into a
        fresh LambdaLR built with the SAME lambda, continue.

        LambdaLR recomputes rates from base_lrs and the lambda (a
        closed form), so the scheduler state ALONE resumes exactly —
        contrast with card 63's StepLR (verified in both cards).
        """
        opt = self._pot(self.base_lr)
        sch = LambdaLR(opt, self.make_lambda())
        for _ in range(save_at):
            opt.step()
            sch.step()
        state = sch.state_dict()  # carries last_epoch; NOT the lambda

        uninterrupted: List[float] = []
        for _ in range(continue_for):
            opt.step()
            sch.step()
            uninterrupted.append(opt.param_groups[0]["lr"])

        opt2 = self._pot(self.base_lr)
        sch2 = LambdaLR(opt2, self.make_lambda())  # same lambda re-supplied
        sch2.load_state_dict(state)
        restored: List[float] = []
        for _ in range(continue_for):
            opt2.step()
            sch2.step()
            restored.append(opt2.param_groups[0]["lr"])
        return {"uninterrupted": uninterrupted, "restored": restored}


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class WarmupCosineLabEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — plus this card's own
    documented edges (a negative lambda, a raising lambda).

    Every scenario catches its documented exception (or demonstrates
    its real non-exception behavior) and returns a printable line.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: the warmup phase is absent (warmup_steps = 0).

        Real behavior (verified): no error; the schedule collapses to
        a pure cosine — asserted against the cosine closed form.
        """
        lab = WarmupCosineLab(base_lr=0.1, warmup_steps=0, total_steps=10, eta_min=0.001)
        measured = lab.scheduled_lrs()
        ok = all(
            math.isclose(measured[t], lab.lr_formula(t), rel_tol=1e-12)
            for t in range(len(measured))
        )
        return (f"warmup_steps=0 (no ramp) -> pure cosine: rate starts at "
                f"{measured[0]:g} and lands on eta_min {measured[-1]:g}; "
                f"closed form holds: {ok}")

    def scenario_empty_input(self) -> str:
        """Empty input: a schedule with zero total steps is unusable."""
        try:
            WarmupCosineLab(total_steps=0)  # type: ignore[arg-type]
        except ValueError as exc:
            return f"caught ValueError: {exc}"
        return "no error (unexpected)"  # pragma: no cover — verified to raise

    def scenario_wrong_type(self) -> str:
        """Wrong type: warmup_steps passed as a string is rejected up front."""
        try:
            WarmupCosineLab(warmup_steps="4")  # type: ignore[arg-type]
        except TypeError as exc:
            return f"caught TypeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: warmup_steps = 20 on a 12-step schedule — the
        ramp outgrows the run.

        Real behavior (verified): no error; the rate rises at every
        step (strictly increasing), never reaches base_lr, and the
        cosine branch never runs.
        """
        lab = WarmupCosineLab(base_lr=0.1, warmup_steps=20, total_steps=12, eta_min=0.0)
        opt = lab._pot(lab.base_lr)
        sch = LambdaLR(opt, lambda t: t / lab.warmup_steps)  # the ramp never ends
        rising: List[float] = [opt.param_groups[0]["lr"]]
        for _ in range(lab.total_steps):
            opt.step()
            sch.step()
            rising.append(opt.param_groups[0]["lr"])
        strictly_rising = all(b > a for a, b in zip(rising, rising[1:]))
        return (f"warmup 20 > total 12 -> rate keeps rising "
                f"{[round(v, 4) for v in rising]}: strictly increasing = "
                f"{strictly_rising}, never reaches base_lr {lab.base_lr:g}, "
                f"never decays")

    def demo_negative_lambda(self) -> str:
        """
        A lambda returning a negative value.

        Real behavior on this build (verified): accepted SILENTLY —
        the rate becomes negative, no exception, no warning.
        """
        opt = WarmupCosineLab._pot(0.1)
        sch = LambdaLR(opt, lambda t: -0.5)
        rates = [opt.param_groups[0]["lr"]]
        for _ in range(2):
            opt.step()
            sch.step()
            rates.append(opt.param_groups[0]["lr"])
        return (f"lambda returns -0.5 -> rates {rates}: NEGATIVE lr accepted "
                f"silently (no error, no warning on this build) — guard it yourself")

    def demo_raising_lambda(self) -> str:
        """A lambda that raises: the exception propagates out of step()."""

        def boom(t: int) -> float:
            if t >= 2:
                raise RuntimeError(f"lambda exploded at t={t}")
            return 1.0

        opt = WarmupCosineLab._pot(0.1)
        sch = LambdaLR(opt, boom)
        try:
            for _ in range(4):
                opt.step()
                sch.step()  # dies at t=2 with the ORIGINAL exception
            return "no error (unexpected)"  # pragma: no cover
        except RuntimeError as exc:
            return f"caught RuntimeError (propagated from the lambda): {exc}"


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class WarmupCosineLabELI5Walkthrough:
    """
    Narrates the whole card in six steps on the highway metaphor from
    the module docstring, in plain language for a five-year-old.
    """

    def run(self, lab: Optional[WarmupCosineLab] = None) -> WarmupCosineLab:
        """Walk the six steps on `lab` (a default lab if None) and return it."""
        if lab is None:
            lab = WarmupCosineLab(warmup_steps=4, total_steps=16, base_lr=0.1, eta_min=0.005)

        print("STEP 1/6 — build the engine: one SGD optimizer, cruise speed "
              f"{lab.base_lr:g}")
        opt = lab._pot(lab.base_lr)
        print(f"        param_groups[0]['lr'] = {opt.param_groups[0]['lr']:g}")

        print("STEP 2/6 — hand the ramp plan to LambdaLR (our lambda)")
        sch = LambdaLR(opt, lab.make_lambda())
        rate0 = opt.param_groups[0]["lr"]
        print(f"        at t=0 the rate is {rate0:g} — the car is stopped: "
              f"the first batch cannot move a weight")

        print(f"STEP 3/6 — merge: drive {lab.warmup_steps} warmup steps, "
              f"stepping the scheduler per BATCH")
        for t in range(1, lab.warmup_steps + 1):
            opt.step()
            sch.step()
            print(f"        step {t}: rate = {opt.param_groups[0]['lr']:.4f} "
                  f"(formula: {lab.lr_formula(t):.4f})")

        print("STEP 4/6 — cruise and take the exit ramp: cosine decay")
        for t in range(lab.warmup_steps + 1, lab.warmup_steps + 3):
            opt.step()
            sch.step()
            print(f"        step {t}: rate = {opt.param_groups[0]['lr']:.4f} "
                  f"(formula: {lab.lr_formula(t):.4f})")
        print(f"        ... gliding down toward eta_min = {lab.eta_min:g}")

        print("STEP 5/6 — finish the run: the rate lands exactly on eta_min")
        while True:
            t_now = sch.last_epoch
            if t_now >= lab.total_steps:
                break
            opt.step()
            sch.step()
        print(f"        at t={sch.last_epoch}: rate = {opt.param_groups[0]['lr']:g} "
              f"== eta_min (landed exactly)")

        print("STEP 6/6 — read the trip log: per-STEP stepping, global counter")
        print(f"        counter last_epoch = {sch.last_epoch} — it counts STEPS "
              f"(one per batch), never reset by epochs")
        return lab


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class WarmupCosineLabVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, lab: WarmupCosineLab, save_to: Optional[Path] = None) -> Path:
        """Draw (a) the schedule shape, (b) the lambda mechanism, (c) the outcome."""
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.6), constrained_layout=True)
        self._panel_shape(axes[0], lab)
        self._panel_mechanism(axes[1], lab)
        self._panel_measured(axes[2], lab)
        fig.suptitle("Card 64 — warmup + cosine decay via LambdaLR")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_64_warmup_cosine.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_shape(self, ax, lab: WarmupCosineLab) -> None:
        """Panel (a): the schedule shape with the two regions shaded."""
        ts = list(range(lab.total_steps + 1))
        rates = [lab.lr_formula(t) for t in ts]
        ax.plot(ts, rates, color="#1f77b4", linewidth=2.4, label="planned schedule")
        ax.fill_between(ts, 0, rates, where=[t < lab.warmup_steps for t in ts],
                        color="#1f77b4", alpha=0.18, label=f"warmup ramp (t < {lab.warmup_steps})")
        ax.fill_between(ts, 0, rates, where=[t >= lab.warmup_steps for t in ts],
                        color="#d62728", alpha=0.12, label="cosine decay region")
        ax.axhline(lab.base_lr, color="#7f7f7f", linestyle=":", linewidth=1.2)
        ax.axhline(lab.eta_min, color="#7f7f7f", linestyle=":", linewidth=1.2)
        ax.set_xlabel("training step t")
        ax.set_ylabel("learning rate")
        ax.set_title("(a) input: warmup ramp + cosine decay shape")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), fontsize=8)
        ax.grid(True, alpha=0.35)

    def _panel_mechanism(self, ax, lab: WarmupCosineLab) -> None:
        """Panel (b): how LambdaLR turns the lambda into the param_group lr."""
        ax.set_title("(b) processing: the LambdaLR mechanism")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.axis("off")
        boxes = [
            (0.3, "scheduler.step()\ncounter t += 1\n(per batch)", "#bbdefb"),
            (3.5, f"lr_lambda(t)\nreturns base x t/{lab.warmup_steps}\nthen cosine/base", "#c8e6c9"),
            (6.7, "param_group['lr']\n= base_lr x lambda(t)\n(next batch's rate)", "#ffe0b2"),
        ]
        for x, label, face in boxes:
            box = FancyBboxPatch((x, 2.6), 2.7, 1.9, boxstyle="round,pad=0.12",
                                 linewidth=1.5, edgecolor="#37474f", facecolor=face)
            ax.add_patch(box)
            ax.text(x + 1.35, 3.55, label, ha="center", va="center", fontsize=8)
        for x_start in (3.05, 6.25):
            ax.annotate("", xy=(x_start + 0.4, 3.55), xytext=(x_start, 3.55),
                        arrowprops=dict(arrowstyle="->", linewidth=1.6, color="#455a64"))
        ax.text(5.0, 5.3, "one call per batch, AFTER optimizer.step()",
                ha="center", fontsize=9, fontweight="bold")
        ax.text(5.0, 1.5, "t=0 is applied at construction — a warmup schedule "
                "starts at a rate of exactly 0.0", ha="center", fontsize=8, color="#b71c1c")

    def _panel_measured(self, ax, lab: WarmupCosineLab) -> None:
        """Panel (c): measured curve + formula overlay + no-warmup comparison."""
        measured = lab.scheduled_lrs()
        ax.plot(range(len(measured)), measured, "o-", markersize=4,
                color="#1f77b4", linewidth=2.0, label="LambdaLR (measured)")
        ax.plot(range(len(measured)), [lab.lr_formula(t) for t in range(len(measured))],
                "x", markersize=5, color="#d62728", linestyle="None",
                label="manual formula (overlay)")
        pure = WarmupCosineLab(base_lr=lab.base_lr, warmup_steps=0,
                               total_steps=lab.total_steps, eta_min=lab.eta_min)
        ax.plot(range(len(measured)), [pure.lr_formula(t) for t in range(len(measured))],
                "--", color="#2ca02c", linewidth=1.6, label="no-warmup comparison")
        ax.axvline(lab.warmup_steps, color="#7f7f7f", linestyle=":", linewidth=1.2)
        ax.set_xlabel("training step t")
        ax.set_ylabel("learning rate")
        ax.set_title("(c) outcome: measured vs formula + no-warmup curve")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), fontsize=8)
        ax.grid(True, alpha=0.35)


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
    torch.manual_seed(SEED)  # formality: this card's math is pure floats
    lab = WarmupCosineLab()

    section("SECTION A — HAPPY PATH: build the schedule, prove the formula")
    lrs = lab.scheduled_lrs()
    print("scheduled rates (t = 0..total_steps):")
    print("  " + ", ".join(f"{v:.5f}" for v in lrs))
    audit = lab.per_step_audit(epochs=2, steps_per_epoch=5)
    print("per-step audit (2 epochs x 5 steps, counter continues across epochs):")
    print("  measured: " + ", ".join(f"{v:.4f}" for v in audit["measured"]))
    rt = lab.round_trip(save_at=6, continue_for=4)
    print(f"round-trip — uninterrupted: {[round(v, 6) for v in rt['uninterrupted']]}")
    print(f"             restored    : {[round(v, 6) for v in rt['restored']]}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = WarmupCosineLabEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[negative lambda] {edges.demo_negative_lambda()}")
    print(f"[raising lambda] {edges.demo_raising_lambda()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = WarmupCosineLabELI5Walkthrough().run(lab)
    assert walked is lab

    section("SECTION D — VISUALIZATION")
    fig_path = WarmupCosineLabVisualizer().plot(lab)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # 1. Every scheduled rate equals the manual formula.
    assert all(
        math.isclose(lrs[t], lab.lr_formula(t), rel_tol=1e-12)
        for t in range(len(lrs))
    ), "scheduled rate deviates from the manual formula"
    # 2. The three anchor points of the ramp/cruise/exit story.
    assert lrs[0] == 0.0, "a warmup schedule must start at a rate of exactly 0.0"
    assert math.isclose(lrs[lab.warmup_steps], lab.base_lr, rel_tol=1e-12), \
        "the ramp must reach base_lr exactly at warmup_steps"
    assert math.isclose(lrs[lab.total_steps], lab.eta_min, abs_tol=1e-15), \
        "the cosine must land exactly on eta_min at total_steps"
    # 3. Per-step audit: the measured sequence follows the global-t formula.
    assert audit["measured"] == audit["formula"] or all(
        math.isclose(a, b, rel_tol=1e-12)
        for a, b in zip(audit["measured"], audit["formula"])
    ), "per-step sequence deviates from the formula at global t"
    assert len(audit["measured"]) == 11, "2 epochs x 5 steps must give t = 0..10"
    # 4. Round-trip: the scheduler state alone resumes exactly.
    assert rt["restored"] == rt["uninterrupted"], "round-trip sequences differ"
    # 5. Edge cases return their documented outcomes.
    assert "pure cosine" in edges.scenario_missing_value()
    assert "closed form holds: True" in edges.scenario_missing_value()
    assert edges.scenario_empty_input().startswith("caught ValueError")
    assert edges.scenario_wrong_type().startswith("caught TypeError")
    assert "strictly increasing = True" in edges.scenario_extreme_value()
    assert "NEGATIVE lr accepted silently" in edges.demo_negative_lambda()
    assert "propagated from the lambda" in edges.demo_raising_lambda()
    # 6. The figure exists and is non-empty.
    assert fig_path.exists() and fig_path.stat().st_size > 0
    print("ALL SELF-CHECKS PASSED — card 64 verified")


if __name__ == "__main__":
    main()
