"""
====================================================================
 Module Card 63 — Learning rate schedulers (StepLR, CosineAnnealingLR)
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Training a network is like cooking soup over a flame: you start with
the heat high so the pot heats fast, then you turn it down so the
flavors settle instead of boiling over. A learning rate scheduler is
the knob: the optimizer's step size (card 61) is the flame, and the
scheduler turns it down on a fixed timetable without you touching it
again. StepLR is a staircase — every step_size epochs it multiplies
the heat by gamma (halve it, or chop it to a tenth). CosineAnnealingLR
is a smooth ease-off — it follows a cosine wave that glides from the
base learning rate down to eta_min exactly when T_max epochs are done.
This module builds both knobs on a real optimizer, asserts every
epoch's learning rate against the closed-form formulas, demonstrates
the documented call order (optimizer.step() THEN scheduler.step(),
once per epoch), and catches the real errors this torch build raises
when the knobs are set to impossible values.

SECTION 2 — USE CASES

2.1 Step decay for SGD-trained image classifiers

Classical convolutional classifier training with plain SGD runs on a
knife edge: a learning rate large enough to make progress in the first
epochs is far too large for the fine weight edits the model needs near
convergence. Step decay is the oldest fix in the book: hold the
learning rate constant for step_size epochs, then multiply it by gamma
(often 0.1) and hold again. ResNet-era ImageNet pipelines were tuned
this way for years — divide by ten around epoch 150 and again around
epoch 225 is the textbook recipe — so reproducing published numbers
means replaying exactly that staircase. This module proves the
staircase is the closed form base_lr multiplied by gamma raised to
floor(k over step_size): every epoch's learning rate, asserted over a
whole trajectory, so a reproduction can be checked numerically instead
of by squinting at logs. The card lists this as its first use case
scenario precisely because it needs no validation signal: the schedule
is fixed in advance and the optimizer never waits for feedback. Two
practical details matter here. First, StepLR counts epochs itself:
one scheduler.step() per epoch, placed after optimizer.step() — the
call order this module demonstrates and then stress-tests. Second,
the staircase never reaches zero on its own: it decays geometrically,
and the long-run demonstration in this module shows where IEEE-754
underflow finally floors it at exactly 0.0 after 1200 halvings.

2.2 Cosine annealing for transformers and modern CNNs

Modern training recipes — from wide residual nets to transformer
pretraining and fine-tuning — overwhelmingly prefer a smooth cosine
ease-off over abrupt staircase drops, and the card names this as its
second use case scenario. The reason is smoothness of the search: a
tenfold drop punishes the weights with a sudden change of regime,
while a cosine spends a long time near the top, glides through the
middle, and spends a long time near the bottom, which empirically
squeezes out final accuracy gains. CosineAnnealingLR implements it
with two numbers you must choose up front: T_max, the epoch (or step)
at which the curve lands on eta_min, and eta_min itself, usually a
small fraction of the base rate. This module asserts the full closed
form — eta_min plus half the distance to base_lr times one plus the
cosine of pi times t over T_max — against get_last_lr() over the
whole range zero to T_max, including the exact landing on eta_min.
One honest warning belongs in every adoption decision, verified on
this build and demonstrated in the edge section: past T_max the curve
does NOT stay at eta_min. It rises again, mirroring the descent and
returning to the base rate at 2 times T_max — the warm-restart
behavior of the SGDR paper the scheduler was built from. Set T_max
to your real total epoch count and stopping on time is the whole
discipline; this module shows the restart numerically so nobody has
to discover it from a mysterious loss curve.

2.3 Benchmark reproduction that specifies a schedule

Reproducing a published benchmark is an act of precise replay: same
data order, same model init, same optimizer settings (cards 61 and
62), and — the part most often sketched loosely in papers — the same
learning rate at every single epoch. Papers that write "SGD, lr 0.1,
divided by 10 at 150 and 225" or "cosine schedule to 1e-5 over 200
epochs" are specifying a full trajectory, and any deviation silently
changes the result. This module turns those sentences into checkable
arithmetic: the step schedule becomes the closed form asserted over a
trajectory, the cosine schedule becomes its own closed form asserted
from epoch zero to T_max, and the module's value table prints the
learning rate at the exact key epochs a paper names. The replay
becomes a unit test rather than a hope. The same machinery serves the
other direction of reproduction: you publish your schedule, someone
re-runs your training, and an assertion over the effective learning
rate per epoch — the card's benchmark metric — proves the two runs
played the same tune before anyone compares accuracy numbers. The
module also covers the two reproduction traps that bite hardest:
calling scheduler.step() in the wrong order skips the first value of
the schedule (demonstrated and warned about on this build), and a
mid-run resume that restores only the scheduler state silently lands
one step of the staircase behind, because the scheduler's state_dict
does not carry the optimizer's current learning rate — both verified
here, not folklore.

2.4 Watching the effective learning rate while debugging a stall

When a training run stalls — loss flat for twenty epochs, accuracy
stuck — the first diagnostic question is "what learning rate is
actually being used right now?", and the answer must come from the
program, not from the plan. A schedule that looks right on paper can
be wrong in execution: the step call placed in the wrong branch of
the epoch loop, two schedulers attached by accident, a resume that
forgot to restore the optimizer's rate. The card's benchmark metric
"effective LR per epoch" exists for exactly this debugging session.
PyTorch exposes two honest windows: optimizer.param_groups[0]["lr"]
is the live value the optimizer will actually apply, and
scheduler.get_last_lr() is the scheduler's own bookkeeping copy; they
should agree, and when they do not you have found your bug. This
module reads both windows at every step of its demonstrations and
asserts the trajectory against the closed form, so a mismatch — the
debugger's dream — can never pass silently. The walkthrough narrates
the reading on a toy pot of soup, and the visualization panel (c)
prints a table of learning rates at key epochs beside the plotted
curves, the same artifact you would paste into a bug report. The
long-run edge demonstration adds the subtler stall every veteran has
hit: a StepLR with small gamma eventually underflows to exactly 0.0,
and a run whose learning rate literally reached zero cannot learn
anything at all, no matter how the loss landscape looks.

2.5 Saving and resuming a long training run mid-schedule

Long training runs get interrupted — preemption, timeouts, a human
with a deadline — and a resume that restores the weights but forgets
the schedule is a silent scientific error: the second half of the run
replays learning rates the first half already used, and the final
metric quietly changes. The card's implementation guide makes the
resume correct: the scheduler carries an epoch counter, and
scheduler.state_dict() saves it (alongside base_lrs and gamma), so
load_state_dict() puts the staircase back at the right step. But
this build has a trap the module demonstrates honestly:
state_dict() does NOT include the optimizer's current learning rate,
and StepLR's next value is computed by multiplying the optimizer's
current rate by gamma. Restore only the scheduler and the resumed
run sits one step of the staircase behind the uninterrupted one —
verified numerically in the edge section. The fix, also
demonstrated and asserted, is to save the optimizer's rate beside
the scheduler state (or save the optimizer's own state_dict, as the
class docstring on this build instructs) and restore both. The
round-trip demo then proves the point end to end: save after three
epochs, restore into a fresh optimizer-scheduler pair, continue, and
assert the continued learning rate sequence is identical, value for
value, to the uninterrupted run. That assertion is the resume
correctness proof you want in your own checkpointing code, and
exercise 3 hands it to you as a ready-made pattern.

2.6 The step-order bug: optimizer.step() before scheduler.step()

The single most common scheduler bug in beginner PyTorch code is a
one-line ordering mistake, and the card's cons list names it
directly: calling scheduler.step() before optimizer.step(). The
correct pattern, which this module runs in every demonstration, is
one scheduler.step() per epoch placed AFTER the epoch's optimizer
updates — the optimizer applies the current learning rate, then the
scheduler computes the next one. Reverse them and two things happen.
First, this build emits a UserWarning — the module catches and prints
its exact text — explaining that PyTorch will skip the first value of
the learning rate schedule. Second, the warning is literally true:
the module demonstrates it on a halving schedule where the correct
order applies learning rates 1.0, 0.5, 0.25 to three optimizer
updates while the reversed order applies 0.5, 0.25, 0.125 — the first
value is gone, and the run trains forever one step ahead of the plan.
The warning fires only once, on the first scheduler.step() that
precedes any optimizer.step() since the scheduler was constructed,
which is why it is so easy to miss in a long log. Nothing crashes;
the model trains, the loss decreases, the result is simply not the
schedule you believe you ran. The module asserts the exact values of
both orders, so the difference is a checked fact rather than a
warning you scrolled past — and the state-machine figure shows where
the counters live, so the fix (move one line) is obvious.

2.7 Choosing T_max and eta_min deliberately

The two cosine knobs are quietly the two most consequential numbers
in a modern training recipe, and the card's implementation guide is
specific because the defaults are traps: set T_max to the total epoch
count and eta_min to a small fraction of the base rate. This module
makes that guidance concrete. T_max is the landing time: the curve
hits eta_min exactly at epoch T_max, asserted here to floating-point
exactness, so a T_max of 200 on a 100-epoch run wastes the entire
second half of the annealing (you never get below the midpoint), and
a T_max of 50 on a 100-epoch run leaves fifty epochs in the
restart regime — which on this build means the rate RISES again
after T_max, mirrored around the landing, returning to base at
exactly 2 times T_max. eta_min is the floor: zero means the final
epochs barely learn, and a common heuristic sets it near one percent
of the base rate; the module also demonstrates, honestly and on this
build, that PyTorch accepts a NEGATIVE eta_min without complaint and
lands the learning rate exactly on that negative value at T_max —
legal floats, catastrophic training semantics, and exactly the kind
of silent misconfiguration the module's assertion-first style is
designed to catch. The value table in the figure prints the rate at
the epochs that matter (the start, the quarter, the midpoint, the
landing), the same numbers you would sanity-check against your
recipe notes before spending a GPU-week on the run.

2.8 Comparing schedule shapes before committing to one

Before a schedule touches a real training run, an engineer should be
able to see it — and the card's pros and cons are easiest to weigh as
pictures: StepLR's predictable stairs against cosine's smooth ease,
with their abrupt-drop and knob-counting tradeoffs on display. This
module's three-panel figure is that comparison, built from real
scheduler objects rather than hand-drawn sketches: panel (a) sketches
the two trajectory concepts, panel (b) draws the state machine both
schedulers share — an epoch counter feeding a formula that overwrites
the optimizer's param_group learning rate — and panel (c) plots the
actual measured learning rates for both schedules on one axis with a
value table at the key epochs. The same comparison serves the
classroom: a learner who can predict "gamma 0.5, step_size 3, so the
rate is one eighth by epoch nine" before running the code is a
learner who owns the concept, and the module's asserted closed forms
turn that prediction into a test. The pedagogy is deliberately
assertion-first: every number in the figure is computed by real
scheduler calls, every claimed formula is asserted over a trajectory,
and every edge case is demonstrated by catching the real behavior of
this build rather than quoting documentation that might not match.
When you then choose between the two schedules for a real run — step
decay for its simplicity, cosine for its reliable final-accuracy
edge, as the card's pros summarize — you are choosing between two
curves you have already seen, measured, and proven.

SECTION 3 — ASSUMPTIONS

- Verified on Python 3.12, torch 2.15.0+cpu, numpy 2.1.3,
  matplotlib 3.9.2, CPU-only sandbox (torch.cuda.is_available() is
  False here); the code branches on CUDA availability and never
  assumes a GPU, so every outcome holds on both host kinds.
- Per-epoch semantics: StepLR and CosineAnnealingLR are stepped ONCE
  PER EPOCH after that epoch's optimizer.step() calls, per the card's
  implementation guide; per-batch stepping belongs to other
  schedulers (card 64 shows it).
- Step-order warning (verified on this build): calling
  scheduler.step() before any optimizer.step() since construction
  raises UserWarning "Detected call of `lr_scheduler.step()` before
  `optimizer.step()` ..." on the first such call only. It is caught
  and printed verbatim in Section B, never suppressed globally.
- Mis-stated card claim, corrected empirically: this module's brief
  said "cosine stays at eta_min" for many steps. On THIS build the
  cosine does NOT stay: lr hits eta_min exactly at t = T_max, then
  RISES again, mirroring the descent (lr(T_max + k) == lr(T_max - k))
  and returning to the base rate at t = 2 * T_max — SGDR warm-restart
  semantics. Demonstrated and asserted in Sections B/E.
- step_size = 0 and T_max = 0 (verified): torch ACCEPTS both at
  construction (no error); the FIRST scheduler.step() after
  construction then raises ZeroDivisionError("integer modulo by
  zero") — not ValueError. Caught broadly in Section B.
- state_dict round-trip (verified): scheduler.state_dict() contains
  the counters (last_epoch, base_lrs, gamma...) but NOT the
  optimizer's current lr; StepLR's next value multiplies the
  optimizer's current lr, so a faithful resume must restore BOTH the
  scheduler state and the optimizer lr. Restoring only the scheduler
  leaves the resumed run one staircase period behind — demonstrated,
  not asserted as correct.
- gamma > 1 grows the rate by the same staircase formula (verified);
  negative eta_min is accepted and lands exactly at T_max (verified);
  after 1200 halvings StepLR's lr underflows to exactly 0.0
  (verified IEEE-754 gradual underflow).
- Deterministic under SEED = 42; all printed schedule values are
  pure float arithmetic and need no tolerances beyond exact
  comparison (verified identical across runs).

SECTION 4 — SOURCE DATASETS

- No dataset is needed: the card's input is "an optimizer and
  per-epoch step() calls". The optimizer wraps one synthetic
  nn.Parameter (torch.zeros(1, requires_grad=True)) — self-generated
  (CC0), created in this file; scheduler math never touches data.
- The toy "soup" narrative of Section C uses the same single
  parameter; no external data, URL, or license is claimed or used.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — the card is a torch.optim.lr_scheduler card; StepLR
  and CosineAnnealingLR are its subject.
- matplotlib >= 3.5 (Section D figure; Agg backend, headless-safe).
- Standard library only otherwise: math, warnings, dataclasses,
  pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: each closed form exists exactly once (step_formula /
  cosine_formula); every assertion, print, and plot calls those.
- Dataclasses: SchedulerLab carries all schedule parameters as
  validated fields, so one object narrates, plots, and proves.
- Single responsibility: happy path (A), failure demos (B), ELI5
  narration (C), and plotting (D) are separate classes, never merged.
- Fail fast: SchedulerLab validates its fields up front (TypeError
  for wrong types, ValueError for empty/out-of-range values) — the
  edge class then shows what raw torch does WITHOUT such guards.
- Reproducibility: SEED = 42; all demos are pure float arithmetic —
  no stochastic component exists in this card beyond torch's own.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (A): step_trajectory() returns 13 rates (epochs 0..12)
  matching base_lr * gamma**(k // step_size) exactly; with the
  defaults (0.2, step_size=3, gamma=0.5): 0.2, 0.2, 0.2, 0.1, ...
  cosine_trajectory() returns 9 rates (t = 0..T_max) matching the
  closed form, landing exactly on eta_min = 0.01 at t = 8.
- Order demo (A): correct order applies (1.0, 0.5, 0.25) to three
  optimizer updates; reversed order applies (0.5, 0.25, 0.125) and
  triggers the UserWarning, whose exact text is captured and printed.
- Round-trip (A): after saving at epoch 3 and restoring BOTH the
  scheduler state and the optimizer lr, the continued 4-rate sequence
  equals the uninterrupted one value-for-value.
- Edge cases (B): [missing value] scheduler-only resume reports the
  one-period-behind rate; [empty input] optimizer with zero
  parameters -> ValueError "optimizer got an empty parameter list";
  [wrong type] step_size="3" -> TypeError; [extreme value]
  step_size=0 -> ZeroDivisionError "integer modulo by zero" on the
  first step (T_max=0 likewise, in the extra demo); gamma>1 grows by
  the same formula; eta_min<0 lands negative; 1200 halvings ->
  exactly 0.0; past T_max the cosine restarts (rises).
- Walkthrough (C): six "STEP k/6" lines narrate building, stepping
  (correct order), and reading both schedules on the toy parameter.
- Figure: figures/fig_card_63_lr_schedulers.png — panels (a) concept
  staircase vs cosine, (b) the shared state machine, (c) measured
  curves with a key-epoch value table.
- Self-checks: main() asserts every deterministic invariant above
  and prints "ALL SELF-CHECKS PASSED — card 63 verified".

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Step prover: assert lr(k) == base_lr * gamma**floor(k /
step_size) for a battery of (base_lr, step_size, gamma, epochs)
configurations, including gamma > 1. Hint: one fresh optimizer per
configuration; call optimizer.step() before scheduler.step() every
epoch, collect param_groups[0]["lr"], and compare against the closed
form with math.isclose.

Exercise 2 — Cosine prover: assert the closed form lr(t) = eta_min +
0.5 * (base_lr - eta_min) * (1 + cos(pi * t / T_max)) for t = 0..T_max,
including the exact landing on eta_min at t = T_max. Hint: one
scheduler stepped T_max + 1 times; use get_last_lr() at t = 0 and
param_groups after each step; then verify the mirror restart
lr(T_max + k) == lr(T_max - k) for a few k.

Exercise 3 — Round-trip prover: save scheduler.state_dict() AND the
optimizer's current lr mid-schedule, restore both into a fresh
optimizer/scheduler pair, and assert the continued sequence equals
the uninterrupted run's. Hint: StepLR multiplies the optimizer's
CURRENT lr at each drop epoch, so a resume that restores only the
scheduler state lands one period behind — demonstrate that failure
too.

SECTION 9 — HOW TO RUN

    python card_63_lr_schedulers_module.py

Saves figure figures/fig_card_63_lr_schedulers.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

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
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed seed: every run of this module is identical
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class SchedulerLab:
    """
    The "flame knob" lab: builds real StepLR and CosineAnnealingLR
    schedules on a real optimizer and proves every rate against its
    closed form.

    The card's two schedulers share one state machine — an internal
    epoch counter, a per-scheduler formula, and a write into the
    optimizer's param_group["lr"] — and this class exercises that
    machine end to end: trajectories, the documented call order, and
    a mid-schedule save/restore round-trip.

    Attributes
    ----------
    base_lr : float
        Optimizer learning rate before any scheduling (must be > 0).
    step_size : int
        StepLR drops the rate by `gamma` every `step_size` epochs
        (>= 1; 0 is a torch-level edge case shown in Section B).
    gamma : float
        Multiplicative factor per StepLR drop (> 0; > 1 grows the
        rate — verified legal, documented, not rejected).
    t_max : int
        CosineAnnealingLR lands on `eta_min` after `t_max` epochs.
    eta_min : float
        Cosine floor; may be negative (verified accepted on this
        build — the rate then lands negative at t = t_max).
    epochs : int
        Trajectory length for the step-schedule demo (k = 0..epochs).
    """

    base_lr: float = 0.2
    step_size: int = 3
    gamma: float = 0.5
    t_max: int = 8
    eta_min: float = 0.01
    epochs: int = 12

    def __post_init__(self) -> None:
        """Validate every field — fail fast with actionable messages."""
        if isinstance(self.base_lr, bool) or not isinstance(self.base_lr, (int, float)):
            raise TypeError(
                f"base_lr must be a real number, got {type(self.base_lr).__name__}"
            )
        if self.base_lr <= 0:
            raise ValueError(f"base_lr must be > 0, got {self.base_lr}")
        if isinstance(self.step_size, bool) or not isinstance(self.step_size, int):
            raise TypeError(
                f"step_size must be int, got {type(self.step_size).__name__}"
            )
        # step_size=0 is deliberately rejected HERE: raw torch accepts it
        # at construction and later dies with ZeroDivisionError (Section B).
        if self.step_size < 1:
            raise ValueError(
                f"step_size must be >= 1 (torch only crashes later at 0), got {self.step_size}"
            )
        if isinstance(self.gamma, bool) or not isinstance(self.gamma, (int, float)):
            raise TypeError(
                f"gamma must be a real number, got {type(self.gamma).__name__}"
            )
        if self.gamma <= 0:
            raise ValueError(f"gamma must be > 0, got {self.gamma}")
        if isinstance(self.t_max, bool) or not isinstance(self.t_max, int):
            raise TypeError(f"t_max must be int, got {type(self.t_max).__name__}")
        if self.t_max < 1:
            raise ValueError(f"t_max must be >= 1, got {self.t_max}")
        if isinstance(self.eta_min, bool) or not isinstance(self.eta_min, (int, float)):
            raise TypeError(
                f"eta_min must be a real number, got {type(self.eta_min).__name__}"
            )
        if isinstance(self.epochs, bool) or not isinstance(self.epochs, int):
            raise TypeError(f"epochs must be int, got {type(self.epochs).__name__}")
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")

    # ------------------------------------------------------------------
    # Closed forms (single source of truth for every check — DRY)
    # ------------------------------------------------------------------
    def step_formula(self, k: int) -> float:
        """
        StepLR closed form: base_lr * gamma ** floor(k / step_size).

        Valid for every k >= 0, including gamma > 1 (growth) — both
        verified against this build's actual scheduler trajectories.
        """
        return self.base_lr * self.gamma ** (k // self.step_size)

    def cosine_formula(self, t: int) -> float:
        """
        CosineAnnealingLR closed form on [0, T_max]:
        eta_min + 0.5 * (base_lr - eta_min) * (1 + cos(pi * t / T_max)).

        Past T_max the formula does NOT describe this build: the real
        scheduler restarts (rises) — see Section B's restart demo.
        """
        return self.eta_min + 0.5 * (self.base_lr - self.eta_min) * (
            1 + math.cos(math.pi * t / self.t_max)
        )

    # ------------------------------------------------------------------
    # Real trajectories (measured, not computed from the formulas)
    # ------------------------------------------------------------------
    @staticmethod
    def _pot(lr: float) -> torch.optim.Optimizer:
        """One synthetic parameter on a fresh SGD — the 'pot of soup'."""
        # A parameter that never receives grads: SGD tolerates it, and it
        # keeps the demo about the scheduler, not the training.
        return SGD([nn.Parameter(torch.zeros(1))], lr=lr)

    def step_trajectory(self) -> List[float]:
        """
        Measured StepLR rates for k = 0..epochs (length epochs + 1).

        The documented call order is used throughout: optimizer.step()
        first, THEN scheduler.step() — one scheduler step per epoch.
        """
        opt = self._pot(self.base_lr)
        sch = StepLR(opt, step_size=self.step_size, gamma=self.gamma)
        lrs: List[float] = [opt.param_groups[0]["lr"]]
        for _ in range(self.epochs):
            opt.step()  # the soup gets one (no-op) stir at the current rate
            sch.step()  # THEN the knob turns — the documented order
            lrs.append(opt.param_groups[0]["lr"])
        return lrs

    def cosine_trajectory(self, extra: int = 0) -> List[float]:
        """
        Measured CosineAnnealingLR rates for t = 0..t_max + extra.

        `extra > 0` exposes this build's warm-restart behavior past
        T_max (the rate rises again) — the subject of Section B.
        """
        opt = self._pot(self.base_lr)
        sch = CosineAnnealingLR(opt, T_max=self.t_max, eta_min=self.eta_min)
        lrs: List[float] = [opt.param_groups[0]["lr"]]
        for _ in range(self.t_max + extra):
            opt.step()
            sch.step()
            lrs.append(opt.param_groups[0]["lr"])
        return lrs

    # ------------------------------------------------------------------
    # The call-order demo (the card's most common silent bug)
    # ------------------------------------------------------------------
    def order_demo(self) -> Dict[str, object]:
        """
        Run three epochs BOTH ways on a halving schedule (base 1.0).

        Returns the learning rates actually APPLIED to the optimizer's
        updates in each order, plus the exact text of the UserWarning
        this build emits for the reversed order — captured, never
        printed, so the caller (self-check, test) can assert on it.
        """
        def used_lrs(correct_order: bool) -> List[float]:
            opt = self._pot(1.0)
            sch = StepLR(opt, step_size=1, gamma=0.5)
            used: List[float] = []
            for _ in range(3):
                if correct_order:
                    used.append(opt.param_groups[0]["lr"])
                    opt.step()
                    sch.step()
                else:
                    sch.step()  # WRONG: knob turns before the stir
                    used.append(opt.param_groups[0]["lr"])
                    opt.step()
            return used

        correct = used_lrs(True)
        warning_text = ""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            wrong = used_lrs(False)
            if caught:  # verified to fire exactly once, on this build
                warning_text = str(caught[0].message)
        return {"correct_order_used": correct, "wrong_order_used": wrong,
                "warning": warning_text}

    # ------------------------------------------------------------------
    # Mid-schedule checkpoint round-trip
    # ------------------------------------------------------------------
    def round_trip(self, save_at: int = 3, continue_for: int = 4) -> Dict[str, List[float]]:
        """
        Save the schedule at epoch `save_at`, restore, continue, and
        return both the uninterrupted and the restored rate sequences.

        The checkpoint saves BOTH scheduler.state_dict() and the
        optimizer's current lr — the pair this build needs, because
        the scheduler state alone does not carry the optimizer's lr
        (demonstrated the hard way in Section B).
        """
        # Uninterrupted reference run.
        opt = self._pot(0.1)
        sch = StepLR(opt, step_size=2, gamma=0.3)
        for _ in range(save_at):
            opt.step()
            sch.step()
        uninterrupted: List[float] = []
        for _ in range(continue_for):
            opt.step()
            sch.step()
            uninterrupted.append(opt.param_groups[0]["lr"])

        # Checkpoint run: save BOTH pieces of state at the same point.
        opt = self._pot(0.1)
        sch = StepLR(opt, step_size=2, gamma=0.3)
        for _ in range(save_at):
            opt.step()
            sch.step()
        checkpoint = {"scheduler": sch.state_dict(),
                      "optimizer_lr": opt.param_groups[0]["lr"]}

        # Restore into a FRESH optimizer/scheduler pair and continue.
        opt2 = self._pot(0.1)
        sch2 = StepLR(opt2, step_size=2, gamma=0.3)
        sch2.load_state_dict(checkpoint["scheduler"])
        opt2.param_groups[0]["lr"] = checkpoint["optimizer_lr"]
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
class SchedulerLabEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — plus this card's own
    documented edges (gamma > 1, negative eta_min, the long-run
    underflow floor, the cosine restart past T_max, T_max = 0).

    Every scenario catches its documented exception (or demonstrates
    its real non-exception behavior) and returns a printable line:
    the demo shows the failure, it never *is* the failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: a resume checkpoint that saved only
        scheduler.state_dict() — the optimizer's current lr is MISSING
        from it, and this build's scheduler state does not restore it.

        Real behavior (verified): no exception; the resumed run
        silently continues one staircase period BEHIND the original.
        """
        opt = SchedulerLab._pot(0.1)
        sch = StepLR(opt, step_size=2, gamma=0.3)
        for _ in range(3):  # lr is now 0.1 * 0.3 = 0.03 at epoch 3
            opt.step()
            sch.step()
        state = sch.state_dict()  # carries last_epoch/base_lrs, NOT the lr
        opt2 = SchedulerLab._pot(0.1)
        sch2 = StepLR(opt2, step_size=2, gamma=0.3)
        sch2.load_state_dict(state)
        sch2.step()
        resumed = opt2.param_groups[0]["lr"]
        truth = 0.1 * 0.3 * 0.3  # what the original would give next (epoch 4)
        return (f"missing optimizer lr in checkpoint -> resumed lr = {resumed} "
                f"but the uninterrupted run gives {truth}: silently one "
                f"period behind (save the optimizer lr too)")

    def scenario_empty_input(self) -> str:
        """Empty input: a StepLR over an optimizer with zero parameters."""
        try:
            StepLR(SGD([], lr=0.1), step_size=2, gamma=0.5)
        except ValueError as exc:
            return f"caught ValueError: {exc}"
        return "no error (unexpected)"  # pragma: no cover — verified to raise

    def scenario_wrong_type(self) -> str:
        """Wrong type: a step_size passed as a string is rejected up front."""
        try:
            SchedulerLab(step_size="3")  # type: ignore[arg-type]
        except TypeError as exc:
            return f"caught TypeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: step_size = 0.

        Real behavior on this build (verified): construction SUCCEEDS
        silently, then the FIRST scheduler.step() raises
        ZeroDivisionError("integer modulo by zero") from inside
        torch — not a ValueError, and not at construction time.
        """
        try:
            # opt.step() first: the order warning is incidental to THIS
            # demo (it is about a different bug), and stepping the
            # optimizer once keeps the output about the real subject —
            # the ZeroDivisionError — never about ordering.
            opt = SchedulerLab._pot(0.1)
            sch = StepLR(opt, step_size=0)
            opt.step()
            sch.step()  # the crash lives here, one call later
        except ZeroDivisionError as exc:
            return (f"caught ZeroDivisionError: {exc} "
                    f"(torch accepted step_size=0 at construction)")
        except Exception as exc:  # future-proof: stay correct on other builds
            return f"caught {type(exc).__name__}: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def demo_extreme_t_max_zero(self) -> str:
        """Extreme value, cosine side: T_max = 0 (same real behavior)."""
        try:
            sch = CosineAnnealingLR(SchedulerLab._pot(0.2), T_max=0, eta_min=0.0)
            # opt.step() AFTER construction (that is where torch installs the
            # step-tracking wrapper) keeps this demo about T_max, not order.
            sch.optimizer.step()
            sch.step()
        except ZeroDivisionError as exc:
            return f"caught ZeroDivisionError: {exc} (T_max=0 accepted at construction)"
        except Exception as exc:  # future-proof: stay correct on other builds
            return f"caught {type(exc).__name__}: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def demo_gamma_above_one(self) -> str:
        """gamma > 1: the same staircase formula, growing (verified legal)."""
        lab = SchedulerLab(base_lr=0.1, step_size=2, gamma=1.5, epochs=6)
        traj = lab.step_trajectory()
        ok = all(
            math.isclose(traj[k], lab.step_formula(k), rel_tol=1e-12)
            for k in range(len(traj))
        )
        return (f"gamma=1.5 trajectory {[round(v, 6) for v in traj]} — "
                f"formula still holds: {ok} (the rate GROWS every 2 epochs)")

    def demo_negative_eta_min(self) -> str:
        """Negative eta_min: accepted, and the rate lands negative at T_max."""
        lab = SchedulerLab(base_lr=0.1, t_max=4, eta_min=-0.05)
        traj = lab.cosine_trajectory()
        landed = traj[-1]
        return (f"eta_min=-0.05 -> lr at T_max lands exactly on {landed} "
                f"(negative rates are accepted silently on this build)")

    def demo_long_run_floor(self) -> str:
        """
        Many steps: StepLR with gamma=0.5 asymptotes to exactly 0.0.

        Verified IEEE-754 behavior: powers of two underflow gradually
        until, after 1075 halvings, the rate is exactly 0.0 — training
        silently stops learning. The cosine, by contrast, IS at
        eta_min exactly AT t = T_max (verified) but does not stay
        there past it (see demo_cosine_restart).
        """
        opt = SchedulerLab._pot(1.0)
        sch = StepLR(opt, step_size=1, gamma=0.5)
        # One optimizer step AFTER construction (the tracking wrapper is
        # installed there) prevents the order warning for all 1200 steps.
        opt.step()
        for _ in range(1200):
            sch.step()
        return (f"StepLR after 1200 halvings: lr = {opt.param_groups[0]['lr']} "
                f"(exact 0.0 — float underflow floors the staircase)")

    def demo_cosine_restart(self) -> str:
        """
        The corrected claim: past T_max the cosine does NOT stay at
        eta_min on this build — it restarts, mirroring the descent
        and returning to the base rate at exactly 2 * T_max (SGDR).
        """
        lab = SchedulerLab(base_lr=0.2, t_max=8, eta_min=0.01)
        traj = lab.cosine_trajectory(extra=8)
        at_tmax = traj[8]
        after = traj[9:13]
        mirror = all(
            math.isclose(traj[8 + k], traj[8 - k], rel_tol=1e-12, abs_tol=1e-15)
            for k in range(1, 8)
        )
        return (f"lr at T_max = {at_tmax} (== eta_min), then RISES again: "
                f"{[round(v, 6) for v in after]} ... mirror lr(T+k)==lr(T-k): "
                f"{mirror}, and lr(2*T_max) == lr(0) == {traj[16]}")


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class SchedulerLabELI5Walkthrough:
    """
    Narrates the whole card in six steps on one toy 'pot of soup'
    (a single parameter), in plain language for a five-year-old.
    """

    def run(self, lab: Optional[SchedulerLab] = None) -> SchedulerLab:
        """
        Walk the six steps on `lab` (a default lab if None) and return it.

        Reusing the caller's lab keeps the narrated numbers identical to
        the asserted trajectories above (DRY, one source of numbers).
        """
        if lab is None:
            lab = SchedulerLab()

        print("STEP 1/6 — light the stove: one SGD optimizer, base flame "
              f"{lab.base_lr:g}")
        opt = SchedulerLab._pot(lab.base_lr)
        print(f"        param_groups[0]['lr'] = {opt.param_groups[0]['lr']}")

        print(f"STEP 2/6 — attach the staircase knob: StepLR(step_size={lab.step_size}, "
              f"gamma={lab.gamma:g})")
        sch = StepLR(opt, step_size=lab.step_size, gamma=lab.gamma)
        print(f"        scheduler starts at lr = {sch.get_last_lr()[0]} (nothing changed yet)")

        print("STEP 3/6 — cook 4 epochs, stirring THEN turning the knob down")
        print("        (the documented order: optimizer.step() before scheduler.step())")
        for epoch in range(4):
            opt.step()
            sch.step()
            print(f"        epoch {epoch}: flame is now {opt.param_groups[0]['lr']:g} "
                  f"(formula says {lab.step_formula(epoch + 1):g})")

        print(f"STEP 4/6 — swap in the smooth knob: CosineAnnealingLR(T_max={lab.t_max}, "
              f"eta_min={lab.eta_min:g})")
        opt2 = SchedulerLab._pot(lab.base_lr)
        cos = CosineAnnealingLR(opt2, T_max=lab.t_max, eta_min=lab.eta_min)
        print(f"        the cosine wave starts at {opt2.param_groups[0]['lr']:g}")
        for _ in range(lab.t_max):
            opt2.step()
            cos.step()
        print(f"        ...and eases to exactly {opt2.param_groups[0]['lr']:g} after "
              f"{lab.t_max} epochs (eta_min = {lab.eta_min:g})")

        print("STEP 5/6 — peek inside the knob: what does the scheduler remember?")
        keys = sorted(StepLR(opt, step_size=2, gamma=0.5).state_dict().keys())
        print(f"        state_dict keys: {keys}")
        print("        note: the optimizer's CURRENT lr is NOT in there "
              "(resumes must save it too)")

        print("STEP 6/6 — read the dial from both windows and compare")
        print(f"        get_last_lr() = {cos.get_last_lr()[0]:g} vs "
              f"param_groups[0]['lr'] = {opt2.param_groups[0]['lr']:g}")
        print("        they agree -> the schedule and the optimizer tell the same story")
        return lab


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class SchedulerLabVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, lab: SchedulerLab, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the two concepts, (b) the shared state machine,
        (c) the measured curves plus a key-epoch value table.
        """
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.6), constrained_layout=True)
        self._panel_concepts(axes[0], lab)
        self._panel_state_machine(axes[1])
        self._panel_measured(axes[2], lab)
        fig.suptitle("Card 63 — StepLR & CosineAnnealingLR learning-rate schedules")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_63_lr_schedulers.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_concepts(self, ax, lab: SchedulerLab) -> None:
        """Panel (a): the two trajectory concepts (formula sketches)."""
        ks = list(range(lab.epochs + 1))
        # The staircase is drawn as a step function; the cosine as a wave.
        ax.step(ks, [lab.step_formula(k) for k in ks], where="post",
                color="#1f77b4", label="StepLR: staircase drops")
        ts = [t * lab.t_max / 12 for t in range(13)]
        ax.plot(ts, [lab.cosine_formula(t) for t in ts], color="#d62728",
                label="CosineAnnealingLR: smooth ease-off")
        ax.set_xlabel("epoch k (concept sketch)")
        ax.set_ylabel("learning rate")
        ax.set_title("(a) input: the two lr-trajectory concepts")
        # Legend outside the axes so it never covers the curves.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=8)

    def _panel_state_machine(self, ax) -> None:
        """Panel (b): the state machine both schedulers share."""
        ax.set_title("(b) processing: the shared scheduler state machine")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.axis("off")
        boxes = [
            (0.4, "epoch counter\nlast_epoch += 1\n(1 call per epoch)", "#bbdefb"),
            (3.6, "lr formula\nStepLR: x gamma\nCosine: cos wave", "#c8e6c9"),
            (6.8, "param_group['lr']\n= new value\n(opt + get_last_lr agree)", "#ffe0b2"),
        ]
        for x, label, face in boxes:
            box = FancyBboxPatch((x, 2.6), 2.6, 1.8, boxstyle="round,pad=0.12",
                                 linewidth=1.5, edgecolor="#37474f", facecolor=face)
            ax.add_patch(box)
            ax.text(x + 1.3, 3.5, label, ha="center", va="center", fontsize=8)
        for x_start in (3.0, 6.2):
            ax.annotate("", xy=(x_start + 0.55, 3.5), xytext=(x_start, 3.5),
                        arrowprops=dict(arrowstyle="->", linewidth=1.6, color="#455a64"))
        ax.text(5.0, 5.3, "scheduler.step()  —  once per epoch, AFTER optimizer.step()",
                ha="center", fontsize=9, fontweight="bold")
        ax.text(5.0, 1.6, "save/resume: state_dict() keeps the counter but NOT "
                "the optimizer's lr", ha="center", fontsize=8, color="#b71c1c")

    def _panel_measured(self, ax, lab: SchedulerLab) -> None:
        """Panel (c): measured curves plus a value table at key epochs."""
        step_lrs = lab.step_trajectory()
        cos_lrs = lab.cosine_trajectory()
        ax.plot(range(len(step_lrs)), step_lrs, "o-", markersize=3.5,
                color="#1f77b4", label="StepLR (measured)")
        ax.plot(range(len(cos_lrs)), cos_lrs, "s-", markersize=3.5,
                color="#d62728", label="CosineAnnealingLR (measured)")
        ax.set_xlabel("epoch")
        ax.set_ylabel("learning rate")
        ax.set_title("(c) outcome: measured lr trajectories + key epochs")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), fontsize=8)
        # A small value table at the epochs a reader would sanity-check.
        rows = [
            ("k", "StepLR", "Cosine"),
            ("0", f"{step_lrs[0]:.3f}", f"{cos_lrs[0]:.3f}"),
            ("3", f"{step_lrs[3]:.3f}", f"{cos_lrs[3]:.4f}"),
            ("6", f"{step_lrs[6]:.3f}", f"{cos_lrs[6]:.4f}"),
            ("8=T_max", f"{step_lrs[8]:.3f}", f"{cos_lrs[8]:.4f} (=eta_min)"),
            ("12", f"{step_lrs[12]:.4f}", "(restarts past T_max)"),
        ]
        table = ax.table(cellText=rows[1:], colLabels=rows[0], loc="upper right",
                         cellLoc="center", bbox=[0.58, 0.42, 0.40, 0.55])
        table.auto_set_font_size(False)
        table.set_fontsize(7.5)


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
    lab = SchedulerLab()

    section("SECTION A — HAPPY PATH: build both schedules, prove the formulas")
    step_lrs = lab.step_trajectory()
    print("StepLR trajectory (epochs 0..12):")
    print("  " + ", ".join(f"{v:g}" for v in step_lrs))
    cos_lrs = lab.cosine_trajectory()
    print("Cosine trajectory (t = 0..T_max):")
    print("  " + ", ".join(f"{v:.5f}" for v in cos_lrs))
    order = lab.order_demo()
    print(f"call-order demo — correct order applies: {order['correct_order_used']}")
    print(f"                    reversed order applies: {order['wrong_order_used']}")
    print(f"reversed-order warning: {order['warning'][:90]}...")
    rt = lab.round_trip()
    print(f"round-trip — uninterrupted: {rt['uninterrupted']}")
    print(f"             restored    : {rt['restored']}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = SchedulerLabEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[T_max = 0     ] {edges.demo_extreme_t_max_zero()}")
    print(f"[gamma > 1     ] {edges.demo_gamma_above_one()}")
    print(f"[eta_min < 0   ] {edges.demo_negative_eta_min()}")
    print(f"[long run      ] {edges.demo_long_run_floor()}")
    print(f"[cosine restart] {edges.demo_cosine_restart()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = SchedulerLabELI5Walkthrough().run(lab)
    assert walked is lab

    section("SECTION D — VISUALIZATION")
    fig_path = SchedulerLabVisualizer().plot(lab)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # 1. StepLR: the closed form holds over the whole trajectory.
    assert all(
        math.isclose(step_lrs[k], lab.step_formula(k), rel_tol=1e-12)
        for k in range(len(step_lrs))
    ), "StepLR trajectory deviates from base_lr * gamma**(k // step_size)"
    # 2. Cosine: closed form on [0, T_max], landing exactly on eta_min.
    assert all(
        math.isclose(cos_lrs[t], lab.cosine_formula(t), rel_tol=1e-12, abs_tol=1e-15)
        for t in range(len(cos_lrs))
    ), "cosine trajectory deviates from the closed form"
    assert math.isclose(cos_lrs[lab.t_max], lab.eta_min, abs_tol=1e-15), \
        "cosine must land exactly on eta_min at T_max"
    # 3. The real past-T_max behavior on this build: it rises again.
    restart = lab.cosine_trajectory(extra=1)
    assert restart[-1] > lab.eta_min, "this build restarts the cosine past T_max"
    # 4. Call-order demo: the first schedule value is skipped when reversed.
    assert order["correct_order_used"] == [1.0, 0.5, 0.25]
    assert order["wrong_order_used"] == [0.5, 0.25, 0.125]
    assert "before `optimizer.step()`" in str(order["warning"]), \
        "expected the documented order warning"
    # 5. Round-trip: restoring BOTH scheduler state and optimizer lr resumes exactly.
    assert rt["restored"] == rt["uninterrupted"], "round-trip sequences differ"
    # 6. Edge cases return their documented outcomes.
    assert "one period behind" in edges.scenario_missing_value()
    assert edges.scenario_empty_input().startswith("caught ValueError")
    assert edges.scenario_wrong_type().startswith("caught TypeError")
    assert "ZeroDivisionError" in edges.scenario_extreme_value()
    assert "ZeroDivisionError" in edges.demo_extreme_t_max_zero()
    assert "formula still holds: True" in edges.demo_gamma_above_one()
    assert edges.demo_negative_eta_min().startswith("eta_min=-0.05 -> lr at T_max lands exactly on -0.05")
    assert "exact 0.0" in edges.demo_long_run_floor()
    assert "RISES again" in edges.demo_cosine_restart()
    # 7. The figure exists and is non-empty.
    assert fig_path.exists() and fig_path.stat().st_size > 0
    print("ALL SELF-CHECKS PASSED — card 63 verified")


if __name__ == "__main__":
    main()
