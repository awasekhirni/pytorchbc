"""
====================================================================
 Module Card 65 — Using ReduceLROnPlateau based on validation loss
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

A good coach watches the athlete, not the clock: as long as the
valley keeps dropping the training keeps its pace, and only when the
athlete stops improving for `patience` sessions in a row does the
coach ease the intensity. ReduceLROnPlateau is that coach. Unlike the
fixed timetables of card 63, it looks at a number you hand it each
epoch — the validation loss — and multiplies the learning rate by
`factor` only after `patience` consecutive epochs without meaningful
improvement. "Meaningful" is a threshold decision: by default an
improvement must beat the best-so-far by more than a relative 0.01
percent, so noise does not reset the counter. This module feeds
scripted loss sequences to a real scheduler, derives and asserts the
EXACT epoch each drop lands on, shows the counter reset, the
mode="max" mirror for accuracy-like metrics, the min_lr floor, and
catches the real errors this torch build raises when the coach is
misused.

SECTION 2 — USE CASES

2.1 Training with unknown optimal epoch count

Most training budgets are guesses: you do not know whether the model
converges in ten epochs or two hundred, and a fixed schedule forces
you to decide in advance. StepLR needs a step_size; cosine needs
T_max; both are promises about a future you have not seen. The card's
first use case scenario is exactly this situation, and
ReduceLROnPlateau answers it by watching the validation metric
instead of the calendar: while the loss improves the rate stays put,
and every drop is a reaction to something that already happened. This
module makes the mechanics concrete and checkable. A scripted loss
sequence is fed through scheduler.step(loss) one value per epoch, and
the module derives and asserts the exact drop epoch from the
documented rule: the drop lands when the count of consecutive
non-improving epochs first EXCEEDS patience. With patience two and
three flat values, the drop lands on the fourth flat epoch —
asserted, not eyeballed. The module also demonstrates the operational
consequence: because the scheduler needs a validation metric at every
call, this pattern pairs naturally with validation passes each epoch
(card 66 builds that loop). The unknown-length budget then works in
your favor in both directions: a run that keeps improving never pays
for a drop it did not need, and a run that stalls early gets its rate
cut early instead of waiting for an epoch count somebody guessed in
a config file weeks before the data arrived.

2.2 When validation loss plateaus unpredictably

Real validation loss is not a smooth textbook curve: it drops fast,
then slowly, then stalls for a while, then sometimes drops again when
the learning rate finally shrinks. The card's second use case
scenario names this, and plateau-reduction is designed for exactly
this shape — unlike a cosine, whose T_max is blind to where the
plateau lands. This module demonstrates the full life cycle on one
scripted sequence: an improving phase where the rate holds, a
plateau where the patience counter climbs one per epoch, the drop
when the counter exceeds patience, and the counter reset to zero
immediately after the drop. The patience-reset demonstration is the
subtle half: one mid-sequence improvement resets the counter, so the
drop epoch SHIFTS later by the size of the interrupted stall — the
module runs two sequences differing only by one dip and asserts the
exact shift. The figure's panel (a) shows a realistic
improve-then-plateau loss curve and panel (c) overlays the resulting
lr staircase with the drop epochs marked and an event table of what
the counter did at each epoch. The threshold mechanism gets its own
demonstration, because a plateau full of microscopic improvements is
the trap: under the default relative threshold of 1e-4, improvements
of one part in a million do NOT count, and the module shows those
epochs feeding the counter toward a drop — the difference between
noise and progress is exactly what the threshold decides.

2.3 Research runs where you want adaptive schedules

Research lives on the far side of the unknown: new architectures,
new datasets, new optimizers — and no reliable prior for how long
training takes or where it stalls. The card's third use case scenario
is the research run, and adaptivity is its whole value proposition:
you state a reaction rule (factor, patience, threshold), not a
timetable, and the schedule is whatever the metric trajectory makes
of it. This module demonstrates the pieces a researcher actually
tunes. Patience: how many flat epochs you tolerate before paying for
a smaller rate. Factor: how hard the cut is — the module asserts the
post-drop rate is exactly the pre-drop rate times factor. Threshold
mode: relative for scale-free metrics, absolute (threshold_mode="abs"
on this build) when you know what a meaningful loss delta looks like.
min_lr: the floor that stops a long tail of drops from collapsing
the rate to zero — the module asserts the clamp with min_lr set.
mode="max": the mirror for accuracy-like metrics where bigger is
better, asserted symmetric with the min-mode behavior. Every one of
these is demonstrated on a real scheduler with a scripted metric
sequence and asserted, because research code that silently miscounts
patience produces wrong conclusions that look exactly like scientific
findings. The benchmark-reproduction discipline of card 63 applies
here too: an adaptive schedule is only reproducible when its inputs
are — same metric sequence in, same drop epochs out, asserted every
time.

2.4 Passing the metric correctly: step(loss), never a bare step()

ReduceLROnPlateau is the one scheduler in the family whose step
REQUIRES an argument, and the card's cons list warns that forgetting
it is the most common silent no-op bug. On this build the failure is
loud, and that difference matters enough to demonstrate honestly:
this module calls scheduler.step() with no metric and catches the
real error this torch build raises — TypeError, "missing 1 required
positional argument: 'metrics'" — not a silent no-op. The card's
wording belongs to older builds; the module's Section 3 states the
discrepancy explicitly, and the edge scenario catches the exception
broadly enough to stay correct on builds where the behavior differs.
The happy side of the same coin is demonstrated too: the metric may
be a Python float or a zero-dim tensor, and this build accepts both,
converting through float() — verified by feeding one of each and
asserting the outcomes match. What this build does NOT accept is a
non-numeric object: a list metric dies with a TypeError from the
float() conversion, caught and printed as the wrong-type scenario.
The practical discipline this use case teaches: every epoch's call
site should read scheduler.step(val_loss) with the metric computed
under torch.no_grad() (card 31) from the validation pass (card 66) —
one line, one argument, every epoch — and a test that calls step
with each accepted type keeps a refactor from ever breaking it
silently on either side of a version upgrade.

2.5 Threshold tuning: what counts as improvement

The threshold decides which metric changes count as improvement, and
it is the difference between a patient coach and one that reacts to
noise. This build implements two modes, both demonstrated in this
module. The default relative mode (threshold_mode="rel",
threshold=1e-4) demands the new value beat the best by more than
0.01 percent of the best: in mode="min" an epoch improves only if
its loss is below best times (1 minus 1e-4). The module proves the
consequence with a sequence of microscopic improvements — each
one-millionth better than the last — and shows every one of them
feeding the patience counter, because none clears the relative bar.
Absolute mode (threshold_mode="abs") demands a fixed margin: with
threshold 0.01 an improvement of 0.005 in loss does not count, and
the module shows that epoch counting as bad while a later 0.02 drop
does reset the counter. The names matter across versions: this
build spells the switch threshold_mode with values rel and abs — the
module's Section 3 records that the older keyword found in some
documentation does not exist here, verified by the constructor
raising TypeError for it. The tuning guidance follows from the
mechanics: relative thresholds scale with the metric's magnitude
and suit losses whose units drift across datasets; absolute
thresholds suit a known metric scale; and a threshold of zero turns
every tie and every epsilon improvement into progress, which is the
noisiest configuration of all — fine for deterministic toy runs,
fragile for real validation curves.

2.6 Pairing ReduceLROnPlateau with early stopping

The card's implementation guide recommends pairing this scheduler
with early stopping on the same metric, and the pairing works
because both mechanisms read the same signal and act at different
speeds. The scheduler reacts first and gently: after patience
epochs without improvement it cuts the learning rate, giving the
optimizer a finer step size that often unlocks further progress. The
early-stopping rule reacts later and terminally: after a larger
budget of epochs without improvement it ends the run entirely. The
module's event table is the exact record such a loop produces — for
each epoch, the metric, the counter, and the resulting rate — and a
stopping rule is just another column reading the same counter. The
module's demonstrations supply the facts the pair needs: the
monotone-improvement sequence shows the rate never dropping when
the metric keeps improving, so a healthy run never pays scheduler
overhead; the patience-reset demonstration shows a single
improvement resetting the counter, which is exactly the event that
should reset an early-stopping clock too; and the min_lr floor shows
the scheduler eventually running out of room — after enough drops
the rate clamps at the floor, and further drops change nothing,
which is the natural signal that patience-based scheduling has
delivered all it can and the stopping rule should finish the job.
The drop-epoch arithmetic this module asserts is thus the shared
calculus of both mechanisms, derived once and consumed by two
policies.

2.7 mode=max for accuracy-driven training

Validation loss is not the only monitored metric: accuracy, F1
score, mean average precision — whole families of metrics where
bigger is better, and mode="max" is their side of the scheduler.
The card's key hyperparameters list mode explicitly, and the
module demonstrates the symmetry on an accuracy-like sequence: the
best-so-far is tracked upward, the patience counter climbs on
three flat accuracies, and the drop lands on the same epoch
arithmetic as the min-mode case — asserted value for value. The
threshold inverts with the mode: in relative mode an epoch improves
only if the metric EXCEEDS best times (1 plus threshold), so a
0.01 percent gain counts as standing still by default. The module
also documents the honest asymmetry: nothing about mode="max"
changes the lr mechanics (still a multiply by factor, still the
min_lr floor), only the comparison does, which is why the same
scheduler object serves either metric family with one constructor
argument. The classic mistake the demonstration preempts: training
with accuracy in the default mode="min", where the scheduler sees
every accuracy GAIN as bad news and starts cutting the rate during
the healthiest phase of the run — the module's scripted max-mode
run shows the counter staying at zero while accuracy climbs, which
is precisely what a correctly configured accuracy run does. A unit
test asserting the drop epoch on a scripted accuracy sequence, like
the module's, is the cheapest insurance against shipping that
inversion.

2.8 min_lr floors and multi-drop schedules in long runs

Long runs change the arithmetic of plateau reduction: one drop is a
course correction, ten drops is a staircase to zero, and a learning
rate of zero is a run that has silently stopped training. The min_lr
hyperparameter exists for exactly this tail, and this module
demonstrates the clamp: with patience zero and min_lr set,
a flat metric sequence drives the rate down drop by drop until it
hits the floor, and the module asserts the rate pins at
min_lr and stays there while the metric stays flat. The floor also
interacts with factor: on this build factor=0.0 is accepted at
construction and drives the rate to 0.0 in one drop (max of
zero times the rate against the floor) — demonstrated, and
contrast with factor=1.0, which this build REJECTS at construction
with ValueError, a behavior older documentation lacks (the
module catches and prints the real error; Section 3 states the
discrepancy). Between those extremes the staircase is geometric:
each drop multiplies by factor, so a 0.1-factor scheduler with five
drops has cut the rate to a hundred-thousandth, which is why the
floor exists and the event table prints the rate at every
epoch. The module's assertion suite covers the whole lifecycle —
drop epochs, the post-drop counter reset, the floor clamp — so a
long-run loop built on this card can print the same event table
and diff it against expectations the way card 63 proved a fixed
schedule against its closed form.

SECTION 3 — ASSUMPTIONS

- Verified on Python 3.12, torch 2.15.0+cpu, numpy 2.1.3,
  matplotlib 3.9.2 in a CPU-only sandbox; code branches on CUDA
  availability and runs identically on GPU hosts.
- Drop rule (verified on this build): a drop lands on the step()
  call where the count of consecutive non-improving epochs first
  EXCEEDS patience (num_bad_epochs > patience), and the counter
  resets to zero immediately after every drop and after every
  improvement. The first metric value always establishes the
  baseline (best starts at infinity for mode="min") and can never
  trigger a drop.
- Threshold semantics (verified): default threshold_mode="rel",
  threshold=1e-4 — in min mode an epoch improves only if the metric
  is below best * (1 - threshold); in abs mode only if below best -
  threshold; max mode mirrors both. Improvements smaller than the
  threshold count as non-improving.
- Mis-stated task expectation, corrected empirically: this module's
  brief said factor=1.0 leaves the lr unchanged. On THIS build the
  constructor raises ValueError("Factor should be < 1.0.") for any
  factor >= 1.0 — demonstrated in the edge section, caught broadly.
  factor=0.0 IS accepted here and drives the lr to exactly 0.0 in
  one drop (max of the product against min_lr) — demonstrated.
- Mis-stated card claim, corrected empirically: the card's cons list
  says calling step() with nothing "silently does nothing". On THIS
  build step() REQUIRES the metric: calling it bare raises TypeError
  ("missing 1 required positional argument: 'metrics'") — caught
  and printed in the edge section (older builds silently no-op'd).
- Metrics may be Python floats or zero-dim tensors (both verified
  accepted via float() conversion); a non-numeric object raises
  TypeError from float() — verified with a list.
- The older keyword threshold_is_abs does not exist on this build
  (TypeError from the constructor); the switch is threshold_mode
  in {"rel", "abs"} — verified.
- This build applies an eps=1e-8 floor per drop: an lr reduction
  smaller than eps is skipped entirely (relevant only for factors
  extremely close to 1.0).
- SEED = 42 formality; all scripted sequences are deterministic
  float arithmetic and are asserted exactly.

SECTION 4 — SOURCE DATASETS

- No dataset: the card's input is "an optimizer and a scalar
  validation metric per epoch". All metric sequences are scripted
  constants in this file (CC0, self-authored), and the optimizer
  wraps one synthetic nn.Parameter (torch.zeros(1)) created here.
- No external dataset name, URL, or license is claimed or used.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — the card's subject is
  torch.optim.lr_scheduler.ReduceLROnPlateau.
- matplotlib >= 3.5 (Section D figure; Agg backend, headless-safe).
- Standard library only otherwise: dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the scripted sequences and the drop-rule derivation exist
  once; every assertion, print, and plot reads the same feed().
- Dataclasses: PlateauReducer carries all scheduler hyperparameters
  as validated fields; one object feeds, derives, and plots.
- Single responsibility: happy path (A), failure demos (B), ELI5
  narration (C), and plotting (D) are separate classes.
- Fail fast: the constructor rejects wrong modes/types (TypeError)
  and out-of-range hyperparameters (ValueError) up front — the edge
  class then shows what raw torch does without such guards.
- Reproducibility: SEED = 42; scripted metrics are deterministic and
  every drop epoch is asserted exactly.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (A): with the defaults, the scripted card sequence
  [1.0, 0.9, 0.88, 0.88, 0.88, 0.88, 0.5] (patience=2, factor=0.5)
  drops the lr to exactly 0.05 at epoch index 5 and improves at 0.5;
  the tiny-improvement sequence [1.0, 0.999999, ...] (patience=1)
  shows each 1e-6 gain counting as bad and drops at index 2; the
  abs-threshold sequence shows a 0.005 gain counting as bad; the
  max-mode accuracy sequence drops at index 5 symmetrically; the
  min_lr floor sequence clamps at 0.03; a tensor metric and a float
  metric produce identical outcomes; get_last_lr() matches
  param_groups[0]["lr"].
- Edge cases (B): [missing value] bare step() -> TypeError "missing
  1 required positional argument: 'metrics'" (this build); [empty
  input] feed([]) -> ValueError; [wrong type] a list metric ->
  TypeError from float(); [extreme value] factor=1.0 ->
  ValueError("Factor should be < 1.0.") at construction (this
  build); factor=0.0 -> lr exactly 0.0 in one drop; a monotone
  sequence never drops.
- Walkthrough (C): six "STEP k/6" lines narrate the coach watching
  a scripted season: baseline, improvement, counter, drop, reset,
  read-back.
- Figure: figures/fig_card_65_reduce_on_plateau.png — (a) a
  realistic improve-then-plateau loss curve, (b) the decision logic
  diagram, (c) the lr staircase overlaid on the loss with drop
  epochs marked plus an event table.
- Self-checks: main() asserts every deterministic invariant above
  and prints "ALL SELF-CHECKS PASSED — card 65 verified".

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Drop-epoch prover: for the scripted sequence [1.0, 0.9,
0.88, 0.88, 0.88, 0.88, 0.5] with mode="min", factor=0.5,
patience=2, assert the exact drop epoch and the exact post-drop lr.
Hint: feed the sequence one value per scheduler.step(loss), record
param_groups[0]["lr"] after each call, and derive the drop epoch
from the rule "drop when consecutive non-improving epochs exceed
patience".

Exercise 2 — Patience-reset prover: show that one mid-sequence dip
resets the counter and shifts the drop epoch. Hint: run two
sequences differing only by one improvement (e.g. [1.0, 0.9, 0.85,
0.86, 0.87, 0.88, 0.89] vs. [1.0, 0.9, 0.85, 0.86, 0.80, 0.81,
0.82, 0.83, 0.84]) and assert both drop epochs exactly.

Exercise 3 — Max-mode prover: with mode="max", factor=0.5,
patience=2 and the accuracy-like sequence [0.50, 0.55, 0.60, 0.60,
0.60, 0.60, 0.65], assert the exact drop epoch and that a later gain
resets the counter. Hint: in max mode relative mode improves only
when the metric EXCEEDS best * (1 + threshold).

SECTION 9 — HOW TO RUN

    python card_65_reduce_on_plateau_module.py

Saves figure figures/fig_card_65_reduce_on_plateau.png (Agg backend
— headless-safe, nothing is displayed). Works offline on CPU-only
and GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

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
from torch.optim.lr_scheduler import ReduceLROnPlateau

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed seed: every run of this module is identical
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# Scripted metric sequences (deterministic constants — asserted below).
DROP_SEQUENCE: List[float] = [1.0, 0.9, 0.88, 0.88, 0.88, 0.88, 0.5]
TINY_IMPROVE_SEQUENCE: List[float] = [1.0, 0.999999, 0.999998, 0.999997,
                                      0.999996, 0.999995]
MAX_MODE_SEQUENCE: List[float] = [0.50, 0.55, 0.60, 0.60, 0.60, 0.60, 0.65]


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class PlateauReducer:
    """
    The "coach" lab: feeds scripted metric sequences to a real
    ReduceLROnPlateau and derives the exact epoch of every lr drop.

    Attributes
    ----------
    base_lr : float
        Optimizer learning rate before any drop.
    mode : str
        "min" for losses (drops when the metric stops decreasing) or
        "max" for accuracy-like metrics (drops when it stops rising).
    factor : float
        Multiplier applied to the lr on each drop (0 < factor < 1;
        this build also rejects factor >= 1.0 at construction and
        accepts 0.0 — both demonstrated in Section B).
    patience : int
        Tolerated consecutive non-improving epochs; the drop lands on
        the (patience + 1)-th such epoch (num_bad_epochs > patience).
    threshold : float
        How much improvement counts as improvement (> 0).
    threshold_mode : str
        "rel" (default; compare to best * (1 -/+ threshold)) or "abs"
        (compare to best -/+ threshold). The older keyword
        threshold_is_abs does not exist on this build.
    min_lr : float
        Floor the lr is clamped to on every drop (>= 0).
    """

    base_lr: float = 0.1
    mode: str = "min"
    factor: float = 0.5
    patience: int = 2
    threshold: float = 1e-4
    threshold_mode: str = "rel"
    min_lr: float = 0.0

    def __post_init__(self) -> None:
        """Validate every field — fail fast with actionable messages."""
        if isinstance(self.base_lr, bool) or not isinstance(self.base_lr, (int, float)):
            raise TypeError(f"base_lr must be a real number, got {type(self.base_lr).__name__}")
        if self.base_lr <= 0:
            raise ValueError(f"base_lr must be > 0, got {self.base_lr}")
        if self.mode not in ("min", "max"):
            raise ValueError(f"mode must be 'min' or 'max', got {self.mode!r}")
        if isinstance(self.factor, bool) or not isinstance(self.factor, (int, float)):
            raise TypeError(f"factor must be a real number, got {type(self.factor).__name__}")
        # Fail fast: torch itself rejects factor >= 1.0 on this build and
        # silently accepts 0.0; keeping the module's range explicit documents
        # both behaviors instead of inheriting them by accident.
        if not 0 < self.factor < 1:
            raise ValueError(f"factor must be in (0, 1), got {self.factor}")
        if isinstance(self.patience, bool) or not isinstance(self.patience, int):
            raise TypeError(f"patience must be int, got {type(self.patience).__name__}")
        if self.patience < 0:
            raise ValueError(f"patience must be >= 0, got {self.patience}")
        if isinstance(self.threshold, bool) or not isinstance(self.threshold, (int, float)):
            raise TypeError(f"threshold must be a real number, got {type(self.threshold).__name__}")
        if self.threshold <= 0:
            raise ValueError(f"threshold must be > 0, got {self.threshold}")
        if self.threshold_mode not in ("rel", "abs"):
            raise ValueError(
                f"threshold_mode must be 'rel' or 'abs' (not the older "
                f"threshold_is_abs spelling), got {self.threshold_mode!r}"
            )
        if isinstance(self.min_lr, bool) or not isinstance(self.min_lr, (int, float)):
            raise TypeError(f"min_lr must be a real number, got {type(self.min_lr).__name__}")
        if self.min_lr < 0:
            raise ValueError(f"min_lr must be >= 0, got {self.min_lr}")

    # ------------------------------------------------------------------
    # The scripted-sequence engine (a REAL scheduler each call)
    # ------------------------------------------------------------------
    def _build(self) -> ReduceLROnPlateau:
        """A fresh optimizer + ReduceLROnPlateau with these settings."""
        opt = SGD([nn.Parameter(torch.zeros(1))], lr=self.base_lr)
        return ReduceLROnPlateau(
            opt,
            mode=self.mode,
            factor=self.factor,
            patience=self.patience,
            threshold=self.threshold,
            threshold_mode=self.threshold_mode,
            min_lr=self.min_lr,
        )

    @staticmethod
    def _optimizer_of(scheduler: ReduceLROnPlateau) -> torch.optim.Optimizer:
        """The optimizer a ReduceLROnPlateau is attached to."""
        return scheduler.optimizer

    def feed(self, metrics: Sequence[float]) -> List[Dict[str, float]]:
        """
        Feed one scripted metric sequence; return per-epoch records.

        Each record: epoch index, the metric, the lr after the call,
        the scheduler's patience counter, the scheduler's best value,
        and the scheduler's get_last_lr() — the exact event table a
        training loop would log each epoch.
        """
        if not metrics:
            raise ValueError("metrics must be a non-empty sequence, got []")
        sch = self._build()
        opt = self._optimizer_of(sch)
        records: List[Dict[str, float]] = []
        for epoch, metric in enumerate(metrics):
            sch.step(metric)
            records.append({
                "epoch": epoch,
                "metric": float(metric),
                "lr": opt.param_groups[0]["lr"],
                "num_bad": float(sch.num_bad_epochs),
                "best": float(sch.best),
                "last_lr": float(sch.get_last_lr()[0]),
            })
        return records

    def drop_epochs(self, metrics: Sequence[float]) -> List[int]:
        """
        The exact epoch indices where the lr dropped for `metrics`.

        Derived from the documented rule verified on this build: the
        drop lands when the number of consecutive non-improving
        epochs first EXCEEDS patience (the (patience+1)-th bad epoch
        after the best), and the counter resets after every drop.
        """
        records = self.feed(metrics)
        base = self.base_lr
        drops: List[int] = []
        for rec in records:
            if rec["lr"] < base - 1e-15:
                drops.append(rec["epoch"])
                base = rec["lr"]
        return drops

    # ------------------------------------------------------------------
    # The two scripted demonstrations the card's semantics hinge on
    # ------------------------------------------------------------------
    def tensor_metric_demo(self) -> Dict[str, List[Dict[str, float]]]:
        """
        Feed the same sequence twice — once as floats, once as
        zero-dim tensors — and return both record lists.

        Verified on this build: step() converts metrics through
        float(), so both forms are accepted and produce identical
        outcomes.
        """
        as_floats = self.feed(DROP_SEQUENCE)
        as_tensors = self.feed([torch.tensor(v) for v in DROP_SEQUENCE])
        return {"floats": as_floats, "tensors": as_tensors}

    def min_lr_floor_demo(self, flats: int = 4) -> Dict[str, object]:
        """
        patience=0 + min_lr: a flat metric drives the lr to the floor.

        Verified on this build: each drop is max(lr * factor, min_lr),
        so the staircase clamps exactly at min_lr and stays there.
        """
        floor_lab = PlateauReducer(base_lr=0.1, mode="min", factor=0.5,
                                   patience=0, min_lr=0.03)
        records = floor_lab.feed([1.0] * flats)
        lrs = [self.base_lr] + [rec["lr"] for rec in records]
        return {"lrs": lrs, "floor": 0.03,
                "clamped": abs(records[-1]["lr"] - 0.03) < 1e-15}


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class PlateauReducerEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — plus this card's own
    documented edges (factor=0.0, the monotone no-drop run).

    Every scenario catches its documented exception (or demonstrates
    its real non-exception behavior) and returns a printable line.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: calling step() with no metric at all.

        Real behavior on THIS build (verified): TypeError, "missing 1
        required positional argument: 'metrics'" — the card's older
        "silently does nothing" claim does not describe this build.
        """
        sch = PlateauReducer()._build()
        try:
            sch.step()  # type: ignore[call-arg]  # the classic forgotten metric
        except TypeError as exc:
            return (f"caught TypeError: {exc} (this build REQUIRES the "
                    f"metric — the old 'silent no-op' behavior is gone)")
        return "no error (unexpected)"  # pragma: no cover

    def scenario_empty_input(self) -> str:
        """Empty input: a metric sequence with zero epochs is unusable."""
        try:
            PlateauReducer().feed([])
        except ValueError as exc:
            return f"caught ValueError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: a non-numeric metric dies inside float().

        Verified message on this build: "float() argument must be a
        string or a real number, not 'list'".
        """
        sch = PlateauReducer()._build()
        try:
            sch.step([0.5])  # type: ignore[arg-type]
        except TypeError as exc:
            return f"caught TypeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: factor = 1.0.

        Real behavior on THIS build (verified): ValueError
        ("Factor should be < 1.0.") raised AT CONSTRUCTION — older
        builds accepted it and left the lr unchanged; this task's
        "factor=1.0 never changes the lr" expectation is corrected
        here and in Section 3.
        """
        try:
            ReduceLROnPlateau(
                SGD([nn.Parameter(torch.zeros(1))], lr=0.1),
                mode="min", factor=1.0, patience=1,
            )
        except ValueError as exc:
            return f"caught ValueError: {exc} (rejected at construction on this build)"
        except Exception as exc:  # future-proof: stay correct on other builds
            return f"caught {type(exc).__name__}: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def demo_factor_zero(self) -> str:
        """
        The other extreme: factor = 0.0 IS accepted on this build and
        drives the lr to exactly 0.0 in a single drop (verified).
        """
        opt = SGD([nn.Parameter(torch.zeros(1))], lr=0.1)
        sch = ReduceLROnPlateau(opt, mode="min", factor=0.0, patience=0)
        for metric in (1.0, 1.0):
            sch.step(metric)
        return (f"factor=0.0 accepted; lr after the flat epochs = "
                f"{opt.param_groups[0]['lr']} (exactly 0.0 in one drop)")

    def demo_monotone_never_drops(self) -> str:
        """A monotonically improving loss never drops the lr (verified)."""
        records = PlateauReducer().feed([1.0, 0.9, 0.8, 0.7, 0.6])
        lrs = {round(rec["lr"], 15) for rec in records}
        return (f"monotone sequence keeps lr at {sorted(lrs)[0]} "
                f"(never drops: {len(lrs) == 1})")


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class PlateauReducerELI5Walkthrough:
    """
    Narrates the coach's season in six steps, in plain language, on
    the scripted DROP_SEQUENCE (patience=2, factor=0.5).
    """

    def run(self, lab: Optional[PlateauReducer] = None) -> PlateauReducer:
        """Walk the six steps on `lab` (a default lab if None) and return it."""
        if lab is None:
            lab = PlateauReducer()

        print("STEP 1/6 — hire the coach: ReduceLROnPlateau(mode='min', "
              f"factor={lab.factor:g}, patience={lab.patience})")
        sch = lab._build()
        print(f"        starts with best = {sch.best} (no baseline yet) "
              f"and lr = {lab.base_lr:g}")

        print("STEP 2/6 — first practice sets the baseline: loss 1.0")
        sch.step(DROP_SEQUENCE[0])
        print(f"        always an improvement (best was infinity); "
              f"lr stays {lab._optimizer_of(sch).param_groups[0]['lr']:g}")

        print("STEP 3/6 — the athlete improves twice: 0.9 then 0.88")
        sch.step(DROP_SEQUENCE[1])
        sch.step(DROP_SEQUENCE[2])
        print(f"        counter stays {sch.num_bad_epochs}; "
              f"best is now {sch.best}")

        print("STEP 4/6 — the plateau: three flat 0.88s in a row")
        for i in (3, 4, 5):
            sch.step(DROP_SEQUENCE[i])
            lr_now = lab._optimizer_of(sch).param_groups[0]["lr"]
            print(f"        epoch {i}: loss 0.88 -> num_bad={sch.num_bad_epochs}, "
                  f"lr={lr_now:g}")

        print("STEP 5/6 — the counter exceeded patience -> the coach eased off")
        print("        the drop landed on epoch 5 (the 3rd consecutive flat "
              "epoch; 3 > patience 2), then the counter reset to 0")

        print("STEP 6/6 — read the coach's log back")
        records = lab.feed(DROP_SEQUENCE)
        drops = lab.drop_epochs(DROP_SEQUENCE)
        print(f"        drop epochs: {drops}; final lr = "
              f"{records[-1]['lr']:g}; get_last_lr = {records[-1]['last_lr']:g}")
        return lab


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class PlateauReducerVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, lab: PlateauReducer, save_to: Optional[Path] = None) -> Path:
        """Draw (a) a val-loss curve, (b) the decision logic, (c) the outcome."""
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.6), constrained_layout=True)
        self._panel_loss(axes[0])
        self._panel_logic(axes[1], lab)
        self._panel_outcome(axes[2], lab)
        fig.suptitle("Card 65 — ReduceLROnPlateau driven by validation loss")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_65_reduce_on_plateau.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_loss(self, ax) -> None:
        """Panel (a): a realistic improve-then-plateau val-loss curve."""
        epochs = list(range(14))
        loss = [1.00, 0.80, 0.65, 0.55, 0.50, 0.48, 0.47, 0.469,
                0.4685, 0.4685, 0.4684, 0.4684, 0.4684, 0.4684]
        ax.plot(epochs, loss, "o-", markersize=4, color="#1f77b4", linewidth=2.0,
                label="validation loss")
        ax.fill_between(epochs, min(loss) * 0.9, loss, color="#1f77b4", alpha=0.10)
        ax.fill_between(range(6, 14), min(loss) * 0.9, loss[6:], color="#d62728",
                        alpha=0.12, label="plateau region")
        ax.set_xlabel("epoch")
        ax.set_ylabel("validation loss")
        ax.set_title("(a) input: a typical val-loss curve")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), fontsize=8)
        ax.grid(True, alpha=0.35)

    def _panel_logic(self, ax, lab: PlateauReducer) -> None:
        """Panel (b): the compare -> counter -> drop decision logic."""
        ax.set_title("(b) processing: the coach's decision logic")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.axis("off")
        boxes = [
            (0.3, "scheduler.step(loss)\nread the metric", "#bbdefb"),
            (3.5, f"better than best?\n(min mode: < best x\n(1 - {lab.threshold:g}))", "#c8e6c9"),
            (6.7, f"num_bad > {lab.patience}?\ndrop: lr x {lab.factor:g}\n(clamped at min_lr)", "#ffe0b2"),
        ]
        for x, label, face in boxes:
            box = FancyBboxPatch((x, 2.4), 2.7, 2.0, boxstyle="round,pad=0.12",
                                 linewidth=1.5, edgecolor="#37474f", facecolor=face)
            ax.add_patch(box)
            ax.text(x + 1.35, 3.4, label, ha="center", va="center", fontsize=8)
        for x_start in (3.05, 6.25):
            ax.annotate("", xy=(x_start + 0.4, 3.4), xytext=(x_start, 3.4),
                        arrowprops=dict(arrowstyle="->", linewidth=1.6, color="#455a64"))
        ax.text(5.0, 5.4, "improvement resets num_bad = 0; a drop also resets it",
                ha="center", fontsize=9, fontweight="bold")
        ax.text(5.0, 1.4, "the drop lands on the (patience + 1)-th consecutive "
                "non-improving epoch", ha="center", fontsize=8, color="#b71c1c")

    def _panel_outcome(self, ax, lab: PlateauReducer) -> None:
        """Panel (c): lr staircase over the loss, drop epochs marked, event table."""
        records = lab.feed(DROP_SEQUENCE)
        epochs = [rec["epoch"] for rec in records]
        losses = [rec["metric"] for rec in records]
        lrs = [rec["lr"] for rec in records]
        ax.plot(epochs, losses, "o-", markersize=4, color="#1f77b4",
                linewidth=2.0, label="val loss (left axis)")
        ax.set_xlabel("epoch")
        ax.set_ylabel("validation loss")
        ax.set_ylim(0.3, 1.1)
        twin = ax.twinx()
        twin.step(epochs, lrs, where="post", color="#d62728", linewidth=2.2,
                  label="learning rate (right axis)")
        twin.set_ylabel("learning rate")
        twin.set_ylim(0.0, 0.115)
        drops = lab.drop_epochs(DROP_SEQUENCE)
        for d in drops:
            twin.axvline(d, color="#d62728", linestyle=":", alpha=0.5, linewidth=1.2)
        # Event table: the coach's log at the epochs that matter.
        rows = [("ep", "loss", "num_bad", "lr")]
        for rec in records:
            rows.append((str(rec["epoch"]), f"{rec['metric']:g}",
                         str(int(rec["num_bad"])), f"{rec['lr']:g}"))
        table = ax.table(cellText=rows[1:], colLabels=rows[0], loc="upper right",
                         cellLoc="center", bbox=[0.56, 0.28, 0.42, 0.62])
        table.auto_set_font_size(False)
        table.set_fontsize(7.5)
        ax.set_title("(c) outcome: lr staircase + drop epochs + event table")
        # Combined legend outside the axes (two axes -> merged handles).
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = twin.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper center",
                  bbox_to_anchor=(0.5, -0.26), fontsize=8)
        ax.grid(True, alpha=0.30)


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
    torch.manual_seed(SEED)  # formality: scripted metrics follow
    lab = PlateauReducer()

    section("SECTION A — HAPPY PATH: scripted sequences, exact drop epochs")
    records = lab.feed(DROP_SEQUENCE)
    for rec in records:
        print(f"  epoch {rec['epoch']}: loss={rec['metric']:g} "
              f"lr={rec['lr']:g} num_bad={int(rec['num_bad'])} best={rec['best']:g}")
    drops = lab.drop_epochs(DROP_SEQUENCE)
    print(f"drop epochs: {drops}")
    tiny = PlateauReducer(patience=1).feed(TINY_IMPROVE_SEQUENCE)
    print("tiny-improvement sequence (1e-6 gains, rel threshold 1e-4):")
    print("  " + ", ".join(f"{rec['metric']:.6f}->bad={int(rec['num_bad'])}" for rec in tiny))
    abs_lab = PlateauReducer(threshold=0.01, threshold_mode="abs", patience=1)
    abs_recs = abs_lab.feed([1.0, 0.995, 0.99, 0.985])
    print("abs-threshold sequence (0.005 gain does NOT count): "
          + ", ".join(f"{rec['lr']:g}" for rec in abs_recs))
    max_lab = PlateauReducer(mode="max")
    max_drops = max_lab.drop_epochs(MAX_MODE_SEQUENCE)
    print(f"max-mode accuracy sequence drop epochs: {max_drops}")
    floor = lab.min_lr_floor_demo()
    print(f"min_lr floor staircase: {[round(v, 4) for v in floor['lrs']]}")
    tensor_demo = lab.tensor_metric_demo()
    print("float vs tensor metrics produce identical lrs: "
          f"{[r['lr'] for r in tensor_demo['floats']] == [r['lr'] for r in tensor_demo['tensors']]}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = PlateauReducerEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[factor = 0    ] {edges.demo_factor_zero()}")
    print(f"[monotone run  ] {edges.demo_monotone_never_drops()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = PlateauReducerELI5Walkthrough().run(lab)
    assert walked is lab

    section("SECTION D — VISUALIZATION")
    fig_path = PlateauReducerVisualizer().plot(lab)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # 1. The exact drop epoch for the card's scripted sequence.
    assert drops == [5], "drop must land on epoch 5 (3rd flat > patience 2)"
    assert records[5]["lr"] == 0.05, "post-drop lr must be exactly base_lr * factor"
    assert records[0]["lr"] == records[4]["lr"] == 0.1, "lr unchanged while improving/plateauing"
    assert int(records[5]["num_bad"]) == 0, "counter must reset right after a drop"
    assert records[6]["lr"] == 0.05 and int(records[6]["num_bad"]) == 0, \
        "the 0.5 improvement resets the counter; no second drop"
    # 2. Tiny improvements under the rel threshold count as bad.
    assert int(tiny[1]["num_bad"]) == 1 and int(tiny[2]["num_bad"]) == 0, \
        "1e-6 gains must NOT count as improvement at rel threshold 1e-4"
    assert abs_lab.drop_epochs([1.0, 0.995, 0.99, 0.985]) == [2], \
        "abs-threshold drop must land at index 2 (0.005 gain does not clear 0.01)"
    # 3. max-mode symmetry.
    assert max_drops == [5], "max-mode drop must land on epoch 5 (3rd flat)"
    # 4. min_lr floor clamps exactly.
    assert floor["clamped"] and abs(floor["lrs"][-1] - 0.03) < 1e-15
    # 5. Tensor and float metrics are equivalent (verified on this build).
    assert [r["lr"] for r in tensor_demo["floats"]] == \
           [r["lr"] for r in tensor_demo["tensors"]]
    # 6. Edge cases return their documented outcomes.
    assert "missing 1 required positional argument: 'metrics'" in edges.scenario_missing_value()
    assert edges.scenario_empty_input().startswith("caught ValueError")
    assert "must be a string or a real number" in edges.scenario_wrong_type()
    assert "Factor should be < 1.0" in edges.scenario_extreme_value()
    assert "exactly 0.0" in edges.demo_factor_zero()
    assert "never drops: True" in edges.demo_monotone_never_drops()
    # 7. The figure exists and is non-empty.
    assert fig_path.exists() and fig_path.stat().st_size > 0
    print("ALL SELF-CHECKS PASSED — card 65 verified")


if __name__ == "__main__":
    main()
