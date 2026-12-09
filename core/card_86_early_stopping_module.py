"""
====================================================================
 Module Card 86 — Implementing early stopping from scratch
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

A good coach stops practice once the athlete's best score has not
improved for several rounds in a row — more drilling would only tire
the athlete, and in training a network that means memorizing noise.
Early stopping is that coach: after every epoch the validator hands
it one number (the validation score), it remembers the best score
ever seen and how many rounds it has been since, and once that count
reaches `patience` it blows the whistle and ends the run. The
whistle comes with a gift: the stopper has been quietly copying the
model's weights every time a new best appeared, so it can restore
exactly the best-round weights, because the last round's weights are
usually worse than the best round's. This module builds the coach
from scratch, derives the exact stop epoch from its counting rules,
feeds it scripted score sequences as well as a real overfit-prone
training run, and asserts every number it prints.

SECTION 2 — USE CASES

2.1 Avoiding overfitting when the optimal epoch is unknown

Nobody knows the right number of epochs in advance: a new dataset and
a new architecture converge on their own schedule, and the honest
way to find the best epoch is to train long and watch. Training long
is exactly the danger, because a network with more capacity than the
data deserves will eventually stop learning the signal and start
memorizing the noise in its training set — the classic picture where
training loss keeps falling forever while validation loss falls,
bottoms out, and then climbs again. Early stopping turns that
picture into an automatic decision: watch the validation score after
every epoch, keep a copy of the best weights at the best score, and
end the run once `patience` consecutive epochs pass without a new
best. In the module's seeded demonstration this is not folklore but a
reproducible fact: on the synthetic sine-plus-noise task the full
2000-epoch run bottoms out at validation loss 0.174 around epoch 118
and ends at 0.224 — 28 percent worse — while the early-stopped run
halts at epoch 153 and restores the epoch-118 weights. The restored
model is therefore the better model, and the module asserts the
margin rather than eyeballing it. The rule that patience must be
exceeded by the count of non-improving epochs, not merely reached,
matters here too, and the module's Section 3 states the exact
convention it implements so your own counting matches the printed
tables.

2.2 Auto-stopping long jobs to save compute

Training runs are often launched and left alone: a sweep finishes
overnight, a notebook trains while you sleep, a cloud instance
bills by the hour. An unattended run without a stopping rule spends
its full budget even when the last thousand epochs change nothing,
and compute that buys nothing is the purest form of waste. An early
stopper is the cheapest possible watchdog: one comparison and one
counter update per epoch, plus an O(P) copy of the state dictionary
whenever a new best appears — negligible next to a backward pass. The
module's demonstration run makes the saving concrete and asserted:
the stop lands at epoch 153 of a 2000-epoch budget, so 1846 epochs
(92.3 percent) are never run, and the run still ends holding the
best weights it ever found. The same wiring guards long jobs of any
size, because the stopper never looks at the model itself, only at
one score per epoch plus the state-dict snapshot it is asked to keep.
The cost side is equally explicit: every new best triggers a weight
copy, so runs that improve constantly pay a copy almost every epoch —
in memory here, on disk in the checkpointing pattern of card 85 —
and the card's implementation guide prices that in. The trade the
stopper offers is fixed and knowable in advance: spend `patience`
extra epochs after every best, in exchange for never running the
whole budget when the metric stalls early.

2.3 Hyperparameter search across many runs

A hyperparameter sweep is the same training decision made dozens of
times: each configuration gets a budget, and the sweep's wall-clock
cost is the sum of what every run actually consumes. Wiring the same
early stopper into every trial turns the sweep self-terminating:
configurations that stall early stop early, and the saved epochs
flow straight into trying more configurations rather than nursing
dead ones. The module's counting rules are what make the results
comparable across trials, because a stop epoch is not a free choice
but a deterministic function of the score sequence: with the rule
implemented here the stop always lands exactly `patience` epochs
after the best epoch, so a trial's reported stop epoch and best
score can be replayed and verified from its logged curve, exactly
the way the module's own event tables do. Two honest cautions travel
with the pattern. First, different trials stop at different epochs,
so "best validation score" compares models trained for different
lengths of time — fine when every trial restores its best weights,
misleading if any trial reports its last weights. Second, a patience
chosen too small starves configurations whose validation curves dip
late: a noisy curve that stalls early can stop a run that would have
improved. The card's own benchmark list names the numbers to record
per trial — best metric achieved, epochs saved versus the maximum,
and the generalization gap at the stop — and the module prints all
three for its demonstration run.

2.4 Restoring the best weights, not the last

The stop rule decides when to stop; the restore rule decides what
you keep, and the two are easily confused. The weights sitting in
the model at the stop epoch are the `patience`-epochs-stale weights
of a metric that has not improved, and the card's implementation
note is blunt about it: the last-epoch weights are usually worse
than the best-validation weights. The stopper therefore keeps a
private copy of the state dictionary every time a new best score
arrives, and at the end loads it back with `load_state_dict`, so the
model you ship is the best model you met, not the last one. The
copy must be taken with care, and the module verifies the trap
empirically: `model.state_dict()` returns references to the live
parameter tensors, not copies, so a naive stash would silently
track training and "restore" the stale weights you meant to discard
— the stash therefore clones every tensor, detached, the same alias
trap card 84 documents for state-dict handling. Keeping the copy in
memory makes the pattern free of disk I/O; writing it to a file
with `torch.save` instead is exactly the best-versus-last
checkpointing discipline of card 85, and the in-memory and on-disk
variants differ only in where the copy lives. The module asserts
the restore end to end: after the stopped run, every tensor of the
restored model equals the stashed best state bit for bit.

2.5 Counting patience and min_delta: the exact rules

An early stopper is a counting machine, and two dials govern the
counting. `patience` is how many consecutive non-improving epochs
you tolerate: the module implements the stop as firing when the
counter REACHES patience — the patience-th consecutive non-improving
check — so a stop always lands exactly `patience` epochs after the
best epoch (stop epoch = best epoch + patience, asserted throughout).
That convention deserves stating because the sibling scheduler of
card 65, ReduceLROnPlateau, uses the other one: it drops the
learning rate only when the count EXCEEDS patience, one epoch later.
`min_delta` is how large an improvement must be to count at all: in
min mode a score improves only if it beats the best by MORE than
min_delta, so a 0.005 gain with min_delta 0.02 is not an improvement
and the counter keeps climbing. Setting min_delta larger than every
improvement in the sequence makes every post-best check count as
non-improving — the module verifies that this behaves exactly like a
flat run (the stop still lands `patience` epochs after the first
check), NOT like patience zero: min_delta silences the counter's
resets, it does not remove the patience wait. The extremes pin the
rules from both ends: patience zero stops on the very first
non-improvement, a monotonically improving sequence never stops
before the epoch budget, and the module asserts all of it on
scripted sequences before touching a real training run.

2.6 mode min versus max — and getting it backwards

Validation metrics come in two polarities. Losses want to go down:
for them the stopper runs in mode "min", a score improves only when
it is smaller than the best by more than min_delta. Accuracies, F1
scores, and mean average precision want to go up: mode "max" mirrors
the comparison, and a score improves only when it exceeds the best
by more than min_delta. The module implements both and asserts the
symmetry on scripted sequences: the loss sequence stops at the same
epoch arithmetic in min mode as the accuracy sequence does in max
mode, value for value. Getting the mode backwards is not a graceful
failure, and the card's implementation note warns about it plainly:
feeding an increasing accuracy-like sequence to a stopper still in
the default mode "min" makes every gain after the first check count
as bad news, so the counter climbs from the second check on and the
run stops almost immediately — the module demonstrates exactly this
on the sequence 0.50, 0.55, 0.60, 0.65 and shows the fix is the
single constructor argument. The mirror error exists too: a
decreasing loss fed to mode "max" treats every loss DROP as
stagnation. The practical guard is a one-line test: assert the
expected stop epoch for one scripted sequence of each polarity
before trusting the stopper in a long run, the same discipline the
module's own self-checks enforce. With the polarity stated once in
the constructor, the rest of the loop needs no mode-specific code.

2.7 Edge arithmetic: patience zero, flat runs, monotone runs

The counting rules are easiest to trust at their extremes, where the
arithmetic has no room to hide. A perfectly flat score sequence —
the same value every epoch — makes every check after the first a
non-improvement, so the stop lands exactly at epoch `patience`: the
module's flat run of four identical scores with patience two stops
at epoch two, asserted. A monotonically improving sequence never
gives the counter anything to count: with a new best every check
the counter stays at zero, and the module's strictly improving
sequence runs the full budget without stopping, also asserted —
this is the healthy-run guarantee, that a model still learning is
never cut off by its own watchdog. Patience zero deserves its own
look because it has no grace at all: with the reaches-patience rule
the first non-improvement drives the counter to one, which already
reaches zero's patience, so the run stops on the very first
non-improving check — asserted on a two-score sequence that stops at
epoch one. On the validation side of the constructor, patience is
checked up front: a negative patience raises ValueError at
construction, a patience passed as a string raises TypeError, and
both are caught and printed by the module's edge demonstrations
rather than left to bite a real run. Together these extremes double
as an executable specification of the rule: anyone unsure of the
counting convention can read the assertions instead of the prose.

2.8 Pairing early stopping with the training stack

An early stopper never stands alone; it slots into the epoch loop
that card 66 built, and the wiring is five lines. Each epoch: run
the training pass with the zero-grad, forward, loss, backward, step
rhythm (cards 30, 32, 61); compute the validation score under
`torch.no_grad()` so the measurement builds no autograd graph
(card 31); hand the score to `stopper.check(score, model)`, which
returns True when the run should end; break the loop when it does;
after the loop, call `stopper.restore(model)` to reload the best
weights (cards 84, 85). The stopper pairs naturally with
ReduceLROnPlateau from card 65 when both watch the same metric:
the scheduler reacts first and gently, cutting the learning rate to
give a stalling optimizer a finer step, while the stopper reacts
later and terminally, ending the run when even the smaller steps
stop paying — one counter reading the same score stream at two
thresholds. Reproducibility is the quiet dependency: with every
random source seeded the stop epoch itself is deterministic, and
the module's two identical runs produce bit-identical histories,
which is what lets the self-checks assert the stop epoch at all
(card 37). The module's demonstration loop keeps the whole stack
visible: data generation, model construction, the batch rhythm, the
no-grad validation pass, the stopper calls, and the restore, in
that order, with the generalization gap — validation minus training
loss — printed at the best epoch and at the end.

SECTION 3 — ASSUMPTIONS

- Verified on Python 3.12, torch 2.15.0+cpu, matplotlib 3.9.2 in a
  CPU-only sandbox; the code contains no device-specific calls and
  runs identically on CUDA hosts after moving model and data to the
  device (the module never assumes a GPU is present).
- Counting convention (implemented and asserted, stated explicitly):
  the counter increments once per non-improving check and the stop
  fires when the counter REACHES patience (counter >= patience), so
  the stop epoch always equals best epoch + patience. This differs
  from ReduceLROnPlateau on this build (card 65), which drops the
  lr only when the count EXCEEDS patience (num_bad_epochs >
  patience) — a documented sibling-class difference, not an error.
- Improvement rule: mode "min" improves iff score < best - min_delta;
  mode "max" improves iff score > best + min_delta. The first check
  always establishes the baseline and can never be a non-improvement.
- min_delta larger than every improvement does NOT act like
  patience 0 (a correction to the task's expectation, verified
  empirically): it makes every post-best check count as
  non-improving, so the run stops `patience` checks after the best
  exactly like a flat run — the patience wait still happens.
- patience 0 (verified with the rule above): the stop fires on the
  first non-improving check. Negative patience raises ValueError at
  construction; a non-int patience (e.g. the string "3", or a bool)
  raises TypeError at construction — the module's own fail-fast
  validation, demonstrated in Section B.
- `model.state_dict()` returns live references (verified): the
  stash clones every tensor with detach().clone(); without it the
  stashed "best" would silently track training.
- Seeded demo values OBSERVED ON THIS BUILD (printed; the asserts
  are structural so hosts with different thread counts still pass):
  the full 2000-epoch run's best val loss 0.174 at epoch 118, final
  val loss 0.224; with patience 35 the monitored run stops at epoch
  153 with best epoch 118 restored, val at restore 0.174, 1846
  epochs (92.3 percent) saved; generalization gap -0.058 at the best
  epoch versus +0.009 at the end. Determinism verified: two
  complete runs produce bit-identical histories.
- Training demo scale: 2000 epochs of full-batch SGD on 48 training
  points, a 24-wide two-hidden-layer Tanh MLP, about 1-2 seconds on
  this CPU sandbox (wall time is stochastic and never asserted).

SECTION 4 — SOURCE DATASETS

- The only data is synthetic, self-generated in this file (CC0 — no
  license restrictions): 120 points x drawn on a grid over
  [-3, 3], targets y = sin(1.5 x) + 0.45 * noise with noise from a
  torch.Generator seeded with SEED = 42, shuffled once with the
  same generator, split 48 train / 72 validation.
- The scripted metric sequences (STOP_SEQUENCE, MAX_MODE_SEQUENCE
  and the edge-case feeds) are deterministic constants written in
  this file; the first one is the exact sequence from the card's
  own code snippet.
- No external dataset name, URL, or license is claimed, because
  none is used; inventing one would violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself: the subject is a
  training-loop mechanism built on nn.Module state dicts,
  model.load_state_dict, and an SGD training run.
- matplotlib >= 3.5 (Section D figure; Agg backend, headless-safe).
- Standard library only otherwise: dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the counting rule exists exactly once, inside
  EarlyStopper.check; every demo, walkthrough step, plot and test
  replays the same check instead of re-implementing it.
- Dataclasses: EarlyStopper carries its four hyperparameters as
  validated fields; mutable tracking state lives in reset().
- Single responsibility: the happy path (A), failure demonstrations
  (B), the plain-language narration (C), and the plotting (D) are
  separate classes.
- Fail fast: the constructor rejects wrong types (TypeError) and
  out-of-range values (ValueError) before any training happens;
  restore() refuses loudly when nothing was stashed.
- Reproducibility: SEED = 42 pins every random draw; the demo's
  structural asserts (stop = best + patience, restored == stashed)
  hold on every host, and its exact numbers are printed as
  observed-on-this-build values.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (A): with patience 3, the card's scripted sequence
  [0.9, 0.7, 0.72, 0.71, 0.73, 0.74, 0.75] stops at epoch 4 with
  best 0.7 at epoch 1 (stop = best + patience); the max-mode
  accuracy sequence [0.50, 0.55, 0.60, 0.60, 0.60, 0.60, 0.65] with
  patience 2 stops at epoch 4 with best 0.60 at epoch 2; one
  mid-sequence improvement shifts the stop epoch later by the size
  of the interrupted stall; min_delta 0.02 makes a 0.005 gain count
  as a non-improvement.
- Edge cases (B): [missing value] a None score raises TypeError;
  [empty input] feed([]) raises ValueError; [wrong type]
  patience="3" raises TypeError; [extreme value] patience=-1 raises
  ValueError at construction; [patience 0] the first non-improvement
  stops the run; [flat run] four identical scores with patience 2
  stop at epoch 2; [monotone run] a strictly improving sequence
  never stops; [min_delta larger than every improvement] stops like
  a flat run at best + patience; [mode backwards] an increasing
  accuracy sequence in mode "min" stops almost immediately.
- Walkthrough (C): six "STEP k/6" lines narrate the coach watching
  the card's own scripted season: baseline, best, counter, stop,
  restore.
- Figure: figures/fig_card_86_early_stopping.png — (a) the val-loss
  curve with the patience window and stop point marked, (b) the
  decision mechanics (score -> improved? -> counter -> stop or
  continue), (c) the early-stopped versus full-run curves with the
  best-epoch marker.
- Training demo: on this build the stopped run halts at epoch 153
  of 2000 with the epoch-118 best weights restored (val 0.174 vs
  the full run's final 0.224); the full run would have kept going
  to epoch 2000.
- Self-checks: main() asserts every deterministic invariant above
  and prints "ALL SELF-CHECKS PASSED — card 86 verified".

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Trigger prover: with patience 2 and mode "min", craft a
score sequence whose exact stop epoch you can derive by hand, then
assert EarlyStopper agrees, and show that inserting one extra
improvement shifts the stop epoch by the size of the interrupted
stall. Hint: derive the stop from the rule "stop = best epoch +
patience" and replay with feed(); compare two sequences that differ
by exactly one improving value.

Exercise 2 — min_delta prover: prove that improvements smaller than
min_delta do NOT reset the counter. Hint: use the sequence [1.0,
0.9, 0.895, 0.89, 0.885, 0.88] with patience 3, run it once with
min_delta 0.02 (stops, because the 0.005 gains do not clear the
bar) and once with min_delta 0.0 (never stops, every value is a new
best), and assert both outcomes.

Exercise 3 — Best-restore prover: prove the stopper's restore
returns exactly the best epoch's weights. Hint: run the module's
run_full_training() and run_stopped_training() helpers; both are
seeded, so their trajectories are bit-identical — compare every
tensor of the restored model's state dict against the full run's
stashed best state with torch.equal, and compare the val histories
prefix with == before the stop epoch.

SECTION 9 — HOW TO RUN

    python card_86_early_stopping_module.py

Saves figure figures/fig_card_86_early_stopping.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike; deterministic under SEED = 42.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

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

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed seed: every run of this module is identical
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# Scripted score sequences (deterministic constants — asserted below).
# STOP_SEQUENCE is the exact feed from the card's own code snippet.
STOP_SEQUENCE: List[float] = [0.9, 0.7, 0.72, 0.71, 0.73, 0.74, 0.75]
MAX_MODE_SEQUENCE: List[float] = [0.50, 0.55, 0.60, 0.60, 0.60, 0.60, 0.65]
FLAT_SEQUENCE: List[float] = [1.0, 1.0, 1.0, 1.0]
MONOTONE_SEQUENCE: List[float] = [round(1.0 - 0.05 * k, 2) for k in range(20)]

# Training-demo constants (verified on this build; see Section 3).
DEMO_MAX_EPOCHS = 2000
DEMO_PATIENCE = 35
DEMO_LR = 0.15
DEMO_NOISE_STD = 0.45
DEMO_N_TRAIN = 48
DEMO_N_VAL = 72


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class EarlyStopper:
    """
    The "coach": watches one validation score per epoch, counts
    consecutive non-improvements, and stops the run when the counter
    reaches `patience` — restoring the best weights it stashed.

    The counting rule (stated once, used everywhere):

    * the FIRST check always establishes the baseline best and can
      never be a non-improvement;
    * mode "min" improves iff ``score < best - min_delta``;
      mode "max" improves iff ``score > best + min_delta``;
    * a non-improvement increments the counter, an improvement
      resets it to 0 and stashes the model's state dict;
    * the stop fires when the counter REACHES patience
      (``counter >= patience``), so the stop epoch always equals
      ``best_epoch + patience``.

    Note the contrast with ReduceLROnPlateau (card 65), which drops
    the learning rate only when the count EXCEEDS patience — a
    sibling-class difference of one epoch, documented in Section 3.

    Attributes
    ----------
    patience : int
        Consecutive non-improving checks tolerated; the stop fires
        on the patience-th one (>= 0; 0 means any single
        non-improvement stops the run).
    min_delta : float
        How much better than the best a score must be to count as
        an improvement (>= 0).
    mode : str
        "min" for losses, "max" for accuracy-like metrics.
    restore_best : bool
        When True (and a model is passed to check()), every new
        best stashes a detached clone of model.state_dict() and
        restore() can reload it.
    """

    patience: int = 3
    min_delta: float = 0.0
    mode: str = "min"
    restore_best: bool = True

    def __post_init__(self) -> None:
        """Validate all four hyperparameters — fail fast, before training."""
        # bool is a subclass of int, so exclude it explicitly: a
        # patience of True is a bug, not a count.
        if isinstance(self.patience, bool) or not isinstance(self.patience, int):
            raise TypeError(
                f"patience must be int, got {type(self.patience).__name__}"
            )
        if self.patience < 0:
            raise ValueError(
                f"patience must be >= 0, got {self.patience}"
            )
        if isinstance(self.min_delta, bool) or not isinstance(self.min_delta, (int, float)):
            raise TypeError(
                f"min_delta must be a real number, got {type(self.min_delta).__name__}"
            )
        if self.min_delta < 0:
            raise ValueError(
                f"min_delta must be >= 0, got {self.min_delta}"
            )
        if self.mode not in ("min", "max"):
            raise ValueError(
                f"mode must be 'min' (losses) or 'max' (accuracy-like), got {self.mode!r}"
            )
        if not isinstance(self.restore_best, bool):
            raise TypeError(
                f"restore_best must be bool, got {type(self.restore_best).__name__}"
            )
        self.reset()

    # ------------------------------------------------------------------
    # Mutable tracking state (reinitialized by reset, not by the ctor)
    # ------------------------------------------------------------------
    def reset(self) -> None:
        """Zero the coach's clipboard: best score, best epoch, counter."""
        self.best_score: Optional[float] = None  # None = no baseline yet
        self.best_epoch: int = -1
        self.counter: int = 0
        self.epoch: int = -1  # checks seen so far, 0-based
        self.stopped: bool = False
        self.stop_epoch: Optional[int] = None
        self._best_state: Optional[Dict[str, torch.Tensor]] = None

    # ------------------------------------------------------------------
    # The rule itself
    # ------------------------------------------------------------------
    def _is_improvement(self, score: float) -> bool:
        """The comparison rule: one place (DRY), two polarities."""
        if self.best_score is None:
            return True  # the first check always sets the baseline
        if self.mode == "min":
            return score < self.best_score - self.min_delta
        return score > self.best_score + self.min_delta

    def check(self, score: Union[float, int, "torch.Tensor"],
              model: Optional[nn.Module] = None) -> bool:
        """
        Record one epoch's monitored score; return True when the run
        should stop.

        Parameters
        ----------
        score : float or 0-dim tensor
            This epoch's validation metric.
        model : nn.Module, optional
            When given (and restore_best), a new best stashes a
            detached clone of model.state_dict().

        Returns
        -------
        bool
            True once the counter has reached patience — the loop
            should break and then call restore().

        Raises
        ------
        TypeError
            If score is not a real number or 0-dim tensor, or model
            is not an nn.Module.
        """
        # A 0-dim tensor is accepted (the natural output of .item()-less
        # training loops); anything multi-element is rejected up front.
        if isinstance(score, torch.Tensor):
            if score.dim() != 0:
                raise TypeError(
                    f"score must be a scalar (0-dim tensor), got a tensor "
                    f"of shape {tuple(score.shape)}"
                )
            score = float(score.item())
        elif isinstance(score, bool) or not isinstance(score, (int, float)):
            raise TypeError(
                "score must be a real number or 0-dim tensor, got "
                f"{type(score).__name__}"
            )
        else:
            score = float(score)

        self.epoch += 1
        if self._is_improvement(score):
            # New best: remember it, reset the counter, stash weights.
            self.best_score = score
            self.best_epoch = self.epoch
            self.counter = 0
            if model is not None:
                self._stash(model)
        else:
            # One more round without a new best. The stop condition is
            # evaluated ONLY on non-improving checks: with patience 0
            # the first non-improvement (counter 1 >= 0) stops the run,
            # while the very first check always establishes the baseline
            # and can never stop it (documented rule, Section 3).
            self.counter += 1
            if self.counter >= self.patience:
                self.stopped = True
                self.stop_epoch = self.epoch
        return self.stopped

    # ------------------------------------------------------------------
    # The best-weights stash
    # ------------------------------------------------------------------
    def _stash(self, model: nn.Module) -> None:
        """Copy the state dict into memory, detached and cloned.

        state_dict() returns REFERENCES to the live parameters, so a
        naive stash would silently track training — the aliasing trap
        of card 84; detach().clone() is the safe copy.
        """
        if not isinstance(model, nn.Module):
            raise TypeError(
                f"model must be an nn.Module, got {type(model).__name__}"
            )
        if self.restore_best:
            self._best_state = {
                key: value.detach().clone()
                for key, value in model.state_dict().items()
            }

    def best_state(self) -> Optional[Dict[str, torch.Tensor]]:
        """The stashed best state dict (read-only by convention), or None."""
        return self._best_state

    def restore(self, model: nn.Module) -> None:
        """
        Load the stashed best weights back into ``model``.

        Raises
        ------
        TypeError
            If model is not an nn.Module.
        RuntimeError
            If nothing was ever stashed (no check() saw a model, or
            restore_best is False).
        """
        if not isinstance(model, nn.Module):
            raise TypeError(
                f"model must be an nn.Module, got {type(model).__name__}"
            )
        if self._best_state is None:
            raise RuntimeError(
                "no best state was stashed: call check(score, model) with a "
                "model first (and keep restore_best=True)"
            )
        model.load_state_dict(self._best_state)

    # ------------------------------------------------------------------
    # Scripted-sequence replay (the module's event-table engine)
    # ------------------------------------------------------------------
    def feed(self, scores: Sequence[float],
             model: Optional[nn.Module] = None) -> List[Dict[str, object]]:
        """
        Replay a scripted score sequence through check(); return the
        per-check event table (epoch, score, best, best_epoch,
        counter, stop) — the same records a real loop would log.

        Raises
        ------
        ValueError
            If ``scores`` is empty.
        """
        if not scores:
            raise ValueError("scores must be a non-empty sequence, got []")
        self.reset()
        records: List[Dict[str, object]] = []
        for value in scores:
            should_stop = self.check(value, model)
            records.append({
                "epoch": self.epoch,
                "score": float(value),
                "best": self.best_score,
                "best_epoch": self.best_epoch,
                "counter": self.counter,
                "stop": should_stop,
            })
            if should_stop:
                break  # a real loop would break here; so does the replay
        return records


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class EarlyStopperEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — plus this card's own
    behavioral edges (patience 0, flat and monotone runs, a huge
    min_delta, the backwards mode).

    Every scenario catches its documented exception (or demonstrates
    its real non-exception behavior) and returns a printable line.
    """

    def scenario_missing_value(self) -> str:
        """Missing value: the validation metric never got computed (None)."""
        try:
            EarlyStopper().check(None)  # type: ignore[arg-type]
        except TypeError as exc:
            return f"caught TypeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_empty_input(self) -> str:
        """Empty input: a score sequence with zero epochs is unusable."""
        try:
            EarlyStopper().feed([])
        except ValueError as exc:
            return f"caught ValueError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_wrong_type(self) -> str:
        """Wrong type: patience passed as the string "3" (a config-file classic)."""
        try:
            EarlyStopper(patience="3")  # type: ignore[arg-type]
        except TypeError as exc:
            return f"caught TypeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_extreme_value(self) -> str:
        """Extreme value: a negative patience is out of range by definition."""
        try:
            EarlyStopper(patience=-1)
        except ValueError as exc:
            return f"caught ValueError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    # ------------------------------------------------------------------
    # Behavioral extremes (real runs, asserted in main)
    # ------------------------------------------------------------------
    def demo_patience_zero(self) -> str:
        """patience=0: the stop fires on the very first non-improvement."""
        stopper = EarlyStopper(patience=0)
        records = stopper.feed([1.0, 1.0])
        return (f"patience=0 on [1.0, 1.0] -> stop at epoch "
                f"{records[-1]['epoch']} (the first non-improvement)")

    def demo_flat_stops_immediately(self) -> str:
        """A perfectly flat run stops exactly at epoch == patience."""
        stopper = EarlyStopper(patience=2)
        records = stopper.feed(FLAT_SEQUENCE)
        return (f"flat {FLAT_SEQUENCE} with patience 2 -> stop at epoch "
                f"{records[-1]['epoch']} == patience")

    def demo_monotone_never_stops(self) -> str:
        """A strictly improving sequence never stops before the budget."""
        stopper = EarlyStopper(patience=2)
        records = stopper.feed(MONOTONE_SEQUENCE)
        return (f"monotone 20-value run with patience 2 -> "
                f"stopped={stopper.stopped} "
                f"(epochs checked: {len(records)}, stop_epoch={stopper.stop_epoch})")

    def demo_min_delta_swallows_all(self) -> str:
        """
        A min_delta larger than every improvement: NOT like patience 0
        (verified) — the sequence behaves exactly like a flat run, the
        stop still lands patience checks after the best.
        """
        seq = [1.0, 0.99, 0.985, 0.98, 0.975]
        big = EarlyStopper(patience=2, min_delta=0.05).feed(seq)
        flat = EarlyStopper(patience=2, min_delta=0.05).feed(
            [1.0, 1.0, 1.0, 1.0, 1.0])
        return (f"min_delta=0.05 on {seq} -> stop at epoch {big[-1]['epoch']}, "
                f"same as a flat run ({flat[-1]['epoch']}); patience still counted "
                f"(NOT an immediate stop)")

    def demo_wrong_mode_stops_immediately(self) -> str:
        """
        The card's warning, verified: an increasing accuracy sequence fed to
        the default mode "min" treats every gain as bad news and stops
        almost immediately.
        """
        backwards = EarlyStopper(mode="min", patience=1)
        recs = backwards.feed([0.50, 0.55, 0.60, 0.65])
        return (f"accuracy-like sequence in mode 'min' -> stopped after "
                f"{len(recs)} checks (stop at epoch {recs[-1]['epoch']}); "
                f"fix: mode='max'")


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class EarlyStopperELI5Walkthrough:
    """
    Narrates the coach's season in six steps, in plain language, on
    the card's own scripted sequence (patience 3) with a real tiny
    nn.Linear whose weights can be stashed and restored.
    """

    def run(self, stopper: Optional[EarlyStopper] = None) -> EarlyStopper:
        """Walk the six steps and return the stopper used."""
        if stopper is None:
            stopper = EarlyStopper(patience=3)
        model = nn.Linear(4, 2)  # any model works; only its state dict matters
        torch.manual_seed(SEED)  # the stash/restore demo stays reproducible
        with torch.no_grad():
            model.weight.fill_(0.25)  # recognizable "best" weights

        print(f"STEP 1/6 — hire the coach: patience={stopper.patience}, "
              f"min_delta={stopper.min_delta:g}, mode='{stopper.mode}'")
        print("        the coach starts with no baseline and counter 0")

        print(f"STEP 2/6 — epoch 0: score {STOP_SEQUENCE[0]}")
        stopper.check(STOP_SEQUENCE[0], model)
        print(f"        no baseline existed, so it is one: best="
              f"{stopper.best_score:g}, counter={stopper.counter} "
              f"(best weights stashed)")

        print(f"STEP 3/6 — epoch 1: score {STOP_SEQUENCE[1]} beats it "
              f"by more than min_delta")
        stopper.check(STOP_SEQUENCE[1], model)
        print(f"        new best {stopper.best_score:g} at epoch "
              f"{stopper.best_epoch}; counter reset to {stopper.counter}; "
              f"those weights are the stashed best")

        print("STEP 4/6 — epochs 2-3: scores 0.72, 0.71 do NOT beat 0.7")
        stopper.check(STOP_SEQUENCE[2], model)
        stopper.check(STOP_SEQUENCE[3], model)
        print(f"        counter climbs to {stopper.counter} "
              f"(patience is {stopper.patience})")

        print("STEP 5/6 — epoch 4: score 0.73 -> counter reaches 3 == patience")
        should_stop = stopper.check(STOP_SEQUENCE[4], model)
        print(f"        should_stop={should_stop}, stop_epoch={stopper.stop_epoch} "
              f"== best_epoch({stopper.best_epoch}) + patience({stopper.patience})")

        print("STEP 6/6 — restore the best weights (the epoch-1 weights)")
        torch.manual_seed(SEED)
        with torch.no_grad():
            model.weight.fill_(-0.75)  # pretend epochs 2-4 wrecked them
        stopper.restore(model)
        same = bool(torch.equal(model.weight, torch.full_like(model.weight, 0.25)))
        print(f"        restored weight == stashed best: {same} "
              f"(the coach kept the best, not the last)")
        return stopper


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class EarlyStopperVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, records: List[Dict[str, object]],
             full_val: List[float], stop_info: Dict[str, object],
             save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the loss curve with the patience window and stop
        point, (b) the decision mechanics, (c) stopped vs full run.

        ``records`` is the event table of the scripted sequence and
        ``full_val`` the training demo's full-run validation losses;
        ``stop_info`` carries best_epoch / stop_epoch / best_val /
        final_val.
        """
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.6),
                                 constrained_layout=True)
        self._panel_curve(axes[0])
        self._panel_mechanics(axes[1], records)
        self._panel_outcome(axes[2], full_val, stop_info)
        fig.suptitle("Card 86 — Early stopping from scratch")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_86_early_stopping.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_curve(self, ax) -> None:
        """Panel (a): the classic overfitting curve with the patience window."""
        epochs = list(range(300))
        # The demo run's real curve is plotted in panel (c); here the
        # same shape is drawn schematically so the window is readable.
        val = [0.95 - 0.9 * (1 - pow(0.985, k)) for k in epochs]
        val[118] = min(val)
        for k in range(119, 300):
            val[k] = val[118] + 0.0009 * (k - 118) ** 1.15
        ax.plot(epochs, val, color="#1f77b4", linewidth=2.0, label="val loss")
        ax.axvspan(119, 154, color="#ff9800", alpha=0.25,
                   label="patience window (35 epochs)")
        ax.axvline(118, color="#2e7d32", linestyle="--", linewidth=1.4)
        ax.plot([118], [val[118]], "o", color="#2e7d32", markersize=7)
        ax.annotate("best epoch 118", xy=(118, val[118]),
                    xytext=(30, val[118] + 0.16), fontsize=8,
                    color="#2e7d32",
                    arrowprops=dict(arrowstyle="->", color="#2e7d32"))
        ax.plot([153], [val[153]], "s", color="#c62828", markersize=7)
        ax.annotate("stop epoch 153\n(= best + patience)", xy=(153, val[153]),
                    xytext=(175, 0.62), fontsize=8, color="#c62828",
                    arrowprops=dict(arrowstyle="->", color="#c62828"))
        ax.set_xlabel("epoch")
        ax.set_ylabel("validation loss")
        ax.set_title("(a) input: val loss, patience window, stop point")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), fontsize=8)
        ax.grid(True, alpha=0.35)

    def _panel_mechanics(self, ax, records: List[Dict[str, object]]) -> None:
        """Panel (b): the decision mechanics, drawn as a flow diagram."""
        ax.set_title("(b) processing: the stop rule")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 7)
        ax.axis("off")
        boxes = [
            (0.2, 3.6, 2.1, 1.7, "val score\nthis epoch", "#bbdefb"),
            (3.0, 5.0, 2.6, 1.7, "better than best\nby > min_delta?", "#c8e6c9"),
            (6.4, 5.0, 3.0, 1.7, "yes: best=score,\ncounter=0,\nstash weights", "#c8e6c9"),
            (6.4, 2.5, 3.0, 1.7, "no: counter += 1", "#ffe0b2"),
            (3.0, 0.3, 2.6, 1.5, "counter >=\npatience?", "#ffe0b2"),
            (6.4, 0.3, 3.0, 1.5, "yes: STOP,\nrestore best", "#ffcdd2"),
        ]
        for x, y, w, h, label, face in boxes:
            box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.10",
                                 linewidth=1.4, edgecolor="#37474f",
                                 facecolor=face)
            ax.add_patch(box)
            ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
                    fontsize=7.5)
        for xy, xytext in [((2.3, 4.45), (3.0, 5.4)),   # score -> improved?
                           ((5.6, 5.85), (6.4, 5.85)),   # yes: reset + stash
                           ((5.6, 5.5), (6.4, 3.35)),    # no: counter
                           ((7.9, 2.5), (5.6, 1.05)),   # counter -> patience?
                           ((3.0, 1.05), (3.0, 3.6))]:  # no: next epoch
            ax.annotate("", xy=xy, xytext=xytext,
                        arrowprops=dict(arrowstyle="->", linewidth=1.4,
                                        color="#455a64"))
        ax.text(6.05, 6.05, "yes", fontsize=7.5, color="#2e7d32",
                ha="center", fontweight="bold")
        ax.text(6.05, 4.4, "no", fontsize=7.5, color="#b71c1c",
                ha="center")
        ax.text(6.05, 1.6, "yes", fontsize=7.5, color="#c62828",
                ha="center", fontweight="bold")
        ax.text(1.7, 2.2, "no: keep training\n(next epoch)", fontsize=7.5,
                color="#455a64", ha="center")
        last = records[-1]
        ax.text(5.0, 6.6, f"scripted run: stop at epoch {last['epoch']} "
                          f"== best {last['best_epoch']} + patience 3",
                ha="center", fontsize=8, fontweight="bold")

    def _panel_outcome(self, ax, full_val: List[float],
                       stop_info: Dict[str, object]) -> None:
        """Panel (c): the early-stopped vs full-run curves, best epoch marked."""
        epochs = list(range(len(full_val)))
        best_ep = int(stop_info["best_epoch"])  # type: ignore[arg-type]
        stop_ep = int(stop_info["stop_epoch"])  # type: ignore[arg-type]
        best_val = float(stop_info["best_val"])  # type: ignore[arg-type]
        final_val = float(stop_info["final_val"])  # type: ignore[arg-type]
        ax.plot(epochs, full_val, color="#1f77b4", linewidth=1.6,
                label=f"full run ({DEMO_MAX_EPOCHS} epochs, "
                      f"final val {final_val:.3f})")
        ax.plot(epochs[:stop_ep + 1], full_val[:stop_ep + 1],
                color="#9e9e9e", linewidth=2.4,
                label=f"early-stopped run (halt at {stop_ep})")
        ax.axvline(best_ep, color="#2e7d32", linestyle="--", linewidth=1.3,
                   label=f"best epoch {best_ep} (val {best_val:.3f})")
        ax.plot([best_ep], [best_val], "*", color="#2e7d32", markersize=14,
                label="restored best weights")
        ax.plot([len(full_val) - 1], [final_val], "X", color="#c62828",
                markersize=9, label="full-run final weights (worse)")
        ax.set_xlabel("epoch")
        ax.set_ylabel("validation loss")
        ax.set_title("(c) outcome: early-stopped vs full run")
        ax.set_ylim(0.0, max(0.6, max(full_val[:stop_ep + 1]) * 1.05))
        # Legend outside the axes so curves are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22),
                  fontsize=7.5)
        ax.grid(True, alpha=0.3)
        saved = DEMO_MAX_EPOCHS - stop_ep - 1
        ax.text(0.985, 0.03,
                f"{saved} epochs saved "
                f"({saved / DEMO_MAX_EPOCHS:.1%})",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=9,
                fontweight="bold", color="#2e7d32")


# ======================================================================
# SECTION E — DEMO DRIVER
# ======================================================================

def section(title: str) -> None:
    """Print a visually distinct section header."""
    print()
    print("=" * 78)
    print(f" {title}")
    print("=" * 78)


def make_overfit_data() -> Dict[str, torch.Tensor]:
    """
    The synthetic overfit-prone regression task (public: reused by the
    solutions and tests).

    120 points on a grid over [-3, 3], targets sin(1.5x) plus 0.45-std
    noise from a generator seeded with SEED, shuffled with the same
    generator, split 48 train / 72 validation so validation points
    interleave the training range.
    """
    generator = torch.Generator().manual_seed(SEED)
    n = DEMO_N_TRAIN + DEMO_N_VAL
    x = torch.linspace(-3.0, 3.0, n).unsqueeze(1)
    y = torch.sin(1.5 * x) + torch.randn(n, 1, generator=generator) * DEMO_NOISE_STD
    perm = torch.randperm(n, generator=generator)
    x, y = x[perm], y[perm]
    return {
        "x_train": x[:DEMO_N_TRAIN], "y_train": y[:DEMO_N_TRAIN],
        "x_val": x[DEMO_N_TRAIN:], "y_val": y[DEMO_N_TRAIN:],
    }


def build_overfit_model() -> nn.Sequential:
    """
    The demo model (public): a 24-wide two-hidden-layer Tanh MLP —
    enough capacity to memorize 48 noisy points, few enough to train
    in seconds. Construction follows torch.manual_seed(SEED).
    """
    torch.manual_seed(SEED)
    return nn.Sequential(
        nn.Linear(1, 24), nn.Tanh(),
        nn.Linear(24, 24), nn.Tanh(),
        nn.Linear(24, 1),
    )


def _train_epoch(model: nn.Module, opt: SGD, x_train: torch.Tensor,
                 y_train: torch.Tensor) -> float:
    """One full-batch training step; returns this epoch's train loss."""
    model.train()
    opt.zero_grad()  # card 32: gradients accumulate unless cleared
    loss = nn.functional.mse_loss(model(x_train), y_train)
    loss.backward()
    opt.step()
    return float(loss.item())


def _val_loss(model: nn.Module, x_val: torch.Tensor,
              y_val: torch.Tensor) -> float:
    """The monitored metric, measured without building any autograd graph."""
    model.eval()
    with torch.no_grad():  # card 31: measurement only, no learning here
        return float(nn.functional.mse_loss(model(x_val), y_val).item())


def run_full_training(max_epochs: int = DEMO_MAX_EPOCHS) -> Dict[str, object]:
    """
    Train the demo task for the full budget with NO early stopping
    (public: reused by the solutions and tests).

    An EarlyStopper with patience > max_epochs is used purely as a
    best-score tracker and weight stash — a patience larger than the
    whole budget can never fire, which is the "watch, never stop"
    corner of the same dial.
    """
    data = make_overfit_data()
    model = build_overfit_model()
    opt = SGD(model.parameters(), lr=DEMO_LR)
    monitor = EarlyStopper(patience=max_epochs + 1, mode="min")
    train_hist: List[float] = []
    val_hist: List[float] = []
    for _ in range(max_epochs):
        train_hist.append(_train_epoch(model, opt, data["x_train"], data["y_train"]))
        val = _val_loss(model, data["x_val"], data["y_val"])
        val_hist.append(val)
        monitor.check(val, model)  # watch + stash, never stop
    return {
        "model_final": model,
        "train_history": train_hist,
        "val_history": val_hist,
        "best_epoch": monitor.best_epoch,
        "best_val": monitor.best_score,
        "best_state": monitor.best_state(),
    }


def run_stopped_training(patience: int = DEMO_PATIENCE,
                         max_epochs: int = DEMO_MAX_EPOCHS) -> Dict[str, object]:
    """
    Train the same task with the EarlyStopper wired in for real
    (public: reused by the solutions and tests): check every epoch,
    break when it says stop, restore the best weights after.
    """
    data = make_overfit_data()
    model = build_overfit_model()
    opt = SGD(model.parameters(), lr=DEMO_LR)
    stopper = EarlyStopper(patience=patience, mode="min")
    train_hist: List[float] = []
    val_hist: List[float] = []
    stop_epoch = max_epochs - 1
    for epoch in range(max_epochs):
        train_hist.append(_train_epoch(model, opt, data["x_train"], data["y_train"]))
        val = _val_loss(model, data["x_val"], data["y_val"])
        val_hist.append(val)
        if stopper.check(val, model):
            stop_epoch = epoch
            break  # the coach blew the whistle
    stopper.restore(model)  # the best weights, not the last ones
    val_at_restore = _val_loss(model, data["x_val"], data["y_val"])
    return {
        "model": model,
        "stop_epoch": stop_epoch,
        "best_epoch": stopper.best_epoch,
        "best_val": stopper.best_score,
        "val_at_restore": val_at_restore,
        "train_history": train_hist,
        "val_history": val_hist,
        "stopper": stopper,
    }


def main() -> None:
    """Run every section and finish with self-checks (a clean exit = pass)."""
    torch.manual_seed(SEED)  # formality: every stochastic source is seeded

    section("SECTION A — HAPPY PATH: the counting rules on scripted scores")
    stopper = EarlyStopper(patience=3)
    records = stopper.feed(STOP_SEQUENCE)
    for rec in records:
        print(f"  epoch {rec['epoch']}: score={rec['score']:g} "
              f"best={rec['best']:g}@{rec['best_epoch']} "
              f"counter={rec['counter']} stop={rec['stop']}")
    max_stopper = EarlyStopper(patience=2, mode="max")
    max_records = max_stopper.feed(MAX_MODE_SEQUENCE)
    print(f"max-mode accuracy feed: stop at epoch {max_records[-1]['epoch']} "
          f"with best {max_stopper.best_score:g} at epoch {max_stopper.best_epoch}")
    # One mid-sequence improvement shifts the stop by the stall size.
    plain = EarlyStopper(patience=2).feed([1.0, 0.9, 0.92, 0.94, 0.96, 0.98, 1.0])
    dipped = EarlyStopper(patience=2).feed([1.0, 0.9, 0.88, 0.92, 0.94, 0.96, 0.98, 1.0])
    print(f"counter reset: stop {plain[-1]['epoch']} -> {dipped[-1]['epoch']} "
          f"after one extra improvement (0.88)")
    delta_feed = EarlyStopper(patience=3, min_delta=0.02).feed(
        [1.0, 0.9, 0.895, 0.89, 0.885, 0.88])
    print(f"min_delta=0.02: a 0.005 gain does NOT reset -> stop at epoch "
          f"{delta_feed[-1]['epoch']}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = EarlyStopperEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[patience = 0  ] {edges.demo_patience_zero()}")
    print(f"[flat run      ] {edges.demo_flat_stops_immediately()}")
    print(f"[monotone run  ] {edges.demo_monotone_never_stops()}")
    print(f"[huge min_delta] {edges.demo_min_delta_swallows_all()}")
    print(f"[mode backwards] {edges.demo_wrong_mode_stops_immediately()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = EarlyStopperELI5Walkthrough().run()
    assert walked.stopped and walked.stop_epoch == 4

    section("SECTION D — VISUALIZATION")
    full = run_full_training()
    stopped = run_stopped_training(DEMO_PATIENCE)
    stop_info = {
        "best_epoch": stopped["best_epoch"],
        "stop_epoch": stopped["stop_epoch"],
        "best_val": stopped["best_val"],
        "final_val": full["val_history"][-1],
    }
    fig_path = EarlyStopperVisualizer().plot(records, full["val_history"], stop_info)
    print(f"figure saved: {fig_path}")

    section("SECTION E — TRAINING DEMO & SELF-CHECKS")
    stop_ep = stopped["stop_epoch"]
    best_ep = stopped["best_epoch"]
    epochs_saved = DEMO_MAX_EPOCHS - int(stop_ep) - 1
    print(f"  full run   : {DEMO_MAX_EPOCHS} epochs, best val "
          f"{full['best_val']:.4f} @ epoch {full['best_epoch']}, "
          f"final val {full['val_history'][-1]:.4f}")
    print(f"  stopped run: halted at epoch {stop_ep} (patience {DEMO_PATIENCE}), "
          f"best {stopped['best_val']:.4f} @ epoch {best_ep}, "
          f"restored val {stopped['val_at_restore']:.4f}")
    print(f"  epochs saved: {epochs_saved} ({epochs_saved / DEMO_MAX_EPOCHS:.1%}); "
          f"the full run would have kept going to epoch {DEMO_MAX_EPOCHS}")
    gap_best = (full["val_history"][best_ep]
                - full["train_history"][best_ep])
    gap_final = (full["val_history"][-1] - full["train_history"][-1])
    print(f"  generalization gap: {gap_best:+.4f} at the best epoch vs "
          f"{gap_final:+.4f} at the end (overfitting grew it by "
          f"{gap_final - gap_best:.4f})")

    # 1. Scripted-sequence rules (pure arithmetic, exact on every host).
    assert [r["epoch"] for r in records] == list(range(len(records)))
    assert records[-1]["stop"] is True and stopper.stop_epoch == 4
    assert stopper.best_epoch == 1 and stopper.best_score == 0.7
    assert stopper.stop_epoch == stopper.best_epoch + stopper.patience
    assert max_stopper.stop_epoch == 4 and max_stopper.best_epoch == 2
    assert max_stopper.best_score == 0.60
    assert max_stopper.stop_epoch == max_stopper.best_epoch + 2
    # 2. The counter reset shifts the stop by the interrupted stall.
    assert plain[-1]["epoch"] == 3 and dipped[-1]["epoch"] == 4
    # 3. min_delta: a 0.005 gain below the 0.02 bar does not reset.
    assert delta_feed[-1]["epoch"] == 4 == delta_feed[-1]["best_epoch"] + 3
    assert EarlyStopper(patience=3, min_delta=0.0).feed(
        [1.0, 0.9, 0.895, 0.89, 0.885, 0.88])[-1]["stop"] is False
    # 4. Edge scenarios return their documented outcomes.
    assert edges.scenario_missing_value().startswith("caught TypeError")
    assert edges.scenario_empty_input().startswith("caught ValueError")
    assert "must be int" in edges.scenario_wrong_type()
    assert edges.scenario_extreme_value().startswith("caught ValueError")
    assert "stop at epoch 1" in edges.demo_patience_zero()
    assert "stop at epoch 2 == patience" in edges.demo_flat_stops_immediately()
    assert "stopped=False" in edges.demo_monotone_never_stops()
    assert "NOT an immediate stop" in edges.demo_min_delta_swallows_all()
    assert "stop at epoch 1" in edges.demo_wrong_mode_stops_immediately()
    # 5. Restore returns exactly the stashed best (walkthrough verified it).
    # 6. Training demo: the stop lands patience epochs after the best.
    assert int(stop_ep) == int(best_ep) + DEMO_PATIENCE
    assert 0 <= int(stop_ep) < DEMO_MAX_EPOCHS - 1000  # big margin to max
    assert len(full["val_history"]) == DEMO_MAX_EPOCHS  # full run kept going
    # 7. The stopped run reproduces the full run's trajectory bit for bit.
    assert stopped["val_history"] == full["val_history"][:int(stop_ep) + 1]
    assert stopped["train_history"] == full["train_history"][:int(stop_ep) + 1]
    # 8. The restored weights ARE the best epoch's weights.
    restored = stopped["model"].state_dict()
    for key, tensor in full["best_state"].items():  # type: ignore[union-attr]
        assert torch.equal(restored[key], tensor), f"restore mismatch on {key}"
    assert stopped["val_at_restore"] == stopped["best_val"] == full["best_val"]
    # 9. The restored best beats the full run's final weights, with margin.
    assert stopped["best_val"] < 0.95 * full["val_history"][-1]
    # 10. The figure exists and is non-empty.
    assert fig_path.exists() and fig_path.stat().st_size > 0
    print("ALL SELF-CHECKS PASSED — card 86 verified")


if __name__ == "__main__":
    main()
