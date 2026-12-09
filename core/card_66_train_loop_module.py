"""
====================================================================
 Module Card 66 — Writing a clean, reusable training & validation loop
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

A sports team never runs a practice drill and a scrimmage the same
way. In practice mode (model.train()) the session is for learning:
mistakes are expected and every drill ends with a note in the
coach's notebook — clear the notebook from yesterday first
(optimizer.zero_grad()), run the play (forward), score the mistake
(loss), work out why it happened (backward), and adjust
(optimizer.step()). In the scrimmage (model.eval() wrapped in
torch.no_grad()) nobody learns anything: the team just plays and the
coach only measures — no notes are taken, meaning no autograd graph
is built and no .grad slot is written (card 31). One practice block
plus one scrimmage is an epoch, and the season log — the history
dict — records training and validation loss and accuracy after every
epoch. This module builds that day plan as one reusable fit(model,
optimizer, loss_fn, train_loader, val_loader, epochs) method, runs
it on a small two-blob classification task, and proves the
properties such a loop must have: metrics land in the history, the
loss decreases, and — because every random source is seeded — two
runs of the same season produce bit-identical logs.

SECTION 2 — USE CASES

2.1 Standard supervised image/text classification

Every supervised classifier — a convolutional net over images, a
transformer over token sequences, or the two-layer MLP in this
module — is trained by the same repeating day plan: a training pass
where the model learns from labeled batches, then a validation pass
where it is only measured on data it never trained on. This module
implements that plan as one reusable fit(model, optimizer, loss_fn,
train_loader, val_loader, epochs) method and demonstrates it end to
end on a small binary classification task: two gaussian blobs of 2-D
points, 160 for training and 40 for validation, twelve epochs of
minibatch SGD. The batch loop is the canonical five-beat rhythm the
card's implementation guide names — zero_grad, forward, loss,
backward, step — and each beat is cross-referenced to its Stage 1
mechanics: backward fills the .grad slots (card 30), zero_grad clears
the previous batch's gradients so they cannot leak into this step
(card 32), and optimizer.step applies the update (card 61). Because
the loop tracks both loss and accuracy on both passes, it exercises
the metric aggregation every real classifier needs: a
batch-size-weighted mean of per-batch losses, and argmax predictions
compared against integer labels. The toy scale is deliberate — the
same loop runs unchanged when the loaders yield image tensors or
token ids instead, because fit only ever sees batches, never the task
itself.

2.2 Reusable template across projects

The value of a loop you can copy between projects comes from what it
does NOT hard-code. This module's fit method receives the model, the
optimizer, the loss function, and the two loaders as arguments, so
nothing about the two-blob demo leaks into the contract: swap in a
convnet with an image loader and the loop body is unchanged, because
it only ever calls model(xb), loss_fn(out, yb), and the optimizer
trio. The history dict is the second half of the template: every run
returns exactly four keys — train_loss, val_loss, train_acc,
val_acc — each a list with one entry per epoch. That stable shape
makes the downstream code reusable too: the same plot function that
draws this module's learning curves draws the next project's curves,
and the same assertion that checks history lengths here catches a
broken early-exit there. The template also encodes the two discipline
rules the card's notes warn about: model.train() at the top of every
training pass and model.eval() at the top of every validation pass —
never once at the top of the script — because each epoch switches
modes twice. The edge-case section shows exactly what each forgotten
line costs. Treated as a template, the whole loop is about forty
lines including validation, small enough to paste into any notebook,
and every line of it is demonstrated and asserted in this module
before you trust it anywhere else.

2.3 Logging per-epoch metrics for comparison

An experiment you cannot compare to yesterday's experiment is a
diary, not science, and per-epoch logging is what makes runs
comparable. This module's history dict is the minimal honest log:
after every epoch it records the training loss and accuracy just
measured, plus the validation loss and accuracy measured immediately
after, so each epoch is one complete row of numbers. The aggregation
is deliberately the boring, correct one — each batch's loss is
weighted by its batch size before averaging, so a smaller final batch
cannot skew the epoch mean, and accuracy is correct predictions over
examples seen. With the fixed seed, two runs of the same
configuration produce bit-identical histories (asserted with
torch.equal at zero tolerance, card 37), which turns comparison into
arithmetic: change one thing — the learning rate, the batch size, the
hidden width — rerun, and every difference in the curves is
attributable to that change. The printed per-epoch table and the
outcome figure show what this logging looks like in practice, and
the diverging-lr edge case shows the other half of honest logging:
when the loss becomes NaN, the history records NaN instead of
hiding it, because a log that quietly drops broken epochs is worse
than no log. The same four-key contract is what the solutions'
figures consume and the test suite asserts, so the log format is
checked, not merely described.

2.4 Forgetting model.eval() in validation: the dropout leak

Dropout is a training-only trick: during a train-mode forward it
randomly zeroes each hidden unit with some probability, forcing the
network not to lean on any single path; in eval mode it does nothing.
The classic bug the card's cons list names — easy to forget .eval()
and report inflated val metrics — happens when the validation pass
still runs with dropout active: the measurement becomes stochastic,
so the same weights give different numbers every pass, and the value
you report is a lottery draw rather than the model's true score.
This module demonstrates the leak with an nn.Dropout model and
asserts the contrast in both directions: two forwards of the same
fixed batch in train mode produce DIFFERENT outputs, while two
forwards in eval mode produce bit-identical ones. It also shows the
operational symptom a practitioner actually notices: two validation
passes over the same val loader in train mode give different numbers —
mean losses 0.353 and 0.315, accuracies 0.800 and 0.875 in the seeded
demo — while two eval-mode passes repeat bit-identically (loss 0.283,
accuracy 0.900). The fix is one line at the top
of the validation pass — model.eval() — plus switching back with
model.train() at the top of the next training pass. BatchNorm leaks
the same way, silently updating its running statistics on validation
data, which is why the card's implementation guide makes the
toggling rule unconditional rather than dropout-specific.

2.5 Forgetting optimizer.zero_grad(): gradients accumulate

PyTorch never clears .grad for you: loss.backward() ADDS the new
gradient to whatever is already stored there, so an optimizer step
without a preceding zero_grad moves along the sum of this batch's
and every earlier batch's gradients. Card 32 demonstrates that
mechanic on one parameter; this module shows its consequence inside
a real loop, honestly and without staging anything: the same
three-epoch run executes twice — once with optimizer.zero_grad() as
the first beat of the batch loop, once without it — and the two loss
trajectories are asserted to be different. The comparison also
corrects a tempting misreading: the buggy run's FIRST epoch loss is
actually lower (0.405 versus 0.503 in the seeded demo), because the
accumulated gradient acts like a much larger learning rate and the
optimizer slams downhill fast — and then the trajectory plateaus at
a WORSE loss (0.393 versus 0.268 at epoch three), because the stale
sum points somewhere useful no more. A bug that looks like a speedup
for one epoch and a plateau after that is the most dangerous kind,
which is why the demo prints both trajectories side by side so you
can watch the divergence start. The discipline is one line —
optimizer.zero_grad() before every backward — and fit makes it
unmissable by keeping it the first beat of the canonical batch
rhythm, re-checked by the module's tests.

2.6 Empty loaders and wrong target dtypes: pipeline guardrails

Data problems should fail loudly, early, and with a message that
names the culprit, and a training loop meets two of them at the
door. The first is an empty training set: constructing a DataLoader
over a dataset with zero samples and shuffle=True raises ValueError
("num_samples should be a positive integer value, but got
num_samples=0") right at construction — verified on this build —
which is the best possible failure shape, because it happens before
a single epoch of wasted work. Without shuffle the loader would
instead iterate zero batches, and the epoch average would divide by
the number of examples seen: a silent 0/0 division error; the demo
deliberately uses shuffle=True to show the loud path while this
paragraph records the quiet one. The second failure is a wrong
target dtype: nn.CrossEntropyLoss demands integer class ids, and
feeding it float targets raises RuntimeError ("expected target
dtype to be Long or Byte, but got Float") from inside the loss
computation — again the real, verified message, caught and printed
rather than paraphrased. Both demos double as guardrail patterns
for the data pipeline cards that follow (68 builds the Dataset
contract, 69 the DataLoader configuration this loop consumes):
validate the split sizes before you train, and coerce labels to
long in the collate step. The edge-case class catches each
exception, so the demo teaches the failure without becoming it.

2.7 A learning rate that diverges to NaN

Set the learning rate to 1000 on this toy problem and training does
not merely go badly — it produces not-a-number, the floating-point
way of saying the numbers have left the building. This module runs
that experiment honestly: within the first epoch the loss crosses
from large to infinite to NaN, the epoch's mean batch loss is itself
NaN, and every later epoch stays NaN, because NaN poisons every
arithmetic operation it touches. Two things make the demo worth
running rather than skipping. First, it does NOT crash: the loop
finishes all three epochs, writes NaN into the history, and exits
cleanly — exactly why NaN is treacherous in real pipelines, where a
training script can happily checkpoint NaN weights and a downstream
eval quietly reports zero accuracy with no traceback anywhere.
Second, it is fully deterministic on this build: the same exploding
trajectory reproduces on every run, so "detect with torch.isnan,
then fix" is a testable recipe rather than folklore. The fixes this
module points to are the neighboring cards: a sane learning rate in
the first place (card 61's optimizer tour), gradient clipping to cap
the step size (card 67), and schedulers that shrink the rate as
training progresses (cards 63-65, where ReduceLROnPlateau reacts to
a stalling validation loss). The healthy lr=0.1 run bookends the
demo: identical pipeline, one constant different, opposite outcome.

2.8 Deterministic reruns: same seed, same history

Reproducibility is the property that makes every other claim in
this module checkable, and it has to be engineered, not hoped for. A
training run draws randomness from at least four places: the
synthetic dataset itself, the shuffling of training batches, the
model's weight initialization, and any stochastic layer like
dropout. This module pins all of them — the dataset is drawn from a
torch.Generator seeded with SEED = 42, the train loader's shuffle
draws from its own seeded generator, model construction happens
right after torch.manual_seed(SEED), and the validation loader does
not shuffle at all (card 37 covers the seed discipline in depth).
The payoff is demonstrated as a hard assertion rather than a
plausibility: two complete twelve-epoch runs produce histories
whose four curves are bit-identical, compared with torch.equal at
zero tolerance. That is a stronger statement than allclose with
some epsilon: the same numbers, the same bits, every epoch. The
module keeps the run small enough that this holds deterministically
on CPU, and the same seeded-run assertion is what the
reproducibility exercise asks you to rebuild. Two practical cautions
travel with the claim: dropout draws are part of the same stream,
so a model with dropout consumes RNG state that a model without it
never touches — changing the architecture changes the stream even at
the same seed — and wall-clock timing is the one quantity that is
never reproducible, which is why this card prints no timing
assertions at all.

SECTION 3 — ASSUMPTIONS

- Verified on Python 3.12, torch 2.15.0+cpu, matplotlib 3.9.2 in a
  CPU-only sandbox (numpy is not used). Code contains no
  device-specific calls; on a CUDA host the same loop works after
  moving model and data to the device (the module never assumes a
  GPU is present).
- Determinism verified on this build: two full runs from SEED = 42
  produce bit-identical histories (torch.equal, 0 tolerance) on CPU.
  Every stochastic source is seeded: the dataset generator, the
  shuffle generator, and torch.manual_seed before model
  construction. num_workers = 0 in every DataLoader.
- Seeded demo values observed on this build (printed, and only
  loosely asserted): train_loss 0.503 -> 0.235, val_loss 0.339 ->
  0.261, train_acc 0.788 -> 0.919 across 12 epochs; the
  forgotten-zero_grad contrast 0.503/0.268 vs 0.405/0.393. The
  asserted invariants are margins (loss decreases, accuracy rises)
  so hosts with different thread counts still pass.
- Empty train loader: DataLoader(..., shuffle=True) over a
  zero-sample dataset raises ValueError at CONSTRUCTION (verified:
  "num_samples should be a positive integer value, but got
  num_samples=0"). Without shuffle it yields zero batches and the
  epoch mean would divide by zero — noted in the use case, not run.
- Wrong target dtype: float targets fed to nn.CrossEntropyLoss raise
  RuntimeError (verified: "expected target dtype to be Long or
  Byte, but got Float"); caught broadly so other builds stay
  covered.
- Extreme learning rate: lr = 1000 makes the FIRST epoch's mean
  train loss NaN (verified) and every later epoch stays NaN; the
  loop does not crash — documented honestly, never asserted as a
  crash.
- The dropout-leak demo uses lr = 0.1, 3 training epochs, p = 0.5;
  the contrast (train-mode forwards differ, eval-mode forwards
  identical) is asserted, exact accuracies are printed only.
- Scope: a CPU-scale toy loop, no mixed precision, no distributed
  training, no timing assertions (wall-clock is stochastic).

SECTION 4 — SOURCE DATASETS

- The only data is synthetic, self-generated in this file (CC0 — no
  license restrictions): two gaussian blobs of 2-D points centered
  at (+1.2, +1.2) and (-1.2, -1.2) with noise standard deviation
  1.3, 100 points per class, drawn from a torch.Generator seeded
  with SEED = 42, shuffled once with the same generator, and split
  160 train / 40 val.
- No external dataset name, URL, or license is claimed, because
  none is used; inventing one would violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself: the subject is the
  nn.Module.train()/eval() and torch.no_grad() training loop, plus
  DataLoader, CrossEntropyLoss and SGD.
- matplotlib >= 3.5 (Section D figure; Agg backend, headless-safe).
- Standard library otherwise: dataclasses, math, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the loop exists exactly once (fit); every demo, walkthrough
  step, plot and test reuses make_data / build_model / run instead
  of re-implementing the pipeline.
- Dataclasses: TrainLoopLab carries the whole configuration
  (seed, lr, epochs, batch_size, hidden) as validated fields.
- Single responsibility: the reusable loop (A), the failure
  demonstrations (B), the plain-language narration (C), and the
  plotting (D) are separate classes.
- Fail fast: the constructor rejects wrong types (TypeError) and
  out-of-range values (ValueError) up front; raw torch failures are
  demonstrated — caught, printed, never paraphrased.
- Reproducibility: SEED = 42 pins every random draw; the history
  comparison is bit-exact (torch.equal), and nothing stochastic
  beyond wall-clock time is left unasserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (A): run() returns a dict with exactly the keys
  train_loss, val_loss, train_acc, val_acc, each of length 12.
  On this build train_loss falls 0.503 -> 0.235 and val_loss falls
  0.339 -> 0.261; train_acc rises 0.788 -> 0.919 and val_acc stays
  finite (0.925 -> 0.875); all values finite. Two runs are
  bit-identical (torch.equal).
- Edge cases (B): [missing value] the missing model.eval() line —
  dropout leak: train-mode forwards DIFFER, eval-mode forwards are
  identical; leaky val losses differ (0.353 vs 0.315) while eval-mode
  ones repeat (0.283); [empty input] shuffle=True over zero samples ->
  ValueError caught at construction; [wrong type] float CE targets
  -> RuntimeError caught; [extreme value] lr=1000 -> the first
  epoch's mean loss is NaN and stays NaN, no crash; [no zero_grad]
  the trajectory changes — first epoch lower, third epoch worse.
- Walkthrough (C): six "STEP k/6" lines narrate one epoch from
  practice mode through the batch drill to no-grad validation, and
  end with a bit-identical rerun verdict.
- Figure: figures/fig_card_66_train_loop.png — (a) the 160/40
  train/val split scatter, (b) the loop anatomy diagram (train mode
  -> batch loop -> eval mode + no-grad validation -> history),
  (c) the 12-epoch history curves plus a summary table.
- Self-checks: main() asserts every deterministic invariant above
  and prints "ALL SELF-CHECKS PASSED — card 66 verified".

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Reproducibility prover: run the full pipeline twice
from the same seed and prove the two histories are bit-identical.
Hint: all stochastic sources must be pinned — the data generator,
the shuffle generator, and torch.manual_seed right before building
the model; compare all four keys with torch.equal at zero
tolerance, not allclose with an epsilon.

Exercise 2 — No-grad prover: prove the validation pass builds no
autograd graph and writes no gradients — every parameter's .grad is
unchanged before/after validation and the validation loss has
grad_fn None. Hint: take one training step first so .grad is
populated, snapshot p.grad.clone() per parameter, run the whole
validation pass under torch.no_grad(), then compare with
torch.equal; a train-mode loss must show grad_fn is not None as
the contrast.

Exercise 3 — Leakage prover: with a model containing nn.Dropout,
prove train-mode forwards are stochastic while eval-mode forwards
are deterministic on the same input. Hint: model.train(); two
forwards of one fixed batch differ; model.eval(); two forwards
are bit-identical; then show two full validation passes repeat the
contrast through the accuracy metric (0.800/0.875 vs a repeated
value in the seeded demo).

SECTION 9 — HOW TO RUN

    python card_66_train_loop_module.py

Saves figure figures/fig_card_66_train_loop.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike; deterministic under SEED = 42.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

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
from torch.utils.data import DataLoader, TensorDataset

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed seed: every run of this module is identical
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# The two-blob dataset contract (verified values, generated in-file):
# centers at (+/-1.2, +/-1.2), noise std 1.3, 100 points per class,
# first 160 shuffled points for training, last 40 for validation.
BLOB_CENTERS: Tuple[Tuple[float, float], ...] = ((1.2, 1.2), (-1.2, -1.2))
BLOB_NOISE_STD: float = 1.3
N_PER_CLASS: int = 100
N_TOTAL: int = 200  # 2 classes x 100 points
N_TRAIN: int = 160  # remaining 40 points are the validation split

# The history contract: exactly these four keys, one entry per epoch.
HISTORY_KEYS: Tuple[str, ...] = ("train_loss", "val_loss", "train_acc", "val_acc")


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class TrainLoopLab:
    """
    The "coach" lab: one reusable training & validation loop, driven
    end to end on a small two-blob classification task.

    This is the happy-path core of the card. fit() is the reusable
    Trainer the card asks for; make_data / build_model / run supply
    the seeded pipeline around it, so every demo, plot, and test
    reuses one implementation (DRY).

    Attributes
    ----------
    seed : int
        One seed for every random source: the dataset generator, the
        shuffle generator, and the model initialization.
    lr : float
        Optimizer learning rate (0.1 is healthy on this task; 1000 is
        the diverging extreme demonstrated in Section B).
    epochs : int
        Number of epochs; the history lists get exactly this length.
    batch_size : int
        Minibatch size for both loaders (160/20 = 8 train batches).
    hidden : int
        Width of the MLP's hidden layer (2 -> hidden -> 2 logits).
    """

    seed: int = SEED
    lr: float = 0.1
    epochs: int = 12
    batch_size: int = 20
    hidden: int = 16

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast with actionable messages."""
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError(f"seed must be int, got {type(self.seed).__name__}")
        if self.seed < 0:
            raise ValueError(f"seed must be >= 0, got {self.seed}")
        if isinstance(self.lr, bool) or not isinstance(self.lr, (int, float)):
            raise TypeError(f"lr must be a real number, got {type(self.lr).__name__}")
        if self.lr <= 0:
            raise ValueError(f"lr must be > 0, got {self.lr}")
        if isinstance(self.epochs, bool) or not isinstance(self.epochs, int):
            raise TypeError(f"epochs must be int, got {type(self.epochs).__name__}")
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")
        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int):
            raise TypeError(f"batch_size must be int, got {type(self.batch_size).__name__}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if isinstance(self.hidden, bool) or not isinstance(self.hidden, int):
            raise TypeError(f"hidden must be int, got {type(self.hidden).__name__}")
        if self.hidden < 1:
            raise ValueError(f"hidden must be >= 1, got {self.hidden}")

    # ------------------------------------------------------------------
    # The seeded pipeline around the loop
    # ------------------------------------------------------------------
    def make_tensors(self) -> Tuple[torch.Tensor, torch.Tensor,
                                    torch.Tensor, torch.Tensor]:
        """
        The two-blob dataset as tensors: (x_train, y_train, x_val, y_val).

        Deterministic by construction: every draw comes from one
        torch.Generator seeded with self.seed (card 37), so the split
        is bit-identical on every run of this module.
        """
        generator = torch.Generator().manual_seed(self.seed)
        centers = torch.tensor(BLOB_CENTERS)
        labels = torch.tensor([0, 1]).repeat_interleave(N_PER_CLASS)
        # Blob = class center + gaussian noise; the noise is the ONLY
        # randomness, and the generator pins it.
        points = centers[labels] + BLOB_NOISE_STD * torch.randn(
            (N_TOTAL, 2), generator=generator
        )
        # Shuffle once so both classes appear in both splits; the same
        # generator draws the permutation (still fully deterministic).
        order = torch.randperm(N_TOTAL, generator=generator)
        points, labels = points[order], labels[order]
        return points[:N_TRAIN], labels[:N_TRAIN], points[N_TRAIN:], labels[N_TRAIN:]

    def make_data(self) -> Tuple[DataLoader, DataLoader]:
        """
        (train_loader, val_loader) over the two-blob split.

        The TRAIN loader shuffles, drawing from its OWN seeded
        generator: batch order is random across epochs but identical
        run to run. The VAL loader never shuffles — a measurement is
        repeatable only if the measured order is fixed.
        num_workers=0 keeps everything in-process and deterministic.
        """
        x_train, y_train, x_val, y_val = self.make_tensors()
        train_loader = DataLoader(
            TensorDataset(x_train, y_train),
            batch_size=self.batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(self.seed),
            num_workers=0,  # in-process loading: deterministic, no fork RNG
        )
        val_loader = DataLoader(
            TensorDataset(x_val, y_val), batch_size=self.batch_size,
            num_workers=0,
        )
        return train_loader, val_loader

    def build_model(self) -> nn.Module:
        """
        A fresh MLP: 2 -> hidden -> 2 (logits for two classes).

        Initialization draws from the GLOBAL torch RNG, so callers who
        want reproducible weights call torch.manual_seed(self.seed)
        first — run() does exactly that, and the walkthrough narrates
        why the order matters.
        """
        return nn.Sequential(
            nn.Linear(2, self.hidden), nn.ReLU(), nn.Linear(self.hidden, 2)
        )

    # ------------------------------------------------------------------
    # THE reusable loop (the card's core deliverable)
    # ------------------------------------------------------------------
    def fit(self, model: nn.Module, optimizer: torch.optim.Optimizer,
            loss_fn: nn.Module, train_loader: DataLoader,
            val_loader: DataLoader,
            epochs: Optional[int] = None) -> Dict[str, List[float]]:
        """
        One clean, reusable training & validation loop.

        Parameters
        ----------
        model : nn.Module
            Any model with model.train()/model.eval() modes.
        optimizer : torch.optim.Optimizer
            Updates the parameters after each backward pass.
        loss_fn : nn.Module
            Any callable loss(out, y) returning a scalar tensor.
        train_loader, val_loader : DataLoader
            Yield (inputs, targets) batches; targets are long class ids.
        epochs : int or None
            Pass None to use the lab's own epoch count.

        Returns
        -------
        dict
            The history: keys train_loss, val_loss, train_acc, val_acc;
            each a list with one float per epoch (the season log).

        Notes
        -----
        The batch rhythm is the canonical five beats — zero_grad,
        forward, loss, backward, step — and the epoch rhythm switches
        modes twice: model.train() before the training pass, then
        model.eval() + torch.no_grad() before validation (cards 30-32
        cover the autograd mechanics; card 31 the no-grad context).
        """
        n_epochs = self.epochs if epochs is None else epochs
        if isinstance(n_epochs, bool) or not isinstance(n_epochs, int):
            raise TypeError(f"epochs must be int, got {type(n_epochs).__name__}")
        if n_epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {n_epochs}")
        history: Dict[str, List[float]] = {key: [] for key in HISTORY_KEYS}

        for _ in range(n_epochs):
            # ---- training pass: PRACTICE mode (dropout on, learning) ----
            model.train()
            total_loss, correct, seen = 0.0, 0, 0
            for xb, yb in train_loader:
                optimizer.zero_grad()          # card 32: stale grads poison the step
                out = model(xb)                # forward
                loss = loss_fn(out, yb)        # how wrong were we?
                loss.backward()                # card 30: autograd fills .grad
                optimizer.step()               # card 61: the update itself
                # Weight each batch by its size so a smaller final
                # batch cannot skew the epoch mean.
                total_loss += loss.item() * xb.size(0)
                correct += (out.argmax(1) == yb).sum().item()
                seen += xb.size(0)
            history["train_loss"].append(total_loss / seen)
            history["train_acc"].append(correct / seen)

            # ---- validation pass: GAME mode (dropout off, measuring) ----
            model.eval()
            total_loss, correct, seen = 0.0, 0, 0
            with torch.no_grad():              # card 31: no graph, no .grad writes
                for xb, yb in val_loader:
                    out = model(xb)
                    loss = loss_fn(out, yb)
                    total_loss += loss.item() * xb.size(0)
                    correct += (out.argmax(1) == yb).sum().item()
                    seen += xb.size(0)
            history["val_loss"].append(total_loss / seen)
            history["val_acc"].append(correct / seen)

        return history

    # ------------------------------------------------------------------
    # The seeded one-call pipeline (used by every demo below)
    # ------------------------------------------------------------------
    def run(self) -> Dict[str, List[float]]:
        """
        One fully seeded end-to-end run: data, model, optimizer, fit.

        Order matters for determinism: torch.manual_seed FIRST, then
        the model draws its initial weights from that stream (the
        data and the shuffle use their own generators and never touch
        it). Calling run() twice yields bit-identical histories —
        the property the reproducibility exercise proves.
        """
        torch.manual_seed(self.seed)  # card 37: pin the init stream
        train_loader, val_loader = self.make_data()
        model = self.build_model()
        optimizer = SGD(model.parameters(), lr=self.lr)
        return self.fit(model, optimizer, nn.CrossEntropyLoss(),
                        train_loader, val_loader)


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class TrainLoopLabEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — plus this card's own
    documented bug (a batch loop without optimizer.zero_grad()).

    Every scenario catches its documented exception (or demonstrates
    its real non-exception behavior) and returns a printable line:
    the demo shows the failure, it never *is* the failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: the model.eval() line is missing from validation.

        The dropout leak, demonstrated with an nn.Dropout model: two
        forwards of the same fixed batch DIFFER in train mode (dropout
        still zeroing random units) and are bit-identical in eval
        mode — asserted, not eyeballed. Two full validation passes
        repeat the contrast through the accuracy metric.
        """
        lab = TrainLoopLab()
        torch.manual_seed(lab.seed)  # reproducible init and training
        train_loader, val_loader = lab.make_data()
        # The same MLP, with a dropout layer between ReLU and the head.
        model = nn.Sequential(
            nn.Linear(2, lab.hidden), nn.ReLU(),
            nn.Dropout(p=0.5), nn.Linear(lab.hidden, 2),
        )
        optimizer = SGD(model.parameters(), lr=lab.lr)
        loss_fn = nn.CrossEntropyLoss()
        # Brief training so the model is better than random guessing.
        model.train()
        for _ in range(3):
            for xb, yb in train_loader:
                optimizer.zero_grad()
                loss_fn(model(xb), yb).backward()
                optimizer.step()

        # The operational symptom FIRST: two full validation passes per
        # mode. The mean loss is a float, so train-mode passes differ
        # almost surely; accuracy is quantized to 1/40 and can coincide
        # by chance, so only the loss contrast is asserted.
        def _val_pass() -> Tuple[float, float]:
            total, correct, seen = 0.0, 0, 0
            with torch.no_grad():
                for x_b, y_b in val_loader:
                    out = model(x_b)
                    total += loss_fn(out, y_b).item() * x_b.size(0)
                    correct += (out.argmax(1) == y_b).sum().item()
                    seen += x_b.size(0)
            return total / seen, correct / seen

        model.train()  # the forgotten line means validation runs like this
        leaky = [_val_pass(), _val_pass()]
        model.eval()
        clean = [_val_pass(), _val_pass()]
        assert leaky[0][0] != leaky[1][0], "train-mode val losses must be unstable"
        assert clean[0][0] == clean[1][0], "eval-mode val losses must repeat"
        assert clean[0][1] == clean[1][1], "eval-mode val accs must repeat"

        # THE mechanism: same fixed batch, two forwards, each mode.
        xb, _yb = next(iter(val_loader))  # no shuffle -> same batch always
        model.train()
        with torch.no_grad():
            train_fwd_1, train_fwd_2 = model(xb), model(xb)
        model.eval()
        with torch.no_grad():
            eval_fwd_1, eval_fwd_2 = model(xb), model(xb)
        assert not torch.equal(train_fwd_1, train_fwd_2), \
            "dropout must make train-mode forwards stochastic"
        assert torch.equal(eval_fwd_1, eval_fwd_2), \
            "eval-mode forwards must be deterministic"

        return (f"dropout leak: train-mode forwards DIFFER, eval-mode identical; "
                f"leaky val losses {leaky[0][0]:.3f} vs {leaky[1][0]:.3f} "
                f"(accs {leaky[0][1]:.3f}/{leaky[1][1]:.3f} — unstable), "
                f"eval-mode {clean[0][0]:.3f} twice (acc {clean[0][1]:.3f}, "
                f"stable)")

    def scenario_empty_input(self) -> str:
        """
        Empty input: a training set with zero samples.

        Verified on this build: DataLoader(..., shuffle=True) over a
        zero-sample dataset raises ValueError AT CONSTRUCTION — the
        loud, early failure every pipeline wants ("num_samples should
        be a positive integer value, but got num_samples=0").
        """
        empty = TensorDataset(
            torch.zeros(0, 2), torch.zeros(0, dtype=torch.long)
        )
        try:
            DataLoader(empty, batch_size=20, shuffle=True)
        except ValueError as exc:
            return (f"caught ValueError: {exc} (raised at construction, "
                    f"before any epoch of wasted work)")
        return "no error (unexpected)"  # pragma: no cover

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: float targets fed to nn.CrossEntropyLoss.

        Verified on this build: the loss computation raises
        RuntimeError ("expected target dtype to be Long or Byte, but
        got Float") — integer class ids are required, floats are not.
        """
        model = nn.Linear(2, 2)
        try:
            nn.CrossEntropyLoss()(
                model(torch.zeros(3, 2)), torch.tensor([0.0, 1.0, 1.0])
            )
        except RuntimeError as exc:
            return f"caught RuntimeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: lr = 1000 diverges to NaN — documented honestly.

        Verified on this build: the FIRST epoch's mean train loss is
        already NaN and every later epoch stays NaN. The loop does NOT
        crash; it records NaN into the history, which is exactly why
        real pipelines must check for NaN (torch.isnan) explicitly.
        """
        history = TrainLoopLab(lr=1000.0, epochs=3).run()
        first = history["train_loss"][0]
        assert math.isnan(first), "lr=1000 must poison the loss on this build"
        assert all(math.isnan(v) for v in history["train_loss"]), \
            "NaN must persist once it appears"
        return (f"lr=1000: epoch-1 mean train loss = {first} (exploded within "
                f"the first epoch; the loop kept running — no crash, NaN "
                f"recorded honestly; fix: sane lr, card 67 clipping, cards "
                f"63-65 schedulers)")

    def demo_forgotten_zero_grad(self) -> str:
        """
        The classic omission: a batch loop without optimizer.zero_grad().

        The same three-epoch run executes twice, once with the
        zeroing beat and once without; the trajectories are asserted
        to differ. Honest detail (verified): the buggy first epoch
        looks FASTER (accumulated grads act like a bigger lr) and then
        plateaus at a WORSE loss — card 32 shows the mechanic, this
        demo shows the consequence inside a real loop.
        """
        def trajectory(zero_grad: bool) -> List[float]:
            # Re-seed before each run: identical init and batch order,
            # so the ONLY difference is the missing zeroing beat.
            torch.manual_seed(SEED)
            lab = TrainLoopLab()
            train_loader, _ = lab.make_data()
            model = lab.build_model()
            optimizer = SGD(model.parameters(), lr=lab.lr)
            loss_fn = nn.CrossEntropyLoss()
            losses: List[float] = []
            for _ in range(3):
                model.train()
                total, seen = 0.0, 0
                for xb, yb in train_loader:
                    if zero_grad:
                        optimizer.zero_grad()  # card 32: the forgotten beat
                    loss = loss_fn(model(xb), yb)
                    loss.backward()
                    optimizer.step()
                    total += loss.item() * xb.size(0)
                    seen += xb.size(0)
                losses.append(total / seen)
            return losses

        correct = trajectory(True)
        buggy = trajectory(False)
        assert correct != buggy, "the missing zero_grad must change the trajectory"
        assert correct[0] > buggy[0], \
            "accumulated grads act like a bigger lr: faster-looking first epoch"
        assert correct[-1] < buggy[-1], \
            "...but the run plateaus at a worse loss"
        return (f"with zero_grad: {[round(v, 3) for v in correct]}; without: "
                f"{[round(v, 3) for v in buggy]} — trajectories differ "
                f"(asserted): the first epoch even looks faster, then it "
                f"plateaus higher")


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class TrainLoopLabELI5Walkthrough:
    """
    Narrates ONE epoch of the loop in plain language — from practice
    mode through the batch drill to no-grad validation — then proves
    the rerun property. Six steps, coach's metaphor throughout.
    """

    def run(self, lab: Optional[TrainLoopLab] = None) -> TrainLoopLab:
        """Walk the six steps on `lab` (a default lab if None) and return it."""
        if lab is None:
            lab = TrainLoopLab()
        torch.manual_seed(lab.seed)  # same stream run() uses: repeatable init
        train_loader, val_loader = lab.make_data()
        model = lab.build_model()
        optimizer = SGD(model.parameters(), lr=lab.lr)
        loss_fn = nn.CrossEntropyLoss()

        print("STEP 1/6 — prepare the practice field: two blobs, "
              f"{N_TRAIN} train / {N_TOTAL - N_TRAIN} val points")
        xb, yb = next(iter(train_loader))
        print(f"        one training batch: x shape {tuple(xb.shape)}, "
              f"classes {sorted(set(yb.tolist()))}")

        print("STEP 2/6 — put the model in PRACTICE mode: model.train()")
        model.train()  # dropout ON, BatchNorm updating — 'we are learning now'
        print("        (a dropout model would zero random units here; "
              "our demo MLP has none)")

        print("STEP 3/6 — one batch drill: zero_grad -> forward -> loss "
              "-> backward -> step")
        optimizer.zero_grad()            # card 32: clear the notebook
        out = model(xb)                  # forward: 2 logits per point
        loss = loss_fn(out, yb)          # how wrong were we?
        loss.backward()                  # card 30: autograd fills .grad
        grad_sum = model[0].weight.grad.abs().sum().item()
        optimizer.step()                # card 61: SGD update with lr 0.1
        print(f"        batch loss {loss.item():.3f}; backward wrote "
              f"gradients (layer-1 |grad| sums to {grad_sum:.2f})")

        print("STEP 4/6 — finish the epoch: average the batch metrics")
        print("        each batch's loss is weighted by its size, so a "
              "smaller last batch cannot skew the epoch mean")
        print("        history appends: train_loss, train_acc (one entry "
              "per epoch)")

        print("STEP 5/6 — switch jerseys: model.eval() + torch.no_grad()")
        model.eval()
        with torch.no_grad():            # card 31: no graph, no .grad writes
            val_out = model(xb)
            val_loss = loss_fn(val_out, yb)
        print(f"        val batch loss {val_loss.item():.3f}; grad_fn is "
              f"{val_loss.grad_fn} (None = no graph was built)")

        print("STEP 6/6 — repeat every epoch; rerun the season and compare")
        first_run = TrainLoopLab(epochs=lab.epochs).run()
        second_run = TrainLoopLab(epochs=lab.epochs).run()
        identical = all(
            torch.equal(torch.tensor(first_run[key]),
                        torch.tensor(second_run[key]))
            for key in HISTORY_KEYS
        )
        print(f"        two seeded {lab.epochs}-epoch runs, bit-identical "
              f"histories: {identical} (torch.equal, 0 tolerance)")
        return lab


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class TrainLoopLabVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, lab: TrainLoopLab, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the train/val split, (b) the loop anatomy,
        (c) the history curves + summary table.

        Returns the saved path so ``main()`` can assert the file exists.
        """
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.6), constrained_layout=True)
        self._panel_split(axes[0], lab)
        self._panel_anatomy(axes[1])
        self._panel_history(axes[2], lab)
        fig.suptitle("Card 66 — a clean, reusable training & validation loop")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_66_train_loop.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_split(self, ax, lab: TrainLoopLab) -> None:
        """Panel (a): the 160/40 train/val split, colored by class."""
        x_train, y_train, x_val, y_val = lab.make_tensors()
        # Train points: filled circles; val points: hollow — the split
        # the loop consumes each epoch.
        ax.scatter(x_train[y_train == 0, 0], x_train[y_train == 0, 1],
                   s=14, color="#1f77b4", alpha=0.55, label="train class 0")
        ax.scatter(x_train[y_train == 1, 0], x_train[y_train == 1, 1],
                   s=14, color="#ff7f0e", alpha=0.55, label="train class 1")
        ax.scatter(x_val[y_val == 0, 0], x_val[y_val == 0, 1],
                   s=34, facecolors="none", edgecolors="#1f77b4",
                   linewidths=1.4, label="val class 0")
        ax.scatter(x_val[y_val == 1, 0], x_val[y_val == 1, 1],
                   s=34, facecolors="none", edgecolors="#ff7f0e",
                   linewidths=1.4, label="val class 1")
        ax.set_xlabel("feature x_1")
        ax.set_ylabel("feature x_2")
        ax.set_title(f"(a) input: train/val split ({N_TRAIN}/{N_TOTAL - N_TRAIN})")
        ax.grid(True, alpha=0.3)
        # Legend outside the axes so the overlapping blobs stay visible.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20),
                  fontsize=7, ncol=2)

    def _panel_anatomy(self, ax) -> None:
        """Panel (b): the per-epoch anatomy of fit() as a cycle of 4 boxes."""
        ax.set_title("(b) process: one epoch of fit()")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 7)
        ax.axis("off")
        boxes = [
            (0.6, 4.6, "1. model.train()\npractice mode\n(dropout ON)", "#c8e6c9"),
            (5.2, 4.6, "2. batch loop:\nzero_grad -> forward -> loss\n"
                       "-> backward -> step\ncards 32 / 30 / 61", "#bbdefb"),
            (5.2, 0.9, "3. model.eval() +\ntorch.no_grad()\ngame mode, measuring\ncard 31", "#ffe0b2"),
            (0.6, 0.9, "4. history.append\ntrain/val loss + acc", "#e1bee7"),
        ]
        for x, y, label, face in boxes:
            box = FancyBboxPatch((x, y), 4.0, 1.9, boxstyle="round,pad=0.12",
                                 linewidth=1.5, edgecolor="#37474f", facecolor=face)
            ax.add_patch(box)
            ax.text(x + 2.0, y + 0.95, label, ha="center", va="center",
                    fontsize=7.5)
        # The cycle: 1 -> 2 -> 3 -> 4 -> back to 1 (next epoch).
        ax.annotate("", xy=(5.2, 5.55), xytext=(4.6, 5.55),
                    arrowprops=dict(arrowstyle="->", linewidth=1.6, color="#455a64"))
        ax.annotate("", xy=(7.2, 2.8), xytext=(7.2, 4.6),
                    arrowprops=dict(arrowstyle="->", linewidth=1.6, color="#455a64"))
        ax.annotate("", xy=(4.6, 1.85), xytext=(5.2, 1.85),
                    arrowprops=dict(arrowstyle="->", linewidth=1.6, color="#455a64"))
        ax.annotate("", xy=(2.6, 4.6), xytext=(2.6, 2.8),
                    arrowprops=dict(arrowstyle="->", linewidth=1.6, color="#455a64"))
        ax.text(2.6, 3.6, "next epoch", rotation=90, ha="center",
                va="center", fontsize=8, color="#b71c1c", fontweight="bold")
        ax.text(5.0, 6.55, "fit(model, optimizer, loss_fn, train_loader, "
                "val_loader, epochs)", ha="center", fontsize=8,
                fontweight="bold")

    def _panel_history(self, ax, lab: TrainLoopLab) -> None:
        """Panel (c): the 12-epoch history curves + a summary table."""
        history = lab.run()
        epochs = list(range(1, lab.epochs + 1))
        ax.plot(epochs, history["train_loss"], "o-", markersize=3.5,
                color="#1f77b4", linewidth=2.0, label="train loss")
        ax.plot(epochs, history["val_loss"], "s--", markersize=3.5,
                color="#d62728", linewidth=1.8, label="val loss")
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss (cross-entropy)")
        ax.set_ylim(0.15, 0.62)
        twin = ax.twinx()
        twin.plot(epochs, history["train_acc"], "^-", markersize=3.5,
                  color="#2e7d32", linewidth=1.8, label="train acc")
        twin.plot(epochs, history["val_acc"], "v--", markersize=3.5,
                  color="#ff7f0e", linewidth=1.6, label="val acc")
        twin.set_ylabel("accuracy")
        twin.set_ylim(0.55, 1.0)
        # Summary table: four epochs of the season log (1-indexed).
        rows = [("epoch", "tr_loss", "va_loss", "tr_acc", "va_acc")]
        for epoch in (1, 4, 8, 12):
            idx = epoch - 1
            rows.append((
                str(epoch),
                f"{history['train_loss'][idx]:.3f}",
                f"{history['val_loss'][idx]:.3f}",
                f"{history['train_acc'][idx]:.3f}",
                f"{history['val_acc'][idx]:.3f}",
            ))
        table = ax.table(cellText=rows[1:], colLabels=rows[0], loc="upper right",
                         cellLoc="center", bbox=[0.57, 0.66, 0.41, 0.32])
        table.auto_set_font_size(False)
        table.set_fontsize(6.5)
        ax.set_title("(c) outcome: history curves (12 epochs)")
        # One merged legend from both axes, outside the plot area.
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = twin.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper center",
                  bbox_to_anchor=(0.5, -0.24), fontsize=7, ncol=2)
        ax.grid(True, alpha=0.3)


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
    torch.manual_seed(SEED)  # formality: run() re-seeds itself anyway
    lab = TrainLoopLab()

    section("SECTION A — HAPPY PATH: fit() on the two-blob task")
    history = lab.run()
    print(f"{'epoch':>5} {'train_loss':>11} {'val_loss':>9} "
          f"{'train_acc':>10} {'val_acc':>9}")
    for epoch in range(lab.epochs):
        print(f"{epoch:>5} {history['train_loss'][epoch]:>11.4f} "
              f"{history['val_loss'][epoch]:>9.4f} "
              f"{history['train_acc'][epoch]:>10.4f} "
              f"{history['val_acc'][epoch]:>9.4f}")
    print(f"train_loss {history['train_loss'][0]:.4f} -> "
          f"{history['train_loss'][-1]:.4f}; train_acc "
          f"{history['train_acc'][0]:.4f} -> {history['train_acc'][-1]:.4f}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = TrainLoopLabEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[no zero_grad  ] {edges.demo_forgotten_zero_grad()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = TrainLoopLabELI5Walkthrough().run(lab)
    assert walked is lab

    section("SECTION D — VISUALIZATION")
    fig_path = TrainLoopLabVisualizer().plot(lab)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # 1. History structure: exactly the contract keys, one entry per epoch.
    assert set(history) == set(HISTORY_KEYS), "history keys must match the contract"
    assert all(len(history[key]) == lab.epochs for key in HISTORY_KEYS), \
        "every history list must have one entry per epoch"
    # 2. Determinism: two fresh runs are bit-identical (torch.equal, 0 tol).
    first_run = lab.run()
    second_run = lab.run()
    for key in HISTORY_KEYS:
        assert torch.equal(torch.tensor(first_run[key]),
                           torch.tensor(second_run[key])), \
            f"{key} must be bit-identical across seeded runs"
    # 3. The loss decreases and accuracy rises (margins verified on this
    #    build; loose enough for hosts with different thread counts).
    assert first_run["train_loss"][0] - first_run["train_loss"][-1] > 0.1, \
        "train loss must decrease across epochs"
    assert first_run["val_loss"][0] - first_run["val_loss"][-1] > 0.03, \
        "val loss must decrease across epochs"
    assert first_run["train_acc"][-1] - first_run["train_acc"][0] > 0.05, \
        "train accuracy must rise across epochs"
    # 4. Val metrics exist in the history and everything is finite.
    assert all(math.isfinite(v) for key in HISTORY_KEYS for v in first_run[key]), \
        "a healthy run must keep every metric finite"
    assert 0.0 <= first_run["val_acc"][-1] <= 1.0, "accuracy is a ratio"
    # 5. Edge scenarios return their documented outcomes (each also
    #    asserts its own contrast internally).
    leak = edges.scenario_missing_value()
    assert "DIFFER" in leak and "identical" in leak, "dropout contrast missing"
    empty = edges.scenario_empty_input()
    assert empty.startswith("caught ValueError") and \
        "num_samples should be a positive integer" in empty, "empty-loader guard"
    wrong = edges.scenario_wrong_type()
    assert wrong.startswith("caught RuntimeError") and \
        "Long or Byte" in wrong, "wrong-dtype guard"
    extreme = edges.scenario_extreme_value()
    assert "nan" in extreme and "no crash" in extreme, "divergence not documented"
    no_zero = edges.demo_forgotten_zero_grad()
    assert "trajectories differ" in no_zero, "zero_grad demo must differ"
    # 6. The figure exists and is non-empty.
    assert fig_path.exists() and fig_path.stat().st_size > 0, \
        "figure missing or empty"
    print("ALL SELF-CHECKS PASSED — card 66 verified")


if __name__ == "__main__":
    main()
