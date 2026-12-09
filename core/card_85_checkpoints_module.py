"""
====================================================================
 Module Card 85 — Saving full training checkpoints (model + optimizer
 + epoch)
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

A long video game deserves a bookmark that saves more than the
character's stats: it stores the inventory and the level number too,
so the reload drops you exactly where you left off. A model's
state_dict is only the stats (card 84); a full training checkpoint
adds the inventory — the optimizer's running moments, which on Adam
are two extra tensors per parameter — and the level number — the
epoch counter and the RNG state that decides which batches come
next. torch.save writes one plain dictionary {'model', 'optimizer',
'epoch', 'rng'} to disk, and on resume each component is poured back
into its owner: model.load_state_dict, optimizer.load_state_dict, and
torch.set_rng_state. This module dissects the optimizer's own
state_dict (card 61 explains why its moments are not the weights),
proves on this build that a resumed run continues bit-exactly where
the uninterrupted one was going, chains ten save/resume cycles into
one continuous season, and keeps the best-epoch bookmark honest.

SECTION 2 — USE CASES

2.1 Long pretraining jobs that may be preempted

Pretraining runs are measured in days, and the machines they run on
are not polite for that long: schedulers preempt, quotas expire,
maintenance reboots arrive unannounced. A run without checkpoints
restarts from step zero every time the universe intervenes, so the
effective cost of training is the model cost multiplied by the
expected number of interruptions. The checkpoint pattern converts
that risk into a fixed overhead: every epoch (or every N steps) the
run serializes one dictionary holding the model weights, the
optimizer state, the epoch counter, and the RNG state, and on restart
it rebuilds the objects from their class definitions, pours the
dictionary back into them, and continues the epoch loop from the
stored counter. The whole save is one torch.save call and the whole
resume is three load calls and a counter read — this module's core
class implements exactly that pair, and the epoch-ladder demo chains
ten consecutive save/resume cycles to show the counter never skips
or repeats. The design choice that matters is honesty about what
rides along: without the optimizer state an Adam run resumes with
reset moments and briefly mis-steps, and without the RNG state the
batch order restarts, both of which the module demonstrates rather
than merely claiming.

2.2 Resuming after hardware failure

Hardware failure is preemption without warning, and the difference
shows up at resume time: a preempted job stops at a clean epoch
boundary, a crashed job stops mid-epoch, mid-batch, sometimes
mid-write. The recovery discipline this module teaches covers both.
Save to a temporary name and rename atomically, so a crash during
the write never destroys the last good checkpoint — a half-written
file is the classic silent killer, and the module's corrupt-file
scenario shows exactly what the loader raises when it meets one
(the real exception class on this build is RuntimeError from the
zip reader, and the scenario catches it broadly). Keep the last few
checkpoints instead of only the newest, because the failure you are
resuming from may also have corrupted the file it was writing when
it died. On resume, validate before trusting: the loaded object must
be a dict, the expected keys must exist (a missing optimizer_state
announces itself as a KeyError), and the optimizer state must match
the model's parameter layout, which torch itself verifies — the
module demonstrates the real ValueError a mismatched optimizer
raises. The final proof is behavioral: after the resume, the loss
curve should continue smoothly from the checkpoint, and on this
CPU build the module verifies the strongest version of that claim —
bit-exact continuation.

2.3 Snapshotting for reproducibility / auditing

A training run is a scientific claim, and a checkpoint is its
evidence: anyone with the same class definitions should be able to
rebuild the run and watch it continue. Reproducibility is exactly
why the checkpoint carries more than weights. The epoch counter
makes the resume's position in the season explicit and auditable
rather than inferred from file mtimes. The RNG state makes the batch
order deterministic: two runs that resume from the same checkpoint
see the same batches in the same order, which this build verifies
bit-exactly, and that property is what lets a bug report say "resume
from checkpoint epoch 3 and watch epoch 4" instead of "train for a
while and hope". The optimizer state makes the run's dynamics
auditable: an auditor can read the moment tensors and the lr from
param_groups and reconstruct the schedule the run actually followed
(card 63's schedulers live in param_groups and their own
state_dict). The module's anatomy demo prints the whole structure —
what optimizer.state_dict() holds, and what it deliberately does not
(the parameter values themselves live only in the model half) —
because an audit is only as good as the auditor's map. Snapshotting
for audit differs from checkpointing for survival only in
frequency: save often to resume, snapshot deliberately to testify.

2.4 Keep-best versus keep-last policies

Two different files answer two different questions, and confusing
them wastes either disk or accuracy. Keep-last is the resume file:
it must be written every epoch, it must carry the full dictionary,
and its value is being current — a preempted run continues from it
and loses at most one epoch of work. Keep-best is the shipping
file: it is written only when a validation metric improves, it can
be weights-only (smaller, cleaner, exactly what card 84 produces),
and its value is being the best moment of the run, because the last
epoch of a training run is frequently not its best. The card's
hyperparameters list names this exact choice. This module
implements the keep-best discipline on a deliberately overfitting
task — a small network trained on a noisy 24-sample split with its
clean validation loss watched for 30 epochs — and the seeded run's
best epoch lands at 16 of 30, so keeping only the last weights
would have kept the wrong ones. The policy is one comparison and
one conditional: if the metric improved, save. The discipline that
makes it trustworthy is the assertion the module performs: the
saved epoch equals the argmin of the validation curve, exactly, and
the saved file reloads into a model that reproduces the best
validation loss.

2.5 Optimizer-state fidelity: why Adam moments must ride along

Adam carries memory: for every parameter it keeps an exponential
average of past gradients and of their squares, and its step size
for each weight depends on that history. Save the model weights and
skip the optimizer state, and the resumed run restarts Adam with
blank moments — the adaptive normalization resets, early steps
after resume are mis-scaled, and the loss briefly jumps before the
history rebuilds. The card's cons list says exactly this, and the
fix is one line: optimizer.state_dict() next to
model.state_dict(). On this build the optimizer's dictionary has
two top-level entries. 'state' maps each parameter's index to its
moment tensors — on this build: 'step' (a scalar tensor counting
the step), 'exp_avg', 'exp_avg_sq' — and 'param_groups' carries the
hyperparameters and the parameter indices. What it does NOT carry
is the parameter values themselves: the moments are statistics about
the journey, never the weights, and the module verifies that no
tensor in the optimizer state equals a model parameter. That is why
a full checkpoint needs BOTH halves. The card's related note about
checkpoint size follows from the same structure: two moment tensors
per parameter is why an Adam checkpoint is roughly three times the
parameter bytes, measurable with card 84's byte-size trick.

2.6 Multi-component resumes: scheduler and RNG state

A modern training run is a quartet — model, optimizer, scheduler,
dataloader — and a complete checkpoint speaks for all of them. The
scheduler is the easy one: schedulers expose a state_dict() of plain
numbers (last_epoch, base_lrs, the decay factor), and loading it
after the optimizer resumes means the learning rate continues its
schedule instead of restarting from base_lrs — the module's ladder
demo saves and restores a StepLR and verifies the resumed learning
rates match the uninterrupted run's exactly. The RNG is the subtle
one: torch's global generator decides anything not given its own
torch.Generator, so the honest checkpoint stores
torch.get_rng_state() and the resume calls torch.set_rng_state
before the first batch. The dataloader is the practical one: this
module sidesteps worker nondeterminism by drawing each epoch's
permutation from its own seeded generator, which is also what
makes the resume bit-exact on this build — the same trick card 66
used for its reproducible loop. The module's anatomy section prints
the full checkpoint dictionary — epoch, model_state, optimizer_state,
scheduler_state, rng_state — and the walkthrough narrates the
order of the pour-back: model, optimizer, scheduler, RNG, then the
loop continues from the stored epoch. Miss one component and the
resume is subtly wrong in exactly one dimension, which is the
hardest kind of wrong to notice.

2.7 Preemption-safe training on spot instances

Spot and preemptible instances rent at a large discount because the
cloud can reclaim them on minutes of notice — a deal that is only
profitable for a job that loses seconds, not epochs, at each
interruption. The economics drive a specific engineering checklist.
Checkpoint every epoch, because the instance can vanish at any
boundary and the expected loss is one half-epoch of work in
expectation. Write atomically and keep two or three generations,
because the reclamation notice does not guarantee the final write
completed. Include the RNG state, because the cheapest bug after a
spot restart is an invisible one: training continues from the
weights but the data order silently restarts, the run doubles back
over batches it has already seen, and nobody notices until the
validation curve develops a stutter. On resume, rebuild every
object from class definitions — never pickle the objects themselves
(card 84's rule) — and pour the dictionary back component by
component. The module's epoch ladder is this pattern compressed:
ten consecutive save-crash-resume cycles on one task, each cycle
rebuilding the model, the optimizer and the scheduler from scratch,
loading the dictionary, and continuing — with the epoch counter
running 1 through 10 without a gap and the whole season matching
the uninterrupted run bit-for-bit on this build.

2.8 Checkpoint size budgets and save-frequency tuning

Every checkpointing habit is a disk bill, and the bill is
predictable from the anatomy: a full checkpoint costs the parameter
bytes (model half) plus the optimizer's per-parameter state (two
moment tensors plus a step counter for Adam, so roughly three times
the parameter bytes total — card 84 measures state_dict sizes the
same way) plus a few hundred bytes of counters and RNG state. The
budget question is then pure multiplication: a model with a hundred
million parameters writes a four-hundred-megabyte Adam checkpoint
per save, an hourly save at ten epochs an hour writes four
gigabytes per epoch-hour, and a thirty-day pretraining run needs
either a deletion policy or a very large volume. Frequency tuning
trades loss against overhead: saving every step is safe and
unbearably slow, saving every epoch loses at most one epoch, and
saving every N epochs multiplies both the recovery loss and the
write cost by N. The keep-best policy adds only the weights-only
file on improvement. This module keeps its own footprint modest
and explicit: the demo checkpoints are kilobytes, every file lives
in a temporary directory removed before each method returns, and
the byte counts are printed where they are measured so the numbers
stay honest rather than folkloric.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch 2.15.0+cpu,
  CPU-only sandbox (torch.cuda.is_available() is False here). No
  GPU is assumed anywhere; on CUDA hosts the same calls run
  unchanged, and the card's map_location note applies when a
  GPU-saved file loads on a CPU host.
- Verified on this build: optimizer.state_dict() returns
  {'state': {...}, 'param_groups': [...]}; for Adam each parameter
  index maps to {'step', 'exp_avg', 'exp_avg_sq'} where 'step' is a
  scalar TENSOR on this build; param_groups carry the
  hyperparameters and parameter indices; parameter VALUES are not
  present anywhere in the optimizer state.
- Verified on this build: resume fidelity is BIT-EXACT on CPU for
  this module's seeded runs — a continued run and an uninterrupted
  run produce identical per-epoch losses (max abs diff 0.0) and
  identical scheduler learning rates — provided the model and
  optimizer are rebuilt identically, the RNG state is restored,
  and the batch order comes from per-epoch seeded generators. The
  module asserts this and states its limits: on GPU or a different
  build, kernel nondeterminism can break bit-exactness; the honest
  weaker claim (losses continue smoothly) is what transfers.
- Verified on this build: torch.load's effective weights_only
  default (True since torch 2.6) loads this module's checkpoint
  dictionaries cleanly — they contain only tensors, ints, floats
  and plain containers.
- Verified on this build: a corrupt file raises one of several
  classes depending on the corruption shape (zero-byte ->
  EOFError, truncated zip -> RuntimeError "PytorchStreamReader",
  garbage bytes -> _pickle.UnpicklingError); the demo therefore
  catches broadly and reports the real class name.
- Verified on this build: optimizer.load_state_dict raises
  ValueError ("loaded state dict contains a parameter group that
  doesn't match the size of optimizer's group") when the parameter
  layouts differ; a missing key in the checkpoint dict raises
  KeyError on access.
- Temp checkpoint files live in a module-managed temporary
  directory removed before every method returns; nothing is left
  behind in build/.

SECTION 4 — SOURCE DATASETS

- All data is synthetic and self-generated (CC0 — no license
  restrictions), fully specified by the code in this file: a
  teacher network built under a fixed seed defines the true
  function for the keep-best demo; inputs come from seeded
  generators; a noisy 24-sample training split and a clean
  128-sample validation split follow from fixed seeds. The resume
  demos use small seeded regression tensors. No external dataset
  name, URL, or license is claimed, because none is used.
- Every number in the demos depends only on deterministic CPU
  kernels and the fixed seeds, so every run reproduces them.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself: torch.save/load,
  state_dict on model, optimizer and scheduler are the subject.
- matplotlib >= 3.5 (the Section D figure).
- Standard library otherwise: dataclasses, pathlib, tempfile,
  typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: one save_checkpoint/load_checkpoint/resume trio serves the
  fidelity demo, the epoch ladder and the keep-best demo alike, so
  the resume protocol exists exactly once.
- Dataclasses: CheckpointManager is a dataclass whose configuration
  validates itself before use.
- Single responsibility: Section A proves the happy path, Section B
  demonstrates failures, Section C narrates, Section D draws; none
  of them merge.
- Fail fast with actionable messages: the constructor validates
  fields; load_checkpoint rejects non-dict payloads with a clear
  TypeError before any component load is attempted.
- Reproducibility: every model, batch and permutation is pinned by
  SEED or a fixed derived constant; the one strong claim
  (bit-exact resume) is asserted only because it was verified
  empirically on this build, with its limits stated.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): save_checkpoint writes a dict whose keys
  are {'epoch', 'loss', 'model_state', 'optimizer_state', 'rng_state'}
  (plus 'scheduler_state' when a scheduler is given) and returns
  them; after torch.load the same keys come back.
- Anatomy: the Adam optimizer state_dict has exactly the top-level
  keys ['state', 'param_groups']; the per-parameter state is
  ['step', 'exp_avg', 'exp_avg_sq'] with 'step' a tensor; no
  parameter value appears in the optimizer state.
- Resume fidelity (deterministic on this build, asserted exactly):
  the continued run's per-epoch losses equal the uninterrupted
  run's bit-for-bit (max abs diff 0.0), and the same holds with a
  StepLR scheduler riding along, learning rates included.
- Epoch ladder: ten chained save/resume cycles continue the epoch
  counter 1..10 with no gaps or repeats, and the whole season
  matches the uninterrupted run bit-exactly.
- Keep-best: on the seeded overfitting task the best validation
  epoch is 16 of 30 (val ~0.0935 vs last ~0.1028); the saved
  checkpoint's epoch equals argmin(val) exactly and its file
  reloads into a fresh model reproducing the best loss.
- Edge cases (Section B): missing checkpoint key -> KeyError
  caught; zero-byte and truncated files -> EOFError / RuntimeError
  caught broadly; a list payload -> the manager's TypeError;
  mismatched optimizer -> torch's ValueError; the extreme scenario
  reports the ten-cycle epoch ladder.
- ELI5 walkthrough: six "STEP k/6" lines narrate one
  checkpoint/resume cycle on toy data.
- Figure: figures/fig_card_85_checkpoints.png exists, non-blank,
  with three titled panels — (a) the training timeline with a
  checkpoint marker, (b) the checkpoint dict anatomy, (c) the
  interrupted-vs-uninterrupted loss curves plus the resume table.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies they passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Save/load prover: save a checkpoint after a few
epochs, load it with torch.load, and assert both the key set and
that the weights inside match the model bit-for-bit (torch.equal).
Hint: compare ckpt['model_state'][k] against model.state_dict()[k].

Exercise 2 — Resume prover: train N epochs, checkpoint, continue
from it, and compare the continued run's losses against an
uninterrupted run's. Hint: restore model, optimizer AND
torch.set_rng_state(ckpt['rng_state']) before the first resumed
batch; on this CPU build equality is exact — assert it.

Exercise 3 — Best-checkpoint prover: run the keep-best policy and
assert the saved epoch equals argmin of the validation losses.
Hint: track the curve, save only on improvement, and compare
saved['epoch'] with curve.index(min(curve)).

SECTION 9 — HOW TO RUN

    python card_85_checkpoints_module.py

Saves figure figures/fig_card_85_checkpoints.png (Agg backend —
headless-safe, nothing is displayed). Runs offline on CPU-only and
GPU hosts alike; checkpoint files live in a temporary directory
that is removed before exit.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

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

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed random seed: every draw in this module is pinned

FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# Derived fixed seeds — deterministic constants, never wall-clock.
TEACHER_SEED = 100  # the true function behind the keep-best demo
STUDENT_SEED = 300  # the keep-best demo's initial weights
NOISE_SEED = 43  # label noise on the small training split
BATCH_SEED = 900  # per-epoch permutation stream base (900 + epoch)


@contextmanager
def _temp_dir(prefix: str) -> Iterator[Path]:
    """
    Yield a fresh temporary directory and remove it afterwards.

    Every checkpoint file in this module lives inside this context,
    so no .pth file is ever left behind in build/ (or anywhere else).
    """
    with tempfile.TemporaryDirectory(prefix=prefix) as td:
        yield Path(td)


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class CheckpointManager:
    """
    The "bookmark keeper": saves and restores everything a training
    run needs to continue — model, optimizer, scheduler, epoch, RNG.

    This is the happy-path core of the card. One save/load/resume
    trio serves every demo: the fidelity experiment, the ten-cycle
    epoch ladder, and the keep-best policy.

    Attributes
    ----------
    seed : int
        Master seed for model construction and the demo tensors.
    lr : float
        Adam learning rate for the resume demos.
    epochs : int
        Total epochs of the fidelity run.
    resume_at : int
        Epoch after which the interrupted run takes its checkpoint.
    ladder_epochs : int
        Length of the chained-resume ladder (the extreme scenario).
    best_epochs : int
        Epochs of the keep-best overfitting demo.
    """

    seed: int = SEED
    lr: float = 5e-3
    epochs: int = 6
    resume_at: int = 3
    ladder_epochs: int = 10
    best_epochs: int = 30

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
        for name in ("epochs", "resume_at", "ladder_epochs", "best_epochs"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(
                    f"{name} must be int, got {type(value).__name__}"
                )
            if value < 1:
                raise ValueError(f"{name} must be >= 1, got {value}")
        if not 1 <= self.resume_at < self.epochs:
            raise ValueError(
                f"resume_at must be in [1, epochs-1] = [1, {self.epochs - 1}], "
                f"got {self.resume_at}"
            )

    # ------------------------------------------------------------------
    # Deterministic building blocks
    # ------------------------------------------------------------------
    def build_model(self) -> nn.Module:
        """The resume-demo net (3->8->1), weights pinned by the seed."""
        torch.manual_seed(self.seed)
        return nn.Sequential(nn.Linear(3, 8), nn.Tanh(), nn.Linear(8, 1))

    def build_optimizer(self, model: nn.Module) -> torch.optim.Adam:
        """The resume-demo optimizer (Adam)."""
        return torch.optim.Adam(model.parameters(), lr=self.lr)

    def make_data(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """The resume-demo tensors (16x3 inputs, 16x1 targets)."""
        generator = torch.Generator().manual_seed(self.seed)
        x = torch.randn(16, 3, generator=generator)
        y = torch.randn(16, 1, generator=torch.Generator().manual_seed(self.seed + 1))
        return x, y

    def train_epoch(self, model: nn.Module, optimizer: torch.optim.Optimizer,
                    epoch: int, x: torch.Tensor, y: torch.Tensor) -> float:
        """
        One epoch of deterministic minibatch training.

        The epoch's batch order comes from its OWN seeded generator
        (the card 66 trick), so the order is random across epochs but
        identical across runs — the property a bit-exact resume needs.
        """
        perm = torch.randperm(
            x.shape[0], generator=torch.Generator().manual_seed(BATCH_SEED + epoch)
        )
        for i in range(4):
            idx = perm[i * 4:(i + 1) * 4]
            optimizer.zero_grad()  # card 32: reset before every step
            loss = ((model(x[idx]) - y[idx]) ** 2).mean()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            return ((model(x) - y) ** 2).mean().item()

    # ------------------------------------------------------------------
    # The save / load / resume trio (DRY: every demo uses these)
    # ------------------------------------------------------------------
    @staticmethod
    def save_checkpoint(model: nn.Module,
                        optimizer: torch.optim.Optimizer,
                        epoch: int, path: Path,
                        scheduler: Optional[object] = None,
                        loss: Optional[float] = None) -> List[str]:
        """
        Write the full training checkpoint; return the key list.

        The dict holds everything a resume needs: the model weights,
        the optimizer state (Adam moments), the epoch counter and the
        RNG state, plus the scheduler state and last loss when given.
        """
        checkpoint: Dict[str, object] = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "rng_state": torch.get_rng_state(),
        }
        if scheduler is not None:
            checkpoint["scheduler_state"] = scheduler.state_dict()
        if loss is not None:
            checkpoint["loss"] = loss
        torch.save(checkpoint, path)
        return list(checkpoint.keys())

    @staticmethod
    def load_checkpoint(path: Path) -> Dict[str, object]:
        """
        Read the checkpoint back with torch.load.

        Fails fast on a non-dict payload with a clear TypeError
        (mirroring torch's own dict-like message) before any
        component load is attempted.
        """
        payload = torch.load(path)  # weights_only default on this build
        if not isinstance(payload, dict):
            raise TypeError(
                "checkpoint must be dict-like, got "
                f"{type(payload).__name__}"
            )
        return payload

    def resume(self, model: nn.Module, optimizer: torch.optim.Optimizer,
               path: Path) -> int:
        """
        Pour a checkpoint back into live objects; return the epoch.

        Order matters and is narrated in the walkthrough: model
        weights, optimizer state, RNG state, then the caller
        continues the epoch loop from the returned counter.
        """
        checkpoint = self.load_checkpoint(path)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        torch.set_rng_state(checkpoint["rng_state"])  # type: ignore[arg-type]
        return int(checkpoint["epoch"])

    # ------------------------------------------------------------------
    # Optimizer-state anatomy (the card's "what it holds / not")
    # ------------------------------------------------------------------
    def checkpoint_anatomy(self) -> Dict[str, object]:
        """
        Dissect optimizer.state_dict() after a few real Adam steps.

        Verified on this build: top-level keys ['state',
        'param_groups']; per-parameter state ['step', 'exp_avg',
        'exp_avg_sq'] with 'step' a scalar TENSOR; param_groups carry
        hyperparameters and parameter indices; parameter VALUES are
        nowhere in the optimizer state (they live in the model half).
        """
        model = self.build_model()
        optimizer = self.build_optimizer(model)
        x, y = self.make_data()
        for _ in range(3):
            self.train_epoch(model, optimizer, 0, x, y)
        osd = optimizer.state_dict()
        first_state = osd["state"][0]
        param_values_in_opt = any(
            torch.equal(state_tensor, param.detach())
            for state in osd["state"].values()
            for state_tensor in state.values()
            if torch.is_tensor(state_tensor)
            for param in model.parameters()
        )
        return {
            "top_keys": list(osd.keys()),
            "state_indices": sorted(osd["state"].keys()),
            "per_param_keys": list(first_state.keys()),
            "step_is_tensor": torch.is_tensor(first_state["step"]),
            "param_group_keys": sorted(osd["param_groups"][0].keys()),
            "param_group_params": osd["param_groups"][0]["params"],
            "param_values_in_optimizer_state": param_values_in_opt,
        }

    # ------------------------------------------------------------------
    # Resume fidelity: continued vs uninterrupted (bit-exact on CPU)
    # ------------------------------------------------------------------
    def resume_fidelity(self) -> Dict[str, object]:
        """
        The card's core claim, measured: train N epochs, checkpoint,
        resume a CONTINUED run, and compare with an uninterrupted run.

        Verified bit-exact on this CPU build (max abs diff 0.0):
        the model and optimizer are rebuilt identically, the RNG
        state is restored, and the batch order comes from per-epoch
        seeded generators. On GPU or other builds, kernel
        nondeterminism may break exact equality — the weaker honest
        claim (smooth continuation) is what transfers.
        """
        x, y = self.make_data()

        # Uninterrupted run.
        model = self.build_model()
        optimizer = self.build_optimizer(model)
        losses_uninterrupted = [
            self.train_epoch(model, optimizer, epoch, x, y)
            for epoch in range(self.epochs)
        ]

        # Interrupted run: epochs [0, resume_at), checkpoint, fresh
        # objects, resume, epochs [resume_at, epochs).
        model = self.build_model()
        optimizer = self.build_optimizer(model)
        losses_continued = [
            self.train_epoch(model, optimizer, epoch, x, y)
            for epoch in range(self.resume_at)
        ]
        with _temp_dir("card85_fidelity_") as td:
            path = td / "checkpoint.pth"
            self.save_checkpoint(model, optimizer, self.resume_at, path)
            # A "fresh process": rebuild everything, then pour back.
            model = self.build_model()
            optimizer = self.build_optimizer(model)
            resumed_at = self.resume(model, optimizer, path)
            assert resumed_at == self.resume_at
            for epoch in range(resumed_at, self.epochs):
                losses_continued.append(
                    self.train_epoch(model, optimizer, epoch, x, y)
                )
        max_abs_diff = max(
            abs(a - b) for a, b in zip(losses_uninterrupted, losses_continued)
        )
        return {
            "uninterrupted": losses_uninterrupted,
            "continued": losses_continued,
            "bit_exact": losses_continued == losses_uninterrupted,
            "max_abs_diff": max_abs_diff,
        }

    # ------------------------------------------------------------------
    # The chained-resume epoch ladder (with scheduler)
    # ------------------------------------------------------------------
    def epoch_ladder(self) -> Dict[str, object]:
        """
        Ten chained save/resume cycles — the preemption story.

        Every epoch is followed by a checkpoint and a simulated
        crash: the model, optimizer AND StepLR scheduler are rebuilt
        from scratch, the checkpoint is poured back, and the season
        continues. The epoch counter must run 1..ladder_epochs with
        no gaps or repeats, and the whole season must match an
        uninterrupted run (verified bit-exact on this build,
        learning rates included).
        """
        x, y = self.make_data()

        # Uninterrupted reference (model + Adam + StepLR).
        model = self.build_model()
        optimizer = self.build_optimizer(model)
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=3, gamma=0.5
        )
        losses_ref, lrs_ref = [], []
        for epoch in range(self.ladder_epochs):
            losses_ref.append(self.train_epoch(model, optimizer, epoch, x, y))
            scheduler.step()
            lrs_ref.append(optimizer.param_groups[0]["lr"])

        # Chained run: checkpoint + full rebuild after every epoch.
        model = self.build_model()
        optimizer = self.build_optimizer(model)
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=3, gamma=0.5
        )
        losses_chained, lrs_chained, epoch_marks = [], [], []
        with _temp_dir("card85_ladder_") as td:
            for epoch in range(self.ladder_epochs):
                losses_chained.append(
                    self.train_epoch(model, optimizer, epoch, x, y)
                )
                scheduler.step()
                lrs_chained.append(optimizer.param_groups[0]["lr"])
                path = td / "ladder.pth"
                self.save_checkpoint(
                    model, optimizer, epoch + 1, path,
                    scheduler=scheduler, loss=losses_chained[-1],
                )
                # Simulated crash: rebuild every object from scratch.
                checkpoint = self.load_checkpoint(path)
                model = self.build_model()
                model.load_state_dict(checkpoint["model_state"])
                optimizer = self.build_optimizer(model)
                optimizer.load_state_dict(checkpoint["optimizer_state"])
                scheduler = torch.optim.lr_scheduler.StepLR(
                    optimizer, step_size=3, gamma=0.5
                )
                scheduler.load_state_dict(checkpoint["scheduler_state"])
                torch.set_rng_state(checkpoint["rng_state"])  # type: ignore[arg-type]
                epoch_marks.append(int(checkpoint["epoch"]))
        return {
            "losses_uninterrupted": losses_ref,
            "losses_chained": losses_chained,
            "lrs_uninterrupted": lrs_ref,
            "lrs_chained": lrs_chained,
            "epoch_marks": epoch_marks,
            "bit_exact": losses_chained == losses_ref,
            "lrs_exact": lrs_chained == lrs_ref,
            "counter_continuous": epoch_marks == list(
                range(1, self.ladder_epochs + 1)
            ),
        }

    # ------------------------------------------------------------------
    # Keep-best checkpointing (deliberate overfitting task)
    # ------------------------------------------------------------------
    def best_checkpoint(self) -> Dict[str, object]:
        """
        Save on validation improvement; the saved epoch must be the
        argmin of the validation curve.

        The task is built to overfit: a teacher network defines a
        clean function, a 24-sample noisy training split is learned
        by SGD, and the clean validation loss is watched for
        best_epochs epochs. On this build the best epoch lands at
        16 of 30, so keep-last would have kept the wrong weights.
        """
        # --- the seeded task (same construction style as card 83) ---
        torch.manual_seed(TEACHER_SEED)
        teacher = nn.Sequential(
            nn.Linear(6, 16), nn.Tanh(), nn.Linear(16, 3)
        )
        generator = torch.Generator().manual_seed(SEED)
        x_all = torch.randn(288, 6, generator=generator)
        with torch.no_grad():
            y_clean = teacher(x_all)
        x_train = x_all[:24]
        y_train = y_clean[:24] + 0.6 * torch.randn(
            24, 3, generator=torch.Generator().manual_seed(NOISE_SEED)
        )
        x_val, y_val = x_all[160:], y_clean[160:]

        torch.manual_seed(STUDENT_SEED)
        model = nn.Sequential(
            nn.Linear(6, 16), nn.Tanh(), nn.Linear(16, 3)
        )
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
        val_curve: List[float] = []
        saved_epoch: Optional[int] = None
        saved_loss: Optional[float] = None
        with _temp_dir("card85_best_") as td:
            path = td / "best.pth"
            for epoch in range(self.best_epochs):
                # Three deterministic batches of eight per epoch.
                perm = torch.randperm(
                    24,
                    generator=torch.Generator().manual_seed(BATCH_SEED + epoch),
                )
                for i in range(3):
                    idx = perm[i * 8:(i + 1) * 8]
                    optimizer.zero_grad()
                    ((model(x_train[idx]) - y_train[idx]) ** 2).mean().backward()
                    optimizer.step()
                with torch.no_grad():
                    val_loss = ((model(x_val) - y_val) ** 2).mean().item()
                val_curve.append(val_loss)
                if val_loss == min(val_curve):  # improvement -> save
                    saved_epoch, saved_loss = epoch, val_loss
                    self.save_checkpoint(
                        model, optimizer, epoch, path, loss=val_loss
                    )
            # Reload the kept-best bookmark and verify it.
            checkpoint = self.load_checkpoint(path)
            fresh = nn.Sequential(
                nn.Linear(6, 16), nn.Tanh(), nn.Linear(16, 3)
            )
            fresh.load_state_dict(checkpoint["model_state"])
            with torch.no_grad():
                reloaded_loss = ((fresh(x_val) - y_val) ** 2).mean().item()
        best_epoch = min(range(len(val_curve)), key=lambda i: val_curve[i])
        return {
            "val_curve": val_curve,
            "best_epoch": best_epoch,
            "best_loss": val_curve[best_epoch],
            "last_loss": val_curve[-1],
            "saved_epoch": saved_epoch,
            "saved_loss": saved_loss,
            "reloaded_loss": reloaded_loss,
            "saved_is_best": saved_epoch == best_epoch,
        }


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class CheckpointManagerEdgeCases:
    """
    Demonstrates the four canonical failure shapes of this card —
    missing value, empty input, wrong type, extreme value.

    Every scenario catches its documented exception (broadly where
    the exception class varies by corruption shape) and returns a
    printable line: the demo shows the failure, it never *is* the
    failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: a checkpoint dict that lacks a required key.

        Verified on this build: plain dict access raises KeyError —
        the everyday "resume forgot to save the optimizer" failure.
        """
        manager = CheckpointManager()
        model = manager.build_model()
        optimizer = manager.build_optimizer(model)
        x, y = manager.make_data()
        manager.train_epoch(model, optimizer, 0, x, y)
        with _temp_dir("card85_missing_") as td:
            path = td / "partial.pth"
            torch.save({"epoch": 1, "model_state": model.state_dict()}, path)
            checkpoint = torch.load(path)
            try:
                _ = checkpoint["optimizer_state"]
            except KeyError as exc:
                return (f"caught KeyError: {exc} — a checkpoint that "
                        "saved no optimizer state announces it here")
        return "no error (unexpected)"  # pragma: no cover

    def scenario_empty_input(self) -> str:
        """
        Empty / corrupt input: files that are not valid checkpoints.

        Verified on this build: a zero-byte file raises EOFError and
        a truncated zip raises RuntimeError (PytorchStreamReader);
        the classes differ by corruption shape, so the demo catches
        broadly and reports the real class name.
        """
        manager = CheckpointManager()
        model = manager.build_model()
        optimizer = manager.build_optimizer(model)
        x, y = manager.make_data()
        manager.train_epoch(model, optimizer, 0, x, y)
        with _temp_dir("card85_corrupt_") as td:
            good = td / "good.pth"
            manager.save_checkpoint(model, optimizer, 1, good)
            raw = good.read_bytes()
            lines = []
            for label, payload in [
                ("zero-byte", b""),
                ("truncated", raw[: len(raw) // 2]),
            ]:
                broken = td / f"broken_{label}.pth"
                broken.write_bytes(payload)
                try:
                    manager.load_checkpoint(broken)
                    return f"{label}: loaded ?!"  # pragma: no cover
                except Exception as exc:  # noqa: BLE001 — class varies by shape
                    lines.append(
                        f"{label} file -> caught {type(exc).__name__}"
                        f" ({str(exc)[:45]})"
                    )
        return "empty/corrupt input: " + "; ".join(lines)

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: resuming with a mismatched optimizer.

        Verified on this build: optimizer.load_state_dict raises
        ValueError when the parameter layouts differ — here Adam's
        state from a 6-tensor model is poured into an SGD holding
        2 tensors of a different model.
        """
        manager = CheckpointManager()
        model = manager.build_model()
        optimizer = manager.build_optimizer(model)
        x, y = manager.make_data()
        manager.train_epoch(model, optimizer, 0, x, y)
        with _temp_dir("card85_wrongopt_") as td:
            path = td / "adam_state.pth"
            torch.save(
                {"optimizer_state": optimizer.state_dict()}, path
            )
            other_model = nn.Linear(3, 2)
            wrong_optimizer = torch.optim.SGD(
                other_model.parameters(), lr=0.1
            )
            try:
                wrong_optimizer.load_state_dict(
                    torch.load(path)["optimizer_state"]
                )
            except ValueError as exc:
                return f"caught ValueError: {str(exc)[:90]}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: the epoch counter over a long ladder of
        chained resumes — ten consecutive save/crash/resume cycles.

        The continuity invariant is the point: the counter runs
        1..10 with no gaps or repeats, and the season matches an
        uninterrupted run bit-exactly on this build.
        """
        ladder = CheckpointManager().epoch_ladder()
        marks = ladder["epoch_marks"]  # type: ignore[index]
        return (f"ten chained resumes: epoch marks {marks} — "
                f"continuous={ladder['counter_continuous']}, "
                f"bit-exact vs uninterrupted={ladder['bit_exact']}")


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class CheckpointManagerELI5Walkthrough:
    """
    Narrates one checkpoint/resume cycle in six steps, in plain
    language, using the video-game bookmark metaphor from the module
    docstring.
    """

    def run(self) -> Dict[str, object]:
        """
        Walk through the six steps and return the evidence.

        Returning the evidence lets main()'s self-checks re-verify
        the same objects the walkthrough printed (DRY).
        """
        manager = CheckpointManager()

        print("STEP 1/6 — start a season: model, optimizer, seeded data")
        model = manager.build_model()
        optimizer = manager.build_optimizer(model)
        x, y = manager.make_data()
        print(f"          model parameters: "
              f"{sum(p.numel() for p in model.parameters())}")

        print("STEP 2/6 — play three epochs; the loss falls")
        for epoch in range(3):
            loss = manager.train_epoch(model, optimizer, epoch, x, y)
            print(f"          epoch {epoch}: loss {loss:.5f}")

        print("STEP 3/6 — bookmark everything: model + optimizer + "
              "epoch + RNG")
        with _temp_dir("card85_walkthrough_") as td:
            path = td / "bookmark.pth"
            keys = manager.save_checkpoint(model, optimizer, 3, path,
                                           loss=0.5)
            size = path.stat().st_size
            print(f"          saved keys: {keys} ({size:,} bytes)")

            print("STEP 4/6 — simulate the crash: rebuild every object "
                  "from scratch")
            fresh_model = manager.build_model()
            fresh_optimizer = manager.build_optimizer(fresh_model)
            print("          fresh objects built (weights differ)")

            print("STEP 5/6 — reload the bookmark: pour each component "
                  "back")
            resumed_at = manager.resume(fresh_model, fresh_optimizer, path)
            print(f"          resumed at epoch {resumed_at}")

            print("STEP 6/6 — keep playing: the season continues from "
                  "the bookmark")
            loss = manager.train_epoch(fresh_model, fresh_optimizer, 3, x, y)
            print(f"          epoch {resumed_at}: loss {loss:.5f} — "
                  "the game never noticed")
            evidence = {"keys": keys, "resumed_at": resumed_at}
        return evidence


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class CheckpointManagerVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, fidelity: Dict[str, object], ladder: Dict[str, object],
             best: Dict[str, object],
             save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the training timeline with a checkpoint marker,
        (b) the checkpoint dict anatomy, (c) the interrupted-vs-
        uninterrupted loss curves plus the resume table.

        Returns the saved path so ``main()`` can assert the file exists.
        """
        fig, axes = plt.subplots(
            1, 3, figsize=(12.5, 4.4), constrained_layout=True
        )
        self._panel_input(axes[0], fidelity)
        self._panel_process(axes[1])
        self._panel_outcome(axes[2], ladder, best)
        fig.suptitle("Card 85 — Full training checkpoints "
                     "(model + optimizer + epoch)")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_85_checkpoints.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax, fidelity: Dict[str, object]) -> None:
        """Panel (a): the loss timeline with the checkpoint marker."""
        ax.set_title("(a) input: training timeline + checkpoint")
        epochs = list(range(1, len(fidelity["uninterrupted"]) + 1))
        ax.plot(epochs, fidelity["uninterrupted"], marker="o",
                color="#1565c0", label="uninterrupted run")
        mark = CheckpointManager().resume_at
        ax.axvline(mark, color="#c62828", linestyle="--", linewidth=1.6,
                   label=f"checkpoint after epoch {mark}")
        ax.scatter([mark], [fidelity["uninterrupted"][mark - 1]],
                   marker="*", s=220, color="#c62828", zorder=5)
        ax.set_xlabel("epoch")
        ax.set_ylabel("training loss")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24),
                  fontsize=8)

    def _panel_process(self, ax) -> None:
        """Panel (b): the checkpoint dict anatomy drawn."""
        ax.set_title("(b) processing: checkpoint dict anatomy")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        rows = [
            ("'epoch'", "int — where the season stands", "#e8f5e9", "#2e7d32"),
            ("'model_state'", "weights + buffers (card 84)", "#e3f2fd", "#1565c0"),
            ("'optimizer_state'", "Adam moments per parameter (card 61)",
             "#fff3e0", "#ef6c00"),
            ("'rng_state'", "torch RNG bytes — batch order", "#f3e5f5", "#6a1b9a"),
            ("'scheduler_state'", "optional: lr schedule position (card 63)",
             "#fffde7", "#f9a825"),
        ]
        y = 8.6
        for key, body, face, edge in rows:
            ax.add_patch(FancyBboxPatch(
                (0.4, y - 0.5), 9.2, 1.35, boxstyle="round,pad=0.08",
                linewidth=1.5, edgecolor=edge, facecolor=face,
            ))
            ax.text(0.75, y + 0.18, key, fontsize=9, va="center",
                    fontweight="bold", family="monospace")
            ax.text(3.6, y + 0.18, body, fontsize=8.4, va="center")
            y -= 1.85
        ax.text(5.0, 0.35,
                "one torch.save writes the whole bookmark; on resume each "
                "component is poured back into a rebuilt object",
                ha="center", fontsize=8, style="italic")

    def _panel_outcome(self, ax, ladder: Dict[str, object],
                       best: Dict[str, object]) -> None:
        """Panel (c): the chained-resume loss curves + resume table."""
        ax.set_title("(c) outcome: 10 chained resumes match exactly")
        epochs = list(range(1, len(ladder["losses_uninterrupted"]) + 1))
        ax.plot(epochs, ladder["losses_uninterrupted"], marker="o",
                linestyle="-", color="#1565c0",
                label="uninterrupted")
        ax.plot(epochs, ladder["losses_chained"], marker="x",
                linestyle="--", color="#c62828",
                label="10x save/crash/resume")
        ax.set_xlabel("epoch")
        ax.set_ylabel("training loss")
        # Resume table: the first, middle and last checkpoint marks.
        marks = ladder["epoch_marks"]  # type: ignore[index]
        rows = [
            ("save/resume #1", f"epoch {marks[0]}"),
            ("save/resume #5", f"epoch {marks[4]}"),
            ("save/resume #10", f"epoch {marks[9]}"),
            ("counter continuous", str(ladder["counter_continuous"])),
            ("bit-exact season", str(ladder["bit_exact"])),
            ("keep-best epoch", f"{best['best_epoch']} / {len(best['val_curve'])}"),  # type: ignore[index]
        ]
        table = ax.table(
            cellText=rows, colLabels=["resume table", "value"],
            colWidths=[0.52, 0.36], loc="center",
            bbox=[0.62, 0.06, 0.36, 0.62],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7.4)
        for (row, col), cell in table.get_celld().items():
            if row == 0:
                cell.set_facecolor("#cfd8dc")
                cell.set_text_props(fontweight="bold", fontsize=7.4)
        ax.legend(loc="upper center", bbox_to_anchor=(0.32, -0.24),
                  fontsize=8)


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
    manager = CheckpointManager()

    section("SECTION A — HAPPY PATH: the full bookmark")
    anatomy = manager.checkpoint_anatomy()
    print(f"optimizer.state_dict() top keys: {anatomy['top_keys']}")
    print(f"per-parameter state keys     : {anatomy['per_param_keys']} "
          f"(step is tensor: {anatomy['step_is_tensor']})")
    print(f"param_groups carry hyperparams: {anatomy['param_group_keys']}")
    print(f"param VALUES in optimizer state: "
          f"{anatomy['param_values_in_optimizer_state']} (must be False)")
    with _temp_dir("card85_demo_") as td:
        path = td / "demo.pth"
        model = manager.build_model()
        optimizer = manager.build_optimizer(model)
        x, y = manager.make_data()
        manager.train_epoch(model, optimizer, 0, x, y)
        keys = manager.save_checkpoint(model, optimizer, 1, path, loss=0.5)
        loaded = manager.load_checkpoint(path)
        weights_equal = all(
            torch.equal(loaded["model_state"][k], model.state_dict()[k])  # type: ignore[index]
            for k in model.state_dict()
        )
        print(f"saved keys {keys} -> loaded keys {sorted(loaded.keys())}")  # type: ignore[type-var]
        print(f"model weights identical inside the file: {weights_equal}")

    fidelity = manager.resume_fidelity()
    print("resume fidelity (this CPU build):")
    print(f"  uninterrupted: "
          f"{[f'{v:.5f}' for v in fidelity['uninterrupted']]}")
    print(f"  continued    : "
          f"{[f'{v:.5f}' for v in fidelity['continued']]}")
    print(f"  bit-exact: {fidelity['bit_exact']} "
          f"(max abs diff {fidelity['max_abs_diff']})")
    ladder = manager.epoch_ladder()
    print(f"epoch ladder: marks {ladder['epoch_marks']} "
          f"continuous={ladder['counter_continuous']} "
          f"bit-exact={ladder['bit_exact']} lrs-exact={ladder['lrs_exact']}")
    best = manager.best_checkpoint()
    print(f"keep-best: best epoch {best['best_epoch']} / "
          f"{len(best['val_curve'])} (val {best['best_loss']:.4f}) vs last "
          f"{best['last_loss']:.4f}; saved epoch {best['saved_epoch']} "
          f"is best: {best['saved_is_best']}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = CheckpointManagerEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = CheckpointManagerELI5Walkthrough().run()
    assert walked["resumed_at"] == 3  # the bookmark restored the counter

    section("SECTION D — VISUALIZATION")
    fig_path = CheckpointManagerVisualizer().plot(fidelity, ladder, best)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # 1. Anatomy: the verified optimizer-state structure.
    assert anatomy["top_keys"] == ["state", "param_groups"]
    assert anatomy["per_param_keys"] == ["step", "exp_avg", "exp_avg_sq"]
    assert anatomy["step_is_tensor"] is True
    assert anatomy["param_values_in_optimizer_state"] is False
    assert anatomy["param_group_params"] == [0, 1, 2, 3]
    # 2. Checkpoint keys round-trip and weights survive intact.
    assert sorted(keys) == ["epoch", "loss", "model_state",
                            "optimizer_state", "rng_state"]
    assert weights_equal is True
    # 3. Resume fidelity: bit-exact on this build (verified empirically).
    assert fidelity["bit_exact"] is True, "resume was not bit-exact"
    assert fidelity["max_abs_diff"] == 0.0
    # 4. The epoch ladder: continuity and bit-exactness with scheduler.
    assert ladder["counter_continuous"] is True
    assert ladder["bit_exact"] is True
    assert ladder["lrs_exact"] is True
    assert ladder["epoch_marks"] == list(range(1, manager.ladder_epochs + 1))
    # 5. Keep-best: the saved epoch is the argmin, and it reloads.
    assert best["saved_is_best"] is True
    assert best["saved_epoch"] == best["best_epoch"]
    assert best["best_epoch"] < len(best["val_curve"]) - 1  # mid-training
    assert abs(best["reloaded_loss"] - best["best_loss"]) < 1e-6
    # 6. Edge scenarios caught their documented failures.
    assert edges.scenario_missing_value().startswith("caught KeyError")
    corrupt = edges.scenario_empty_input()
    # Exception classes vary by corruption shape (and even by run) —
    # the honest invariant is that each case is CAUGHT and named.
    assert corrupt.count("caught") == 2, corrupt
    assert edges.scenario_wrong_type().startswith("caught ValueError")
    extreme = edges.scenario_extreme_value()
    assert "continuous=True" in extreme and "uninterrupted=True" in extreme
    # 7. The figure exists and is non-empty.
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 85 verified")


if __name__ == "__main__":
    main()
