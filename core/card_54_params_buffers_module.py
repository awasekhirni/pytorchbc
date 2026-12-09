"""
====================================================================
 Module Card 54 — Inspecting model parameters and named buffers
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

The card's own picture is a car hood: open it and read the parts
list. Parameters are the tunable bits — the screws the optimizer
turns, each with a name, a shape and a requires_grad flag. Buffers
are the fixed extras that travel with the model anyway, like
BatchNorm's running statistics — written by forward passes, saved
into checkpoints, but never handed to the optimizer. This module
opens one small hood and produces the full parts list two ways:
named_parameters() for the screws, named_buffers() for the extras,
and state_dict() for everything a checkpoint file keeps. It then
freezes screws on purpose to watch their .grad stay empty, ties one
screw under two names to catch the deduplication rule, and proves
which buffers a saved file keeps and which it forgets.

SECTION 2 — USE CASES

2.1 Building optimizer parameter groups and weight-decay filters

Every optimizer constructor in PyTorch takes parameter groups, and
every parameter group is built from a walk: the classic weight-decay
exclusion pattern passes one filtered group with weight_decay=0.0
alongside the default group, and the filter is a loop over
named_parameters(). The card's own note sharpens that filter: select
by param.ndim <= 1 — biases and normalization scales are
one-dimensional — rather than by name substring matching, because
names are brittle; a layer renamed from fc1 to encoder silently
changes which tensors the filter catches, while a shape never lies
about what the tensor is. This module builds the walk that feeds that
pattern: named_parameters() yields (name, Parameter) pairs, and the
inventory table it prints — name, shape, numel, requires_grad — is
exactly the list an engineer reads before writing the groups. The
deduplication flag matters here too, and the card is explicit: keep
remove_duplicate=True (the default) so tied weights shared under two
names are not handed to the optimizer twice, which would double their
updates; the tied-weight demo below shows the two counts this build
really produces, one name versus two for a single shared tensor. The
same walk answers the budgeting question that precedes every run:
how many trainable values are there, a single sum over numel.
Getting the groups wrong is silent — the run trains happily, just
not the model you meant.

2.2 Debugging shapes, dtypes, and which tensors require grad

When a model misbehaves, the first diagnostic is a parts list, and
this card's walks produce it. named_parameters() reports each
parameter's qualified name and shape, so the classic shape-mismatch
crash (mat1 and mat2 shapes cannot be multiplied) becomes a
two-column lookup: find the two layers whose shapes do not compose,
and the offending dimension names itself. The dtype question needs
the same walk — a mixed-precision run that suddenly produces NaNs is
often one float32 parameter hiding among float16 tensors, and
comparing p.dtype along the walk finds the stray in seconds. The
requires_grad column catches the freeze bugs: a transfer-learning
run that appears to train nothing usually has a frozen layer nobody
unfroze, and inspecting requires_grad along the inventory shows
every frozen tensor as one boolean. The buffers complete the picture:
named_buffers() lists the running statistics BatchNorm accumulates,
and a quick value check distinguishes a model whose statistics are
moving (train mode) from one stuck (eval mode). This module prints
exactly that table — name, kind, shape, numel, requires_grad — for a
demo network with persistent and non-persistent buffers, so every
column is populated with a real value a learner can audit. The
card's complexity note is honest about cost: the walk is O(P) in the
number of tensors, so it is cheap enough to run after every model
edit — the habit that catches a silent bug while it is still one
edit old, before it hides inside a week of training.

2.3 Extracting buffers like running BN stats for analysis

Buffers are the model's notebook: tensors that travel with the
module, are updated by forward passes, but are not learned by the
optimizer. BatchNorm's running_mean and running_var are the
canonical examples — statistics the layer accumulates across
batches so that eval-mode inference can normalize without
recomputing batch statistics. Extracting them for analysis is a
named_buffers() walk: each yield is a (name, tensor) pair, and the
analysis that follows is ordinary tensor work — plotting the mean's
drift across training, checking that the variance never collapsed
toward zero, or diffing the statistics before and after fine-tuning
to see which channels a new task moved. The persistence flag is
the subtlety this module demonstrates: register_buffer(...,
persistent=False) keeps the tensor in named_buffers() — the walk
sees it, .to(device) moves it, the analysis reads it — while
excluding it from state_dict(), so it is neither saved to
checkpoints nor restored by load_state_dict(). This build verifies
both facts and asserts them: the demo model's step counter and the
BatchNorm statistics appear in state_dict(), the non-persistent
scale does not, and named_buffers() lists all five either way. The
card's third scenario names exactly this workflow, and the module's
inventory marks each buffer persistent or not, because the
difference matters the day an analyst loads a checkpoint and the
buffer they expected is simply absent — a missing value that one
state_dict coverage query explains.

2.4 Freezing parameters for transfer learning, and the grad bookkeeping

Transfer learning freezes the backbone and trains the head, and
requires_grad_(False) is the switch — but the inspection story
around it is where beginners get burned, and this module verifies
every claim on this build. The happy audit is one column: after
freezing, named_parameters() shows requires_grad False for the
frozen names and True everywhere else, and the trainable-versus-
total counts from the card's benchmark list split accordingly. The
subtle behavior is what .grad does after backward: a parameter
frozen BEFORE the backward pass has .grad None afterwards (verified
and asserted here), because autograd never builds a path to a leaf
that does not require grad — None means no gradient was computed,
not an empty tensor. The trap is the other order: freeze a
parameter AFTER it already has a gradient and the stale .grad stays
in place (verified), and an optimizer still holding that parameter
keeps applying the old gradient unless zero_grad clears it — the
zeroing discipline of card 32 becomes a correctness requirement,
not housekeeping. This module demonstrates both orders on the same
seeded model and prints the two outcomes side by side, because the
difference is invisible in a loss log and visible only in the
inventory. The freezer demo freezes every parameter whose name
contains bias and asserts the three-part contract: frozen names
have requires_grad False, their .grad is None after backward, and
every other parameter still receives a gradient.

2.5 Tied weights and the remove_duplicate flag

Weight tying gives one parameter object two homes — the classic
transformer example is an embedding matrix that serves as both the
input lookup and the output projection — and the inspection walks
answer the sharing differently on this build. One shared object is
one object: it is not a copy (that distinction is card 10's
clone/detach lesson), so both homes hold the very same tensor.
named_parameters(remove_duplicate=True), the default, yields the
tied tensor once under its first name; named_parameters(
remove_duplicate=False) yields it under both names (verified
counts: one versus two for a parameter registered under two child
modules); and state_dict() always stores BOTH keys, because a
checkpoint must stay loadable into a model whose tying you later
remove. The accounting mismatch is the teaching point: the
deduplicated walk answers how many distinct tensors the optimizer
will touch, while the state_dict count answers how many keys the
file must hold — two different questions, two different numbers,
and a report that mixes them double-counts tied weights. One more
verified surprise completes the picture: parameters() itself has NO
remove_duplicate argument on this build (passing it raises
TypeError, because the keyword lives on named_parameters() only),
so code that needs the flag must use the named walk and drop the
names it does not want. The card's implementation note says keep
the default to avoid double-counting, and the module's edge-case
section asserts both counts side by side so the difference is a
fact the learner has seen, not a warning they have read.

2.6 Serialization coverage: persistent vs non-persistent buffers

A model's serializable footprint is exactly its state_dict, and the
inventory walk tells you what is inside before you save. The merge
rule this module demonstrates: state_dict holds every parameter plus
every PERSISTENT buffer, and nothing else — on this build the demo
model's six parameters and four persistent buffers produce ten
keys, while the non-persistent buffer is absent, verified and
asserted. The persistence decision is made at registration:
register_buffer(name, tensor, persistent=True) (the default) makes
the tensor part of every checkpoint; persistent=False keeps it
alive in memory, visible to named_buffers() and moved by
.to(device), but excluded from saving and loading. When is
non-persistent the right call? For derived state that can be
recomputed — a cached mask, a scale the constructor rebuilds, a
counter that only matters within a run — state that would waste
checkpoint bytes and break compatibility whenever its shape changes
between versions. The debugging payoff is symmetric:
load_state_dict with strict=True fails loudly on a missing key, so
a buffer that silently vanished from a checkpoint names itself in
the error, and the coverage query — which names are in state_dict?
— is one line over the walk. This module prints the full key list
next to the buffer list and marks each buffer persistent or not,
the two lists a learner should hold side by side before their first
real checkpoint, because their difference is exactly the set of
tensors a saved model forgets on purpose.

2.7 Registered versus plain attributes, and the non-tensor rejection

The registrar accepts tensors only through its official doors, and
this module demonstrates both doors failing. The first is the quiet
one: assigning a plain tensor to a module attribute —
self.scratch = torch.zeros(3) — stores it as an ordinary Python
attribute that forward() can still use, but named_buffers() never
lists it and state_dict() never saves it (both verified on this
build); the module keeps computing while its inventory silently
lies by omission. The fix is one call: register_buffer("scratch",
tensor) and the tensor appears in both walks, persistent by
default. The second door fails loudly: register_buffer refuses a
non-tensor value with a TypeError — this build's message is
"cannot assign 'float' object to buffer 'bad' (torch Tensor or None
required)" — and the None in that message is a real feature,
because registering a buffer as None is the sanctioned way to
declare a placeholder that .to(device) will skip until you fill it.
The trap matters because it is invisible on the happy path: the
model runs, the loss falls, and only the checkpoint reveals that
the state you cared about was never saved. The habit this module
builds is the coverage audit after every construction change: walk
named_buffers(), walk state_dict(), and read both lists — a buffer
that exists in Python but not in the inventory is a bug whose only
symptom appears months later, in a load that cannot find a key it
was promised.

2.8 Reading the zero-gradient diagnostic like an engineer

The most valuable lesson this card's build surfaced hides in the
gradient column of the inventory: the bias of the Linear layer
directly before BatchNorm comes out of backward with a gradient
norm of about 2.4e-08 — zero to float precision — and the number
teaches three things at once. First, the mathematics: BatchNorm in
train mode subtracts the batch mean, so any constant shift of the
pre-activation cancels exactly, which makes that bias
mathematically untrainable — the residue a learner sees is float32
rounding, not signal. Second, the reading skill: a gradient norm
that prints as 0.000000 is not a bug in the walk, it is the layer
telling you the parameter cannot learn where it sits, which is
exactly why standard recipes put no bias before normalization
layers and count that bias's values as wasted memory. Third, the
diagnostic habit: .grad inspection after one backward (the card 30
pattern, with card 32's zeroing discipline) converts a vague
training suspicion into a column of numbers, read inside
torch.no_grad() so inspection adds nothing to any graph (card 31).
This module prints the full gradient table for its seeded demo
model, asserts the near-zero bias against a 1e-6 bound, and draws
the norms in the outcome figure — so the day a real training log
shows a parameter that never moves, the learner has already seen
what a structurally dead gradient looks like, and knows to move the
layer rather than to tune the learning rate.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0 (validated
  on 2.15.0+cpu). The sandbox is CPU-only (torch.cuda.is_available()
  == False) and headless; no expected outcome assumes a GPU, and the
  code branches on nothing GPU-specific, so it behaves identically
  on CUDA hosts.
- The demo model (DemoNet) on this build: 6 parameter tensors (74
  values) named fc1.weight ... fc2.bias; named_buffers() lists 5 —
  step_count, ema_scale, bn.running_mean, bn.running_var,
  bn.num_batches_tracked (own buffers first, then children); the
  state_dict holds 10 keys = 6 parameters + 4 persistent buffers,
  and ema_scale (registered persistent=False) is absent from it.
  Both persistence facts are asserted, not assumed.
- register_buffer with a non-tensor raises TypeError on this build,
  message "cannot assign 'float' object to buffer 'bad' (torch
  Tensor or None required)"; the demo catches the class broadly and
  quotes the message.
- Tied parameters (one nn.Parameter object registered under two
  child modules): named_parameters(remove_duplicate=True) yields 1
  entry, remove_duplicate=False yields 2, state_dict holds BOTH
  keys; parameters() accepts NO remove_duplicate keyword on this
  build (TypeError: unexpected keyword argument). All asserted.
- Freezing: a parameter frozen with requires_grad_(False) BEFORE
  backward has .grad None afterwards (asserted); a parameter frozen
  AFTER backward keeps its stale .grad (asserted and documented as
  the trap; pair with zero_grad, card 32).
- The pre-BatchNorm bias gradient on this build measures 2.37e-08
  under SEED = 42 — a float32 rounding residue of an exact
  mathematical zero, NOT literal 0.0 (verified: (grad == 0).all()
  is False). The module asserts < 1e-6 and documents the residue
  honestly; printed norms quote the measured values.
- Backward uses a scalar MSE loss; grad norms quoted for the
  seeded demo (batch 16, model and data both seeded SEED): loss
  0.9892, norms fc1.weight 0.4072, fc1.bias ~2.4e-08, bn.weight
  0.2039, bn.bias 0.1565, fc2.weight 0.7128, fc2.bias 0.4314.
  Self-checks assert these with wide margins (> 0.05, < 5).
- The large-model demo (20 blocks of Linear + BatchNorm1d inside a
  ModuleList, card 53's container) registers 80 parameter tensors,
  60 buffers, 140 state_dict keys — asserted.
- Named walks are single-use iterators (the card's con list): every
  walk in this module is materialized to a list or looped once.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed: the card's own
  input_dataset field says "operates on an existing nn.Module
  instance". Every tensor in this module is self-generated (CC0 —
  no license restrictions) and reproducible from the code in this
  file under the fixed SEED = 42.
- The inspection targets are the seeded DemoNet (one Linear, one
  BatchNorm1d, one Linear, plus one persistent and one
  non-persistent buffer registered in its constructor) and a
  seeded 20-block WideNet for the large-model scenario.
- The backward demo uses a seeded random batch (16 rows of input
  and target), generated inside make_batch() with torch.manual_seed
  so the printed loss and gradient norms are identical on every
  run. No dataset name, URL, or license is claimed.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (dataclasses, pathlib, typing).
- torch >= 2.0 — justified by the card itself: nn.Module,
  register_buffer, parameters() / named_parameters(), buffers() /
  named_buffers(), state_dict(), requires_grad_, backward.
- matplotlib >= 3.5 — the three-panel figure in Section D.
- Nothing else: no pandas, no scikit-learn, no network access.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the model factory, the inventory walk, the counts report and
  the backward driver each exist exactly once in ParameterInspector;
  every section reuses them instead of re-walking.
- Dataclasses: ParameterInspector holds only the demo's
  hyperparameters (dims, batch, seed); every demo piece is a small,
  separately callable, documented unit.
- Single responsibility: inspecting (Section A), demonstrating
  failure modes (Section B), teaching (Section C) and plotting
  (Section D) never share a method.
- Fail fast with actionable messages: the constructor validates
  every field with TypeError / ValueError before any torch call;
  torch's own structural errors (non-tensor buffers, bad kwargs)
  are demonstrated, never hidden.
- Reproducibility: SEED = 42 fixes model init and the backward
  batch, so every number in Section 7 reappears on every run; no
  wall-clock timing is used anywhere.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): the inventory table lists 11 rows (6
  parameter rows then 5 buffer rows) with name, kind, shape, numel,
  requires_grad and persistent per row; the counts report reads
  param_tensors=6, trainable_tensors=6, param_values=74,
  buffer_tensors=5, persistent_buffers=4, non_persistent_buffers=1,
  state_dict_keys=10; the state_dict holds every parameter and
  every persistent buffer and NOT ema_scale.
- After one seeded backward: loss 0.9892 (asserted 0.5 < loss <
  1.5) and every parameter has a non-None .grad; the gradient
  norms read approximately 0.407, 0.000000, 0.204, 0.156, 0.713,
  0.431 for fc1.weight, fc1.bias, bn.weight, bn.bias, fc2.weight,
  fc2.bias (asserted: every non-bias norm in (0.05, 5); the
  pre-BatchNorm bias fc1.bias below 1e-6 — zero to float
  precision, the BN absorption nugget).
- Freezer contract: after freezing every name containing "bias"
  (fc1.bias, bn.bias, fc2.bias) on a fresh model and running one
  backward, those three have requires_grad False and .grad None
  while fc1.weight and fc2.weight keep non-None gradients
  (asserted); trainable_tensors drops from 6 to 3 (asserted).
- The stale-grad trap: freezing fc2.bias AFTER a backward keeps
  its old .grad in place (verified, printed with its norm) — the
  reason zero_grad (card 32) is part of the freeze discipline.
- Edge case 1, missing value (tied parameters): the deduplicated
  walk yields 1 name, remove_duplicate=False yields 2, state_dict
  holds BOTH keys, and parameters(remove_duplicate=True) raises
  TypeError (all four asserted; the "missing" second name is an
  accounting fact, not a loss).
- Edge case 2, empty input (empty registry): a bare nn.Module()
  has 0 parameters, 0 buffers, 0 state_dict keys and every walk
  returns nothing without crashing; a plain-attribute tensor
  (model.scratch = torch.zeros(3)) exists in Python but the
  inventory returns an EMPTY answer for it — in neither
  named_buffers() nor state_dict() (all asserted).
- Edge case 3, wrong type: register_buffer("bad", 1.5) raises
  TypeError with this build's message (caught and printed); the
  demo never crashes.
- Edge case 4, extreme value (large model): the 20-block WideNet's
  inventory has 140 rows with the SAME per-row fields (table shape
  unchanged, asserted), and the counts scale linearly (80 params, 60
  buffers, 140 keys — asserted).
- Walkthrough (Section C): six STEP lines build the model, walk the
  parameters, walk the buffers, read the gradients, freeze the
  biases, and merge the state_dict coverage.
- Figure: figures/fig_card_54_params_buffers.png — three titled
  panels: (a) the inventory tree (parameters vs buffers, with
  shapes), (b) the inspection walk (named_parameters ->
  named_buffers -> state_dict merge), (c) the inventory table plus
  the gradient norms after backward, with the near-zero pre-BN
  bias highlighted.
- Self-checks: main() ends by asserting every deterministic
  invariant above; a clean exit certifies they all passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — describe(model) tool: build describe(model) that
returns one formatted table of every parameter and buffer row
(name, kind, shape, numel, requires_grad) with a footer reporting
the row count and the total numel, and assert both footer numbers
against a hand count you write down from the architecture first.
Hint: iterate named_parameters() then named_buffers(); the hand
count is the whole point — 6 + 5 rows and 74 + 21 values on the
demo model.

Exercise 2 — buffer prover: prove the persistence contract —
assert every persistent buffer name is a state_dict key, the
non-persistent name is NOT, and named_buffers() still lists all
five buffers either way. Hint: derive the persistent set as
"buffer names that appear in state_dict keys" rather than trusting
the registration call.

Exercise 3 — freezer: freeze every parameter whose name contains
"bias" on a fresh model, run one backward, and assert the
three-part contract — frozen names have requires_grad False,
their .grad is None, every other parameter has a non-None .grad.
Hint: freeze BEFORE the backward (the order is the lesson), and
note the card's production advice: ndim <= 1 is the robust filter,
name patterns are the simplified contract here.

SECTION 9 — HOW TO RUN

    python card_54_params_buffers_module.py

Saves figure figures/fig_card_54_params_buffers.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# The Agg backend renders figures straight to files without a display
# server — this sandbox (and most CI runners) is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import torch
import torch.nn as nn

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # the single fixed seed: model init and the backward batch
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


# ======================================================================
# THE DEMO MODELS (the hoods this module opens)
# ======================================================================

class DemoNet(nn.Module):
    """
    The demo network: parameters, persistent buffers, and one
    deliberately non-persistent buffer.

    Structure (verified on this build): 6 parameter tensors (74
    values) from fc1 / bn / fc2; 5 buffers — ``step_count``
    (persistent), ``ema_scale`` (non-persistent), and the three
    BatchNorm statistics ``bn.running_mean`` / ``bn.running_var`` /
    ``bn.num_batches_tracked`` (persistent). The state_dict holds
    10 keys: the non-persistent ``ema_scale`` is excluded.
    """

    def __init__(self, in_dim: int = 4, hidden: int = 8, out_dim: int = 2) -> None:
        super().__init__()  # first line, always — card 51's rule
        self.fc1 = nn.Linear(in_dim, hidden)
        self.bn = nn.BatchNorm1d(hidden)
        self.fc2 = nn.Linear(hidden, out_dim)
        # A persistent buffer: saved into every state_dict.
        self.register_buffer("step_count", torch.zeros((), dtype=torch.long))
        # A non-persistent buffer: visible to named_buffers(), moved by
        # .to(device), but NEVER saved — the card's persistence flag.
        self.register_buffer("ema_scale", torch.ones(3), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.bn(self.fc1(x))))


class TiedLeaf(nn.Module):
    """Holds one parameter under the name ``tied``."""

    def __init__(self, shared: nn.Parameter) -> None:
        super().__init__()
        self.register_parameter("tied", shared)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.tied


class TiedPair(nn.Module):
    """
    One nn.Parameter object registered under TWO child modules —
    the weight-tying specimen for the remove_duplicate demo.

    Verified on this build: the deduplicated walk finds 1 name,
    the non-deduplicated walk finds 2, and state_dict holds both
    keys (a checkpoint must survive removing the tie later).
    """

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(SEED)
        shared = nn.Parameter(torch.randn(3, 3))
        self.first = TiedLeaf(shared)
        self.second = TiedLeaf(shared)  # the SAME object, not a copy


class Block(nn.Module):
    """One Linear + BatchNorm block: 4 parameter tensors, 3 buffers."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.fc = nn.Linear(dim, dim)
        self.bn = nn.BatchNorm1d(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.bn(self.fc(x)))


class WideNet(nn.Module):
    """
    The large-model specimen: n_blocks Blocks inside a ModuleList
    (card 53's container), used to show the inventory table keeps
    its shape as the model grows.

    Verified on this build with 20 blocks: 80 parameter tensors, 60
    buffers, 140 state_dict keys — perfectly linear in the blocks.
    """

    def __init__(self, n_blocks: int = 20, dim: int = 16) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(Block(dim) for _ in range(n_blocks))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:  # the loop is the pipeline (card 53)
            x = block(x)
        return x


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class ParameterInspector:
    """
    The "hood inspector": walks a model's parameters and buffers,
    reports the inventory, drives one backward pass, and freezes
    parameters by name pattern.

    Every card concept has exactly one method here (DRY):
    ``build_model`` the demo factory, ``inventory`` the unified walk,
    ``counts`` the card's benchmark metrics, ``persistent_buffers`` /
    ``non_persistent_buffers`` the persistence split, ``run_backward``
    the card 30 pattern with card 32 zeroing, ``grad_norms`` the
    .grad inspection, and ``freeze_by_pattern`` the freezer.

    Attributes
    ----------
    in_dim, hidden, out_dim : int
        Demo network widths (each >= 1): Linear(in_dim, hidden),
        BatchNorm1d(hidden), Linear(hidden, out_dim).
    batch : int
        Rows in the seeded backward batch (>= 2; BatchNorm in train
        mode refuses a single sample).
    seed : int
        The fixed random seed for model init and the batch (SEED).
    """

    in_dim: int = 4
    hidden: int = 8
    out_dim: int = 2
    batch: int = 16
    seed: int = SEED

    def __post_init__(self) -> None:
        """Validate every field — fail fast with clear messages."""
        for label in ("in_dim", "hidden", "out_dim", "batch"):
            value = getattr(self, label)
            # bool is a subclass of int in Python — exclude it explicitly.
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(
                    f"{label} must be int, got {type(value).__name__}"
                )
            if value < 1:
                raise ValueError(f"{label} must be >= 1, got {value}")
        if self.batch < 2:
            # BatchNorm1d in train mode needs more than one sample.
            raise ValueError(
                f"batch must be >= 2 for the train-mode BatchNorm, got {self.batch}"
            )
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError(f"seed must be int, got {type(self.seed).__name__}")

    # ------------------------------------------------------------------
    # The model factory (seeded, so every number is reproducible)
    # ------------------------------------------------------------------
    def build_model(self) -> DemoNet:
        """Build the seeded demo network (parameters AND both buffer kinds)."""
        torch.manual_seed(self.seed)  # layer init flows from the seed
        return DemoNet(self.in_dim, self.hidden, self.out_dim)

    # ------------------------------------------------------------------
    # The unified inventory walk (the card's two registries, one table)
    # ------------------------------------------------------------------
    def inventory(self, model: nn.Module) -> List[Dict[str, object]]:
        """
        One row per parameter AND per buffer: name, kind, shape, numel,
        requires_grad, persistent.

        Every row carries the SAME fields (the "table shape" the
        large-model edge case proves unchanged): parameters report
        requires_grad and are always persistent (state_dict saves
        them); buffers report requires_grad None — the optimizer never
        trains them — and their registered persistence.
        """
        rows: List[Dict[str, object]] = []
        for name, param in model.named_parameters():  # dedup by default
            rows.append({
                "name": name,
                "kind": "parameter",
                "shape": tuple(param.shape),
                "numel": param.numel(),
                "requires_grad": bool(param.requires_grad),
                "persistent": True,  # state_dict always saves parameters
            })
        for name, buf in model.named_buffers():
            rows.append({
                "name": name,
                "kind": "buffer",
                "shape": tuple(buf.shape),
                "numel": buf.numel(),
                "requires_grad": None,  # buffers are never trained
                "persistent": name in model.state_dict(),
            })
        return rows

    def format_inventory(self, model: nn.Module) -> str:
        """Render the inventory as the table the demo prints."""
        header = (f"{'name':<24} {'kind':<10} {'shape':>7} {'numel':>6} "
                  f"{'req_grad':>8} {'persistent':>10}")
        lines = [header, "-" * len(header)]
        for row in self.inventory(model):
            req = "-" if row["requires_grad"] is None else str(row["requires_grad"])
            lines.append(
                f"{str(row['name']):<24} {str(row['kind']):<10} "
                f"{str(row['shape']):>7} {int(row['numel']):>6} {req:>8} "
                f"{str(row['persistent']):>10}"
            )
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # The counts report (the card's benchmark metrics, as one dict)
    # ------------------------------------------------------------------
    def counts(self, model: nn.Module) -> Dict[str, int]:
        """
        Parameter count (trainable vs total), buffer count, and
        state_dict key coverage — the card's three benchmark metrics.

        The persistence split is DERIVED, not trusted: a buffer is
        persistent exactly when its name is a state_dict key, which
        is the definition a checkpoint actually obeys.
        """
        params = list(model.named_parameters())  # remove_duplicate=True
        sd_keys = set(model.state_dict().keys())
        buffer_names = [name for name, _ in model.named_buffers()]
        persistent = [n for n in buffer_names if n in sd_keys]
        return {
            "param_tensors": len(params),
            "trainable_tensors": sum(1 for _, p in params if p.requires_grad),
            "param_values": sum(p.numel() for _, p in params),
            "buffer_tensors": len(buffer_names),
            "persistent_buffers": len(persistent),
            "non_persistent_buffers": len(buffer_names) - len(persistent),
            "state_dict_keys": len(sd_keys),
        }

    def persistent_buffers(self, model: nn.Module) -> List[str]:
        """Buffer names that state_dict saves (the checkpoint's view)."""
        sd_keys = set(model.state_dict().keys())
        return [n for n, _ in model.named_buffers() if n in sd_keys]

    def non_persistent_buffers(self, model: nn.Module) -> List[str]:
        """Buffer names state_dict forgets (memory-only, verified)."""
        sd_keys = set(model.state_dict().keys())
        return [n for n, _ in model.named_buffers() if n not in sd_keys]

    # ------------------------------------------------------------------
    # The backward driver (card 30's pattern with card 32's zeroing)
    # ------------------------------------------------------------------
    def make_batch(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """The seeded input/target batch (16 rows by default)."""
        torch.manual_seed(self.seed)  # the batch is identical every run
        x = torch.randn(self.batch, self.in_dim)
        y = torch.randn(self.batch, self.out_dim)
        return x, y

    def run_backward(self, model: nn.Module) -> float:
        """
        One seeded forward+backward on the mean squared error; returns
        the loss and fills every trainable parameter's .grad.

        zero_grad(set_to_none=True) first (card 32): a clean .grad
        inspection needs a clean slate, and None — not zeros — is the
        honest "no gradient yet" value this module demonstrates.
        """
        model.zero_grad(set_to_none=True)  # card 32: clear stale gradients
        x, y = self.make_batch()
        loss = ((model(x) - y) ** 2).mean()
        loss.backward()  # card 30: fill parameter.grad
        return float(loss.item())

    def grad_norms(self, model: nn.Module) -> Dict[str, Optional[float]]:
        """
        L2 norm of .grad per parameter, or None where no gradient was
        computed (frozen-before-backward parameters read None here).

        Inspection runs under torch.no_grad() (card 31): reading
        statistics must never build graph nodes of its own.
        """
        with torch.no_grad():
            return {
                name: (None if p.grad is None else float(p.grad.norm().item()))
                for name, p in model.named_parameters()
            }

    # ------------------------------------------------------------------
    # The freezer (transfer learning's switch, with its contract)
    # ------------------------------------------------------------------
    def freeze_by_pattern(self, model: nn.Module, pattern: str) -> List[str]:
        """
        Set requires_grad False on every parameter whose name contains
        ``pattern``; return the frozen names.

        Freeze BEFORE the backward pass if you want .grad to stay None
        — the order-of-operations lesson this card's demo teaches.
        (Production note from the card: ndim <= 1 is the robust
        no-decay filter; a name pattern is the simplified contract.)
        """
        if not isinstance(pattern, str):
            raise TypeError(
                f"pattern must be str, got {type(pattern).__name__}"
            )
        if not pattern:
            # "" is contained in every name — freezing everything by
            # accident is exactly the silent footgun to refuse.
            raise ValueError("pattern must be a non-empty string, got ''")
        frozen: List[str] = []
        for name, param in model.named_parameters():
            if pattern in name:
                param.requires_grad_(False)
                frozen.append(name)
        return frozen


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class ParameterInspectorEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — with the real behavior
    of this torch build.

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure. All counts below were verified on this exact build
    (torch 2.15.0+cpu) and are asserted, not narrated.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: one tied parameter under two names.

        VERIFIED on this build: named_parameters(remove_duplicate=True)
        yields 1 name (the second goes MISSING from the walk),
        remove_duplicate=False yields 2, state_dict holds BOTH keys,
        and parameters() accepts NO remove_duplicate keyword at all
        (TypeError — the flag lives on named_parameters() only).
        """
        pair = TiedPair()
        dedup = [n for n, _ in pair.named_parameters(remove_duplicate=True)]
        full = [n for n, _ in pair.named_parameters(remove_duplicate=False)]
        sd_keys = list(pair.state_dict().keys())
        assert dedup == ["first.tied"], "the dedup walk keeps the first name"
        assert full == ["first.tied", "second.tied"], "the full walk sees both"
        assert "first.tied" in sd_keys and "second.tied" in sd_keys, (
            "state_dict stores BOTH tied keys"
        )
        # The kwarg surprise: parameters() has no remove_duplicate.
        try:
            list(pair.parameters(remove_duplicate=True))  # type: ignore[call-arg]
            kwarg_line = "no error (unexpected on this build)"  # pragma: no cover
        except TypeError as exc:
            kwarg_line = f"parameters(remove_duplicate=...) raised TypeError: {exc}"
        return (
            f"one tied tensor, two homes: dedup walk {dedup} (the second name "
            f"goes missing), full walk {full}, state_dict keeps BOTH keys; "
            f"{kwarg_line}"
        )

    def scenario_empty_input(self) -> str:
        """
        Empty input: an empty registry, and the attribute it ignores.

        VERIFIED on this build: a bare nn.Module() has 0 parameters,
        0 buffers, 0 state_dict keys — every walk returns nothing
        without crashing. The sibling quiet trap: a plain tensor
        attribute (model.scratch = torch.zeros(3)) exists in Python
        but named_buffers() and state_dict() both return an EMPTY
        answer for it — register_buffer is the only door in.
        """
        empty = nn.Module()
        n_params = len(list(empty.named_parameters()))
        n_buffers = len(list(empty.named_buffers()))
        n_keys = len(empty.state_dict())
        assert (n_params, n_buffers, n_keys) == (0, 0, 0), "empty registry"

        model = ParameterInspector().build_model()
        model.scratch = torch.zeros(3)  # plain attribute — NOT registered
        buffer_names = [n for n, _ in model.named_buffers()]
        assert "scratch" not in buffer_names, "plain attributes never register"
        assert "scratch" not in model.state_dict(), "nor are they saved"
        assert len(buffer_names) == 5, "the five real buffers still list"
        return (
            f"empty nn.Module: {n_params} parameters, {n_buffers} buffers, "
            f"{n_keys} state_dict keys — every walk returns nothing, no "
            "crash; plain attribute model.scratch = torch.zeros(3): "
            "named_buffers() and state_dict() both return an EMPTY answer "
            "for it (asserted) — register_buffer is the only door in"
        )

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: register_buffer refuses a non-tensor value.

        VERIFIED on this build: TypeError, message "cannot assign
        'float' object to buffer 'bad' (torch Tensor or None
        required)" — the None in that message is a real feature:
        registering a placeholder as None is the sanctioned way to
        declare a buffer that .to(device) skips until filled.
        """
        model = ParameterInspector().build_model()
        try:
            model.register_buffer("bad", 1.5)  # type: ignore[arg-type]
            return "no error (unexpected)"  # pragma: no cover
        except TypeError as exc:
            return (
                f"caught TypeError: {exc} — the registrar accepts only a "
                "Tensor (or None as a declared placeholder)"
            )

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: a 20-block model — the table grows, its shape
        does not.

        VERIFIED on this build: 80 parameter tensors (6080 values),
        60 buffers, 140 state_dict keys — exactly 20 x (4 params +
        3 buffers) — and every inventory row still carries the same
        six fields: the O(P) walk scales, the table shape is stable.
        """
        inspector = ParameterInspector()
        big = WideNet(n_blocks=20)
        rows = inspector.inventory(big)
        field_sets = {tuple(sorted(row.keys())) for row in rows}
        assert len(field_sets) == 1, "inventory rows must share one field set"
        assert len(rows) == 140, "80 parameters + 60 buffers"
        counts = inspector.counts(big)
        assert counts["param_tensors"] == 80 == 20 * 4
        assert counts["param_values"] == 6080 == 20 * 304
        assert counts["buffer_tensors"] == 60 == 20 * 3
        assert counts["state_dict_keys"] == 140
        return (
            f"20-block WideNet: {counts['param_tensors']} parameter tensors "
            f"({counts['param_values']} values), {counts['buffer_tensors']} "
            f"buffers, {counts['state_dict_keys']} state_dict keys — 20 x "
            "(4+3), exactly linear; every row keeps the SAME six fields "
            "(table shape unchanged, asserted)"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class ParameterInspectorELI5Walkthrough:
    """
    Narrates the hood inspection in six steps, in plain language:
    build the model, read the screws, read the extras, run one
    backward, freeze the biases, and merge the checkpoint view.
    """

    def run(self) -> ParameterInspector:
        """
        Walk through the six steps and return the inspector so the
        caller reuses it (DRY).
        """
        inspector = ParameterInspector()

        print("STEP 1/6 — open the hood: build the demo model")
        model = inspector.build_model()
        print(f"        {len(inspector.inventory(model))} inventory rows "
              f"(parameters and buffers together)")

        print("STEP 2/6 — read the screws: named_parameters() inventory")
        for name, param in model.named_parameters():
            print(f"        {name:<12} shape={tuple(param.shape)} "
                  f"numel={param.numel()} requires_grad={param.requires_grad}")

        print("STEP 3/6 — read the extras: named_buffers() lists BOTH kinds")
        for name in inspector.persistent_buffers(model):
            print(f"        {name:<22} persistent — state_dict saves it")
        for name in inspector.non_persistent_buffers(model):
            print(f"        {name:<22} NON-persistent — state_dict forgets it")

        print("STEP 4/6 — one backward pass, then read .grad (cards 30/32)")
        loss = inspector.run_backward(model)
        for name, norm in inspector.grad_norms(model).items():
            shown = "None" if norm is None else f"{norm:.6f}"
            print(f"        {name:<12} grad_norm={shown}")
        print(f"        loss = {loss:.4f}")

        print("STEP 5/6 — freeze the biases BEFORE backward, look again")
        frozen_model = inspector.build_model()
        frozen = inspector.freeze_by_pattern(frozen_model, "bias")
        inspector.run_backward(frozen_model)
        for name, norm in inspector.grad_norms(frozen_model).items():
            shown = "None (no gradient computed)" if norm is None else f"{norm:.6f}"
            print(f"        {name:<12} {shown}")
        print(f"        frozen names: {frozen} — trainable now "
              f"{inspector.counts(frozen_model)['trainable_tensors']}")

        print("STEP 6/6 — merge the checkpoint view: state_dict coverage")
        keys = list(model.state_dict().keys())
        print(f"        {len(keys)} keys = 6 parameters + 4 persistent buffers")
        print(f"        ema_scale in state_dict: {'ema_scale' in model.state_dict()}")
        return inspector


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class ParameterInspectorVisualizer:
    """Renders the hood inspection in three labelled panels."""

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the inventory tree, (b) the inspection walk into
        state_dict, (c) the inventory table + gradient norms after
        backward; return the saved path so main() can assert it.
        """
        inspector = ParameterInspector()
        model = inspector.build_model()
        loss = inspector.run_backward(model)
        norms = inspector.grad_norms(model)

        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2),
                                  constrained_layout=True)
        self._panel_tree(axes[0])
        self._panel_walk(axes[1], inspector, model)
        self._panel_outcome(axes[2], inspector, model, loss, norms)
        fig.suptitle("Card 54 — Inspecting model parameters and named buffers")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_54_params_buffers.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    # ------------------------------------------------------------------
    def _panel_tree(self, ax) -> None:
        """Panel (a): the inventory tree — modules, tensors, shapes."""
        ax.set_title("(a) input: the inventory tree")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")

        # Color code: parameters blue, persistent buffers green,
        # the non-persistent buffer orange and dashed.
        param_style = ("#e3f2fd", "#1565c0")
        buf_style = ("#e8f5e9", "#2e7d32")
        npbuf_style = ("#fff3e0", "#ef6c00")

        def chip(x: float, y: float, w: float, h: float, text: str,
                 fill: str, edge: str, dashed: bool = False,
                 size: float = 7.0, bold: bool = False) -> None:
            ax.add_patch(FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0.06",
                linewidth=1.1, edgecolor=edge, facecolor=fill,
                linestyle="--" if dashed else "-",
            ))
            ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                    fontsize=size, color="#263238",
                    fontweight="bold" if bold else "normal")

        # Root and the four branches.
        chip(3.5, 8.9, 3.0, 0.85, "DemoNet (the hood)", "#f5f5f5",
             "#455a64", size=9, bold=True)
        chip(0.15, 7.15, 2.25, 0.8, "fc1  Linear(4\u21928)", *param_style, size=7.5)
        chip(2.75, 7.15, 2.55, 0.8, "bn  BatchNorm1d(8)", *param_style, size=7.5)
        chip(5.65, 7.15, 2.25, 0.8, "fc2  Linear(8\u21922)", *param_style, size=7.5)
        chip(8.15, 7.15, 1.7, 0.8, "own buffers", *buf_style, size=7.5)
        for x_tip in (1.3, 4.0, 6.8, 9.0):
            ax.add_patch(FancyArrowPatch(
                (x_tip, 8.85), (x_tip, 8.0), arrowstyle="->",
                mutation_scale=10, color="#455a64"))

        # Parameters (the tunable bits).
        chip(0.15, 6.05, 2.25, 0.7, "weight (8, 4)", *param_style)
        chip(0.15, 5.2, 2.25, 0.7, "bias (8,)", *param_style)
        chip(5.65, 6.05, 2.25, 0.7, "weight (2, 8)", *param_style)
        chip(5.65, 5.2, 2.25, 0.7, "bias (2,)", *param_style)
        # BatchNorm: 2 parameters + 3 buffers (its running statistics).
        chip(2.75, 6.05, 2.55, 0.7, "weight (8,)", *param_style)
        chip(2.75, 5.2, 2.55, 0.7, "bias (8,)", *param_style)
        chip(2.75, 4.35, 2.55, 0.7, "running_mean (8,)", *buf_style)
        chip(2.75, 3.5, 2.55, 0.7, "running_var (8,)", *buf_style)
        chip(2.75, 2.65, 2.55, 0.7, "num_batches_trk ()", *buf_style)
        # The two own buffers: one saved, one deliberately forgotten.
        chip(8.15, 6.05, 1.7, 0.7, "step_count ()", *buf_style)
        chip(8.15, 5.2, 1.7, 0.7, "ema_scale (3,)", *npbuf_style, dashed=True)
        for x_tip in (1.3, 4.0, 6.8, 9.0):
            ax.add_patch(FancyArrowPatch(
                (x_tip, 7.1), (x_tip, 6.8), arrowstyle="->",
                mutation_scale=9, color="#90a4ae"))

        ax.text(5.0, 1.55, "6 parameters (74 values) + 5 buffers (21 values):\n"
                           "named_parameters() sees the blue chips, named_buffers() "
                           "the green and orange ones",
                ha="center", fontsize=7.5, color="#455a64")
        ax.text(5.0, 0.55, "the dashed orange chip is registered persistent=False —\n"
                           "alive in memory, absent from every checkpoint",
                ha="center", fontsize=7.5, style="italic", color="#ef6c00")
        # Legend outside the plot area (below the panel).
        handles = [FancyBboxPatch((0, 0), 1, 1, facecolor=param_style[0],
                                  edgecolor=param_style[1]),
                   FancyBboxPatch((0, 0), 1, 1, facecolor=buf_style[0],
                                  edgecolor=buf_style[1]),
                   FancyBboxPatch((0, 0), 1, 1, facecolor=npbuf_style[0],
                                  edgecolor=npbuf_style[1], linestyle="--")]
        ax.legend(handles, ["parameter (trainable)", "persistent buffer",
                           "non-persistent buffer"],
                  loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3,
                  fontsize=7, handlelength=1.4)

    # ------------------------------------------------------------------
    def _panel_walk(self, ax, inspector: ParameterInspector,
                    model: DemoNet) -> None:
        """Panel (b): named_parameters + named_buffers -> state_dict merge."""
        ax.set_title("(b) processing: the inspection walk")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")

        def box(x: float, y: float, w: float, h: float, title: str,
                detail: str, fill: str, edge: str) -> None:
            ax.add_patch(FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0.1", linewidth=1.5,
                edgecolor=edge, facecolor=fill))
            ax.text(x + w / 2, y + h - 0.55, title, ha="center",
                    va="center", fontsize=9, fontweight="bold", color=edge)
            ax.text(x + w / 2, y + h / 2 - 0.5, detail, ha="center",
                    va="center", fontsize=7.5, color="#263238")

        box(0.25, 5.9, 3.3, 2.6, "named_parameters()",
            "6 rows: (name, Parameter)\nshape, numel, requires_grad",
            "#e3f2fd", "#1565c0")
        box(0.25, 1.4, 3.3, 2.6, "named_buffers()",
            "5 rows: (name, Tensor)\nstep_count, ema_scale,\nbn.running_* (3)",
            "#e8f5e9", "#2e7d32")
        box(5.6, 3.6, 4.1, 3.2, "state_dict()",
            "10 keys = 6 parameters\n+ 4 persistent buffers",
            "#ede7f6", "#5e35b1")
        # Both walks merge into the checkpoint view.
        ax.add_patch(FancyArrowPatch((3.7, 7.2), (5.5, 6.0),
                                     arrowstyle="->", mutation_scale=12,
                                     color="#1565c0", linewidth=1.4))
        ax.add_patch(FancyArrowPatch((3.7, 2.7), (5.5, 4.4),
                                     arrowstyle="->", mutation_scale=12,
                                     color="#2e7d32", linewidth=1.4))
        ax.text(4.55, 6.9, "saved", fontsize=7, color="#1565c0", ha="center")
        ax.text(4.4, 3.05, "persistent\nfilter", fontsize=7, color="#2e7d32",
                ha="center")
        # The excluded buffer, annotated on the green arrow's path.
        ax.text(6.0, 1.9, "ema_scale (3,) excluded — registered\n"
                         "persistent=False, verified on this build",
                fontsize=7.5, color="#ef6c00", ha="center",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff3e0",
                          edgecolor="#ef6c00"))
        ax.text(5.0, 0.6, "the deduplicated walk feeds the optimizer;\n"
                          "the merged view is exactly what a checkpoint keeps",
                ha="center", fontsize=7.5, color="#455a64")

    # ------------------------------------------------------------------
    def _panel_outcome(self, ax, inspector: ParameterInspector,
                       model: DemoNet, loss: float,
                       norms: Dict[str, Optional[float]]) -> None:
        """Panel (c): the inventory table + grad norms after backward."""
        order = [name for name in norms]
        values = [norms[name] for name in order]
        y_pos = list(range(len(order)))[::-1]
        colors = ["#ef6c00" if name == "fc1.bias" else "#1565c0"
                  for name in order]
        bars = ax.barh(y_pos, values, height=0.62, color=colors)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([f"{name}  {tuple(model.get_parameter(name).shape)}"
                            for name in order], fontsize=8)
        for bar, value in zip(bars, values):
            label = f"{value:.2e}" if value < 1e-4 else f"{value:.4f}"
            ax.text(bar.get_width() + 0.015, bar.get_y() + bar.get_height() / 2,
                    label, va="center", fontsize=7.5)
        ax.set_xlabel("grad L2 norm after one seeded backward")
        ax.set_xlim(0, max(values) * 1.45)
        ax.set_title("(c) outcome: inventory + grad norms after backward")
        # The teaching nugget: the pre-BatchNorm bias cannot learn.
        ax.annotate("2.4e-08 — zero to float precision:\nBN's mean subtraction "
                   "absorbs the bias", xy=(0.02, 0.13),
                   xycoords="axes fraction", fontsize=7.5, color="#ef6c00",
                   fontweight="bold")
        # The compact inventory table as a text box.
        table = (
            "inventory: 6 params (74 values)\n"
            "  + 5 buffers (21 values, 4 persistent)\n"
            "state_dict: 10 keys — ema_scale excluded\n"
            f"seeded loss: {loss:.4f}   trainable: 6 \u2192 3\n"
            "after freezing the 3 'bias' names"
        )
        ax.text(0.985, 0.97, table, transform=ax.transAxes, va="top",
                ha="right", fontsize=7, family="monospace",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#f3f9ff",
                          edgecolor="#1565c0"))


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
    section("SECTION A — HAPPY PATH: the parts list, measured")
    inspector = ParameterInspector()
    model = inspector.build_model()
    print(inspector.format_inventory(model))
    print(f"counts: {inspector.counts(model)}")
    print(f"persistent buffers:   {inspector.persistent_buffers(model)}")
    print(f"non-persistent:       {inspector.non_persistent_buffers(model)}")
    sd_keys = list(model.state_dict().keys())
    print(f"state_dict keys ({len(sd_keys)}): {sd_keys}")
    loss = inspector.run_backward(model)
    print(f"one seeded backward: loss = {loss:.4f}")
    for name, norm in inspector.grad_norms(model).items():
        print(f"  grad_norm[{name:<12}] = {norm:.6f}")

    print()
    print("-- the freezer contract: freeze 'bias' BEFORE backward --")
    frozen_model = inspector.build_model()
    frozen = inspector.freeze_by_pattern(frozen_model, "bias")
    inspector.run_backward(frozen_model)
    frozen_norms = inspector.grad_norms(frozen_model)
    print(f"frozen names: {frozen}")
    for name, norm in frozen_norms.items():
        state = "None" if norm is None else f"{norm:.6f}"
        print(f"  grad_norm[{name:<12}] = {state}")
    print(f"trainable_tensors: 6 -> "
          f"{inspector.counts(frozen_model)['trainable_tensors']}")

    print()
    print("-- the stale-grad trap: freeze AFTER backward --")
    stale_model = inspector.build_model()
    inspector.run_backward(stale_model)
    stale_model.fc2.bias.requires_grad_(False)
    stale_norm = stale_model.fc2.bias.grad.norm().item()
    print(f"fc2.bias frozen AFTER backward keeps its stale .grad "
          f"(norm {stale_norm:.6f}) — pair freezing with zero_grad "
          "(card 32) or the optimizer replays the old gradient")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = ParameterInspectorEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = ParameterInspectorELI5Walkthrough().run()
    assert isinstance(walked, ParameterInspector), "walkthrough reuses the core"

    section("SECTION D — VISUALIZATION")
    fig_path = ParameterInspectorVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # --- the counts report: every benchmark metric, exact ----------------
    assert inspector.counts(model) == {
        "param_tensors": 6, "trainable_tensors": 6, "param_values": 74,
        "buffer_tensors": 5, "persistent_buffers": 4,
        "non_persistent_buffers": 1, "state_dict_keys": 10,
    }, "the counts report must match the verified build numbers"
    # --- the inventory table: shape and order ----------------------------
    inv = inspector.inventory(model)
    assert len(inv) == 11, "6 parameters + 5 buffers"
    field_sets = {tuple(sorted(row.keys())) for row in inv}
    assert len(field_sets) == 1, "every row shares the same fields"
    param_rows = [r["name"] for r in inv if r["kind"] == "parameter"]
    assert param_rows == ["fc1.weight", "fc1.bias", "bn.weight", "bn.bias",
                          "fc2.weight", "fc2.bias"]
    buffer_rows = [r["name"] for r in inv if r["kind"] == "buffer"]
    assert set(buffer_rows) == {"step_count", "ema_scale", "bn.running_mean",
                                 "bn.running_var", "bn.num_batches_tracked"}
    # --- persistence: both facts asserted, not trusted -------------------
    sd = model.state_dict()
    assert "step_count" in sd and "bn.running_mean" in sd
    assert "bn.running_var" in sd and "bn.num_batches_tracked" in sd
    assert "ema_scale" not in sd, "the non-persistent buffer is forgotten"
    # named_buffers lists BOTH kinds (verified on this build).
    assert set(buffer_rows) == {n for n, _ in model.named_buffers()}
    # --- the backward story: loss, norms, the BN nugget ------------------
    assert 0.5 < loss < 1.5, f"seeded loss out of the verified band: {loss}"
    norms = inspector.grad_norms(model)
    assert all(v is not None for v in norms.values()), "all six grads filled"
    assert norms["fc1.bias"] < 1e-6, (
        f"the pre-BN bias must be ~0 (measured {norms['fc1.bias']:.2e})"
    )
    for name, value in norms.items():
        if name != "fc1.bias":
            assert 0.05 < value < 5.0, f"{name} norm out of band: {value}"
    # --- determinism under the seed --------------------------------------
    model2 = inspector.build_model()
    loss2 = inspector.run_backward(model2)
    assert loss2 == loss, "two seeded runs must agree bit-exactly"
    assert inspector.grad_norms(model2) == norms
    # --- the freezer contract ---------------------------------------------
    assert frozen == ["fc1.bias", "bn.bias", "fc2.bias"]
    assert all(frozen_norms[n] is None for n in frozen), "frozen -> None"
    assert all(frozen_norms[n] is not None
               for n in param_rows if n not in frozen), "others trained"
    assert inspector.counts(frozen_model)["trainable_tensors"] == 3
    # --- the stale-grad trap ------------------------------------------------
    assert stale_model.fc2.bias.grad is not None, "stale grad kept"
    assert not stale_model.fc2.bias.requires_grad, "but it IS frozen"
    # --- the edge scenarios kept their promises ----------------------------
    missing = edges.scenario_missing_value()
    assert "state_dict keeps BOTH keys" in missing
    assert "raised TypeError" in missing, "parameters() has no such kwarg"
    empty = edges.scenario_empty_input()
    assert "0 parameters, 0 buffers, 0 state_dict keys" in empty
    assert "EMPTY answer" in empty, "the plain-attribute trap is shown"
    wrong = edges.scenario_wrong_type()
    assert wrong.startswith("caught TypeError")
    assert "torch Tensor or None required" in wrong
    extreme = edges.scenario_extreme_value()
    assert "140 state_dict keys" in extreme
    assert "table shape unchanged" in extreme
    # --- the figure ---------------------------------------------------------
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 54 verified")


if __name__ == "__main__":
    main()
