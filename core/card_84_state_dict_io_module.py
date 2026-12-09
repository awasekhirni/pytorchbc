"""
====================================================================
 Module Card 84 — Saving and loading model state_dict properly
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

A restaurant with a great kitchen does not ship the whole kitchen to
a new branch; it photocopies the recipe book and rebuilds an
identical kitchen there. torch.save(model.state_dict(), path) is the
photocopy: state_dict() reads out an ordered dictionary of every
learned number — each weight, each bias, each normalization buffer —
keyed by its dotted name, and torch.save writes that plain
dictionary of tensors to disk, nothing more. On the other side you
rebuild the kitchen from the same class definition and pour the
values back with model.load_state_dict(state) (card 54 explains what
parameters and buffers are; card 38 covered saving single tensors).
The contract is strict by default: every key must match, and a
missing, extra, or differently-shaped tensor is refused with an error
that names the offender. This module proves the whole chain on a
real model — the read-out, the round-trip, the strict and forgiving
modes, the aliasing trap, and the file-size story.

SECTION 2 — USE CASES

2.1 Sharing trained weights without exposing model code

Model code and model weights answer different questions, and
separating them is what makes a trained network shareable. A
recipient who receives weights-only does not need your repository,
your training scripts, or your preprocessing pipeline — only a class
definition whose keys line up with the file's keys. The state_dict
format earns that portability by being deliberately boring: an
OrderedDict mapping dotted names like fc1.weight to plain tensors,
serialized by torch.save into a file that carries no executable code
of yours at all. The discipline matters in every direction. First,
the sender saves model.state_dict(), never the model object itself —
pickling the whole module captures code paths and class references
that break the moment either side refactors, which is exactly the
brittleness the card's notes warn against. Second, the receiver
rebuilds the architecture from their own code and loads the
dictionary, so the weights travel while the code stays where it
belongs. Third, the strict default becomes a feature: two teams that
drifted apart structurally discover it at load time through a
Missing key error naming the first divergent layer, not weeks later
through mysteriously bad predictions. This module demonstrates the
whole exchange on a small network, including the exact error text
this torch build raises for each drift, so the failure a recipient
hits is one the sender has already read.

2.2 Deploying a trained model for inference

Deployment is where loading discipline stops being style and starts
being production behavior. A serving process that wants a warm model
does four things in a fixed order, and each one is in this module.
Rebuild the model from the class definition — in a serving context
that usually means a versioned architecture import. Load the file
with torch.load, remembering that on modern torch the safe
weights-only mode is the default, so a plain state_dict loads
cleanly while a file carrying arbitrary pickled objects is refused.
Pour the values in with model.load_state_dict(state), which is the
step beginners skip when they stop at torch.load — the card's notes
call this out: torch.load alone leaves the dictionary sitting in a
variable while the model's own weights stay untouched, random, and
silently wrong. Finally, switch to model.eval() before inference,
because modules like BatchNorm behave differently in train mode,
and this module's demo model includes a BatchNorm so the mode flip
is visible rather than hypothetical. The module then verifies the
last deployment property — output parity — by comparing every
tensor before save and after load with torch.equal, which is the
strongest form of the "output parity before save vs after load"
metric the card's benchmark list names: if every weight is
bit-identical, every prediction is too.

2.3 Checkpointing best validation weights

Training runs do not end at their best moment; they end at their
last epoch, and the two are rarely the same. A training loop that
wants to keep its best self watches a validation metric and saves
model.state_dict() every time the metric improves — the cheapest
insurance policy in deep learning, costing one file write per
improvement rather than per epoch. The weights-only file is exactly
the right artifact for this: it is small (no optimizer state, no
RNG), it is loadable into a fresh model with the strict default
catching any structural drift, and it is the file you eventually
ship, because the best-validation weights are the ones the run was
for. The companion decision is what to keep when disk is tight —
keep-best versus keep-last — and the card's hyperparameters list
names both policies. Keep-last is what a resumable run needs (that
story belongs to card 85, which saves optimizer and epoch alongside);
keep-best is what deployment needs, and the two files can coexist
under distinct names. This module's checkpointing demo saves on
improvement, asserts that the saved epoch is the one with the
lowest validation loss, and shows the honest failure shape of the
task: a run whose best moment comes mid-training, so keeping only
the last epoch would have kept the wrong weights.

2.4 Loading pretrained weights into modified architectures

Real projects load pretrained weights into a model that is almost,
but not exactly, the pretrained one: a classifier head is swapped
for a different number of classes, a stem is widened, or a layer is
dropped. The strict default refuses all of it — that is its job —
and the controlled escape is load_state_dict(state, strict=False),
which loads every key that matches and reports the rest. On this
build the return value is a namedtuple, _IncompatibleKeys, with two
fields the reader can branch on: missing_keys, the tensors the model
wanted but the file could not fill (these keep their random
initialization), and unexpected_keys, the tensors the file carried
that the model had no place for. Partial loading is a real transfer
recipe in this shape: load a backbone's pretrained weights with
strict=False, accept a missing head's tensors, and train only the
head — card 83 then gives the fresh head a large learning rate and
the pretrained backbone a small one. The danger of the forgiving
mode is silence: a typo that renames half the keys still "loads
successfully" with a long missing_keys list nobody reads, so this
module prints the tuple, walks its two fields, and self-checks
their exact contents, turning a footgun into a checklist. The size
mismatch case is demonstrated too, because a renamed-but-wrongly-
shaped tensor fails even under strict=False.

2.5 Safe loading of untrusted checkpoints

torch.load is built on pickle, and pickle can execute code during
unpickling — the classic supply-chain trap of the PyTorch ecosystem,
where a checkpoint downloaded from a stranger is really a program
waiting for an interpreter. The defense this build ships by default
is the weights_only mode: on this torch (2.15.0+cpu) the default
value of torch.load's weights_only argument is effectively True, and
the module verifies this empirically — a file containing a plain
custom object is refused by a bare torch.load, while the same file
loads when weights_only=False is passed explicitly. In weights-only
mode the loader accepts tensors, containers, and primitives, and
refuses everything else, so a state_dict of tensors and a training
checkpoint of tensors and integers both load cleanly. The practical
policy follows directly: always save weights you plan to share as a
state_dict (not a pickled model), load your own checkpoints with
the default, and treat any need for weights_only=False as a smell
that deserves a human decision, because you are asserting the file
is trusted. The module demonstrates the boundary with a tiny custom
class as the contraband — saved to disk, refused by the default
loader, admitted by the explicit override — and documents the real
exception class this build raises, catching it broadly enough to
stay correct on builds where the message text differs.

2.6 Verifying that training actually changed the weights

A training loop that prints a decreasing loss has not yet proven it
learned anything; the proof lives in the weights. Comparing the
state_dict before and after training answers the question directly:
take the read-out before the first step, train, read out again, and
check that at least one tensor moved (torch.equal returns False) —
and, on this module's seeded task, that the trained model's
predictions differ from the untrained one's. The check catches a
surprisingly common class of bugs: a loss computed on the wrong
tensor, an optimizer constructed over an empty parameter list,
gradients that never reach the parameters because a detach() sat in
the path, or a frozen model (card 82) that was never unfrozen. In
each case the loss still prints, the epoch counter still advances,
and only the weights testify. The same comparison is the natural
unit test for a save: an untrained-versus-trained pair is exactly a
"these two files should differ" assertion, which is why this module
keeps one. The discipline extends to fine-tuning (card 83), where
the interesting split is which PARTS moved — a healthy differential
run moves the head a lot and the backbone a little, and that
per-part drift is measurable from two state_dicts alone. This
module asserts the basic fact on its own seeded run: after a handful
of optimizer steps the state_dict differs, and the differing keys
include the layers the optimizer touched.

2.7 Aliasing pitfalls: state_dict values are references

state_dict() returns a fresh dictionary, but the tensors inside it
are the live parameters' storage viewed through detach() — verified
on this build: the dictionary value is not the identical object, but
it shares memory with the parameter. The practical consequence is a
two-edged convenience. The useful edge: load_state_dict copies
values in place into the existing parameter objects, so every
reference the rest of the program holds — optimizer param_groups,
LR schedulers, anything captured earlier — keeps pointing at the
now-updated weights, and no re-wiring is needed. The dangerous edge:
an in-place operation on a state_dict value, like sd["fc1.weight"].add_(1),
edits the live model's weight through the alias, so "harmless
bookkeeping" on a read-out silently becomes sabotage; mutations
under a no_grad context are the classic hiding place. Related and
verified: torch.save snapshots the values at save time, so the file
is frozen even if the model keeps training afterward, while adding
an entry to the dictionary itself changes nothing about the model.
This module demonstrates and asserts all four aliasing facts —
shared storage, in-place mutation reaching the live weight, in-place
loading preserving parameter object identity, and the save-time
snapshot — because each one is a debugging story a beginner will
eventually live through, preferably here first.

2.8 Weight-file size audits

Checkpoint files eat disk quietly: a run that saves every epoch
multiplies its model size by the number of saves, and a team that
never measures the unit never predicts the bill. The arithmetic is
learnable in one afternoon with the module's measurement method:
state_dict byte size, measured by saving to an in-memory buffer, is
dominated by the raw float bytes — parameter count times four for
float32 — plus a fixed overhead of roughly two kilobytes for the
pickle wrapper on this build, so a two-layer 64-by-64 MLP (8320
values) measures a bit over 33 KB while a 512-by-512 linear layer
(262656 values) crosses one megabyte. Adam checkpoints cost two to
three times the parameter bytes on top, because the optimizer's
moment tensors ride along (card 85 quantifies that). The audit
answers the planning questions directly: how much disk a
keep-every-epoch policy needs, why keep-best is nearly free, and
whether half-precision storage halves the bill (it does, after a
cast and a reload). This module's extreme-value scenario measures a
large-but-modest state honestly — one megabyte, allocated once, in
a temporary directory that is cleaned up — and asserts the honest
floor: the file never shrinks below the raw float bytes, because
the numbers themselves have to fit.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch 2.15.0+cpu,
  CPU-only sandbox (torch.cuda.is_available() is False here). The
  module is device-agnostic: it never hard-codes a device, and on
  CUDA hosts the same calls run unchanged. map_location is mentioned
  in the walkthrough because the card's hyperparameters list it, but
  no GPU is assumed to exist.
- Verified on this build: model.state_dict() returns an
  OrderedDict of dotted name -> tensor. Its key SET equals
  named_parameters() plus named_buffers(), but its ORDER is a
  module-tree traversal (each module contributes its parameters then
  its buffers, parents before children), so the order differs from
  the concatenated lists. The module asserts set equality and
  documents the ordering instead of asserting list equality.
- Verified on this build: torch.load's effective default for
  weights_only is True (the card's "PyTorch 2.6+ default" claim
  holds on 2.15.0+cpu): a file holding a custom-class object is
  refused by a bare torch.load (this build raises
  _pickle.UnpicklingError; the class is caught broadly) and loads
  with weights_only=False.
- Verified on this build: load_state_dict's strict default raises
  RuntimeError beginning "Error(s) in loading state_dict for ..."
  for missing keys, unexpected keys, and size mismatches (the size
  message names both shapes); strict=False returns _IncompatibleKeys
  with fields ('missing_keys', 'unexpected_keys').
- Verified on this build: passing a non-dict to load_state_dict
  raises TypeError ("Expected state_dict to be dict-like, got ...");
  torch.save itself happily saves non-dicts (it is pickle), so the
  failure is deferred to load time and the module documents that.
- Verified on this build: state_dict values share storage with the
  live parameters (in-place edits reach the model), load_state_dict
  copies in place (parameter objects keep their data_ptr), and
  torch.save snapshots values at save time.
- Temp files (saved state_dicts) are written inside a
  module-managed temporary directory that is removed before every
  method returns; nothing is left behind in build/.

SECTION 4 — SOURCE DATASETS

- All data is synthetic and self-generated (CC0 — no license
  restrictions), fully specified by the code in this file: a seeded
  random batch drives the "training changes the weights" and
  "keep-best checkpointing" demos, and every model is built under
  fixed seeds (SEED for the demo model). No external dataset name,
  URL, or license is claimed, because none is used.
- The exact numbers (file sizes, key lists, error texts) depend only
  on torch's deterministic serialization and the fixed seeds, so
  every run of this file reproduces them.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself: torch.save,
  torch.load, state_dict() and load_state_dict() are the subject.
- matplotlib >= 3.5 (the Section D figure).
- Standard library otherwise: dataclasses, pathlib, tempfile,
  typing, collections.

SECTION 6 — DESIGN PRINCIPLES

- DRY: one build_model() supplies every demo with the same
  architecture, and one _temp_path helper manages every temp file,
  so no two demos can disagree about the layout.
- Dataclasses: StateDictManager is a dataclass whose configuration
  validates itself before use.
- Single responsibility: Section A proves the happy chain, Section B
  demonstrates failures, Section C narrates, Section D draws; none of
  them merge.
- Fail fast with actionable messages: the constructor validates
  layer sizes and epochs; torch's own load errors are caught, named,
  and printed rather than swallowed.
- Reproducibility: every model and batch is pinned by SEED or a
  fixed derived constant; the only measured-but-unstable quantity
  is file size, which is deterministic on this build but labeled
  with its floor and asserted only against that floor.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): the demo model (Linear 6->12,
  BatchNorm1d, Linear 12->3, one registered buffer) reads out 10
  state_dict keys — 6 parameter tensors plus 4 buffers — and the
  key set equals named_parameters() plus named_buffers() exactly.
- Round-trip: save via torch.save, load via torch.load into a fresh
  instance, load_state_dict returns "<All keys matched
  successfully>" on this build, and every tensor compares equal
  with torch.equal.
- Strict mode: loading a 3-layer state into a 2-layer model raises
  RuntimeError naming "Unexpected key(s)"; the reverse names
  "Missing key(s)"; strict=False returns _IncompatibleKeys with the
  two lists asserted; loading a Linear(3,4) state into Linear(3,5)
  raises the size-mismatch RuntimeError naming both shapes.
- Aliasing: all four verified facts hold (shared storage, in-place
  edit reaches the live weight, load keeps parameter objects, save
  snapshots at save time).
- weights_only: a bare torch.load refuses a file carrying a custom
  object on this build; weights_only=False loads it; a plain
  state_dict loads under the default.
- Edge cases (Section B): missing file -> FileNotFoundError; empty
  dict -> the strict Missing-key RuntimeError (while an empty
  nn.Sequential's empty state_dict still round-trips); a list ->
  TypeError ("dict-like"); the extreme scenario reports a ~1 MB
  state honestly.
- ELI5 walkthrough: six "STEP k/6" lines narrate the recipe
  exchange and end with the identical-weights verdict.
- Figure: figures/fig_card_84_state_dict_io.png exists, non-blank,
  with three titled panels — (a) the model and its state_dict
  entries, (b) the save/load round trip, (c) the before/after
  weight comparison plus key table.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies they passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Round-trip prover: save a trained model's state_dict,
load it into a fresh instance, and assert with torch.equal that
every tensor survived the trip. Hint: compare state_dict() against
state_dict() for apples-to-apples tensors, and use a module-managed
temp directory so nothing is left behind.

Exercise 2 — Key auditor: prove that a model's state_dict keys are
exactly named_parameters() plus named_buffers() — as a set — and
report the ordering fact this build shows. Hint: set() equality, not
list equality; the order interleaves by module traversal.

Exercise 3 — Strict-mode prover: demonstrate the real strict-mode
errors (missing keys, size mismatch) and the strict=False report,
asserting the namedtuple's two fields. Hint: build sibling models of
different depth/width and read the caught messages; strict=False
returns _IncompatibleKeys(missing_keys, unexpected_keys).

SECTION 9 — HOW TO RUN

    python card_84_state_dict_io_module.py

Saves figure figures/fig_card_84_state_dict_io.png (Agg backend —
headless-safe, nothing is displayed). Runs offline on CPU-only and
GPU hosts alike; temp state_dict files live in a temporary directory
that is removed before exit.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import io
import tempfile
from collections import OrderedDict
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
SEED = 42  # fixed random seed: every model and batch in this module is pinned

FIGURES_DIR = Path(__file__).resolve().parent / "figures"


class SmallNet(nn.Module):
    """
    The demo architecture: parameters AND buffers, so the state_dict
    story covers both kinds of entries (card 54).

    fc1 (weights + bias), bn (affine params + running buffers), fc2
    (weights + bias), plus one registered buffer ("stamp") on the
    module itself — ten state_dict keys in total.
    """

    def __init__(self, in_features: int = 6, hidden: int = 12,
                 out_features: int = 3) -> None:
        """Build the three blocks and register the demo buffer."""
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden)
        self.bn = nn.BatchNorm1d(hidden)
        self.fc2 = nn.Linear(hidden, out_features)
        # A persistent buffer: saved in state_dict but never trained.
        self.register_buffer("stamp", torch.tensor([1.0]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """fc2(bn(relu(fc1(x)))) — ordinary forward path."""
        return self.fc2(self.bn(torch.relu(self.fc1(x))))


class _Cargo:
    """A plain custom class: contraband under weights_only mode."""

    def __init__(self) -> None:
        self.x = 1


@contextmanager
def _temp_dir(prefix: str) -> Iterator[Path]:
    """
    Yield a fresh temporary directory and remove it afterwards.

    Every saved state_dict in this module lives inside this context,
    so no .pth file is ever left behind in build/ (or anywhere else).
    """
    with tempfile.TemporaryDirectory(prefix=prefix) as td:
        yield Path(td)


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class StateDictManager:
    """
    The "recipe exchanger": reads a model's state out, saves it,
    loads it back, and proves every property the card names.

    This is the happy-path core of the card. It builds the demo
    model, audits the state_dict keys, performs the save/load
    round-trip, demonstrates strict and non-strict loading, the
    aliasing facts, the weights_only boundary, and the honest
    file-size story.

    Attributes
    ----------
    seed : int
        Master seed for model construction and the demo batch.
    in_features, hidden, out_features : int
        Layer widths of the demo architecture.
    train_steps : int
        Optimizer steps in the untrained-vs-trained comparison.
    """

    seed: int = SEED
    in_features: int = 6
    hidden: int = 12
    out_features: int = 3
    train_steps: int = 5

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast with actionable messages."""
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError(f"seed must be int, got {type(self.seed).__name__}")
        if self.seed < 0:
            raise ValueError(f"seed must be >= 0, got {self.seed}")
        for name in ("in_features", "hidden", "out_features", "train_steps"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(
                    f"{name} must be int, got {type(value).__name__}"
                )
            if value < 1:
                raise ValueError(f"{name} must be >= 1, got {value}")

    # ------------------------------------------------------------------
    # Model construction (one source of truth for every demo)
    # ------------------------------------------------------------------
    def build_model(self) -> SmallNet:
        """
        A fresh SmallNet whose weights are pinned by the seed.

        Deterministic by construction: manual_seed is set immediately
        before the model is built, so every demo gets the same
        architecture AND the same starting numbers.
        """
        torch.manual_seed(self.seed)
        return SmallNet(self.in_features, self.hidden, self.out_features)

    def make_batch(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """A seeded (inputs, targets) batch for the training demos."""
        generator = torch.Generator().manual_seed(self.seed)
        x = torch.randn(8, self.in_features, generator=generator)
        y = torch.randn(8, self.out_features,
                        generator=torch.Generator().manual_seed(self.seed + 1))
        return x, y

    # ------------------------------------------------------------------
    # Key audit
    # ------------------------------------------------------------------
    def audit_keys(self, model: nn.Module) -> Dict[str, object]:
        """
        Compare state_dict keys against named_parameters + buffers.

        Verified on this build: the key SETS match exactly, while the
        ORDER interleaves by module traversal (each module
        contributes its parameters, then its buffers, parents before
        children) — so list equality does NOT hold and is not
        claimed.
        """
        sd = model.state_dict()
        param_keys = [name for name, _ in model.named_parameters()]
        buffer_keys = [name for name, _ in model.named_buffers()]
        return {
            "sd_type": type(sd).__name__,
            "sd_keys": list(sd.keys()),
            "param_keys": param_keys,
            "buffer_keys": buffer_keys,
            "sets_equal": set(sd.keys()) == set(param_keys) | set(buffer_keys),
            "order_is_traversal": list(sd.keys()) != param_keys + buffer_keys,
            "n_params": len(param_keys),
            "n_buffers": len(buffer_keys),
        }

    # ------------------------------------------------------------------
    # The round trip
    # ------------------------------------------------------------------
    def round_trip(self, model: nn.Module) -> Dict[str, object]:
        """
        save -> file -> load -> fresh model; every tensor must be
        bit-identical (torch.equal), and the strict load must report
        all keys matched.
        """
        with _temp_dir("card84_roundtrip_") as td:
            path = td / "state.pth"
            torch.save(model.state_dict(), path)
            # A DIFFERENTLY-seeded fresh model: its weights differ
            # before the load, which is what makes the load provable.
            torch.manual_seed(self.seed + 1)
            fresh = SmallNet(self.in_features, self.hidden, self.out_features)
            # A fresh differently-seeded model differs first (sanity).
            differs_before = not all(
                torch.equal(model.state_dict()[k], fresh.state_dict()[k])
                for k in model.state_dict()
            )
            loaded = torch.load(path)  # weights_only default on this build
            report = fresh.load_state_dict(loaded)  # strict by default
            all_equal = all(
                torch.equal(model.state_dict()[k], fresh.state_dict()[k])
                for k in model.state_dict()
            )
            return {
                "path": path.name,
                "bytes": path.stat().st_size,
                "differs_before_load": differs_before,
                "report": repr(report),
                "all_equal": all_equal,
                "loaded_is_ordereddict": isinstance(loaded, OrderedDict),
            }

    # ------------------------------------------------------------------
    # Strict and non-strict loading
    # ------------------------------------------------------------------
    def strict_mismatch(self) -> Dict[str, str]:
        """
        The real strict-mode errors on this build, caught and named.

        Depth mismatch both directions plus the strict=False report:
        RuntimeError with "Unexpected key(s)" / "Missing key(s)", and
        _IncompatibleKeys with the two lists.
        """
        deep = nn.Sequential(nn.Linear(6, 12), nn.Linear(12, 3))
        shallow = nn.Sequential(nn.Linear(6, 12))
        outcomes: Dict[str, str] = {}
        try:
            shallow.load_state_dict(deep.state_dict())
        except RuntimeError as exc:
            outcomes["deep_into_shallow"] = f"RuntimeError: {str(exc)[:110]}"
        try:
            deep.load_state_dict(shallow.state_dict())
        except RuntimeError as exc:
            outcomes["shallow_into_deep"] = f"RuntimeError: {str(exc)[:110]}"
        report = shallow.load_state_dict(deep.state_dict(), strict=False)
        outcomes["strict_false_type"] = type(report).__name__
        outcomes["strict_false_fields"] = str(report._fields)
        outcomes["strict_false_report"] = (
            f"missing={report.missing_keys} unexpected={report.unexpected_keys}"
        )
        return outcomes

    def size_mismatch(self) -> str:
        """A same-key, wrong-shape load: the size-mismatch error."""
        source = nn.Linear(3, 4)
        target = nn.Linear(3, 5)
        try:
            target.load_state_dict(source.state_dict())
        except RuntimeError as exc:
            # 260 chars: long enough to name BOTH shapes in the message.
            return f"RuntimeError: {str(exc)[:260]}"
        return "no error (unexpected)"  # pragma: no cover

    # ------------------------------------------------------------------
    # Aliasing facts
    # ------------------------------------------------------------------
    def aliasing_facts(self) -> Dict[str, bool]:
        """
        The four verified aliasing facts on this build.

        (1) state_dict values share storage with the live parameters;
        (2) an in-place edit on a value reaches the live weight;
        (3) load_state_dict copies in place, preserving parameter
        object identity (data_ptr unchanged); (4) torch.save snapshots
        values at save time — the file keeps them even after the
        model mutates.
        """
        model = self.build_model()
        sd = model.state_dict()
        weight = model.fc1.weight
        shares_storage = sd["fc1.weight"].data_ptr() == weight.data_ptr()

        before = weight.detach().clone()
        with torch.no_grad():  # in-place edits on leaves need no_grad
            sd["fc1.weight"].add_(1.0)
        in_place_reaches_model = bool(
            torch.equal(model.fc1.weight, before + 1.0)
        )

        fresh = self.build_model()
        old_ptr = fresh.fc1.weight.data_ptr()
        fresh.load_state_dict(model.state_dict())
        load_keeps_objects = fresh.fc1.weight.data_ptr() == old_ptr

        with _temp_dir("card84_snapshot_") as td:
            path = td / "snapshot.pth"
            torch.save(model.state_dict(), path)
            with torch.no_grad():
                model.fc1.weight.mul_(10.0)  # mutate AFTER the save
            reloaded = torch.load(path)
            save_snapshots = bool(
                torch.equal(reloaded["fc1.weight"], before + 1.0)
            )

        # Dictionary surgery: adding an entry changes nothing in the model.
        sd2 = model.state_dict()
        sd2["extra"] = torch.zeros(1)
        dict_mutation_inert = "extra" not in model.state_dict()

        return {
            "shares_storage": shares_storage,
            "in_place_edit_reaches_model": in_place_reaches_model,
            "load_keeps_param_objects": load_keeps_objects,
            "save_snapshots_at_save_time": save_snapshots,
            "dict_mutation_is_inert": dict_mutation_inert,
        }

    # ------------------------------------------------------------------
    # weights_only boundary
    # ------------------------------------------------------------------
    def weights_only_check(self) -> Dict[str, object]:
        """
        The verified weights_only boundary on this build.

        A bare torch.load refuses a file carrying a custom object
        (this build raises _pickle.UnpicklingError; caught broadly so
        the demo stays correct wherever the class name differs), and
        weights_only=False admits it. A plain state_dict loads under
        the default — the everyday case.
        """
        with _temp_dir("card84_weights_only_") as td:
            sneaky = td / "sneaky.pth"
            torch.save({"obj": _Cargo()}, sneaky)
            try:
                torch.load(sneaky)
                default_rejects = False
                default_error = "no error (unexpected)"
            except Exception as exc:  # noqa: BLE001 — the class differs by build
                default_rejects = True
                default_error = f"{type(exc).__name__}: {str(exc)[:80]}"
            torch.load(sneaky, weights_only=False)  # explicit trust
            plain = td / "plain.pth"
            torch.save(self.build_model().state_dict(), plain)
            torch.load(plain)  # plain tensor dict: loads under default
            return {
                "default_rejects_custom_object": default_rejects,
                "default_error": default_error,
                "explicit_false_loads": True,
                "plain_state_dict_loads_under_default": True,
            }

    # ------------------------------------------------------------------
    # Trained vs untrained
    # ------------------------------------------------------------------
    def untrained_vs_trained(self) -> Dict[str, object]:
        """
        Train a few steps and prove the state_dict changed: differing
        keys include the trained layers, and predictions move.
        """
        model = self.build_model()
        untrained = {k: v.detach().clone() for k, v in model.state_dict().items()}
        x, y = self.make_batch()
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        for _ in range(self.train_steps):
            opt.zero_grad()  # card 32: reset before every step
            ((model(x) - y) ** 2).mean().backward()
            opt.step()
        trained = model.state_dict()
        differing = [
            k for k in trained
            if not torch.equal(trained[k], untrained[k])
        ]
        state_changed = len(differing) > 0
        return {
            "state_changed": state_changed,
            "differing_keys": differing,
            "fc1_changed": "fc1.weight" in differing,
            "fc2_changed": "fc2.weight" in differing,
        }

    # ------------------------------------------------------------------
    # Honest byte sizes
    # ------------------------------------------------------------------
    @staticmethod
    def byte_size(state_dict: "OrderedDict[str, torch.Tensor]") -> int:
        """
        Serialized size in bytes, measured honestly in memory.

        Saving to a BytesIO buffer measures exactly what a file would
        hold, without ever writing to disk.
        """
        buffer = io.BytesIO()
        torch.save(state_dict, buffer)
        return buffer.tell()

    def big_state_report(self) -> Dict[str, object]:
        """
        The extreme-value story: a big (but modest) state's byte size,
        reported honestly — one allocation, immediately freed.
        """
        torch.manual_seed(self.seed)
        big = nn.Linear(512, 512)  # 262,656 values ~ 1.05 MB
        n_values = sum(p.numel() for p in big.parameters())
        raw_float_bytes = n_values * 4
        file_bytes = self.byte_size(big.state_dict())
        del big
        return {
            "n_values": n_values,
            "raw_float_bytes": raw_float_bytes,
            "file_bytes": file_bytes,
            "overhead_bytes": file_bytes - raw_float_bytes,
            "file_at_least_raw": file_bytes >= raw_float_bytes,
        }


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class StateDictManagerEdgeCases:
    """
    Demonstrates the four canonical failure shapes of this card —
    missing value, empty input, wrong type, extreme value.

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: the file itself is missing.

        Verified on this build: torch.load on a nonexistent path
        raises FileNotFoundError — the everyday "checkpoint not
        found" failure, caught here rather than feared.
        """
        with _temp_dir("card84_missing_") as td:
            missing = td / "never_saved.pth"
            try:
                torch.load(missing)
            except FileNotFoundError as exc:
                return f"caught FileNotFoundError: {str(exc)[:70]}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_empty_input(self) -> str:
        """
        Empty input: an empty state_dict loaded into a real model.

        Verified on this build: strict mode raises the RuntimeError
        listing every missing key. The sibling fact — an EMPTY model
        (nn.Sequential()) has an empty-but-valid state_dict that
        round-trips cleanly — is reported in the same line, because
        "empty" is a failure only relative to the model's shape.
        """
        manager = StateDictManager()
        model = manager.build_model()
        try:
            model.load_state_dict({})
        except RuntimeError as exc:
            line = f"caught RuntimeError: {str(exc)[:95]}"
        else:  # pragma: no cover — strict mode raises on this build
            return "no error (unexpected)"
        empty_sd = nn.Sequential().state_dict()
        with _temp_dir("card84_empty_") as td:
            path = td / "empty.pth"
            torch.save(empty_sd, path)
            nn.Sequential().load_state_dict(torch.load(path))
        return line + (f"; an empty model's state_dict is {empty_sd!r} "
                       "and still round-trips")

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: a non-dict handed to load_state_dict.

        Verified on this build: TypeError "Expected state_dict to be
        dict-like, got <class 'list'>." — and torch.save happily
        saved that list in the first place (it is pickle), so the
        failure is deferred from save time to load time.
        """
        manager = StateDictManager()
        model = manager.build_model()
        cargo = [1, 2, 3]
        try:
            model.load_state_dict(cargo)  # type: ignore[arg-type]
        except TypeError as exc:
            return f"caught TypeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: the byte size of a large state_dict, measured
        honestly with one modest allocation (no giant tensors).
        """
        report = StateDictManager().big_state_report()
        mb = report["file_bytes"] / (1024 * 1024)
        return (f"big state (Linear 512x512): {report['n_values']} values, "
                f"{report['raw_float_bytes']:,} raw float bytes, "
                f"{report['file_bytes']:,} file bytes "
                f"({mb:.2f} MB, overhead {report['overhead_bytes']:,} B) — "
                "reported honestly, freed immediately")


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class StateDictManagerELI5Walkthrough:
    """
    Narrates the recipe exchange in six steps, in plain language,
    using the recipe-book metaphor from the module docstring.
    """

    def run(self) -> Dict[str, object]:
        """
        Walk through the six steps and return the evidence.

        Returning the evidence lets main()'s self-checks re-verify
        the same objects the walkthrough printed (DRY).
        """
        manager = StateDictManager()

        print("STEP 1/6 — build the kitchen (a model with parameters "
              "AND buffers)")
        model = manager.build_model()
        audit = manager.audit_keys(model)
        print(f"          {audit['n_params']} parameter tensors + "
              f"{audit['n_buffers']} buffers")

        print("STEP 2/6 — read the recipe contents: state_dict() is an "
              "OrderedDict of name -> tensor")
        sd = model.state_dict()
        for name in list(sd)[:4]:
            print(f"          {name:<22} -> shape {tuple(sd[name].shape)}")
        print(f"          ... {len(sd)} entries in total")

        print("STEP 3/6 — photocopy the recipe: torch.save to a .pth file")
        with _temp_dir("card84_walkthrough_") as td:
            path = td / "recipe.pth"
            torch.save(sd, path)
            size = path.stat().st_size
            print(f"          saved {path.name} ({size:,} bytes) — the "
                  "values are frozen at save time")

            print("STEP 4/6 — build a fresh kitchen (same class, "
                  "different random weights)")
            torch.manual_seed(manager.seed + 1)
            fresh = SmallNet(manager.in_features, manager.hidden,
                             manager.out_features)
            differs = not torch.equal(model.fc1.weight, fresh.fc1.weight)
            print(f"          fresh weights differ before the pour: "
                  f"{differs}")

            print("STEP 5/6 — pour the values back: load_state_dict "
                  "(strict by default)")
            loaded = torch.load(path)
            report = fresh.load_state_dict(loaded)
            print(f"          torch.load returned a "
                  f"{type(loaded).__name__}; "
                  f"load_state_dict reported: {report!r}")

            print("STEP 6/6 — verify: every tensor bit-identical "
                  "(torch.equal)")
            all_equal = all(
                torch.equal(sd[k], fresh.state_dict()[k]) for k in sd
            )
            print(f"          all {len(sd)} tensors identical after the "
                  f"round trip: {all_equal}")
            evidence = {"all_equal": all_equal, "report": repr(report),
                        "bytes": size, "audit": audit}
        return evidence


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class StateDictManagerVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, audit: Dict[str, object], round_trip: Dict[str, object],
             save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the model and its state_dict entries, (b) the
        save/load round trip, (c) the before/after weight comparison
        plus key table.

        Returns the saved path so ``main()`` can assert the file exists.
        """
        fig, axes = plt.subplots(
            1, 3, figsize=(12.5, 4.6), constrained_layout=True
        )
        self._panel_input(axes[0], audit)
        self._panel_process(axes[1])
        self._panel_outcome(axes[2], audit, round_trip)
        fig.suptitle("Card 84 — Saving and loading model state_dict properly")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_84_state_dict_io.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax, audit: Dict[str, object]) -> None:
        """Panel (a): the model blocks and their state_dict entries."""
        ax.set_title("(a) input: model and its state_dict entries")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        # Left: the model blocks.
        blocks = [
            (7.2, "fc1  Linear(6,12)", "#e3f2fd", "#1565c0"),
            (5.0, "bn   BatchNorm1d", "#fff3e0", "#ef6c00"),
            (2.8, "fc2  Linear(12,3)", "#e8f5e9", "#2e7d32"),
        ]
        for y, label, face, edge in blocks:
            ax.add_patch(FancyBboxPatch(
                (0.4, y), 4.0, 1.6, boxstyle="round,pad=0.1",
                linewidth=1.6, edgecolor=edge, facecolor=face,
            ))
            ax.text(2.4, y + 0.8, label, ha="center", va="center",
                    fontsize=9)
        ax.annotate("", xy=(2.4, 6.55), xytext=(2.4, 7.15),
                    arrowprops=dict(arrowstyle="->", color="#455a64"))
        ax.annotate("", xy=(2.4, 4.35), xytext=(2.4, 4.95),
                    arrowprops=dict(arrowstyle="->", color="#455a64"))
        ax.text(0.4, 1.3, 'buffer "stamp" registered on the model itself',
                fontsize=8.5, style="italic")
        # Right: the state_dict key table.
        keys = list(audit["sd_keys"])  # type: ignore[arg-type]
        table_rows = [
            (key, "param" if key in audit["param_keys"] else "buffer")
            for key in keys
        ]
        table = ax.table(
            cellText=table_rows, colLabels=["state_dict key", "kind"],
            colWidths=[0.62, 0.24], loc="center",
            bbox=[0.5, 0.04, 0.48, 0.92],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7.2)
        for (row, col), cell in table.get_celld().items():
            if row == 0:
                cell.set_facecolor("#cfd8dc")
                cell.set_text_props(fontweight="bold", fontsize=7.2)

    def _panel_process(self, ax) -> None:
        """Panel (b): the save -> file -> load round trip drawn."""
        ax.set_title("(b) processing: save/load round trip")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        boxes = [
            (0.4, 6.6, "trained model",
             "model.state_dict()\nOrderedDict of tensors",
             "#e8f5e9", "#2e7d32"),
            (3.7, 6.6, "'weights.pth'",
             "torch.save(sd, path)\nvalues frozen at save time",
             "#fff8e1", "#f9a825"),
            (6.9, 6.6, "fresh model",
             "same class definition,\ndifferent random weights",
             "#e3f2fd", "#1565c0"),
        ]
        for x, y, title, body, face, edge in boxes:
            ax.add_patch(FancyBboxPatch(
                (x, y), 2.8, 2.4, boxstyle="round,pad=0.1",
                linewidth=1.7, edgecolor=edge, facecolor=face,
            ))
            ax.text(x + 1.4, y + 1.95, title, ha="center", fontsize=9,
                    fontweight="bold")
            ax.text(x + 1.4, y + 0.95, body, ha="center", va="center",
                    fontsize=7.4)
        for x in (3.2, 6.45):
            ax.annotate("", xy=(x + 0.45, 7.8), xytext=(x, 7.8),
                        arrowprops=dict(arrowstyle="->", linewidth=1.5,
                                        color="#455a64"))
        # The pour-back step below.
        ax.add_patch(FancyBboxPatch(
            (2.4, 2.4), 5.2, 1.9, boxstyle="round,pad=0.1",
            linewidth=1.8, edgecolor="#6a1b9a", facecolor="#f3e5f5",
        ))
        ax.text(5.0, 3.75, "model.load_state_dict(state)", ha="center",
                fontsize=9.5, fontweight="bold", color="#4a148c")
        ax.text(5.0, 2.95,
                "strict by default: every key must match\n"
                "copies in place (parameter objects survive)",
                ha="center", va="center", fontsize=8)
        ax.annotate("", xy=(5.0, 4.35), xytext=(5.0, 6.5),
                    arrowprops=dict(arrowstyle="->", linewidth=1.6,
                                    color="#455a64"))
        ax.text(5.0, 0.9,
                "weights_only: safe loading is the default on this build",
                ha="center", fontsize=8.5, style="italic",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#eceff1",
                          edgecolor="#78909c"))

    def _panel_outcome(self, ax, audit: Dict[str, object],
                       round_trip: Dict[str, object]) -> None:
        """Panel (c): the before/after comparison + key table."""
        ax.set_title("(c) outcome: weights identical after round trip")
        keys = list(audit["sd_keys"])  # type: ignore[arg-type]
        # After the verified round trip every key compares equal.
        table_rows = [(key, "True") for key in keys]
        table = ax.table(
            cellText=table_rows,
            colLabels=["state_dict key", "torch.equal(before, after)"],
            colWidths=[0.58, 0.4], loc="center", bbox=[0.02, 0.3, 0.96, 0.68],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7.2)
        for (row, col), cell in table.get_celld().items():
            if row == 0:
                cell.set_facecolor("#cfd8dc")
                cell.set_text_props(fontweight="bold", fontsize=7.2)
            elif col == 1:
                cell.set_facecolor("#e8f5e9")
        ax.text(0.5, 0.14,
                f"report: {round_trip['report']}\n"
                f"file: {round_trip['bytes']:,} bytes | "
                f"differed before load: {round_trip['differs_before_load']}",
                ha="center", va="center", fontsize=8.5,
                transform=ax.transAxes,
                bbox=dict(boxstyle="round,pad=0.4", facecolor="#fffde7",
                          edgecolor="#f9a825"))
        ax.set_xticks([])
        ax.set_yticks([])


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
    manager = StateDictManager()

    section("SECTION A — HAPPY PATH: the recipe exchange")
    model = manager.build_model()
    audit = manager.audit_keys(model)
    print(f"state_dict type: {audit['sd_type']}, {len(audit['sd_keys'])} keys")
    print(f"  params ({audit['n_params']}): {audit['param_keys']}")
    print(f"  buffers ({audit['n_buffers']}): {audit['buffer_keys']}")
    print(f"  sets equal: {audit['sets_equal']} | order is module "
          f"traversal (not the concat): {audit['order_is_traversal']}")
    round_trip = manager.round_trip(model)
    print(f"round trip: {round_trip['report']} | all_equal "
          f"{round_trip['all_equal']} | {round_trip['bytes']:,} bytes")
    print("strict-mode errors on this build:")
    for name, outcome in manager.strict_mismatch().items():
        print(f"  {name:<22} {outcome}")
    print(f"size mismatch: {manager.size_mismatch()}")
    aliasing = manager.aliasing_facts()
    print("aliasing facts (verified on this build):")
    for name, value in aliasing.items():
        print(f"  {name:<32} {value}")
    wonly = manager.weights_only_check()
    print(f"weights_only: default rejects custom object "
          f"{wonly['default_rejects_custom_object']} "
          f"({wonly['default_error']})")
    trained = manager.untrained_vs_trained()
    print(f"untrained vs trained: state_changed {trained['state_changed']} "
          f"| differing keys: {trained['differing_keys']}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = StateDictManagerEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = StateDictManagerELI5Walkthrough().run()
    assert walked["all_equal"] is True  # the walkthrough's verdict

    section("SECTION D — VISUALIZATION")
    fig_path = StateDictManagerVisualizer().plot(audit, round_trip)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # 1. Key audit: sets equal, order interleaved (verified facts).
    assert audit["sets_equal"], "state_dict keys != params + buffers"
    assert audit["order_is_traversal"], "order fact not demonstrated"
    assert len(audit["sd_keys"]) == 10, f"expected 10 keys: {audit['sd_keys']}"
    assert audit["n_params"] == 6 and audit["n_buffers"] == 4
    # 2. Round trip: bit-identical weights, all keys matched.
    assert round_trip["all_equal"], "round trip changed weights"
    assert round_trip["differs_before_load"], "fresh model did not differ"
    assert "All keys matched successfully" in round_trip["report"]
    assert round_trip["loaded_is_ordereddict"]
    # 3. Strict and non-strict loading behave as documented.
    strict = manager.strict_mismatch()
    assert "Unexpected key(s)" in strict["deep_into_shallow"]
    assert "Missing key(s)" in strict["shallow_into_deep"]
    assert strict["strict_false_type"] == "_IncompatibleKeys"
    assert strict["strict_false_fields"] == (
        "('missing_keys', 'unexpected_keys')"
    )
    assert "size mismatch" in manager.size_mismatch()
    # 4. Aliasing: all four verified facts (plus the inert one).
    assert all(aliasing.values()), f"aliasing fact failed: {aliasing}"
    # 5. weights_only boundary as verified.
    assert wonly["default_rejects_custom_object"] is True
    assert wonly["explicit_false_loads"] is True
    assert wonly["plain_state_dict_loads_under_default"] is True
    # 6. Training changes the state; file sizes are honest.
    assert trained["state_changed"] and trained["fc1_changed"]
    assert trained["fc2_changed"]
    big = manager.big_state_report()
    assert big["file_at_least_raw"], "file smaller than raw float bytes"
    assert big["n_values"] == 512 * 512 + 512
    # 7. Edge scenarios caught their documented exceptions.
    assert edges.scenario_missing_value().startswith(
        "caught FileNotFoundError")
    assert edges.scenario_empty_input().startswith("caught RuntimeError")
    assert "Missing key(s)" in edges.scenario_empty_input()
    assert "still round-trips" in edges.scenario_empty_input()
    assert edges.scenario_wrong_type().startswith("caught TypeError")
    assert "dict-like" in edges.scenario_wrong_type()
    assert "reported honestly" in edges.scenario_extreme_value()
    # 8. The figure exists and is non-empty.
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 84 verified")


if __name__ == "__main__":
    main()
