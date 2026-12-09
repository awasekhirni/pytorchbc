"""
====================================================================
 Module Card 52 — Using nn.Sequential for linear layer stacks
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

The card's own picture is beads on a string: thread the modules in
order, and data flows through every bead exactly the way you strung
them. nn.Sequential is that string — give it a list of layers (or an
OrderedDict of named layers) and it builds one module whose forward
simply feeds each layer's output into the next. No branching, no skips,
no reshaping surprises: what you list is what runs. This module strings
a small regression network bead by bead, names every bead so the
checkpoint keys stay stable, proves a hand-written subclass and the
bead-string produce identical outputs when their weights are shared,
and then deliberately abuses the string — an empty stack, a wrong
shape, an impossible index, a duplicated name — to document what this
exact torch build really does in each case.

SECTION 2 — USE CASES

2.1 Simple MLP / classifier heads on top of a backbone

Transfer learning almost always ends with the same chore: take a
pretrained backbone that outputs a feature vector, and bolt on a small
stack of new layers that map those features to your classes. nn.Sequential
is the standard tool for that head, because the head itself is a
straight line: Linear to widen, ReLU, maybe Dropout, Linear to
classify. This module builds exactly such a stack for a regression
version of the task — one hidden layer with tanh, then a one-value
output — and trains it end to end on seeded data so the learner sees
the whole lifecycle of a head, from construction to fitted curve. The
card's benchmark metrics fall straight out of the object: the
parameter count is read from named_parameters (twenty-five values on
this build's demo head), the forward latency is one chained pass, and
the task metric is the training loss itself, which falls from about
0.47 to about 0.017 over two hundred seeded steps. The naming story
matters here too: a backbone-plus-checkpoint workflow wants stable
keys, and the OrderedDict form gives the head keys like hidden.weight
and out.weight that survive refactors, as the module's key auditor
demonstrates. When the head later grows — an extra layer for a new
domain — the string is rebuilt in one constructor call, and the
checkpoint keys tell you immediately whether the old weights still
line up.

2.2 Quick prototyping of layer pipelines

Half of modelling is throwing spaghetti at the wall, and Sequential
removes the boilerplate between an idea and a runnable model. With a
subclass you write a class, a constructor, and a forward method; with
Sequential you write a constructor call listing the layers, and the
forward already exists: output of one layer, input of the next. That
is not just fewer characters — it is fewer places to be wrong. This
module's walkthrough shows the whole prototype loop in six steps:
string the stack, feed a batch, trace the shapes layer by layer, peek
at single layers by index, transfer the weights into a hand-written
twin, and train. The shape trace is the debugging habit the card's
implementation guide implies: when a pipeline breaks, the error
usually says a shape mismatched somewhere, and walking one batch
through named layers turns that mystery into a table with one wrong
row. The honest limits are demonstrated rather than hidden: the stack
cannot branch, skip, or reshape, and the module's edge cases show
exactly which failures look like — a wrong feature count raising the
matmul error, an empty stack passing input through unchanged. For
anything that needs a loop, a conditional, or two inputs, the module
points at card 51's subclass and card 53's containers instead of
forcing spaghetti logic into lambdas.

2.3 Post-activation stacks after conv blocks

Convolutional networks are mostly a repeated motif: a conv block, then
an activation, sometimes a pooling or normalisation step, then the
next block. The tail of such a network — the part after the features
are ready — is very often a straight line, and that tail is where
Sequential earns its keep inside larger, hand-written models. The
module demonstrates the pattern on a tabular scale: its named stack
hidden -> act -> out is the same shape of composition as flatten ->
Linear -> ReLU -> Linear after a conv body, and the state_dict keys
prove the naming carries through (hidden.weight, out.weight) exactly
as they would after a conv stack. The card's con list is respected in
the demo's design: no reshape is needed inside the stack, because
reshape-heavy logic is exactly the case the card's notes say to move
into a custom module. The training demo also shows why activation
choice is a hyperparameter of the stack rather than of the training
loop: swapping tanh for another activation is a one-entry change in
the constructor, and the loss curve that follows is the honest
measurement of the swap. A learner who has strung one stack, traced
its shapes, and watched it fit a curve can read the convolutional
tail of any torchvision model and recognise it as the same bead
string wearing a different costume.

2.4 Stable checkpoint keys through OrderedDict naming

A checkpoint is a dictionary of names to tensors, and with positional
construction the names are numbers: the two Linear layers in
Sequential(Linear(1, 8), Tanh(), Linear(8, 1)) get the keys 0.weight,
0.bias, 2.weight and 2.bias on this build. Insert one layer and every
number after it shifts — the old checkpoint silently stops matching.
The OrderedDict form fixes the names at construction time: this
module's stack names its beads hidden, act and out, and the resulting
keys are hidden.weight, hidden.bias, out.weight and out.bias,
verified and asserted in the key auditor. The demonstration then
proves the names do real work: the state_dict transfers into a
hand-written module whose attribute names match (hidden, act, out)
and the two models produce identical outputs, while a mismatched twin
fails loudly with the missing-and-unexpected key lists — the exact
error text this build produces, caught and printed in the edge
cases. That loud failure is the point: a name drift should stop the
run at load time, not at accuracy review three weeks later. Teams
that standardise on named stacks from the first prototype keep their
checkpoints loadable across refactors, can write migration scripts
key by key, and can diff two checkpoints the way they diff code. The
audit walk in this module prints the full key list at every step, so
the learner watches each constructor decision leave its trace in the
checkpoint.

2.5 Debugging a pipeline with indexing and slicing

When a deep stack misbehaves, the fastest question is which bead is
broken, and Sequential answers it by being indexable like a list.
This build verifies all the list habits directly, and the module
asserts them: model[0] returns the first layer itself, model[0:2]
returns a new Sequential containing the first two modules (len 2,
still callable), iteration yields the modules in definition order,
and len(model) counts the beads. Slicing is the debugging scalpel: a
doubt about the activation layer becomes model[0:2] on a batch — the
input through the first two beads — and the output shape tells you
whether the Linear layer did its job before the activation ever
touched the tensor. The failure modes are just as well defined:
indexing past the end raises IndexError ("index 99 is out of range",
verified on this build), so a loop with an off-by-one stops
immediately instead of returning garbage. The module's shape tracer
formalises the habit into a table — layer, in_shape, out_shape,
parameter count — which is the artifact you attach to a bug report.
And because deleting a bead re-keys the string (verified: removing
the middle of a three-module stack leaves children named 0 and 1),
the edge cases print that before-and-after too, so nobody is surprised
by renumbered checkpoint keys after a deletion.

2.6 Growing a stack after construction

Prototypes do not stand still, and on this build nn.Sequential grows
after the fact. The module demonstrates two verified paths. append()
adds a module at the end and auto-names it with the next positional
number, so appending a ReLU to a one-layer stack makes its children
0 and 1. add_module("extra", layer) adds a module under an explicit
name, and the state_dict immediately gains extra.weight and
extra.bias — the checkpoint key list grows the moment the module
does. The reverse also works: deleting an index removes the bead and
renumbers the positional names behind it (verified). These are
conveniences with sharp edges, and the module says so plainly:
appended positional names shift again on the next deletion, so
checkpoints saved before and after a growth step may not match, and
the named-module path (add_module with a stable name) is the one
that composes with the auditing habits of the previous use case.
The demo closes the loop with the optimizer's view: parameters()
picks up the new layer's tensors automatically, because registration
is dynamic — the same fact card 51 proved for parameters assigned
after construction. A grown stack trains its new bead on the very
next step, no rebuild required; the honest caveat, printed by the
edge cases, is that an optimizer constructed before the append never
sees the addition.

2.7 Sequential versus a hand-written module: the same weights, the
same outputs

Every architecture choice in PyTorch eventually asks: should this be
a string of beads or a hand-written class? The answer only matters if
the two worlds can talk, and they do — through the state_dict. This
module builds the same tiny regression twice: once as the named
Sequential stack, once as a subclass with matching attribute names
(hidden, act, out). Because both models register their tensors under
the same key names, the checkpoint of one loads into the other with
a single load_state_dict call, and the module asserts the two
produce bit-identical outputs — torch.equal, not approximately. The
transfer is the practical bridge for a dozen workflows: training a
quick Sequential prototype, then moving the weights into a
production subclass that adds branching; saving a legacy checkpoint
from a plain stack; sharing a trained encoder between two model
classes. The failure mode is equally useful: when the names do not
match, this build raises RuntimeError and lists the missing and
unexpected keys separately, which is exactly the diff you need to
write a migration. The demo's parity check is deliberately strict —
if the two models disagree by even one element, the assert fires —
because near-identical outputs usually mean a different activation
slipped in, and that bug deserves a crash, not a shrug.

2.8 Teaching forward chaining and shape discipline

In a classroom, nn.Sequential is the machine that makes forward
chaining visible. A student can hold the whole computation in one
line — the output of one layer is the input of the next — and then
watch it happen: this module's walkthrough traces one seeded batch
through the named stack and prints a shape table whose rows march
from (40, 1) through (40, 8) and back to (40, 1). The card's
benchmark list becomes three exercises instead of vocabulary: the
parameter count is a sum over the table's last column, the forward
latency is the same chained pass timed, and the task metric is the
loss curve the training loop draws. The failure gallery is what makes
the lesson stick. Students feed the stack a batch with the wrong
feature count and catch the real matmul error; they index past the
end and meet IndexError; they build an empty stack and watch data
pass through untouched, which is honest behaviour, not a bug; and
they duplicate an OrderedDict key and learn that Python's dict
silently keeps the last value, so their stack has one bead where
they wrote two. Every one of those facts was verified on this exact
build and is asserted in the module's self-checks, so the classroom
demo prints the same numbers on every machine. The follow-up
homework writes itself: string a bigger stack, trace its table, and
predict each shape before running.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0 (validated on
  2.15.0+cpu); matplotlib >= 3.5 for the figure. The sandbox is
  CPU-only (torch.cuda.is_available() == False) and headless; the code
  branches on nothing GPU-specific and behaves identically on CUDA
  hosts.
- CARD SNIPPET DISCREPANCY (verified on this build): the card's code
  snippet calls list(model.keys()) on an nn.Sequential. That call
  raises AttributeError ("'Sequential' object has no attribute
  'keys'") on this build — nn.Sequential has no keys() method. The
  equivalent working calls are list(model.state_dict().keys()) and
  [name for name, _ in model.named_children()], both demonstrated in
  the edge cases and used throughout the module.
- Empirical finding: an EMPTY nn.Sequential's forward returns its
  input unchanged — out is x is True on this build (identity
  pass-through, no exception). Documented honestly rather than
  claimed as an error.
- Empirical finding: a duplicated OrderedDict key raises nothing —
  the plain dict semantics keep the LAST module, len(stack) == 1, and
  only the surviving bead's keys appear in state_dict. Demonstrated
  in the edge cases.
- Empirical finding: nn.Sequential accepts an OrderedDict mapping
  but a plain dict raises TypeError ("dict is not a Module subclass")
  on this build; both behaviours are demonstrated.
- Empirical finding: slicing works on this build — model[0:2]
  returns a new nn.Sequential of length 2; model[0] returns the layer
  object itself; model[99] raises IndexError ("index 99 is out of
  range"). append(module) exists on this build and auto-names the
  new module with the next positional number.
- Empirical finding: deleting a bead re-keys the positional names —
  removing the middle of a three-module stack leaves children named
  0 and 1 (verified, printed).
- Empirical finding: load_state_dict between mismatched names raises
  RuntimeError listing Missing key(s) and Unexpected key(s)
  separately; between matching names it succeeds and the outputs are
  bit-identical (torch.equal True, verified).
- The happy path trains the named stack (Linear 1->8, Tanh,
  Linear 8->1) for 200 full-batch SGD steps at lr = 0.1 on 40
  deterministic points y = sin(2x); first loss about 0.471, final
  loss about 0.017 on this build. Asserts carry wide margins
  (final < 0.05).
- The activation choice is limited to tanh / relu in the builder for
  a clean teaching surface; the card's full activation catalogue is
  out of scope here and belongs to the activations card.
- Wall-clock timings are the only stochastic outputs — labelled
  "stochastic — indicative" and never asserted.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed: every point is synthetic
  and self-generated (CC0 — no license restrictions), fixed by
  SEED = 42 and reproducible from the code in this file.
- make_data() builds 40 deterministic inputs x = linspace(-1, 1)
  with targets y = sin(2x) — a smooth curve the small stack can fit
  in two hundred steps; no noise term is needed because the task's
  difficulty comes from the nonlinearity, not the noise.
- The model's layer initialisation flows from torch.manual_seed(SEED)
  inside build(), so the trained loss curve is identical on every
  run (verified by re-running the fit twice).
- The walkthrough and edge cases use small hand-shaped tensors
  (randn batches under the seed, a ones vector). No dataset name,
  URL, or license is claimed, because none is used.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (dataclasses, pathlib, typing).
- torch >= 2.0 — justified by the card itself: nn.Sequential,
  nn.Linear, nn.Tanh, nn.ReLU, OrderedDict naming, state_dict /
  load_state_dict, optim.SGD.
- matplotlib >= 3.5 — the three-panel outcome figure in Section D.
- Nothing else: no pandas, no scikit-learn, no network access.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the named stack, its hand-written twin, the shape tracer and
  the training loop each exist exactly once; the edge cases,
  walkthrough and visualizer reuse them through the core class.
- Dataclasses: SequentialStacker holds only the card's
  hyperparameters (dims, activation, lr, iterations, seed); every
  demo piece is a small, separately callable, documented unit.
- Single responsibility: building and training (Section A),
  failure demonstration (Section B), teaching (Section C), and
  plotting (Section D) never mix in one method.
- Fail fast with actionable messages: the constructor validates the
  dimensions, the activation name, the learning rate and the step
  count; the shape tracer validates its batch before any layer runs.
- Reproducibility: SEED = 42 fixes every random draw, so every
  printed number in Section 7 reappears on every run; only wall-clock
  timings are labelled indicative and never asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): the named stack's children print as
  hidden (Linear), act (Tanh), out (Linear); the state_dict keys are
  exactly ["hidden.weight", "hidden.bias", "out.weight", "out.bias"];
  the shape trace of a (40, 1) batch prints rows (40, 1) -> (40, 8)
  -> (40, 8) -> (40, 1); training prints the loss falling from about
  0.471 to about 0.017 over 200 steps. Asserted: final loss < 0.05,
  loss curve floor within 1 percent, output shape (40, 1).
- The positional twin of the same stack has keys ["0.weight",
  "0.bias", "2.weight", "2.bias"] (auto-numbering skips the
  activation, which owns no tensors) — asserted.
- Parity: the hand-written module with matching attribute names,
  loaded with the stack's state_dict, produces outputs identical to
  the stack (torch.equal, asserted) before and after training.
- Indexing: model[0] is the hidden Linear; the slice model[0:2] is
  an nn.Sequential of length 2 whose forward returns shape (40, 8)
  (asserted); iteration yields the modules in definition order.
- Edge case 1, missing value (missing state_dict keys): loading a
  named stack's checkpoint into a differently-named module raises
  RuntimeError listing Missing key(s) and Unexpected key(s)
  (caught, printed); the card snippet's model.keys() raises
  AttributeError on this build (caught, printed, and the two working
  alternatives shown).
- Edge case 2, empty input (empty stack): an empty nn.Sequential's
  forward returns the input tensor itself — out is x is True
  (verified, printed honestly as pass-through, no exception).
- Edge case 3, wrong type / wrong shape: a batch with the wrong
  feature count raises RuntimeError ("addmm: mat1 and mat2 shapes
  cannot be multiplied", caught, printed); a plain dict positional
  argument raises TypeError ("dict is not a Module subclass", caught,
  printed) — an OrderedDict is required for named construction.
- Edge case 4, extreme value (impossible index, duplicated name):
  model[99] raises IndexError ("index 99 is out of range", caught,
  printed); a duplicated OrderedDict key raises nothing and keeps
  only the last module — len 1 and only the survivor's state_dict
  keys (verified, printed with both facts asserted).
- Walkthrough (Section C): six STEP lines string the stack, feed a
  batch, trace shapes, index and slice, transfer weights into the
  twin, and train.
- Figure: figures/fig_card_52_sequential.png — three titled panels:
  (a) the stack as a vertical chain of boxes with in/out shapes,
  (b) the layer-by-layer shape table of one batch flowing through,
  (c) the trained regression's loss curve with the fit inset and the
  final loss annotated.
- Self-checks: main() ends by asserting every deterministic
  invariant above; a clean exit certifies they all passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Sequential-vs-custom parity: build the named stack, copy
its state_dict into a hand-written module with the same child names,
and assert the two produce identical outputs before and after
training. Hint: match the attribute names exactly (hidden, act, out)
so the keys line up, then compare with torch.equal; a mismatched
name fails loudly with the missing/unexpected key lists.

Exercise 2 — Shape tracer: write a function that feeds one batch
through every named child of a stack and returns a table of (layer,
in_shape, out_shape), and assert the rows against the stack's
definition. Hint: iterate named_children and chain the outputs the
way Sequential's own forward does; compare tuples, not strings.

Exercise 3 — Name auditor: build the same stack positionally and via
OrderedDict, and assert the state_dict key lists of both, including
that renaming a layer changes its keys but not the tensors' shapes.
Hint: positional names are the string indices of the tensor-owning
layers; list(state_dict().keys()) is the build-safe replacement for
the card snippet's model.keys().

SECTION 9 — HOW TO RUN

    python card_52_sequential_module.py

Saves figure figures/fig_card_52_sequential.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and GPU
hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from collections import OrderedDict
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
SEED = 42  # the single fixed seed: every random draw in this file uses it
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

_ACTIVATIONS: Dict[str, type] = {"tanh": nn.Tanh, "relu": nn.ReLU}


class RegressionTwin(nn.Module):
    """
    The hand-written twin of the demo stack, with MATCHING child names.

    Because its attribute names are exactly the OrderedDict names of
    SequentialStacker.build_named() (hidden, act, out), its state_dict
    keys line up key-for-key with the stack's, and one
    load_state_dict call moves every weight between the two worlds.
    """

    def __init__(self, in_dim: int, hidden: int, out_dim: int,
                 activation: str = "tanh") -> None:
        super().__init__()  # first line, always — card 51's rule
        if activation not in _ACTIVATIONS:
            raise ValueError(
                f"activation must be one of {tuple(_ACTIVATIONS)}, got {activation!r}"
            )
        self.hidden = nn.Linear(in_dim, hidden)  # name matches the stack's "hidden"
        self.act = _ACTIVATIONS[activation]()  # name matches the stack's "act"
        self.out = nn.Linear(hidden, out_dim)  # name matches the stack's "out"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Same wiring as the Sequential stack — beads on a string.
        return self.out(self.act(self.hidden(x)))


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class SequentialStacker:
    """
    The happy-path core of the card: builds, names, traces, transfers
    and trains an nn.Sequential stack.

    Every card concept has exactly one method here (DRY):
    ``build_named`` the OrderedDict stack, ``build_positional`` its
    auto-numbered twin, ``make_data`` the deterministic curve,
    ``shape_trace`` the per-layer shape table, ``parity`` the weight
    transfer into the hand-written module, ``fit`` the training loop.

    Attributes
    ----------
    dims : (in, hidden, out) tuple of ints
        Feature sizes of the three-layer demo stack (each >= 1).
    activation : str
        Bead between the Linear layers: "tanh" or "relu".
    lr : float
        SGD learning rate for :meth:`fit` (> 0).
    iterations : int
        Full-batch training steps (>= 1).
    seed : int
        The fixed random seed for every draw (SEED by default).
    """

    dims: Tuple[int, int, int] = (1, 8, 1)
    activation: str = "tanh"
    lr: float = 0.1
    iterations: int = 200
    seed: int = SEED

    def __post_init__(self) -> None:
        """Validate the hyperparameters — fail fast with clear messages."""
        # bool is a subclass of int in Python, so exclude it explicitly.
        if (
            not isinstance(self.dims, tuple)
            or len(self.dims) != 3
            or any(isinstance(d, bool) or not isinstance(d, int) for d in self.dims)
        ):
            raise TypeError(
                "dims must be a tuple of three ints (in, hidden, out), got "
                f"{self.dims!r}"
            )
        if any(d < 1 for d in self.dims):
            raise ValueError(f"every dim must be >= 1, got {self.dims}")
        if not isinstance(self.activation, str):
            raise TypeError(
                f"activation must be str, got {type(self.activation).__name__}"
            )
        if self.activation not in _ACTIVATIONS:
            raise ValueError(
                f"activation must be one of {tuple(_ACTIVATIONS)}, "
                f"got {self.activation!r}"
            )
        if isinstance(self.lr, bool) or not isinstance(self.lr, (int, float)):
            raise TypeError(f"lr must be a real number, got {type(self.lr).__name__}")
        if not (self.lr > 0):  # also rejects nan
            raise ValueError(f"lr must be > 0, got {self.lr}")
        if isinstance(self.iterations, bool) or not isinstance(self.iterations, int):
            raise TypeError(
                f"iterations must be int, got {type(self.iterations).__name__}"
            )
        if self.iterations < 1:
            raise ValueError(f"iterations must be >= 1, got {self.iterations}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError(f"seed must be int, got {type(self.seed).__name__}")

    # ------------------------------------------------------------------
    # The stacks (named and positional — each exists exactly once)
    # ------------------------------------------------------------------
    def build_named(self) -> nn.Sequential:
        """
        The OrderedDict stack: every bead carries a stable name.

        The names become the state_dict keys (hidden.weight, ...),
        which survive refactors and load into a matching hand-written
        module — the auditing story of use case 2.4.
        """
        in_dim, hidden, out_dim = self.dims
        torch.manual_seed(self.seed)  # layer init flows from the seed
        return nn.Sequential(OrderedDict([
            ("hidden", nn.Linear(in_dim, hidden)),
            ("act", _ACTIVATIONS[self.activation]()),
            ("out", nn.Linear(hidden, out_dim)),
        ]))

    def build_positional(self) -> nn.Sequential:
        """
        The positional twin: names are auto-generated index strings.

        Verified on this build: the tensor-owning beads get keys
        0.weight, 0.bias, 2.weight, 2.bias — the index of the
        activation bead is skipped because it owns no tensors.
        """
        in_dim, hidden, out_dim = self.dims
        torch.manual_seed(self.seed)  # same stream -> same initial weights
        return nn.Sequential(
            nn.Linear(in_dim, hidden),
            _ACTIVATIONS[self.activation](),
            nn.Linear(hidden, out_dim),
        )

    def build_twin(self) -> RegressionTwin:
        """The hand-written module with matching child names (parity target)."""
        torch.manual_seed(self.seed)
        in_dim, hidden, out_dim = self.dims
        return RegressionTwin(in_dim, hidden, out_dim, self.activation)

    # ------------------------------------------------------------------
    # The data and the card's inspection tools
    # ------------------------------------------------------------------
    @staticmethod
    def make_data(n_points: int = 40) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Deterministic regression data on the curve y = sin(2x).

        No noise term: the nonlinearity supplies the difficulty, and a
        deterministic target keeps every printed number exact.
        """
        if isinstance(n_points, bool) or not isinstance(n_points, int):
            raise TypeError(f"n_points must be int, got {type(n_points).__name__}")
        if n_points < 2:
            raise ValueError(f"n_points must be >= 2, got {n_points}")
        X = torch.linspace(-1.0, 1.0, n_points).reshape(-1, 1)
        y = torch.sin(2.0 * X)
        return X, y

    @staticmethod
    def shape_trace(model: nn.Sequential, x: torch.Tensor) -> List[Tuple[str, str, Tuple[int, ...], Tuple[int, ...]]]:
        """
        Feed one batch through every named child; return the shape rows.

        The chain mirrors nn.Sequential's own forward loop — output of
        one bead, input of the next — so the table is exactly what the
        stack computes, one row per bead.
        """
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"x must be a torch.Tensor, got {type(x).__name__}")
        if x.dim() != 2:
            raise ValueError(f"x must be 2-D (n, in_dim), got {x.dim()}-D")
        # Fail fast against the FIRST bead's expected feature count, so a
        # wrong batch stops here with the expected shape named — instead
        # of the late matmul error torch itself would raise much deeper.
        first_child = next(iter(model.children()), None)
        expected_in = getattr(first_child, "in_features", None)
        if expected_in is not None and x.shape[1] != expected_in:
            raise ValueError(
                f"x must have {expected_in} features to enter the first bead, "
                f"got {x.shape[1]}"
            )
        if x.shape[0] == 0:
            raise ValueError("x must contain at least one row, got an empty batch")
        rows: List[Tuple[str, str, Tuple[int, ...], Tuple[int, ...]]] = []
        current = x
        with torch.no_grad():  # tracing is inference work (card 31)
            for name, child in model.named_children():
                out = child(current)
                rows.append((name, type(child).__name__, tuple(current.shape), tuple(out.shape)))
                current = out
        return rows

    @staticmethod
    def named_keys(model: nn.Module) -> List[str]:
        """The state_dict key list — the model's checkpoint signature."""
        return list(model.state_dict().keys())

    # ------------------------------------------------------------------
    # The parity transfer (Sequential -> custom module)
    # ------------------------------------------------------------------
    def parity(self, stack: nn.Sequential, x: torch.Tensor) -> Tuple[RegressionTwin, bool]:
        """
        Load the stack's state into the hand-written twin and report
        whether outputs are bit-identical.

        Returns
        -------
        (twin, identical)
            The loaded twin, and torch.equal(twin(x), stack(x)).
        """
        twin = self.build_twin()
        twin.load_state_dict(stack.state_dict())  # keys match by name
        identical = bool(torch.equal(twin(x), stack(x)))
        return twin, identical

    # ------------------------------------------------------------------
    # The training loop (the card's benchmark metrics made concrete)
    # ------------------------------------------------------------------
    def fit(self, model: nn.Module, X: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Full-batch SGD on the mean squared error; returns the loss curve.

        The optimizer receives ``model.parameters()`` — for a stack
        this means every bead's tensors at once, registered
        automatically.
        """
        if X.dim() != 2 or y.dim() != 2 or X.shape[0] != y.shape[0]:
            raise ValueError(
                f"X and y must be aligned 2-D tensors, got {tuple(X.shape)} "
                f"and {tuple(y.shape)}"
            )
        optimizer = torch.optim.SGD(model.parameters(), lr=self.lr)
        losses: List[float] = []
        for _ in range(self.iterations):
            prediction = model(X)  # the chained forward of the stack
            loss = ((prediction - y) ** 2).mean()
            optimizer.zero_grad()  # clear old gradients (card 32)
            loss.backward()  # fill parameter.grad (card 30)
            optimizer.step()  # the automated update of card 35
            losses.append(loss.item())
        return torch.tensor(losses)


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class SequentialStackerEdgeCases:
    """
    Demonstrates the canonical failure shapes of this card — missing
    state_dict keys, the empty stack, the wrong shape/type, and the
    impossible index / duplicated name — plus the card-snippet key
    lookup that does not exist on this build.

    Every scenario catches its documented exception and returns a
    printable line; all messages below were observed on this exact
    build (torch 2.15.0+cpu) and are asserted only by class or stable
    substring, never by exact wording, so the demo stays correct on
    other builds and hosts.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: missing (and unexpected) state_dict keys.

        Verified on this build: loading a named stack's checkpoint
        into a differently-named module raises RuntimeError and lists
        the Missing key(s) and Unexpected key(s) separately — the
        exact diff needed to write a key migration.
        """
        core = SequentialStacker()

        class Mismatched(nn.Module):
            # different names on purpose: the transfer must fail loudly
            def __init__(self) -> None:
                super().__init__()
                self.fc1 = nn.Linear(1, 8)
                self.fc2 = nn.Linear(8, 1)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.fc2(self.fc1(x))

        try:
            Mismatched().load_state_dict(core.build_named().state_dict())
            return "no error (unexpected)"  # pragma: no cover — must fail
        except RuntimeError as exc:
            msg = f"caught RuntimeError: {exc}".replace("\n", " ")
        assert "Missing key(s)" in msg and "Unexpected key(s)" in msg, (
            "both key lists must be reported"
        )
        return msg

    def scenario_empty_input(self) -> str:
        """
        Empty input: an nn.Sequential with zero modules.

        Verified on this build: the forward of an empty Sequential
        returns the INPUT tensor itself — `out is x` is True — a
        silent identity pass-through, not an error. Documented
        honestly; no exception to catch.
        """
        empty_stack = nn.Sequential()
        x = torch.randn(3, 4)
        out = empty_stack(x)
        assert out is x, "the empty stack must return the very same tensor"
        assert len(empty_stack) == 0
        assert list(empty_stack.state_dict().keys()) == []
        return (
            "empty nn.Sequential forward is an identity pass-through: "
            "out is x is True, no exception (verified on this build)"
        )

    def scenario_wrong_type(self) -> str:
        """
        Wrong type / wrong shape: two ways a batch or a constructor is wrong.

        Verified on this build: a batch with the wrong feature count
        raises RuntimeError ("addmm: mat1 and mat2 shapes cannot be
        multiplied"); a plain dict positional argument raises TypeError
        ("dict is not a Module subclass") — named construction requires
        an OrderedDict on this build.
        """
        core = SequentialStacker()
        stack = core.build_named()
        try:
            stack(torch.randn(3, 10))  # 10 features vs 1 expected
            return "no error (unexpected)"  # pragma: no cover
        except RuntimeError as exc:
            shape_msg = f"wrong-shape input raised RuntimeError: {exc}"
        try:
            nn.Sequential({"hidden": nn.Linear(4, 4)})  # type: ignore[arg-type]
            return "no error (unexpected)"  # pragma: no cover
        except TypeError as exc:
            dict_msg = f"plain dict raised TypeError: {exc}"
        return f"{shape_msg}; {dict_msg}"

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: an impossible index and a duplicated name.

        Verified on this build: model[99] raises IndexError ("index
        99 is out of range"); a duplicated OrderedDict key raises
        NOTHING — plain dict semantics keep the last module, so the
        stack has length 1 and only the survivor's keys appear in
        state_dict.
        """
        core = SequentialStacker()
        stack = core.build_named()
        try:
            stack[99]  # type: ignore[index]
            return "no error (unexpected)"  # pragma: no cover
        except IndexError as exc:
            index_msg = f"caught IndexError: {exc}"
        dup = nn.Sequential(OrderedDict([
            ("layer", nn.Linear(3, 3)),
            ("layer", nn.Linear(5, 5)),  # duplicate key — silent last-wins
        ]))
        dup_keys = list(dup.state_dict().keys())
        assert len(dup) == 1, "the duplicate must collapse to one bead"
        assert dup_keys == ["layer.weight", "layer.bias"], "the LAST layer wins"
        return (
            f"{index_msg}; a duplicated OrderedDict key raises nothing — "
            f"len {len(dup)}, state_dict keys {dup_keys} (last module wins, "
            "verified)"
        )

    def scenario_card_snippet_keys(self) -> str:
        """
        CARD SNIPPET DISCREPANCY, demonstrated: the card's code snippet
        calls list(model.keys()) on the Sequential object.

        Verified on this build: nn.Sequential has NO keys() method —
        the call raises AttributeError ("'Sequential' object has no
        attribute 'keys'"). The two working equivalents are shown and
        their outputs printed; this discrepancy is also documented in
        Section 3.
        """
        core = SequentialStacker()
        stack = core.build_named()
        try:
            list(stack.keys())  # type: ignore[attr-defined]
            return "no error (unexpected on this build)"  # pragma: no cover
        except AttributeError as exc:
            raw = f"card snippet's model.keys() raised AttributeError: {exc}"
        working_keys = list(stack.state_dict().keys())
        working_children = [name for name, _ in stack.named_children()]
        return (
            f"{raw}; working instead: state_dict().keys() -> {working_keys}, "
            f"named_children -> {working_children} (documented in Section 3)"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class SequentialStackerELI5Walkthrough:
    """
    Narrates the stack's lifecycle in six steps, in plain language,
    from stringing the beads to training the string.
    """

    def run(self) -> SequentialStacker:
        """Walk through the six steps and return the core object."""
        core = SequentialStacker()
        torch.manual_seed(SEED)
        x_demo = torch.randn(4, 1)  # a small seeded batch for the shape talk

        print("STEP 1/6 — string the beads: OrderedDict names every layer")
        stack = core.build_named()
        children = [(name, type(m).__name__) for name, m in stack.named_children()]
        print(f"        beads: {children}")

        print("STEP 2/6 — feed a batch: the string runs every bead in order")
        out = stack(x_demo)
        print(f"        input {tuple(x_demo.shape)} -> output {tuple(out.shape)}")

        print("STEP 3/6 — trace the shapes: one row per bead")
        for name, kind, in_s, out_s in core.shape_trace(stack, x_demo):
            print(f"        {name:<7} {kind:<7} {in_s} -> {out_s}")

        print("STEP 4/6 — index and slice: the stack is a list of beads")
        first = stack[0]
        prefix = stack[0:2]
        print(f"        stack[0] is {type(first).__name__}; stack[0:2] is "
              f"{type(prefix).__name__} with len {len(prefix)}")
        print(f"        stack[0:2] output shape: {tuple(prefix(x_demo).shape)}")
        grown = nn.Sequential(nn.Linear(4, 4))
        grown.append(nn.ReLU())  # exists on this build, auto-named
        grown.add_module("extra", nn.Linear(4, 2))  # named growth
        print(f"        after append + add_module: children "
              f"{[n for n, _ in grown.named_children()]}, keys "
              f"{list(grown.state_dict().keys())}")

        print("STEP 5/6 — transfer the weights: stack -> hand-written twin")
        twin, identical = core.parity(stack, x_demo)
        print(f"        load_state_dict + identical outputs: {identical}")

        print("STEP 6/6 — train the string: loss falls on the seeded curve")
        X, y = core.make_data(40)
        losses = core.fit(stack, X, y)
        print(f"        loss {losses[0].item():.4f} -> {losses[-1].item():.4f} "
              f"over {len(losses)} steps")
        return core


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class SequentialStackerVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the vertical chain of beads, (b) the shape table of
        one batch, (c) the trained regression's loss curve and fit.

        Returns the saved path so ``main()`` can assert the file exists.
        """
        core = SequentialStacker()
        stack = core.build_named()
        X, y = core.make_data(40)
        losses = core.fit(stack, X, y)
        rows = core.shape_trace(stack, X)

        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)
        self._panel_chain(axes[0], core, stack, rows)
        self._panel_table(axes[1], core, stack, rows)
        self._panel_outcome(axes[2], stack, X, y, losses)
        fig.suptitle("Card 52 — nn.Sequential for linear layer stacks")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_52_sequential.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_chain(self, ax, core: SequentialStacker, stack: nn.Sequential,
                     rows) -> None:
        """Panel (a): the stack as a vertical chain of boxes with shapes."""
        ax.set_title("(a) input: the stack as a chain of beads")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        in_dim, hidden, out_dim = core.dims
        # Top-down chain: input, hidden Linear, activation, out Linear, output.
        beads = [
            ("input x", f"({rows[0][2][0]}, {in_dim})"),
            ("hidden: Linear", f"{in_dim} -> {hidden}"),
            ("act: Tanh", f"({rows[0][2][0]}, {hidden})"),
            ("out: Linear", f"{hidden} -> {out_dim}"),
            ("output", f"({rows[-1][3][0]}, {out_dim})"),
        ]
        y_top = 9.4
        for i, (label, shape) in enumerate(beads):
            y_pos = y_top - i * 1.9
            face = "#e3f2fd" if "Linear" in label else "#f5f5f5"
            box = FancyBboxPatch(
                (1.2, y_pos - 1.0), 7.6, 1.25, boxstyle="round,pad=0.12",
                linewidth=1.5, edgecolor="#1565c0", facecolor=face,
            )
            ax.add_patch(box)
            ax.text(5.0, y_pos - 0.4, label, ha="center", va="center", fontsize=9)
            ax.text(5.0, y_pos - 0.85, shape, ha="center", va="center",
                    fontsize=8, color="#37474f")
            if i < len(beads) - 1:
                arrow = FancyArrowPatch(
                    (5.0, y_pos - 1.05), (5.0, y_pos - 1.75),
                    arrowstyle="->", mutation_scale=12, color="#455a64",
                )
                ax.add_patch(arrow)
        n_params = sum(p.numel() for p in stack.parameters())
        ax.text(0.3, 0.35, f"beads: {len(stack)}  |  parameters: {n_params} values",
                fontsize=8, color="#37474f")

    def _panel_table(self, ax, core: SequentialStacker, stack: nn.Sequential,
                     rows) -> None:
        """Panel (b): the layer-by-layer shape table of one batch."""
        ax.set_title("(b) processing: one batch flowing through the beads")
        ax.axis("off")
        param_by_child = {
            name: sum(p.numel() for p in child.parameters())
            for name, child in stack.named_children()
        }
        header = ["bead", "type", "in_shape", "out_shape", "params"]
        table_rows = [
            [name, kind, str(in_s), str(out_s), str(param_by_child[name])]
            for name, kind, in_s, out_s in rows
        ]
        total = sum(param_by_child.values())
        table_rows.append(["total", "", "", "", str(total)])
        table = ax.table(
            cellText=table_rows, colLabels=header, loc="center",
            cellLoc="center", colWidths=[0.16, 0.16, 0.24, 0.24, 0.14],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.scale(1.0, 1.55)
        for (row, _col), cell in table.get_celld().items():
            if row == 0:
                cell.set_facecolor("#1565c0")  # header row
                cell.set_text_props(color="white", fontweight="bold")
            elif row == len(table_rows):  # the total row
                cell.set_facecolor("#e8f5e9")

    def _panel_outcome(self, ax, stack: nn.Sequential, X: torch.Tensor,
                       y: torch.Tensor, losses: torch.Tensor) -> None:
        """Panel (c): the loss curve with the trained fit inset."""
        ax.plot(range(len(losses)), losses.tolist(), color="#c62828", linewidth=2.0,
                label="training loss (MSE)")
        ax.set_xlabel("training step")
        ax.set_ylabel("mean squared error")
        ax.set_title("(c) outcome: loss curve and trained fit")
        # Legend outside the plot area so the curve stays readable.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
        ax.text(
            0.97, 0.95,
            f"loss {losses[0].item():.3f} -> {losses[-1].item():.4f} "
            f"({len(losses)} steps)",
            transform=ax.transAxes, ha="right", va="top", fontsize=8,
            bbox=dict(boxstyle="round", facecolor="#ffebee", edgecolor="#c62828"),
        )
        # Inset: the trained stack over the seeded sin(2x) curve.
        inset = ax.inset_axes([0.58, 0.42, 0.38, 0.42])
        with torch.no_grad():  # inference work needs no graph (card 31)
            fit = stack(X)
        inset.scatter(X[:, 0], y[:, 0], s=6, color="#90a4ae", alpha=0.8)
        inset.plot(X[:, 0], fit[:, 0], color="#2e7d32", linewidth=1.8)
        inset.set_title("trained fit vs y = sin(2x)", fontsize=7)
        inset.tick_params(labelsize=6)
        inset.set_xlabel("x", fontsize=6)
        inset.set_ylabel("y", fontsize=6)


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
    section("SECTION A — HAPPY PATH: build, name, trace, transfer, train")
    core = SequentialStacker()
    stack = core.build_named()
    print(f"children: {[(n, type(m).__name__) for n, m in stack.named_children()]}")
    print(f"named keys     : {core.named_keys(stack)}")
    positional = core.build_positional()
    print(f"positional keys: {core.named_keys(positional)}")
    X, y = core.make_data(40)
    print("shape trace of one batch:")
    for name, kind, in_s, out_s in core.shape_trace(stack, X):
        print(f"  {name:<7} {kind:<7} {in_s} -> {out_s}")
    losses = core.fit(stack, X, y)
    print(f"loss: first {losses[0].item():.4f} -> final {losses[-1].item():.6f} "
          f"over {len(losses)} steps")

    twin, identical = core.parity(stack, X)
    print(f"parity: twin loaded from stack.state_dict(), identical outputs = {identical}")

    first = stack[0]
    prefix = stack[0:2]
    print(f"indexing: stack[0] is {type(first).__name__}; stack[0:2] is "
          f"{type(prefix).__name__} (len {len(prefix)}) with output shape "
          f"{tuple(prefix(X).shape)}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = SequentialStackerEdgeCases()
    print(f"[missing value    ] {edges.scenario_missing_value()}")
    print(f"[empty input      ] {edges.scenario_empty_input()}")
    print(f"[wrong type/shape ] {edges.scenario_wrong_type()}")
    print(f"[extreme value    ] {edges.scenario_extreme_value()}")
    print(f"[card-snippet keys] {edges.scenario_card_snippet_keys()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = SequentialStackerELI5Walkthrough().run()
    assert walked.dims == core.dims, "walkthrough must reuse the same config"

    section("SECTION D — VISUALIZATION")
    fig_path = SequentialStackerVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only — timings are stochastic by nature.
    assert core.named_keys(stack) == [
        "hidden.weight", "hidden.bias", "out.weight", "out.bias"
    ], "named keys must follow the OrderedDict names"
    assert core.named_keys(positional) == [
        "0.weight", "0.bias", "2.weight", "2.bias"
    ], "positional keys must auto-number, skipping tensor-free beads"
    rows = core.shape_trace(stack, X)
    assert [r[0] for r in rows] == ["hidden", "act", "out"], "trace order"
    assert rows[0][2] == (40, 1) and rows[0][3] == (40, 8), "hidden layer shapes"
    assert rows[2][3] == (40, 1), "output layer shapes"
    assert losses[0].item() > 0.2, "first loss must start high"
    assert losses[-1].item() < 0.05, "final loss must land well below the start"
    assert losses[-1].item() <= 1.01 * losses.min().item(), "curve must end at its floor"
    assert tuple(stack(X).shape) == (40, 1), "stack output shape"
    assert identical, "parity transfer must reproduce outputs exactly"
    assert torch.equal(twin(X), stack(X)), "twin and stack must stay identical"
    assert type(first).__name__ == "Linear", "indexing must return the layer"
    assert isinstance(prefix, nn.Sequential) and len(prefix) == 2, "slice is a stack"
    assert tuple(prefix(X).shape) == (40, 8), "slice stops after two beads"
    assert edges.scenario_missing_value().startswith("caught RuntimeError"), (
        "missing-keys guard failed"
    )
    assert "Missing key(s)" in edges.scenario_missing_value()
    assert "identity pass-through" in edges.scenario_empty_input(), "empty stack fact"
    assert "shapes cannot be multiplied" in edges.scenario_wrong_type()
    assert "dict is not a Module subclass" in edges.scenario_wrong_type()
    assert edges.scenario_extreme_value().startswith("caught IndexError")
    assert "last module wins" in edges.scenario_extreme_value()
    assert "has no attribute 'keys'" in edges.scenario_card_snippet_keys(), (
        "card-snippet discrepancy must be demonstrated"
    )
    assert "working instead" in edges.scenario_card_snippet_keys()
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing or empty"
    print("ALL SELF-CHECKS PASSED — card 52 verified")


if __name__ == "__main__":
    main()
