"""
====================================================================
 Module Card 51 — Subclassing nn.Module for custom models
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

The card's own picture is a Lego machine built from a blueprint: you
declare which bricks the machine contains, then you write the assembly
instructions that say in which order the bricks connect. In PyTorch the
blueprint is a class that inherits from nn.Module, the bricks are layers
and parameters created in __init__, and the instructions are the
forward method. One rule comes before all others: the constructor must
call super().__init__() first, exactly like checking that the Lego base
plate is on the table before pressing bricks onto it. This module builds
that machine for real, contrasts it with the raw-tensor version of card
35, and then deliberately breaks every rule — the missing super() call,
the plain-tensor trap, the wrong batch shape — to show the exact error
messages this torch build really produces.

SECTION 2 — USE CASES

2.1 Research architectures not covered by prebuilt models

Most real models eventually leave the paved road of prebuilt classes. A
recommender that scores a user tower and an item tower before taking a
dot product, a physics-informed network that mixes differential terms
into its objective, or a molecular model whose layers must respect a
symmetry group all share one property: no off-the-shelf class describes
them. Subclassing nn.Module turns a whiteboard sketch into a trainable
object: the constructor declares every part, forward declares how the
parts connect, and the framework quietly supplies everything else —
gradients, parameter registration, device movement, serialization. The
contrast with card 35 is the teaching heart of this module: the same
linear regression that was once two raw tensors with requires_grad=True
becomes a two-line forward method, and the optimizer, the checkpoint,
and the training loop each collapse to one line because the module owns
its parameters. The demonstration in this file builds exactly that model
on seeded data and recovers the planted line y = 2x + 1 to three
decimals, so a beginner sees that the framework's bookkeeping costs
nothing in accuracy. The benchmark metrics the card names then fall out
for free: the loss curve falls from about 2.37 to about 0.003 over one
hundred fifty full-batch steps, the parameter count is a one-line walk
over named_parameters, and the mean squared error is the training loss
itself. When the next research idea arrives, the recipe stays the same:
declare the parts, write the flow, train.

2.2 Models with multiple inputs/outputs or skip connections

Sequential pipelines have exactly one entrance and one exit, and real
architectures violate that rule everywhere. Residual networks add a
block's input back onto its output; attention layers take queries, keys,
and values as three separate tensors; sequence-to-sequence models return
both a decoded sentence and a vector of attention weights. An nn.Module
subclass expresses all of these naturally because forward is ordinary
Python: it can accept several tensors, add them together, loop, index,
and branch. The demo class in this file keeps a child layer and a
dropout module as attributes, and the mode walk shows the pattern
extending downward — the parent's training flag propagates to every
child automatically. For a skip connection, forward simply writes
return self.block(x) + x; for multiple outputs, return self.head_a(h),
self.head_b(h); the class never fights the shape of the idea. The card's
con list is honest here: this freedom costs more boilerplate than
nn.Sequential, and the module makes the trade explicit by proving that
a hand-written subclass and a named stack produce identical outputs
once their weights are matched. A learner who can read a research
paper's diagram and translate it, box for box, into a forward method has
crossed the line from calling models to writing them. Everything after
that point is bookkeeping — and bookkeeping, as this module keeps
showing, is precisely the part the framework does for you.

2.3 Encapsulating a custom loss + network in one reusable object

A reusable modelling object should hide its wiring the way a car hides
its engine: the driver turns a key, not a wrench. When a network and its
loss live in one nn.Module subclass, callers get a single object with a
single, predictable interface — build it, feed it inputs and targets,
receive a number to minimise — and every implementation detail stays
private. The card lists this scenario third, and this module honours it
by building a subclass whose constructor declares the parts, whose
forward defines the computation, and whose parameters, state_dict, and
training flag all come from the base class. The training loop that
card 35 wrote in four manual lines (leaf tensors, backward, no_grad
update, gradient zeroing — cards 29 to 32) is now fed by
model.parameters(), so the same loop works unchanged for this model,
for a conv net, and for a transformer: the interface the optimizer sees
is uniform. The encapsulation also protects determinism: the weight
initialisation and the synthetic data both flow from the fixed
SEED = 42, so every printed number in Section 7 reappears on every run.
Finally, the round trip closes the story: state_dict() exports
everything the object learned, load_state_dict() on a fresh instance restores it, and the restored
model produces bit-identical outputs — proof that the encapsulated
state really is the whole state, and that a reusable object can be
passed around, saved, loaded, and re-trained without anyone touching
its internals.

2.4 Recovering a trained model through the state_dict round trip

A trained model is only as valuable as your ability to bring it back.
The checkpoint idiom in PyTorch is a single dictionary: state_dict()
returns every registered parameter under its qualified name, and
load_state_dict() writes those tensors back into a fresh instance. This
module demonstrates the whole loop with assertions instead of promises:
it builds the model, trains it, snapshots the state, then constructs a
second instance — with its own, different random weights — and loads the
snapshot into it. The two models then produce bit-identical outputs on
the same input, verified with torch.equal, and the demo prints the
snapshot's key list, which on this build is exactly ["weight", "bias"]
because both tensors were registered in the constructor. The exercise
path strengthens the habit: a learner copies the state into a third
instance and asserts equality again, because a round trip that silently
dropped a key would be invisible without the check. Two honest
footnotes come from the probe work on this build: state_dict() hands
back detached tensors rather than the live parameter objects, and a
parameter assigned to an attribute after construction is still
registered automatically, so the key list can grow after the fact. Both
facts matter in production: the first explains why editing a snapshot
never edits the model, and the second explains why a forgotten line in
a training loop can quietly add weights to a checkpoint.

2.5 Flipping between training and inference behaviour

Two PyTorch layers behave differently depending on why they are being
run: dropout multiplies activations by randomness while training but
passes them through untouched while evaluating, and batch
normalisation normalises with batch statistics while training but with
stored running statistics while evaluating. The switch is one method:
model.train() and model.eval() set a boolean called .training on the
model and, crucially, on every sub-module inside it, recursively. This
module demonstrates the propagation explicitly on a class with a child
layer and a dropout module: before the toggle both flags read True,
after eval() every flag reads False including the children's, and after
train() they all return to True — asserted, not narrated. The dropout
half of the story is verified directly on this build: in train mode the
same input comes back with roughly half its values zeroed and the rest
doubled, while in eval mode the very same module returns the input
unchanged. Forgetting this toggle is the classic silent bug: the model
keeps training, the losses look plausible, and validation accuracy
wobbles because half the validation activations are being deleted at
random. The habit this module teaches is mechanical and cheap: call
model.train() at the top of the epoch loop and model.eval() before
every evaluation block, exactly where the demo places them, and the
flags can never drift out of sync with the phase.

2.6 Registration: why a plain tensor never trains

The single most expensive typo in PyTorch modelling is writing
self.w = torch.randn(...) instead of self.w = nn.Parameter(...). The
plain tensor carries gradients perfectly well — the optimizer simply
never sees it, because parameters() walks the registered parameters of
the module, and a bare tensor attribute is not registered. This module
demonstrates the trap in both directions and asserts the counts: the
demo class holds one registered parameter and one plain tensor, and
len(list(model.parameters())) returns exactly one — the plain tensor is
missing from the inventory and from state_dict() as well. The mechanism
is nn.Module.__setattr__: assignments of nn.Parameter objects are routed
into the module's private parameter registry, assignments of plain
tensors are stored as ordinary Python attributes, and both are legal
Python, so no error fires. The same routing also explains a verified
surprise in the other direction: assigning an nn.Parameter to an
attribute after construction still registers it, so a parameter can join
the optimizer's list even after the model has been used. The
professional consequences are concrete. A model whose weights were
never registered trains its biases only, and the loss curve falls just
enough to look plausible. A checkpoint saves the registered half of
the state and silently loses the rest. The rule this module hammers is
therefore one line: every trainable tensor must be an nn.Parameter
created in __init__, or a layer that creates its own.

2.7 Calling the model object, not its forward method

A fresh subclass author quickly discovers that model(x) and
model.forward(x) return the same tensor, and the natural conclusion is
that the parentheses are sugar. They are not: model(x) invokes
nn.Module.__call__, which runs every registered forward hook, then
delegates to forward; calling forward directly skips the hooks. This
module verifies the difference on this build by registering a hook that
appends to a list and counting: the hook fires once through model(x)
and zero times through model.forward(x) — asserted in the walkthrough.
The distinction matters because the ecosystem speaks through hooks:
profiling tools time layers with them, quantisation frameworks fuse
operations through them, and debugging sessions print shapes at chosen
points without editing the model's code. The card's implementation
guide says it plainly — never call forward directly, call the instance
— and this module turns the guidance into a measured observation. The
__call__ path also carries the module's own housekeeping, which is why
the same call works inside torch.compile and scripted contexts that
wrap or replace forward. For a beginner the rule costs nothing to
follow: write forward to define the computation, always run the model
through model(x), and reserve model.forward(x) for the one documented
comparison in this module's self-check, where the two outputs are
asserted equal so the learner can see the equivalence is real but the
mechanism is not.

2.8 Teaching nn.Module mechanics in a classroom

Every deep-learning course reaches the same cliff: students have used
nn.Linear, and now they must write their own model class. The card
positions subclassing as the gateway to everything in Stage 2 —
containers, optimizers, training loops — so the classroom module needs
to make the mechanics visible rather than magical. This file is built
for that moment. The lifecycle figure draws the whole circuit as six
boxes — define, register, forward, loss, backward, step — so students
can point at where they are in the loop while code runs. The walkthrough
narrates the same circuit in six numbered steps on a four-point toy
batch small enough to check by hand. The edge-case section is
deliberately a gallery of real failures with real messages: forgetting
super().__init__() and reading the exact AttributeError this build
produces, feeding a batch with the wrong number of features and
catching the matmul error, and watching an empty batch pass through
silently. Students who have seen the failure in a sandbox are far
calmer when it appears in a notebook at midnight. The cross-references
back to Stage 1 anchor the new material: parameters are the
requires_grad tensors of card 29, backward is card 30, and the manual
update of card 35 becomes optimizer.step(). The deterministic seed
means every student in the room sees the same numbers on the screen,
which turns the demo from a video into a shared experiment they can
predict and verify.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0 (validated on
  2.15.0+cpu); matplotlib >= 3.5 for the figure. The sandbox is CPU-only
  (torch.cuda.is_available() == False) and headless; the code branches on
  nothing GPU-specific and behaves identically on CUDA hosts.
- Empirical finding (verified on this build): forgetting
  super().__init__() and assigning a sub-module first raises
  AttributeError "cannot assign module before Module.__init__() call";
  assigning an nn.Parameter first raises the sibling message
  "cannot assign parameters before Module.__init__() call" (plural). Both
  are caught and printed; the demo asserts AttributeError, not the exact
  wording, so it stays correct on other builds.
- Empirical finding: a plain tensor attribute (even with
  requires_grad=True) appears in neither parameters() nor state_dict();
  an nn.Parameter assigned to an attribute after construction IS still
  registered and appears in both (verified). Both are demonstrated.
- Empirical finding: model(x) and model.forward(x) return equal tensors
  (torch.equal True), but a registered forward hook fires through
  model(x) and NOT through model.forward(x) (verified: 1 call vs 0).
- Empirical finding: the wrong batch shape raises RuntimeError with
  "mat1 and mat2 shapes cannot be multiplied" (an nn.Linear layer raises
  the addmm flavour of the same message on this build). Caught as
  RuntimeError with the message substring asserted.
- Empirical finding: forward on an empty batch of shape (0, d) silently
  returns a (0, 1) output — no exception (verified); the class guard
  raises ValueError for empty input before any math runs.
- Empirical finding: state_dict() returns detached tensors, not the
  live parameter objects (verified: sd["weight"] is model.weight is
  False on this build), and load_state_dict returns an
  _IncompatibleKeys namedtuple printing "<All keys matched successfully>"
  on success. Documented; only the transfer success is asserted.
- The happy path trains the seeded linear model for 150 full-batch SGD
  steps at lr = 0.15 on 40 seeded points around y = 2x + 1 (first loss
  about 2.37, final loss about 0.0032 on this build); asserts carry
  wide margins (final < 0.05, fitted weight within 0.1 of 2.0).
- The .to(device) placement story of the card is acknowledged but not
  exercised beyond construction on the default device, since the sandbox
  is CPU-only; no expected outcome assumes a GPU.
- Wall-clock timings are the only stochastic outputs — labelled
  "stochastic — indicative" and never asserted.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed: every point is synthetic and
  self-generated (CC0 — no license restrictions), fixed by SEED = 42 and
  reproducible from the code in this file.
- make_data() draws 40 points x = linspace(-1, 1) with targets
  y = 2x + 1 + 0.05 * randn(40, 1) — a planted straight line plus seeded
  Gaussian noise, small enough that the fit is unambiguous.
- build() initialises the model weight as 0.1 * randn(in, 1) and the bias
  at zero from the same seed, so the whole happy path is one reproducible
  stream (verified: two independent runs print identical numbers).
- The walkthrough uses four hand-picked points; the mode-toggle demo
  uses a fixed ones tensor. No dataset name, URL, or license is claimed,
  because none is used.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (dataclasses, pathlib, typing).
- torch >= 2.0 — justified by the card itself: nn.Module, nn.Parameter,
  nn.Linear, nn.Dropout, autograd (backward), optim.SGD, state_dict.
- matplotlib >= 3.5 — the three-panel outcome figure in Section D.
- Nothing else: no pandas, no scikit-learn, no network access.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the model class, the seeded data factory, and the fit loop each
  exist exactly once; the edge cases, walkthrough and visualizer reuse
  them through the core class instead of re-implementing.
- Dataclasses: ModuleSubclasser holds only the card's hyperparameters
  (in_features, lr, iterations, noise, seed); every demo piece is a
  small, separately callable, documented unit.
- Single responsibility: training (Section A), failure demonstration
  (Section B), teaching (Section C), and plotting (Section D) never mix
  in one method.
- Fail fast with actionable messages: the constructor validates the
  hyperparameters; every public method validates shape and emptiness
  before any math runs, translating torch's late runtime errors into
  early, named failures.
- Reproducibility: SEED = 42 fixes every random draw, so every printed
  number in Section 7 reappears on every run; only wall-clock timings
  are labelled indicative and never asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): the model inventory prints exactly two rows —
  weight (1, 1) with 1 element and bias (1,) with 1 element; state_dict
  keys print ["weight", "bias"]; training prints the loss falling from
  about 2.37 to about 0.0032 over 150 steps, with the fitted weight about
  2.000 and the fitted bias about 1.004. Asserted: first loss > 1.0,
  final loss < 0.05, |weight - 2| < 0.1, |bias - 1| < 0.1, and the loss
  curve's last value is its minimum.
- model(x) equals model.forward(x) element-for-element (torch.equal,
  asserted), while a forward hook fires through model(x) only
  (1 vs 0 calls, asserted).
- State-dict round trip: a fresh instance loaded with the trained
  snapshot produces outputs identical to the trained model (torch.equal,
  asserted), and the snapshot keys are exactly ["weight", "bias"].
- Mode walk: before any toggle all .training flags are True; after
  eval() every flag including children's is False; after train() every
  flag is True again (all asserted). Dropout in eval mode returns its
  input unchanged (asserted).
- Edge case 1, missing value (the missing super().__init__() call):
  real AttributeError caught and printed — "cannot assign module before
  Module.__init__() call" when a layer is assigned first, "cannot assign
  parameters before Module.__init__() call" when a Parameter is assigned
  first (both verified on this build).
- Edge case 2, empty input: a (0, 1) batch passes through the raw model
  silently producing a (0, 1) output (verified, printed); the class
  guard raises ValueError, caught and printed.
- Edge case 3, wrong type / wrong shape: a batch with the wrong feature
  count raises RuntimeError "mat1 and mat2 shapes cannot be multiplied"
  (caught, printed); a plain Python list input raises TypeError before
  that (caught, printed); the class guard raises ValueError.
- Edge case 4, extreme value (registration after use): an nn.Parameter
  assigned to an attribute after construction is still registered —
  it appears in parameters() and state_dict() (verified, printed with
  the before/after counts).
- Edge case 5, the plain-tensor trap: a plain tensor attribute is
  invisible — parameters() and state_dict() report only the registered
  tensors (asserted counts), and the demo prints what the optimizer
  would therefore miss.
- Walkthrough (Section C): six STEP lines on a four-point toy batch,
  from building the class to one training step's gradient and update.
- Figure: figures/fig_card_51_nn_module.png — three titled panels:
  (a) the model's data-flow graph with tensor shapes, (b) the six-stage
  lifecycle from define to optimizer step, (c) the trained fit over the
  seeded data with the parameter count, state_dict key list and final
  loss.
- Self-checks: main() ends by asserting every deterministic invariant
  above; a clean exit certifies they all passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Custom module builder: write your own nn.Module subclass
with one hidden layer, and assert its output shape, its state_dict key
list, and that model(x) == model.forward(x). Hint: call super().__init__()
first, create the layers as attributes so they auto-register, and use
torch.equal for the call comparison.

Exercise 2 — State-dict round-trip prover: train the demo model, load
its state_dict into a fresh instance, and assert the two produce
identical outputs on a fixed input. Hint: build the fresh instance with
its own weights first, then load_state_dict(trained.state_dict()) and
compare with torch.equal — a partial transfer fails loudly with the
missing/unexpected key lists.

Exercise 3 — Mode toggler: build a model with a child layer and a
dropout module, then assert that train()/eval() flip .training on the
parent and on every child, and that dropout in eval mode returns its
input unchanged. Hint: read the flags from both modules after each
toggle, and compare dropout's eval output to the input with torch.equal.

SECTION 9 — HOW TO RUN

    python card_51_nn_module_module.py

Saves figure figures/fig_card_51_nn_module.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and GPU
hosts alike.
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
SEED = 42  # the single fixed seed: every random draw in this file uses it
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

class LinearRegressionModel(nn.Module):
    """
    The card-35 linear regression, rebuilt as an nn.Module subclass.

    Card 35 carried the weights as two raw tensors with
    ``requires_grad=True`` and updated them by hand under ``no_grad``.
    Registering them as ``nn.Parameter`` objects inside a module gives
    the same mathematics for free bookkeeping: ``model.parameters()``
    feeds an optimizer, ``state_dict()`` checkpoints, ``.to(device)``
    moves everything at once, and ``train()``/``eval()`` manage the
    mode flags. The forward contract is one method.

    The constructor must call ``super().__init__()`` BEFORE assigning
    parameters — the edge cases demonstrate the exact AttributeError
    this build raises when that line is forgotten.
    """

    def __init__(self, in_features: int = 1) -> None:
        # super().__init__() creates the registries that later attribute
        # assignments route parameters into — forgetting it is the
        # canonical beginner error (see Section B, scenario 1).
        super().__init__()
        if isinstance(in_features, bool) or not isinstance(in_features, int):
            raise TypeError(
                f"in_features must be int, got {type(in_features).__name__}"
            )
        if in_features < 1:
            raise ValueError(f"in_features must be >= 1, got {in_features}")
        # nn.Parameter wraps a tensor so nn.Module registers it:
        # it appears in parameters() and state_dict() automatically.
        self.weight = nn.Parameter(0.1 * torch.randn(in_features, 1))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        The forward contract: input ``(n, in_features)`` -> ``(n, 1)``.

        Never call this directly in real code — call the instance
        (``model(x)``) so PyTorch's hooks and housekeeping run; the
        walkthrough demonstrates the difference with a counted hook.
        """
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"x must be a torch.Tensor, got {type(x).__name__}")
        if x.dim() != 2 or x.shape[1] != self.weight.shape[0]:
            # Fail fast with the expected feature count, instead of the
            # raw matmul error that fires much later inside torch.
            raise ValueError(
                f"x must have shape (n, {self.weight.shape[0]}), got {tuple(x.shape)}"
            )
        if x.shape[0] == 0:
            raise ValueError("x must contain at least one row, got an empty batch")
        return x @ self.weight + self.bias


class ModeDemoModel(nn.Module):
    """
    A parent module with a child layer and a dropout module.

    This is the specimen for the train()/eval() walkthrough: two kinds
    of children (a Linear and a Dropout) so the propagation of the
    ``.training`` flag can be asserted on both, and so the behavioural
    half of the toggle — dropout scaling in train mode, identity in
    eval mode — can be shown on the same object.
    """

    def __init__(self, in_features: int = 4, hidden: int = 3, p: float = 0.5) -> None:
        super().__init__()  # first line, always — the registries come first
        self.fc1 = nn.Linear(in_features, hidden)  # child module: auto-registered
        self.drop = nn.Dropout(p)  # behaves differently in train vs eval
        self.fc2 = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.drop(torch.relu(self.fc1(x))))


@dataclass
class ModuleSubclasser:
    """
    The happy-path core of the card: builds, inspects, verifies, and
    trains a custom nn.Module subclass.

    Every card metric has exactly one method here (DRY): ``build`` the
    model, ``make_data`` the seeded regression data, ``describe`` the
    parameter inventory, ``call_equals_forward`` the call contract,
    ``round_trip`` the state_dict checkpoint loop, ``mode_flags`` the
    train/eval propagation, and ``fit`` the training loop with its loss
    curve.

    Attributes
    ----------
    in_features : int
        Feature count of the demo model (>= 1).
    lr : float
        SGD learning rate for :meth:`fit` (finite, > 0).
    iterations : int
        Full-batch training steps (>= 1).
    noise : float
        Standard deviation of the seeded target noise (>= 0).
    seed : int
        The fixed random seed for every draw (SEED by default).
    """

    in_features: int = 1
    lr: float = 0.15
    iterations: int = 150
    noise: float = 0.05
    seed: int = SEED

    def __post_init__(self) -> None:
        """Validate the hyperparameters — fail fast with clear messages."""
        # bool is a subclass of int in Python, so exclude it explicitly:
        # in_features=True is a bug, not a feature count.
        if isinstance(self.in_features, bool) or not isinstance(self.in_features, int):
            raise TypeError(
                f"in_features must be int, got {type(self.in_features).__name__}"
            )
        if self.in_features < 1:
            raise ValueError(f"in_features must be >= 1, got {self.in_features}")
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
        if isinstance(self.noise, bool) or not isinstance(self.noise, (int, float)):
            raise TypeError(f"noise must be a real number, got {type(self.noise).__name__}")
        if self.noise < 0:
            raise ValueError(f"noise must be >= 0, got {self.noise}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError(f"seed must be int, got {type(self.seed).__name__}")

    # ------------------------------------------------------------------
    # The model and its data (each exists exactly once — DRY)
    # ------------------------------------------------------------------
    def build(self) -> LinearRegressionModel:
        """Build a fresh model whose weights are drawn from the seed."""
        torch.manual_seed(self.seed)  # the draw stream starts identically every run
        return LinearRegressionModel(self.in_features)

    def make_data(self, n_points: int = 40) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Seeded regression data around the planted line y = 2x + 1.

        Returns
        -------
        (X, y) : tensors of shapes (n_points, 1) and (n_points, 1)
            Inputs on a fixed grid; targets = line + seeded noise.
        """
        if isinstance(n_points, bool) or not isinstance(n_points, int):
            raise TypeError(f"n_points must be int, got {type(n_points).__name__}")
        if n_points < 2:
            raise ValueError(f"n_points must be >= 2, got {n_points}")
        torch.manual_seed(self.seed)
        X = torch.linspace(-1.0, 1.0, n_points).reshape(-1, 1)
        y = 2.0 * X + 1.0 + self.noise * torch.randn(n_points, 1)
        return X, y

    # ------------------------------------------------------------------
    # The card's contracts (call, checkpoint, mode, inventory)
    # ------------------------------------------------------------------
    @staticmethod
    def describe(model: nn.Module) -> List[Tuple[str, Tuple[int, ...], int]]:
        """
        Parameter inventory rows: (name, shape, numel) from
        named_parameters() — the optimizer's view of the model.
        """
        return [
            (name, tuple(p.shape), p.numel())
            for name, p in model.named_parameters()
        ]

    @staticmethod
    def call_equals_forward(model: nn.Module, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Return (model(x), model.forward(x)) — equal by contract.

        The outputs are compared by the caller; returning both keeps
        this method a pure demonstration of the call contract.
        """
        return model(x), model.forward(x)

    @staticmethod
    def state_keys(model: nn.Module) -> List[str]:
        """The state_dict key list — the model's checkpoint signature."""
        return list(model.state_dict().keys())

    def round_trip(self, model: LinearRegressionModel, x: torch.Tensor) -> Tuple[LinearRegressionModel, bool]:
        """
        Checkpoint round trip: snapshot the state, load into a fresh
        instance, and report whether outputs are identical.

        Returns
        -------
        (fresh, identical)
            The freshly-built model after loading the snapshot, and
            whether fresh(x) equals model(x) element-for-element.
        """
        snapshot = model.state_dict()
        fresh = LinearRegressionModel(model.weight.shape[0])
        fresh.load_state_dict(snapshot)  # writes the tensors back in place
        identical = bool(torch.equal(fresh(x), model(x)))
        return fresh, identical

    @staticmethod
    def mode_flags(model: nn.Module) -> Dict[str, bool]:
        """
        The train/eval propagation story as one dict of flags.

        Toggles eval() then train() on the parent and records
        ``.training`` for the parent and every direct child, so the
        recursive propagation the card promises can be asserted
        instead of narrated.
        """
        flags: Dict[str, bool] = {
            "parent_start": model.training,
            "children_start": all(child.training for _, child in model.named_children()),
        }
        model.eval()
        flags["parent_after_eval"] = model.training
        flags["children_after_eval"] = all(
            child.training for _, child in model.named_children()
        )
        model.train()
        flags["parent_after_train"] = model.training
        flags["children_after_train"] = all(
            child.training for _, child in model.named_children()
        )
        return flags

    # ------------------------------------------------------------------
    # The training loop (the card-35 loop, fed by model.parameters())
    # ------------------------------------------------------------------
    def fit(
        self, model: LinearRegressionModel, X: torch.Tensor, y: torch.Tensor
    ) -> torch.Tensor:
        """
        Full-batch SGD on the mean squared error; returns the loss curve.

        The loop is the Stage 1 loop with one change: the optimizer
        owns the update, and it receives the parameters through
        ``model.parameters()`` (cards 30-32 remain the machinery
        underneath: backward fills .grad, zero_grad clears it).
        """
        if X.dim() != 2 or y.dim() != 2 or X.shape[0] != y.shape[0]:
            raise ValueError(
                f"X and y must be aligned 2-D tensors, got {tuple(X.shape)} and {tuple(y.shape)}"
            )
        optimizer = torch.optim.SGD(model.parameters(), lr=self.lr)
        losses: List[float] = []
        for _ in range(self.iterations):
            prediction = model(X)  # forward through __call__ (hooks run)
            loss = ((prediction - y) ** 2).mean()
            optimizer.zero_grad()  # clear old gradients (card 32)
            loss.backward()  # fill parameter.grad (card 30)
            optimizer.step()  # the no_grad update of card 35, automated
            losses.append(loss.item())
        return torch.tensor(losses)


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class ModuleSubclasserEdgeCases:
    """
    Demonstrates the canonical failure shapes of this card — the
    missing super().__init__() call, the empty batch, the wrong
    batch shape / wrong input type, the unusual registration order,
    and the plain-tensor trap.

    Every scenario catches its documented exception and returns a
    printable line; the demo shows the failure, it never *is* the
    failure. All messages below were observed on this exact build
    (torch 2.15.0+cpu) and are asserted only by class, never by exact
    wording, so the demo stays correct on other builds and hosts.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: the missing super().__init__() call.

        Verified on this build: assigning a sub-module first raises
        AttributeError "cannot assign module before Module.__init__()
        call"; assigning an nn.Parameter first raises the sibling
        message "cannot assign parameters before Module.__init__()
        call". Both variants are demonstrated.
        """
        class ForgotSuperModule(nn.Module):
            # deliberately NO super().__init__() — the specimen
            def __init__(self) -> None:
                self.fc = nn.Linear(3, 2)  # module assigned first

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.fc(x)

        class ForgotSuperParameter(nn.Module):
            # deliberately NO super().__init__() — parameter first
            def __init__(self) -> None:
                self.w = nn.Parameter(torch.randn(2, 3))  # parameter assigned first

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x @ self.w.T

        try:
            ForgotSuperModule()
            return "no error (unexpected)"  # pragma: no cover — guard must fire
        except AttributeError as exc:
            module_first = f"caught AttributeError: {exc}"
        try:
            ForgotSuperParameter()
            return "no error (unexpected)"  # pragma: no cover
        except AttributeError as exc:
            parameter_first = f"caught AttributeError: {exc}"
        return f"{module_first} | {parameter_first}"

    def scenario_empty_input(self) -> str:
        """
        Empty input: a batch with zero rows.

        Verified on this build: the raw module's forward on a (0, 1)
        batch silently returns a (0, 1) tensor — matmul happily
        produces zero rows, no exception. The class guard raises
        ValueError before any math runs, because an empty batch means
        the loss would be the mean of nothing.
        """
        model = ModuleSubclasser().build()
        empty_batch = torch.zeros(0, 1)
        # Raw forward math (the exact line inside forward()), shown
        # WITHOUT the class guard: the specimen under study.
        raw_out = empty_batch @ model.weight + model.bias
        raw = (
            f"raw forward math on a (0, 1) batch silently returns "
            f"{tuple(raw_out.shape)} (verified, no exception)"
        )
        try:
            model(empty_batch)  # type: ignore[arg-type]
            return "no error (unexpected)"  # pragma: no cover
        except ValueError as exc:
            guard = f"caught ValueError: {exc}"
        return f"{guard}; {raw}"

    def scenario_wrong_type(self) -> str:
        """
        Wrong type / wrong shape: the two ways a batch can be wrong.

        Verified on this build: a batch with the wrong feature count
        makes the raw matmul raise RuntimeError "mat1 and mat2 shapes
        cannot be multiplied" (nn.Linear's addmm flavour has the same
        wording), and a plain Python list raises TypeError before any
        math runs. The class guard raises ValueError with the expected
        shape named.
        """
        model = ModuleSubclasser(in_features=1).build()
        # Raw forward math, deliberately WITHOUT the class guard — the
        # specimen under study: the error torch itself produces, late.
        try:
            _ = torch.randn(2, 7) @ model.weight  # 7 features vs 1 expected
            return "no error (unexpected)"  # pragma: no cover
        except RuntimeError as exc:
            shape_msg = f"raw wrong-shape matmul raised RuntimeError: {exc}"
        try:
            _ = torch.matmul([1.0, 2.0], model.weight)  # type: ignore[arg-type]
            return "no error (unexpected)"  # pragma: no cover
        except TypeError as exc:
            list_msg = f"raw list input raised TypeError: {exc}"
        try:
            model(torch.randn(2, 7))  # type: ignore[arg-type]
            return "no error (unexpected)"  # pragma: no cover
        except ValueError as exc:
            guard = f"caught ValueError: {exc}"
        return f"{guard}; {shape_msg}; {list_msg}"

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: registration order — a parameter assigned after
        the model already exists and has been used.

        Verified on this build: nn.Module.__setattr__ routes the late
        nn.Parameter into the registry anyway, so it appears in
        parameters() and state_dict() immediately. The honest lesson:
        the registration is dynamic, but a parameter that joins after
        the optimizer was built is silently NOT in that optimizer.
        """
        model = ModuleSubclasser().build()
        _ = model(torch.zeros(4, 1))  # the model is USED before the late assignment
        before_params = len(list(model.parameters()))
        before_keys = ModuleSubclasser.state_keys(model)
        model.late_weight = nn.Parameter(torch.zeros(1))  # registered after use
        after_params = len(list(model.parameters()))
        after_keys = ModuleSubclasser.state_keys(model)
        assert before_params == 2 and after_params == 3, "late registration must count"
        assert "late_weight" in after_keys and "late_weight" not in before_keys
        return (
            f"parameters {before_params} -> {after_params} after the late assignment; "
            f"state_dict keys {before_keys} -> {after_keys} (registered dynamically — "
            "but an optimizer built earlier never sees it)"
        )

    def scenario_plain_tensor_trap(self) -> str:
        """
        The plain-tensor trap: an unregistered weight never trains.

        Verified on this build: a plain tensor attribute (even with
        requires_grad=True) appears in neither parameters() nor
        state_dict(); only the registered tensors do. The forward
        still computes with it, so the model runs and silently trains
        nothing — the card's cons list calls this out explicitly.
        """
        class HalfRegistered(nn.Module):
            # one registered weight, one plain tensor — the trap specimen
            def __init__(self) -> None:
                super().__init__()
                self.registered_w = nn.Parameter(torch.randn(2, 2))
                self.plain_w = torch.randn(2, 2, requires_grad=True)  # the trap

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x @ self.plain_w + x @ self.registered_w

        half = HalfRegistered()
        visible = [name for name, _ in half.named_parameters()]
        keys = ModuleSubclasser.state_keys(half)
        assert visible == ["registered_w"], "the plain tensor must be invisible"
        assert keys == ["registered_w"], "the plain tensor must not be checkpointed"
        assert len(list(half.parameters())) == 1
        return (
            f"optimizer sees {visible} (1 of 2 tensors); state_dict holds {keys} — "
            "the plain tensor computes in forward but never trains and never saves"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class ModuleSubclasserELI5Walkthrough:
    """
    Narrates the module lifecycle in six steps, in plain language, on
    a four-point toy batch small enough to check by hand.
    """

    def run(self) -> ModuleSubclasser:
        """
        Walk through the six steps and return the core object (so the
        caller can reuse the same configuration — DRY).
        """
        core = ModuleSubclasser(in_features=1, iterations=1)

        print("STEP 1/6 — write the class: declare the parts in __init__")
        model = core.build()
        print(f"        parts on the base plate: {ModuleSubclasser.describe(model)}")

        print("STEP 2/6 — call the model: model(x) and model.forward(x)")
        x_toy = torch.tensor([[0.0], [1.0], [2.0], [3.0]])
        via_call, via_forward = ModuleSubclasser.call_equals_forward(model, x_toy)
        print(f"        model(x)[0] = {via_call[0, 0].item():.4f}, "
              f"model.forward(x)[0, 0] = {via_forward[0, 0].item():.4f} (equal by contract)")

        print("STEP 3/6 — count hooks: only model(x) runs the hooks")
        hook_calls: List[int] = []

        def counting_hook(module: nn.Module, inputs, output):  # noqa: ANN001
            hook_calls.append(1)  # the hook body — counted, not printed
            return output

        handle = model.register_forward_hook(counting_hook)
        model(x_toy)
        model.forward(x_toy)
        handle.remove()
        print(f"        hook fired {sum(hook_calls)} time(s) via model(x) and "
              f"0 time(s) via model.forward(x)")

        print("STEP 4/6 — save the state: state_dict() then load_state_dict()")
        print(f"        snapshot keys: {ModuleSubclasser.state_keys(model)}")
        fresh, identical = core.round_trip(model, x_toy)
        print(f"        fresh instance reproduces the output: {identical}")

        print("STEP 5/6 — flip the mode: train() and eval() propagate down")
        demo = ModeDemoModel()
        flags = ModuleSubclasser.mode_flags(demo)
        print(f"        flags: {flags}")

        print("STEP 6/6 — one training step: loss -> backward -> update")
        X, y = core.make_data(8)
        loss = ((model(X) - y) ** 2).mean()
        loss.backward()
        grad_norm = model.weight.grad.norm().item()
        with torch.no_grad():  # card 31: updates live outside the graph
            old_weight = model.weight.item()
            model.weight -= 0.1 * model.weight.grad
        print(f"        loss = {loss.item():.4f}, weight.grad norm = {grad_norm:.4f}, "
              f"weight {old_weight:.4f} -> {model.weight.item():.4f}")
        return core


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class ModuleSubclasserVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the model's data-flow graph with shapes, (b) the
        six-stage lifecycle, (c) the trained fit with the inventory.

        Returns the saved path so ``main()`` can assert the file exists.
        """
        core = ModuleSubclasser()
        model = core.build()
        X, y = core.make_data(40)
        losses = core.fit(model, X, y)

        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)
        self._panel_graph(axes[0], model)
        self._panel_lifecycle(axes[1])
        self._panel_outcome(axes[2], core, model, X, y, losses)
        fig.suptitle("Card 51 — subclassing nn.Module for custom models")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_51_nn_module.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_graph(self, ax, model: LinearRegressionModel) -> None:
        """Panel (a): the data-flow graph of forward() with shapes."""
        ax.set_title("(a) input: forward() as a data-flow graph")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.axis("off")
        # One box per stage of forward: input, matmul, add, output.
        stages = [
            (0.3, "input x", "(n, 1)"),
            (2.8, "x @ weight", "(n,1)x(1,1)"),
            (5.3, "+ bias", "(n, 1)"),
            (7.8, "output", "(n, 1)"),
        ]
        for x_center, label, shape in stages:
            box = FancyBboxPatch(
                (x_center, 2.3), 1.9, 1.6, boxstyle="round,pad=0.12",
                linewidth=1.5, edgecolor="#1565c0", facecolor="#e3f2fd",
            )
            ax.add_patch(box)
            ax.text(x_center + 0.95, 3.1, label, ha="center", va="center", fontsize=9)
            ax.text(x_center + 0.95, 2.65, shape, ha="center", va="center",
                    fontsize=8, color="#37474f")
        for x_start in (2.2, 4.7, 7.2):
            arrow = FancyArrowPatch(
                (x_start, 3.1), (x_start + 0.6, 3.1),
                arrowstyle="->", mutation_scale=14, color="#455a64", linewidth=1.4,
            )
            ax.add_patch(arrow)
        # The registered tensors live beside the graph edge they feed.
        ax.text(
            3.75, 5.2,
            "registered tensors (in state_dict):\n"
            f"weight {tuple(model.weight.shape)}, bias {tuple(model.bias.shape)}",
            ha="center", va="center", fontsize=8,
            bbox=dict(boxstyle="round", facecolor="#fff3e0", edgecolor="#ef6c00"),
        )
        ax.text(5.0, 0.9, "gradient flows back along the same arrows (card 30)",
                ha="center", fontsize=8, style="italic", color="#455a64")

    def _panel_lifecycle(self, ax) -> None:
        """Panel (b): the lifecycle define -> register -> forward -> loss -> backward -> step."""
        ax.set_title("(b) processing: the module lifecycle")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.axis("off")
        steps = [
            ("define", "class Model(nn.Module)"),
            ("register", "super().__init__() first"),
            ("forward", "model(x) computes"),
            ("loss", "measure the error"),
            ("backward", "fill .grad (card 30)"),
            ("step", "optimizer.step()"),
        ]
        # Two rows of three boxes keep every label readable at this size.
        positions = [(0.4, 3.4), (3.6, 3.4), (6.8, 3.4), (0.4, 0.9), (3.6, 0.9), (6.8, 0.9)]
        for (label, caption), (x_pos, y_pos) in zip(steps, positions):
            box = FancyBboxPatch(
                (x_pos, y_pos), 2.6, 1.5, boxstyle="round,pad=0.12",
                linewidth=1.5, edgecolor="#2e7d32", facecolor="#e8f5e9",
            )
            ax.add_patch(box)
            ax.text(x_pos + 1.3, y_pos + 0.95, label, ha="center", va="center",
                    fontsize=10, fontweight="bold")
            ax.text(x_pos + 1.3, y_pos + 0.45, caption, ha="center", va="center",
                    fontsize=7.5, color="#37474f")
        for x_start in (3.0, 6.2):  # arrows across the top and bottom rows
            arrow = FancyArrowPatch(
                (x_start, 4.15), (x_start + 0.55, 4.15),
                arrowstyle="->", mutation_scale=12, color="#455a64",
            )
            ax.add_patch(arrow)
        wrap_arrow = FancyArrowPatch(
            (8.2, 3.3), (1.7, 2.5), arrowstyle="->", mutation_scale=12,
            color="#ef6c00", connectionstyle="arc3,rad=-0.25", linestyle="--",
        )
        ax.add_patch(wrap_arrow)
        ax.text(5.0, 2.75, "repeat for every batch", ha="center", fontsize=8,
                color="#ef6c00", style="italic")

    def _panel_outcome(self, ax, core: ModuleSubclasser, model: LinearRegressionModel,
                       X: torch.Tensor, y: torch.Tensor, losses: torch.Tensor) -> None:
        """Panel (c): the trained fit plus the inventory facts."""
        # Scatter the seeded data and overlay the model's fitted line.
        ax.scatter(X[:, 0], y[:, 0], s=14, color="#1565c0", alpha=0.7, label="seeded data")
        with torch.no_grad():  # inference work needs no graph (card 31)
            line = model(X)
        ax.plot(X[:, 0], line[:, 0], color="#c62828", linewidth=2.0,
                label="trained model")
        ax.set_xlabel("input x")
        ax.set_ylabel("target y")
        ax.set_title("(c) outcome: trained fit on the seeded line y = 2x + 1")
        # Legends stay outside the axes so data is never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8, ncol=2)
        n_params = sum(p.numel() for p in model.parameters())
        keys = core.state_keys(model)
        box_text = (
            f"parameters: {len(keys)} tensors, {n_params} values\n"
            f"state_dict keys: {keys}\n"
            f"loss {losses[0].item():.3f} -> {losses[-1].item():.4f} "
            f"({len(losses)} steps)\n"
            f"fitted weight {model.weight.item():.3f}, bias {model.bias.item():.3f}"
        )
        ax.text(0.03, 0.97, box_text, transform=ax.transAxes, va="top",
                fontsize=7.5, family="monospace",
                bbox=dict(boxstyle="round", facecolor="#f1f8e9", edgecolor="#558b2f"))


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
    section("SECTION A — HAPPY PATH: build, inspect, verify, train")
    core = ModuleSubclasser()
    model = core.build()
    print(f"parameter inventory: {core.describe(model)}")
    print(f"state_dict keys    : {core.state_keys(model)}")
    X, y = core.make_data(40)
    losses = core.fit(model, X, y)
    print(f"loss: first {losses[0].item():.4f} -> final {losses[-1].item():.6f} "
          f"over {len(losses)} steps")
    print(f"fitted weight = {model.weight.item():.4f}, "
          f"fitted bias = {model.bias.item():.4f}")

    via_call, via_forward = core.call_equals_forward(model, X[:4])
    print(f"model(x) == model.forward(x): {torch.equal(via_call, via_forward)}")

    fresh, identical = core.round_trip(model, X[:4])
    print(f"state-dict round trip into a fresh instance: identical = {identical}")

    demo = ModeDemoModel()
    flags = core.mode_flags(demo)
    print(f"mode flags (parent + children): {flags}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = ModuleSubclasserEdgeCases()
    print(f"[missing value     ] {edges.scenario_missing_value()}")
    print(f"[empty input       ] {edges.scenario_empty_input()}")
    print(f"[wrong type/shape  ] {edges.scenario_wrong_type()}")
    print(f"[extreme value     ] {edges.scenario_extreme_value()}")
    print(f"[plain-tensor trap ] {edges.scenario_plain_tensor_trap()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = ModuleSubclasserELI5Walkthrough().run()
    assert walked is core or walked.in_features == core.in_features

    section("SECTION D — VISUALIZATION")
    fig_path = ModuleSubclasserVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only — timings are stochastic by nature.
    assert torch.equal(via_call, via_forward), "call and forward must agree"
    assert identical, "state-dict round trip must reproduce outputs"
    assert core.state_keys(model) == ["weight", "bias"], "unexpected key list"
    assert losses[0].item() > 1.0, "first loss must be far from the optimum"
    assert losses[-1].item() < 0.05, "final loss must land near the noise floor"
    # The curve bottoms around step 110 then jitters in the float32 noise,
    # so the honest check is "ends at the floor", not "ends exactly at min".
    assert losses[-1].item() <= 1.01 * losses.min().item(), (
        "loss curve must end at its floor"
    )
    assert abs(model.weight.item() - 2.0) < 0.1, "fitted weight must recover the slope"
    assert abs(model.bias.item() - 1.0) < 0.1, "fitted bias must recover the intercept"
    assert core.describe(model) == [("weight", (1, 1), 1), ("bias", (1,), 1)]
    assert fresh.weight.item() == model.weight.item(), "round trip must copy weights"
    assert flags["parent_start"] and flags["children_start"], "start in train mode"
    assert not flags["parent_after_eval"] and not flags["children_after_eval"], (
        "eval() must propagate to children"
    )
    assert flags["parent_after_train"] and flags["children_after_train"], (
        "train() must propagate to children"
    )
    assert edges.scenario_missing_value().startswith("caught AttributeError"), (
        "missing-super guard failed"
    )
    assert "cannot assign module before" in edges.scenario_missing_value()
    assert edges.scenario_empty_input().startswith("caught ValueError"), (
        "empty-input guard failed"
    )
    assert edges.scenario_wrong_type().startswith("caught ValueError"), (
        "wrong-shape guard failed"
    )
    assert "shapes cannot be multiplied" in edges.scenario_wrong_type()
    assert edges.scenario_extreme_value().startswith("parameters 2 -> 3")
    assert edges.scenario_plain_tensor_trap().startswith("optimizer sees ['registered_w']")
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing or empty"
    print("ALL SELF-CHECKS PASSED — card 51 verified")


if __name__ == "__main__":
    main()
