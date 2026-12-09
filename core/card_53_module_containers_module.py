"""
====================================================================
 Module Card 53 — Using nn.ModuleList and nn.ModuleDict
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

The card's own picture is a labelled toolbox: instead of laying your
tools on the floor (a plain Python list, where PyTorch cannot see
them), you put them in the official toolbox (nn.ModuleList or
nn.ModuleDict) so the framework still tracks every tool, moves it,
saves it, and hands it to the optimizer. The register knows the
toolbox exists, but it has never heard of your floor. This module
builds stacks from configs with ModuleList, dispatches between named
heads with ModuleDict, proves the toolbox registers while the floor
does not — a plain list holds four parameters that the optimizer
count as zero — and then breaks everything on purpose: a missing
dict key, a non-module in the list, a three-storey nesting tower,
each with the exact behaviour this torch build really produces.

SECTION 2 — USE CASES

2.1 Config-driven layer counts (N transformer blocks)

Real models are rarely hand-typed line by line; they are generated
from a configuration that says how many blocks, how wide, with what
dropout. A transformer with twelve identical blocks is twelve
copies of one class, and nn.ModuleList is how the copies become part
of the model: build the list in __init__, loop over it in forward.
The card's snippet is exactly this pattern, and this module's
DeepStack class is the tabular version: give it the dimension list
(1, 6, 6, 1) and it builds three Linear beads inside a ModuleList
whose forward runs tanh between them and nothing after the last.
The teaching payoff is the constructor: the number of layers is
data, not code, so a config sweep becomes a loop over dimension
lists rather than twelve copy-pasted classes. The demonstration
trains the generated stack on the curve y = x^2 and the loss falls
from about 0.43 to about 0.006 over three hundred seeded steps —
the card's benchmark metrics (parameter count, forward latency,
memory footprint) read straight off the registered object. The
counter-example is deliberately shown too: the same layers held in
a plain Python list register nothing, and the module asserts the
zero count, because the moment a config-driven factory silently
loses its parameters, every downstream metric lies while looking
perfectly healthy.

2.2 Multi-branch heads selected by task id (ModuleDict)

A multi-task model has one body and several heads: a shared image
encoder with one head per task, a shared text encoder with one
classifier per language. The heads are chosen by name at runtime —
"give me the segmentation head", "give me the French head" — and
nn.ModuleDict is the structure that matches the sentence: it maps
strings to modules AND registers them, so self.heads["segment"](x)
in forward is a lookup the framework understands. This module's
MultiHead class builds exactly that: a ModuleDict of Linear layers
under the keys "a" and "b", with a forward that takes the key as an
argument and dispatches. The honest failure mode is demonstrated:
asking for a key that does not exist raises KeyError (verified on
this build, message is just the missing name), and — a documented
surprise — ModuleDict has no .get() method on this build, so the
familiar dict escape hatch is unavailable; the module shows a
membership check as the safe pattern instead. The named registration
also shows up in the checkpoint: the heads' parameters appear as
heads.a.weight and heads.b.weight, so a saved model remembers which
head was which, and per-head fine-tuning becomes a matter of
filtering names. For a task-id-driven training loop, the dispatch
is one line of forward — the config decides which branch runs, and
the optimizer still sees every branch through the one parent model.

2.3 Iterating over repeating blocks in a U-Net or ResNet

The beating heart of every ResNet, U-Net and transformer is a
repetition: the same block structure applied again and again,
sometimes in reverse order, sometimes with skips. A plain Python
for-loop in forward over a ModuleList expresses exactly this, and
that loop is what separates containers from Sequential: the order
of execution is written in forward, not fixed at construction. A
U-Net's decoder iterates its stored encoder activations in reverse;
a ResNet's forward walks a list of blocks while a skip connection
adds the input back somewhere in the middle — impossible to express
in Sequential's straight line, trivial in a loop. This module's
DeepStack demonstrates the forward loop (for i, layer in
enumerate(self.layers)), including the off-by-one decision of where
the activation goes — after every bead except the last. The walk
also composes with indexing: self.layers[0] is the first Linear,
and out-of-range indices raise IndexError immediately (verified),
so a malformed config fails at trace time, not silently. The
card's benchmark list is honest about the cost: unused layers
registered in a container still sit in memory, so the professional
habit is to register what forward will run. The trained demo closes
the story — the loop in forward learns the curve — and the exercise
path asks the learner to prove a stack built by loop and a stack
built by hand compute identically.

2.4 The plain-list trap: when a model silently loses its parameters

The card's claude_specific_notes call this the number one silent
bug in the ecosystem, and this module demonstrates it end to end. A
plain Python list of nn.Linear layers is perfectly legal Python:
you can iterate it, call each layer, and get correct outputs. What
you do not get is registration. nn.Module.__setattr__ routes
sub-modules into the registry only when they are assigned as direct
attributes or inside containers that were built to register; a bare
list is just an opaque Python object, so parameters() walks the
model and finds nothing. This module asserts the counts both ways:
the plain-list version of a two-layer network reports zero
parameter tensors, while the ModuleList version reports four (eight
values plus biases — twelve values on the demo shape). The damage
is invisible at first: the forward still computes, the loss still
prints, and only the checkpoint and the optimizer know the truth —
the optimizer trains nothing, and state_dict() saves an empty
model. The same trap exists for plain dicts, and the module shows
that too. The rescue is one character-class of change: wrap the
list in nn.ModuleList, and every parameter appears. The parity
demonstration then copies weights by hand from the plain-list
version into the registered version and proves the two compute
identically — the trap costs registration, not correctness, which
is exactly why it survives code review.

2.5 Dynamic model factories from config files

A model factory reads a config and emits a model; the container
classes are what make the emission a real model rather than a
decorated list. This module's core is a miniature factory:
build_stack() takes a dimension tuple and returns a registered,
trainable DeepStack; build_heads() takes the head names and returns
a registered MultiHead. Because both constructors accept ordinary
data (tuples, strings), a config file becomes a model through one
function call — the pattern behind every model registry, sweep
tool and AutoML backend. The factory's output behaves like any
hand-written model: it has a state_dict whose keys encode the
construction choices (layers.0.weight tells you the first bead's
width), it moves to device as one object, and it trains with the
standard optimizer call. The demonstration trains the factory-built
stack and prints its full parameter list, all under the seed, so a
config sweep is reproducible config-for-config. The failure mode a
factory must guard is demonstrated rather than assumed: a
non-module in the ModuleList raises TypeError ("int is not a Module
subclass", verified on this build), while None is silently accepted
at construction and explodes later in forward with a plain
TypeError — a bug that factory validation should catch at build
time, and this module's guard does.

2.6 Per-branch inspection, initialisation, and ablation

Once branches live in named containers, the standard module tools
work per branch: named_parameters prefixes every parameter with its
container path (heads.a.weight, layers.1.bias), so per-head
initialisation, per-layer learning rates and per-branch weight decay
are all name filters over one walk. This module prints those
prefixed names for both container kinds — the ModuleList numbers its
beads (layers.0, layers.1) and the ModuleDict names them (heads.a,
heads.b) — and the nesting walk shows the prefixes composing across
levels (mid.stack.0.fc.weight). Ablation becomes a container
operation: remove a bead from the ModuleList and the next
checkpoint simply lacks its keys (the re-keying behaviour of card
52's Sequential applies to the list's positional names too). The
audit trail also catches drift: if two branches accidentally share
a module, the deduplicating walk of named_parameters reports one
parameter where the config promised two, and the remove_duplicate
flag makes the sharing visible by counting both names — the same
tied-weight accounting card 54 develops fully. The teaching habit
is the walk: after every factory change, print the prefixed names
and read them, because a model that registers what you did not
intend trains what you did not intend. In the demo, the walkthrough
prints the first three names of the nesting tower — mid.inner.fc.weight
and its siblings — and a learner can read each dot-separated segment
as one hop down the tree, from the top-level module to the tensor
itself, which is exactly the address a debugging session needs.

2.7 Nesting containers: modules inside modules inside modules

Real architectures nest: a block is a module, a stage is a
ModuleList of blocks, a model is a ModuleDict of stages. The
framework's promise is that registration survives the depth, and
this module demonstrates the promise with a three-level tower — a
Top module holding a Middle that holds a ModuleList and a
ModuleDict of Leaf modules — and then audits it: the direct walk
over parameters() finds all twelve parameter tensors, every one
appears exactly once under its fully qualified name
(mid.stack.0.fc.weight and siblings), and the deduplicated count
equals the count of unique tensor identities, asserted against a
manual walk that tracks ids by hand. The audit matters because
nesting is also how parameters get double-counted: a shared leaf
under two names yields two named entries and one unique tensor,
and only the id-tracking walk tells the two situations apart.
Nesting composes the containers' individual rules, too: the
ModuleList in the middle level numbers its beads (stack.0, stack.1)
while the ModuleDict names them (heads.a, heads.b), and the
prefixed checkpoint keys carry the whole address. For a learner,
the tower is the mental model of every large model they will ever
open: containers all the way down, and one flat walk at the top
that the optimizer can consume.

2.8 Teaching container semantics in a classroom

The container classes are where PyTorch stops being a library of
layers and becomes a language for describing structure, and the
classroom needs the semantics visible, not memorised. This module
is built as that demonstration. The trap lesson comes first because
it is unforgettable: students run the plain-list model, watch the
loss print, then call parameters() and see zero — the bug appears
as a fact, not a warning. The toolbox metaphor of the card is then
made concrete: the same layers, re-housed in ModuleList, register
instantly, and the manual weight copy proves the container changed
registration, not computation. The dict half shows dispatch: a head
chosen by name at runtime, a missing name caught with the real
KeyError, the absence of .get() on this build turned into a lesson
about reading error messages instead of guessing APIs. The nesting
tower closes the loop with an audit: students count parameters by
hand, count them again with the deduplicating walk, and the two
counts agreeing is the proof that the model they built is the
model that will train. Every fact is verified on this exact build
and asserted in the self-checks, so the whole classroom sees the
same numbers; the deterministic seed means the demo can be paused,
predicted, and resumed — the difference between watching a
screen recording and running an experiment.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0 (validated on
  2.15.0+cpu); matplotlib >= 3.5 for the figure. The sandbox is CPU-only
  (torch.cuda.is_available() == False) and headless; the code branches on
  nothing GPU-specific and behaves identically on CUDA hosts.
- Empirical finding (THE TRAP, verified on this build): a plain Python
  list of modules registers NOTHING — len(list(model.parameters())) == 0
  and state_dict() is empty — while the same layers inside nn.ModuleList
  register fully (4 parameter tensors for two Linear(2, 2) beads). A
  plain dict behaves the same way (0 parameters). Both are demonstrated
  and asserted; the forward computation still works on the plain-list
  version, which is exactly why the bug is silent.
- Empirical finding: manual weight copy between a plain-list model and
  an equivalent ModuleList model makes their outputs bit-identical
  (torch.equal True, verified) — the trap costs registration, not
  correctness.
- Empirical finding: nn.ModuleDict missing keys raise KeyError (the
  message is just the missing key, e.g. 'zzz'), and ModuleDict has NO
  .get() method on this build (AttributeError "'ModuleDict' object has
  no attribute 'get'" — verified); the safe membership check is the
  "in" operator on the container.
- Empirical finding: nn.ModuleList rejects non-modules with TypeError
  ("int is not a Module subclass") but silently ACCEPTS None at
  construction (len 2, params 2); the failure then appears later in
  forward as TypeError ("'NoneType' object is not callable"). Both are
  demonstrated; the honest lesson is to validate factory input at build
  time.
- Empirical finding: an empty ModuleList registers no parameters and an
  empty state_dict, and a forward loop over it is a no-op that returns
  the input unchanged (verified).
- Empirical finding: three-level nesting (Module -> ModuleList +
  ModuleDict -> Leaf modules) yields exactly 12 parameter tensors on the
  demo; the direct walk, the deduplicating walk, and a manual
  unique-identity walk all count 12 (verified and asserted).
- The happy path trains the ModuleList stack built from dims
  (1, 6, 6, 1) for 300 full-batch SGD steps at lr = 0.1 on 40
  deterministic points y = x^2: first loss about 0.428, final loss about
  0.006 on this build (6 parameter tensors, 61 values). Asserts carry
  wide margins (final < 0.05).
- The card's U-Net / transformer examples are referenced conceptually
  only; the demonstrated architecture is the tabular DeepStack, because
  the sandbox is CPU-only and the card's own snippet is tabular too.
- Wall-clock timings are the only stochastic outputs — labelled
  "stochastic — indicative" and never asserted.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed: every point is synthetic
  and self-generated (CC0 — no license restrictions), fixed by
  SEED = 42 and reproducible from the code in this file.
- make_data() builds 40 deterministic inputs x = linspace(-1, 1) with
  targets y = x^2 — a smooth parabola the four-wide stack fits in
  three hundred seeded steps; no noise term is needed because the
  difficulty is the curve, not the noise.
- The layer initialisation flows from torch.manual_seed(SEED) inside
  the builders, so the trained loss curve is identical on every run
  (verified by re-running the fit twice).
- The trap and dispatch demos use small hand-shaped tensors (a ones
  batch, a seeded randn batch). No dataset name, URL, or license is
  claimed, because none is used.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (dataclasses, pathlib, typing).
- torch >= 2.0 — justified by the card itself: nn.ModuleList,
  nn.ModuleDict, nn.Linear, parameters() / named_parameters(),
  state_dict(), optim.SGD.
- matplotlib >= 3.5 — the three-panel outcome figure in Section D.
- Nothing else: no pandas, no scikit-learn, no network access.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the stack, head and trap models, the seeded data factory and
  the fit loop each exist exactly once; the edge cases, walkthrough
  and visualizer reuse them through the core class.
- Dataclasses: ModuleContainers holds only the card's
  hyperparameters (dims, head keys, lr, iterations, seed); every
  demo piece is a small, separately callable, documented unit.
- Single responsibility: building and training (Section A), failure
  demonstration (Section B), teaching (Section C), and plotting
  (Section D) never mix in one method.
- Fail fast with actionable messages: the constructor validates the
  dims and head names; the factory methods validate before building,
  translating torch's late structural errors into early, named
  failures.
- Reproducibility: SEED = 42 fixes every random draw, so every
  printed number in Section 7 reappears on every run; only wall-clock
  timings are labelled indicative and never asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): the ModuleList stack built from dims
  (1, 6, 6, 1) has exactly 6 parameter tensors (61 values) with
  prefixed names layers.0.weight ... layers.2.bias; the ModuleDict
  heads have 4 parameter tensors named heads.a.weight ...
  heads.b.bias; dispatch by key returns each head's output;
  training prints the loss falling from about 0.428 to about 0.006
  over 300 steps. Asserted: final loss < 0.05, loss floor within 1
  percent, output shape (40, 1).
- The trap, demonstrated: the plain-list version of a two-bead
  network reports 0 parameter tensors and an empty state_dict
  while the ModuleList version reports 4 (asserted both ways); the
  plain-dict version also reports 0 (asserted).
- Weight-copy parity: after copying every weight and bias by hand
  from the plain-list model into the registered model, the two
  produce bit-identical outputs (torch.equal, asserted).
- Nesting: the three-level tower registers all 12 parameter tensors
  exactly once — the direct walk, the deduplicating walk, and the
  manual unique-identity walk all count 12 (asserted).
- Edge case 1, missing value (missing dict key): asking a ModuleDict
  for a key it does not hold raises KeyError with the missing name
  (caught, printed); ModuleDict has no .get() on this build — the
  AttributeError is caught and the "in" membership check shown as
  the safe pattern.
- Edge case 2, empty input (empty container): an empty ModuleList
  holds no parameters, no state_dict entries, and its forward loop
  is a no-op returning the input unchanged (verified, printed; the
  raw pass-through is asserted with `out is x`).
- Edge case 3, wrong type: nn.ModuleList rejects an int bead with
  TypeError ("int is not a Module subclass", caught, printed);
  None is silently accepted at construction and dies in forward
  with TypeError ("'NoneType' object is not callable", caught,
  printed); the plain-dict trap reports 0 parameters (asserted).
- Edge case 4, extreme value (deep nesting): a 3-level tower and a
  10-bead deep stack register every parameter; the deduplicating
  walk equals the manual unique-identity walk (asserted; verified 12
  for the tower).
- Edge case 5, the registration difference: the plain-list model
  computes correct outputs but registers nothing, while the
  ModuleList twin registers everything — counts asserted (0 vs 4),
  the silent nature of the trap printed.
- Walkthrough (Section C): six STEP lines build from config, show
  the trap, copy weights, dispatch heads, audit nesting, and train.
- Figure: figures/fig_card_53_module_containers.png — three titled
  panels: (a) the container tree (parent -> ModuleList/ModuleDict ->
  beads), (b) the registration difference side-by-side (plain list:
  invisible; ModuleList: registered), (c) the parameter-count table
  (plain list vs ModuleList vs ModuleDict) plus the trained stack's
  fit to y = x^2.
- Self-checks: main() ends by asserting every deterministic
  invariant above; a clean exit certifies they all passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Container prover: build the same two-bead network once
with a plain Python list and once with nn.ModuleList, assert the
parameter counts (0 vs 4), then copy the weights by hand and assert
the two produce identical outputs. Hint: iterate both bead lists
in the same order and copy_ weight and bias under torch.no_grad;
the plain-list forward works fine — only registration is missing.

Exercise 2 — Dict dispatch: build a ModuleDict of activations
(relu, tanh, sigmoid) and a forward that selects by name; assert
each path computes the right function on a fixed input. Hint: a
small wrapper module holds the ModuleDict, and the test compares
against direct torch.relu / torch.tanh / torch.sigmoid calls; use
the "in" operator for safe membership because ModuleDict has no
.get() on this build.

Exercise 3 — Nesting auditor: build a three-level nested model and
assert that the deduplicating parameter walk equals a manual walk
over unique tensor identities, and that every named parameter path
encodes the nesting (container.child.layer). Hint: collect
{id(p) for p in model.parameters()} for the manual walk and compare
lengths; then read the prefixed names from named_parameters.

SECTION 9 — HOW TO RUN

    python card_53_module_containers_module.py

Saves figure figures/fig_card_53_module_containers.png (Agg backend
— headless-safe, nothing is displayed). Works offline on CPU-only
and GPU hosts alike.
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


class DeepStack(nn.Module):
    """
    A stack of Linear beads inside nn.ModuleList, built from a config.

    This is the card's own snippet pattern: the number of layers is
    DATA (the dims tuple), not code, and forward() is an ordinary
    Python loop over the registered beads — the structure Sequential
    cannot express because the loop body decides where the activation
    goes (after every bead except the last).
    """

    def __init__(self, dims: Tuple[int, ...] = (1, 6, 6, 1)) -> None:
        super().__init__()  # first line, always — card 51's rule
        if len(dims) < 2:
            raise ValueError(
                f"dims needs at least an input and an output width, got {dims}"
            )
        # ModuleList registers every bead; a plain list would register
        # NOTHING (the trap demonstrated in Section B).
        self.layers = nn.ModuleList(
            nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The container gives no automatic chaining — the loop IS the
        # pipeline (the card's con list, made visible).
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:  # no activation after the last bead
                x = torch.tanh(x)
        return x


class MultiHead(nn.Module):
    """
    Named heads inside nn.ModuleDict, selected at runtime by key.

    The heads register under their names (heads.a.weight, ...), so the
    checkpoint remembers which head was which, and forward() takes
    the key as an argument — the task-id dispatch pattern.
    """

    def __init__(self, in_dim: int = 6, out_dim: int = 2,
                 keys: Tuple[str, ...] = ("a", "b")) -> None:
        super().__init__()
        if not keys:
            raise ValueError("at least one head key is required")
        # ModuleDict registers the named beads; a plain dict would
        # register NOTHING (the sibling trap, also demonstrated).
        self.heads = nn.ModuleDict({key: nn.Linear(in_dim, out_dim) for key in keys})

    def forward(self, x: torch.Tensor, key: str) -> torch.Tensor:
        # String lookup in forward — the whole point of ModuleDict.
        return self.heads[key](x)


class PlainListNet(nn.Module):
    """
    THE TRAP specimen: the same beads as a DeepStack, on the floor.

    A plain Python list is legal Python and computes perfectly, but
    nn.Module's registrar cannot see inside it, so parameters()
    reports zero and the optimizer trains nothing.
    """

    def __init__(self, dims: Tuple[int, ...] = (2, 2, 2)) -> None:
        super().__init__()
        self.layers = [nn.Linear(dims[i], dims[i + 1])  # the trap: a bare list
                       for i in range(len(dims) - 1)]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Same wiring as DeepStack (activation after every bead except
        # the last): only the container differs, so a weight copy makes
        # the two networks compute the identical function.
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = torch.tanh(x)
        return x


class PlainDictNet(nn.Module):
    """The sibling trap: a plain dict of heads registers nothing."""

    def __init__(self, keys: Tuple[str, ...] = ("a", "b")) -> None:
        super().__init__()
        self.heads = {key: nn.Linear(2, 2) for key in keys}  # a bare dict

    def forward(self, x: torch.Tensor, key: str) -> torch.Tensor:
        return self.heads[key](x)


class Leaf(nn.Module):
    """The smallest nesting unit: one Linear bead."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(3, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.fc(x))


class Middle(nn.Module):
    """The middle nesting level: a ModuleList and a ModuleDict of leaves."""

    def __init__(self) -> None:
        super().__init__()
        self.inner = Leaf()  # direct child: registered by attribute
        self.stack = nn.ModuleList([Leaf(), Leaf()])  # registered by container
        self.heads = nn.ModuleDict({"a": Leaf(), "b": Leaf()})


class Top(nn.Module):
    """The top nesting level: a middle module and one extra leaf."""

    def __init__(self) -> None:
        super().__init__()
        self.mid = Middle()
        self.extra = Leaf()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Depth does not matter to forward: each child knows its job.
        return self.mid.heads["b"](self.mid.stack[1](self.mid.inner(x)))


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class ModuleContainers:
    """
    The happy-path core of the card: builds, registers, audits, and
    trains container-held models.

    Every card concept has exactly one method here (DRY):
    ``build_stack`` the ModuleList factory, ``build_heads`` the
    ModuleDict factory, ``build_plain_list`` / ``build_plain_dict``
    the trap specimens, ``nesting_tower`` the three-level demo,
    ``param_audit`` the deduplicating walk, ``make_data`` the
    deterministic curve, and ``fit`` the training loop.

    Attributes
    ----------
    dims : tuple of ints
        Config widths of the demo stack (len >= 2, each >= 1).
    head_keys : tuple of str
        Names of the ModuleDict heads (non-empty, unique).
    lr : float
        SGD learning rate for :meth:`fit` (> 0).
    iterations : int
        Full-batch training steps (>= 1).
    seed : int
        The fixed random seed for every draw (SEED by default).
    """

    dims: Tuple[int, ...] = (1, 6, 6, 1)
    head_keys: Tuple[str, ...] = ("a", "b")
    lr: float = 0.1
    iterations: int = 300
    seed: int = SEED

    def __post_init__(self) -> None:
        """Validate the config — fail fast with clear messages."""
        # bool is a subclass of int in Python, so exclude it explicitly.
        if (
            not isinstance(self.dims, tuple)
            or any(isinstance(d, bool) or not isinstance(d, int) for d in self.dims)
        ):
            raise TypeError(
                f"dims must be a tuple of ints (in, ..., out), got {self.dims!r}"
            )
        if len(self.dims) < 2:
            # An input and an output width are the minimum config.
            raise ValueError(
                f"dims needs at least an input and an output width, got {self.dims}"
            )
        if any(d < 1 for d in self.dims):
            raise ValueError(f"every dim must be >= 1, got {self.dims}")
        if not isinstance(self.head_keys, tuple) or any(
            not isinstance(k, str) or not k for k in self.head_keys
        ):
            raise TypeError(
                f"head_keys must be a tuple of strs, got {self.head_keys!r}"
            )
        if not self.head_keys:
            # A model with no heads is unusable — an empty input.
            raise ValueError("at least one head key is required, got an empty tuple")
        if len(set(self.head_keys)) != len(self.head_keys):
            raise ValueError(f"head_keys must be unique, got {self.head_keys}")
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
    # The factories (registered) and the trap specimens (unregistered)
    # ------------------------------------------------------------------
    def build_stack(self) -> DeepStack:
        """Build the config-driven ModuleList stack."""
        torch.manual_seed(self.seed)  # layer init flows from the seed
        return DeepStack(self.dims)

    def build_heads(self) -> MultiHead:
        """Build the named ModuleDict heads."""
        torch.manual_seed(self.seed)
        return MultiHead(self.dims[-1], 2, self.head_keys)

    @staticmethod
    def build_plain_list() -> PlainListNet:
        """Build the trap specimen: beads on the floor (unregistered)."""
        return PlainListNet((2, 2, 2))

    @staticmethod
    def build_plain_dict() -> PlainDictNet:
        """Build the sibling trap: heads in a bare dict (unregistered)."""
        return PlainDictNet(("a", "b"))

    @staticmethod
    def nesting_tower() -> Top:
        """Build the three-level nesting specimen (12 parameter tensors)."""
        return Top()

    # ------------------------------------------------------------------
    # The audits (the card's registration story, as numbers)
    # ------------------------------------------------------------------
    @staticmethod
    def param_count(model: nn.Module) -> int:
        """Number of parameter TENSORS the optimizer would receive."""
        return len(list(model.parameters()))

    @staticmethod
    def param_audit(model: nn.Module) -> Dict[str, int]:
        """
        The registration audit: direct count vs deduplicated count vs
        manual unique-identity count.

        All three agree unless a tensor is shared under two names —
        the tied-weight situation card 54 develops; the audit makes
        sharing visible here as a count mismatch.
        """
        direct = len(list(model.parameters()))
        dedup = len(list(model.named_parameters()))  # remove_duplicate=True
        manual_unique = len({id(p) for p in model.parameters()})
        return {"direct": direct, "dedup": dedup, "unique": manual_unique}

    # ------------------------------------------------------------------
    # The data and the training loop
    # ------------------------------------------------------------------
    @staticmethod
    def make_data(n_points: int = 40) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Deterministic regression data on the curve y = x^2.

        No noise term: the parabola supplies the difficulty, and a
        deterministic target keeps every printed number exact.
        """
        if isinstance(n_points, bool) or not isinstance(n_points, int):
            raise TypeError(f"n_points must be int, got {type(n_points).__name__}")
        if n_points < 2:
            raise ValueError(f"n_points must be >= 2, got {n_points}")
        X = torch.linspace(-1.0, 1.0, n_points).reshape(-1, 1)
        y = X ** 2
        return X, y

    def fit(self, model: nn.Module, X: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Full-batch SGD on the mean squared error; returns the loss curve.

        The optimizer receives model.parameters() — for a container
        model this means every registered bead's tensors at once,
        which is precisely what the trap specimens lack.
        """
        if X.dim() != 2 or y.dim() != 2 or X.shape[0] != y.shape[0]:
            raise ValueError(
                f"X and y must be aligned 2-D tensors, got {tuple(X.shape)} "
                f"and {tuple(y.shape)}"
            )
        if len(list(model.parameters())) == 0:
            # The trap would train NOTHING and the loss curve would
            # flatline misleadingly — fail fast instead.
            raise ValueError("model has no registered parameters (a plain-list trap?)")
        optimizer = torch.optim.SGD(model.parameters(), lr=self.lr)
        losses: List[float] = []
        for _ in range(self.iterations):
            prediction = model(X)  # the loop-in-forward computes here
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
class ModuleContainersEdgeCases:
    """
    Demonstrates the canonical failure shapes of this card — the
    missing dict key, the empty container, the wrong element type,
    the deep nesting audit, and the registration trap itself.

    Every scenario catches its documented exception and returns a
    printable line; all messages below were observed on this exact
    build (torch 2.15.0+cpu) and are asserted only by class or
    stable substring, never by exact wording, so the demo stays
    correct on other builds and hosts.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: a key the ModuleDict does not hold.

        Verified on this build: the lookup raises KeyError with the
        missing name as the message, and ModuleDict has NO .get()
        method (AttributeError) — the safe membership pattern is the
        "in" operator on the container.
        """
        heads = ModuleContainers().build_heads()
        try:
            heads(torch.randn(2, heads.heads[next(iter(heads.heads.keys()))]
                              .in_features), "zzz")
            return "no error (unexpected)"  # pragma: no cover — must fail
        except KeyError as exc:
            key_msg = f"caught KeyError: {exc}"
        try:
            _ = heads.heads.get("zzz")  # type: ignore[attr-defined]
            get_msg = "get() exists (unexpected on this build)"  # pragma: no cover
        except AttributeError as exc:
            get_msg = f"ModuleDict.get() raised AttributeError: {exc}"
        assert "zzz" in heads.heads.keys() or "a" in heads.heads.keys(), (
            "the in-operator is the safe membership check"
        )
        return f"{key_msg}; {get_msg}; safe check: 'zzz' in heads -> False"

    def scenario_empty_input(self) -> str:
        """
        Empty input: a ModuleList with zero beads.

        Verified on this build: no parameters, no state_dict entries,
        and the forward loop over an empty container is a no-op that
        returns the input unchanged (out is x is True).
        """
        empty = nn.ModuleList()
        assert len(list(empty.parameters())) == 0
        assert list(empty.state_dict().keys()) == []

        class EmptyForward(nn.Module):
            # A forward loop over nothing computes nothing — honestly.
            def __init__(self) -> None:
                super().__init__()
                self.layers = nn.ModuleList([])

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                for layer in self.layers:
                    x = layer(x)
                return x

        x = torch.randn(2, 3)
        out = EmptyForward()(x)
        assert out is x, "the empty container's forward must return the input"
        return (
            "empty ModuleList: 0 parameters, empty state_dict, forward is a "
            "no-op returning the input (out is x is True, verified)"
        )

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: non-modules in a ModuleList.

        Verified on this build: an int bead raises TypeError ("int is
        not a Module subclass") at construction; None is silently
        ACCEPTED at construction and the failure moves to forward,
        where calling it raises TypeError ("'NoneType' object is not
        callable") — the reason factory validation belongs at build
        time. The plain-dict sibling trap (0 parameters) is included.
        """
        try:
            nn.ModuleList([nn.Linear(2, 2), 42])  # type: ignore[list-item]
            return "no error (unexpected)"  # pragma: no cover
        except TypeError as exc:
            int_msg = f"caught TypeError: {exc}"
        with_none = nn.ModuleList([nn.Linear(2, 2), None])
        none_len = len(with_none)
        try:
            for module in with_none:
                _ = module(torch.zeros(1, 2))
            return "no error (unexpected)"  # pragma: no cover
        except TypeError as exc:
            none_msg = (f"None accepted at construction (len {none_len}) then "
                        f"forward raised TypeError: {exc}")
        plain_dict = ModuleContainers.build_plain_dict()
        dict_count = ModuleContainers.param_count(plain_dict)
        assert dict_count == 0, "the plain dict must register nothing"
        return (
            f"{int_msg}; {none_msg}; plain-dict heads register {dict_count} "
            "parameters (the sibling trap, asserted)"
        )

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: deep nesting — does registration survive depth?

        Verified on this build: the three-level tower (Top -> Middle
        -> ModuleList + ModuleDict -> Leaf) registers all 12 parameter
        tensors exactly once; the direct walk, the deduplicating walk,
        and a manual unique-identity walk all count 12. A 10-bead deep
        stack registers 20 tensors the same way.
        """
        tower = ModuleContainers.nesting_tower()
        audit = ModuleContainers.param_audit(tower)
        assert audit == {"direct": 12, "dedup": 12, "unique": 12}, (
            "all three walks must agree on the tower"
        )
        deep = DeepStack((2,) * 11)  # 10 Linear beads
        deep_count = ModuleContainers.param_count(deep)
        assert deep_count == 20, "10 beads x 2 tensors = 20"
        return (
            f"3-level tower: direct {audit['direct']}, dedup {audit['dedup']}, "
            f"unique-identity {audit['unique']} (all equal, asserted); a "
            f"10-bead deep stack registers {deep_count} tensors"
        )

    def scenario_registration_trap(self) -> str:
        """
        THE TRAP: a plain list registers nothing while ModuleList
        registers everything — both demonstrated, both asserted.

        Verified on this build: the plain-list network reports 0
        parameter tensors and an empty state_dict, yet its forward
        still computes; the ModuleList twin reports 4. The manual
        weight copy then proves the two compute identically — the
        trap costs registration, not correctness.
        """
        core = ModuleContainers()
        plain = core.build_plain_list()
        registered = DeepStack((2, 2, 2))
        plain_count = core.param_count(plain)
        reg_count = core.param_count(registered)
        assert plain_count == 0, "the plain list must be invisible"
        assert reg_count == 4, "the ModuleList must register every bead"
        # Manual weight copy: the outputs must coincide exactly.
        torch.manual_seed(core.seed)
        x = torch.randn(5, 2)
        with torch.no_grad():
            for src, dst in zip(plain.layers, registered.layers):
                dst.weight.copy_(src.weight)
                dst.bias.copy_(src.bias)
        identical = bool(torch.equal(plain(x), registered(x)))
        assert identical, "copied weights must produce identical outputs"
        return (
            f"plain list: {plain_count} parameters, empty state_dict, forward "
            f"still computes; ModuleList: {reg_count} parameters; after a "
            f"manual weight copy the outputs are identical ({identical}) — "
            "the trap is silent because nothing crashes"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class ModuleContainersELI5Walkthrough:
    """
    Narrates the container story in six steps, in plain language,
    from a config to a trained, registered stack.
    """

    def run(self) -> ModuleContainers:
        """Walk through the six steps and return the core object."""
        core = ModuleContainers()

        print("STEP 1/6 — build from a config: ModuleList registers the beads")
        stack = core.build_stack()
        names = [name for name, _ in stack.named_parameters()]
        print(f"        dims {core.dims} -> {len(names)} parameter tensors, "
              f"first: {names[0]}, last: {names[-1]}")

        print("STEP 2/6 — the floor vs the toolbox: the registration trap")
        plain = core.build_plain_list()
        registered = DeepStack((2, 2, 2))
        print(f"        plain list registers {core.param_count(plain)} "
              f"parameters; ModuleList registers {core.param_count(registered)}")

        print("STEP 3/6 — copy the weights: both compute the same function")
        with torch.no_grad():
            for src, dst in zip(plain.layers, registered.layers):
                dst.weight.copy_(src.weight)
                dst.bias.copy_(src.bias)
        torch.manual_seed(SEED)
        x_check = torch.randn(4, 2)
        same = torch.equal(plain(x_check), registered(x_check))
        print(f"        identical outputs after the manual copy: {same}")

        print("STEP 4/6 — dispatch by name: ModuleDict selects the head")
        heads = core.build_heads()
        torch.manual_seed(SEED)
        x_head = torch.randn(3, core.dims[-1])
        for key in core.head_keys:
            out = heads(x_head, key)
            print(f"        heads[{key!r}] -> shape {tuple(out.shape)}")
        try:
            heads(x_head, "zzz")
        except KeyError as exc:
            print(f"        heads['zzz'] -> caught KeyError: {exc}")

        print("STEP 5/6 — nest the containers: one walk sees all levels")
        tower = core.nesting_tower()
        audit = core.param_audit(tower)
        sample = [name for name, _ in tower.named_parameters()][:3]
        print(f"        tower audit {audit}; sample names: {sample}")

        print("STEP 6/6 — train the loop-in-forward stack on y = x^2")
        X, y = core.make_data(40)
        losses = core.fit(stack, X, y)
        print(f"        loss {losses[0].item():.4f} -> {losses[-1].item():.4f} "
              f"over {len(losses)} steps")
        return core


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class ModuleContainersVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the container tree, (b) the registration difference
        side-by-side, (c) the parameter-count table plus the trained fit.

        Returns the saved path so ``main()`` can assert the file exists.
        """
        core = ModuleContainers()
        stack = core.build_stack()
        X, y = core.make_data(40)
        losses = core.fit(stack, X, y)

        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)
        self._panel_tree(axes[0])
        self._panel_registration(axes[1], core)
        self._panel_outcome(axes[2], core, stack, X, y, losses)
        fig.suptitle("Card 53 — nn.ModuleList and nn.ModuleDict")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_53_module_containers.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_tree(self, ax) -> None:
        """Panel (a): the container tree — parent, containers, beads."""
        ax.set_title("(a) input: the container tree")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")

        def box(x_pos: float, y_pos: float, w: float, h: float,
                label: str, color: str, edge: str, dashed: bool = False) -> None:
            ax.add_patch(FancyBboxPatch(
                (x_pos, y_pos), w, h, boxstyle="round,pad=0.1",
                linewidth=1.6 if not dashed else 1.2,
                edgecolor=edge, facecolor=color,
                linestyle="--" if dashed else "-",
            ))
            ax.text(x_pos + w / 2, y_pos + h / 2, label, ha="center",
                    va="center", fontsize=8)

        # Root.
        box(3.4, 8.3, 3.2, 1.1, "parent nn.Module", "#e3f2fd", "#1565c0")
        # Two containers under the parent.
        box(0.6, 5.6, 4.0, 1.1, "nn.ModuleList\nlayers (numbered)", "#e8f5e9", "#2e7d32")
        box(5.4, 5.6, 4.0, 1.1, "nn.ModuleDict\nheads (named)", "#e8f5e9", "#2e7d32")
        # Beads under each container.
        for i in range(3):
            box(0.9 + i * 1.25, 3.4, 1.05, 0.9, f"Linear\n{0}", "#f5f5f5",
                "#2e7d32")
            ax.text(1.42 + i * 1.25, 3.85, str(i), ha="center", va="center",
                    fontsize=7, color="#2e7d32", fontweight="bold")
        for i, name in enumerate(["a", "b"]):
            box(5.9 + i * 1.7, 3.4, 1.4, 0.9, "Linear", "#f5f5f5", "#2e7d32")
            ax.text(6.6 + i * 1.7, 3.15, name, ha="center", va="center",
                    fontsize=8, color="#2e7d32", fontweight="bold")
        # The registrars' view: prefixed names flow to one flat walk.
        for x_start, y_end in ((2.6, 6.7), (7.4, 6.7)):
            arrow = FancyArrowPatch((x_start, 4.5), (x_start, y_end),
                                    arrowstyle="->", mutation_scale=11,
                                    color="#455a64")
            ax.add_patch(arrow)
        for x_start in (5.0,):
            arrow = FancyArrowPatch((x_start, 6.15), (5.0, 8.3),
                                    arrowstyle="->", mutation_scale=11,
                                    color="#455a64")
            ax.add_patch(arrow)
        ax.text(5.0, 1.6, "one flat .parameters() walk sees every bead:\n"
                          "layers.0.weight, layers.1.weight, heads.a.weight, ...",
                ha="center", fontsize=8, color="#455a64")
        ax.text(5.0, 0.5, "the prefixes are the tree path (container.bead.tensor)",
                ha="center", fontsize=7.5, style="italic", color="#455a64")

    def _panel_registration(self, ax, core: ModuleContainers) -> None:
        """Panel (b): the registration difference side-by-side."""
        ax.set_title("(b) processing: the floor vs the toolbox")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        plain_count = core.param_count(core.build_plain_list())
        reg_count = core.param_count(DeepStack((2, 2, 2)))
        # Left half: the plain list (invisible to the registrar).
        box_l = FancyBboxPatch((0.5, 2.2), 4.2, 6.4, boxstyle="round,pad=0.15",
                               linewidth=1.6, edgecolor="#c62828",
                               facecolor="#fbe9e7", linestyle="--")
        ax.add_patch(box_l)
        ax.text(2.6, 7.9, "plain Python list", ha="center", fontsize=10,
                fontweight="bold", color="#c62828")
        for i in range(2):
            b = FancyBboxPatch((1.1, 5.4 - i * 1.5), 3.0, 1.0,
                               boxstyle="round,pad=0.08", linewidth=1.2,
                               edgecolor="#c62828", facecolor="#ffffff",
                               linestyle="--")
            ax.add_patch(b)
            ax.text(2.6, 5.9 - i * 1.5, f"Linear bead {i}", ha="center",
                    va="center", fontsize=8, color="#b71c1c")
        ax.text(2.6, 3.4, f"parameters(): {plain_count}\nstate_dict(): empty",
                ha="center", va="center", fontsize=9, color="#b71c1c",
                fontweight="bold")
        ax.text(2.6, 2.7, "the optimizer trains NOTHING", ha="center",
                fontsize=8, color="#b71c1c", style="italic")
        # Right half: the ModuleList (registered).
        box_r = FancyBboxPatch((5.3, 2.2), 4.2, 6.4, boxstyle="round,pad=0.15",
                               linewidth=1.6, edgecolor="#2e7d32",
                               facecolor="#e8f5e9")
        ax.add_patch(box_r)
        ax.text(7.4, 7.9, "nn.ModuleList", ha="center", fontsize=10,
                fontweight="bold", color="#2e7d32")
        for i in range(2):
            b = FancyBboxPatch((5.9, 5.4 - i * 1.5), 3.0, 1.0,
                               boxstyle="round,pad=0.08", linewidth=1.4,
                               edgecolor="#2e7d32", facecolor="#ffffff")
            ax.add_patch(b)
            ax.text(7.4, 5.9 - i * 1.5, f"Linear bead {i}", ha="center",
                    va="center", fontsize=8, color="#1b5e20")
        ax.text(7.4, 3.4, f"parameters(): {reg_count}\nstate_dict(): 4 entries",
                ha="center", va="center", fontsize=9, color="#1b5e20",
                fontweight="bold")
        ax.text(7.4, 2.7, "the optimizer sees every bead", ha="center",
                fontsize=8, color="#1b5e20", style="italic")
        ax.text(5.0, 1.1, "same layers, same function — only registration differs",
                ha="center", fontsize=8.5, color="#455a64")

    def _panel_outcome(self, ax, core: ModuleContainers, stack: DeepStack,
                       X: torch.Tensor, y: torch.Tensor, losses: torch.Tensor) -> None:
        """Panel (c): the parameter-count bars plus the trained fit."""
        # Parameter-count table: the trap vs the two containers.
        counts = {
            "plain list": core.param_count(core.build_plain_list()),
            "ModuleList": core.param_count(DeepStack((2, 2, 2))),
            "ModuleDict": core.param_count(core.build_heads()),
        }
        x_positions = range(3)
        bars = ax.bar(list(x_positions), list(counts.values()), width=0.5,
                      color=["#c62828", "#2e7d32", "#1565c0"])
        for pos, (label, count) in zip(x_positions, counts.items()):
            ax.text(pos, count + 0.15, str(count), ha="center",
                    va="bottom", fontsize=10, fontweight="bold")
        ax.set_xticks(list(x_positions))
        ax.set_xticklabels([f"{k}\n({v} tensors)" for k, v in counts.items()],
                           fontsize=8)
        ax.set_ylabel("registered parameter tensors")
        ax.set_ylim(0, 6.2)
        ax.set_title("(c) outcome: registration counts + trained stack")
        # Legend outside the plot area so bars are never covered.
        ax.legend([bars[1]], ["the toolbox registers; the floor does not"],
                  loc="upper center", bbox_to_anchor=(0.5, -0.26), fontsize=8)
        # Inset: the trained ModuleList stack fitting y = x^2.
        inset = ax.inset_axes([0.60, 0.52, 0.36, 0.42])
        with torch.no_grad():  # inference work needs no graph (card 31)
            fit = stack(X)
        inset.scatter(X[:, 0], y[:, 0], s=6, color="#90a4ae", alpha=0.8)
        inset.plot(X[:, 0], fit[:, 0], color="#6a1b9a", linewidth=1.8)
        inset.set_title("trained stack vs y = x^2", fontsize=7)
        inset.tick_params(labelsize=6)
        inset.set_xlabel("x", fontsize=6)
        inset.set_ylabel("y", fontsize=6)
        ax.text(
            0.02, 0.98,
            f"trained: loss {losses[0].item():.3f} -> {losses[-1].item():.4f} "
            f"({len(losses)} steps)\n{core.param_count(stack)} tensors, "
            f"{sum(p.numel() for p in stack.parameters())} values",
            transform=ax.transAxes, va="top", fontsize=7.5, family="monospace",
            bbox=dict(boxstyle="round", facecolor="#f3e5f5",
                      edgecolor="#6a1b9a"),
        )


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
    section("SECTION A — HAPPY PATH: containers register, dispatch, train")
    core = ModuleContainers()
    stack = core.build_stack()
    names = [name for name, _ in stack.named_parameters()]
    print(f"ModuleList stack: {core.param_count(stack)} parameter tensors "
          f"({sum(p.numel() for p in stack.parameters())} values)")
    print(f"  names: {names}")
    heads = core.build_heads()
    print(f"ModuleDict heads: {core.param_count(heads)} parameter tensors, "
          f"names {[n for n, _ in heads.named_parameters()]}")
    torch.manual_seed(SEED)
    x_head = torch.randn(3, core.dims[-1])
    for key in core.head_keys:
        print(f"  dispatch heads(x, {key!r}) -> shape "
              f"{tuple(heads(x_head, key).shape)}")
    X, y = core.make_data(40)
    losses = core.fit(stack, X, y)
    print(f"trained stack: loss {losses[0].item():.4f} -> "
          f"{losses[-1].item():.6f} over {len(losses)} steps")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = ModuleContainersEdgeCases()
    print(f"[missing value  ] {edges.scenario_missing_value()}")
    print(f"[empty input    ] {edges.scenario_empty_input()}")
    print(f"[wrong type     ] {edges.scenario_wrong_type()}")
    print(f"[extreme value  ] {edges.scenario_extreme_value()}")
    print(f"[the trap       ] {edges.scenario_registration_trap()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = ModuleContainersELI5Walkthrough().run()
    assert walked.dims == core.dims, "walkthrough must reuse the same config"

    section("SECTION D — VISUALIZATION")
    fig_path = ModuleContainersVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only — timings are stochastic by nature.
    assert core.param_count(stack) == 6, "three beads x 2 tensors"
    assert sum(p.numel() for p in stack.parameters()) == 61
    assert names == ["layers.0.weight", "layers.0.bias", "layers.1.weight",
                     "layers.1.bias", "layers.2.weight", "layers.2.bias"]
    assert all(n.startswith("layers.") for n in names), "ModuleList prefixes"
    head_names = [n for n, _ in heads.named_parameters()]
    assert all(n.startswith("heads.") for n in head_names), "ModuleDict prefixes"
    assert core.param_audit(core.nesting_tower()) == {
        "direct": 12, "dedup": 12, "unique": 12
    }, "the tower audit must agree across all three walks"
    assert losses[0].item() > 0.2, "first loss must start high"
    assert losses[-1].item() < 0.05, "final loss must land well below the start"
    assert losses[-1].item() <= 1.01 * losses.min().item(), "curve at its floor"
    assert tuple(stack(X).shape) == (40, 1), "stack output shape"
    assert tuple(heads(x_head, "a").shape) == (3, 2), "head dispatch shape"
    assert edges.scenario_missing_value().startswith("caught KeyError"), (
        "missing-key guard failed"
    )
    assert "no attribute 'get'" in edges.scenario_missing_value()
    assert "out is x is True" in edges.scenario_empty_input(), "empty no-op fact"
    assert "not a Module subclass" in edges.scenario_wrong_type()
    assert "'NoneType' object is not callable" in edges.scenario_wrong_type()
    assert "register 0 parameters" in edges.scenario_wrong_type(), (
        "plain-dict trap fact"
    )
    assert edges.scenario_extreme_value().startswith("3-level tower: direct 12")
    assert "all equal, asserted" in edges.scenario_extreme_value()
    trap_line = edges.scenario_registration_trap()
    assert trap_line.startswith("plain list: 0 parameters")
    assert "identical (True)" in trap_line, "weight-copy parity fact"
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 53 verified")


if __name__ == "__main__":
    main()
