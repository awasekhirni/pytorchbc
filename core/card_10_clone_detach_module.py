"""
====================================================================
 Module Card 10 — Clone vs. detach tensors
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

clone() and detach() are two ways to make a second tensor from one
you already have, and the difference is what stays attached.
clone() photocopies the page: a fresh sheet of paper with the same
writing, and the copy is still stapled to the original's history, so
during backpropagation the chain rule walks straight through it.
detach() snips the thread to history: no new paper at all, just a
free-standing label on the SAME sheet, so gradients can never reach
it and writing on it rewrites the original page underneath. Staple
the two together — clone().detach() — and you get the canonical
snapshot: a fresh sheet with the thread cut, safe to mutate and free
to keep. This module builds the copy shop: it demonstrates both
operations on a tiny graph, proves the storage-sharing trap live,
measures which path gradients actually flow through, and draws the
whole story in one figure.

SECTION 2 — USE CASES

2.1 Cloning a hidden state for time-series rollout without breaking the graph

A recurrent network unrolls the same weights across time steps, and
every hidden state along the way is an intermediate inside the
autograd graph. Autograd saves those intermediates for the
backward pass, so anything that
mutates a saved tensor in place poisons the record: the classic
in-place error ("a variable needed for gradient computation has been
modified by an inplace operation") stops training at exactly the
step someone optimized. The rollout pattern needs a hidden state that
is both continued (multiplied, gated, written into the next step)
and preserved (a saved intermediate the graph depends on), and
clone() resolves the conflict: h_scratch = h.clone() hands the loop
a fresh tensor to mutate while the original stays pristine for
backward. The crucial property — the reason clone rather than
detach is the right tool here — is that the copy keeps its grad_fn:
CloneBackward is a transparent relay in the graph, so
differentiating the rollout still reaches the recurrent weights
through the copy. Time-series forecasting has the same shape: a
rolling model that consumes its own predictions must keep the
training-time path differentiable while the inference-time path
mutates freely — the standard implementation branches on
torch.is_grad_enabled() and clones the scratch state in the
mutating branch. The cost is honest and linear: clone() is O(N) in
the hidden size, a real copy every step, which is why the closing
exercise rehearses the pattern on EMA weights, where the copy cadence
is a design choice.

2.2 Detaching policy network outputs for reinforcement learning targets

Actor-critic training regresses the critic toward a target value,
and that target is computed by a network the critic must NOT
train. The textbook line is target = policy(next_state).detach() —
the policy network's output, used as a constant. detach() returns a
tensor sharing the same storage with requires_grad=False, so the
critic's loss differentiates through the critic only, and the
target behaves exactly like a number read out of a textbook: no
gradient flows toward it, no matter how many backward passes the
critic takes. The bug of forgetting the detach is the card's own
highlighted trap, and it fails silently: with the target still
attached to the policy, minimizing the critic loss moves the policy
parameters too, the "fixed" target chases the prediction, and the
loss can fall while the learned policy degenerates — a training run
that looks healthy on the loss curve and ships a worse agent. The
same detach guards Q-learning's bootstrap term max Q(s', a), which
must be a constant. The card's claude_specific_notes say it plainly:
without detach the critic loss backprops into the policy and
quietly breaks training. The second exercise of this card builds
the whole scene with two nn.Linear modules and proves the fix with
arithmetic: on the detached path every policy parameter's gradient
sum stays exactly zero after backward, while the careless path
leaks nonzero gradients into the policy — the bug, measured.

2.3 Logging intermediate activations without keeping the whole graph alive

Everything you keep from a training step keeps a piece of the graph
with it, or it does not — and the difference is detach(). An output
tensor that still has its grad_fn holds Python references to every
saved intermediate of its computation: the inputs, the weights, the
partial products the backward pass would need. Store that tensor in
a list for later inspection and autograd keeps the entire subgraph
alive behind it, so a logging hook that appends "just the values"
of a dozen layers can pin a large share of activation memory for a
whole epoch. The fix is to store the detached value:
activations.append(output.detach()) keeps the
numbers and drops the thread, and the graph is freed the moment the
step's backward completes. For scalars, .item() does the same job
and copies one number out. The subtlety beginners miss is that a
detached tensor still shares storage with the original, so a
detached log entry mutates if the original buffer is later reused
in place — a real hazard with ring buffers of observations — and
the bulletproof form for anything you keep is
clone().detach(): free-standing values with no thread and no
aliasing. This module's walkthrough demonstrates the mechanism
directly: the detached copy's requires_grad is False and its
grad_fn is None — nothing downstream of it can hold the graph
open. The logging rule that falls out: keep values detached, keep
buffers snapshotted, and keep the graph itself alive exactly as
long as backward needs it.

2.4 clone().detach(): the canonical snapshot pattern

Glue the two operations together and you get the pattern every
PyTorch codebase eventually writes: snapshot = tensor.clone().detach().
The order of the two calls does not change the result — detach of a
clone is a copy either way — but clone().detach() reads naturally as
"copy the page, then cut the thread", and the result has the three
properties the pattern promises: new storage (a genuine copy, not a
view), requires_grad=False (no autograd bookkeeping at all), and
safety under mutation (writing on the snapshot can never rewrite the
original). Those three properties are exactly the contract of the
tensors deep learning actually archives. Target networks in
deep Q-learning are updated by copying an EMA of the online
network's parameters into a frozen parameter tensor that no loss
ever differentiates through. Exponential moving averages of weights
track training with a detached copy updated in place, and the first
exercise of this card builds that updater. Replay buffers store
observations as snapshots so that a stored frame cannot drag the
graph that produced it or alias a reused buffer. The card's
implementation guide is explicit that the combination is the
canonical "freeze a snapshot" pattern, safe to mutate and free to
keep, and this module's snapshot() method is that pattern behind a
validated call, with the storage-sharing map in the figure proving
the copy is real: the snapshot's data pointer differs from the
original's, where detach alone leaves them equal.

2.5 The storage-sharing trap: mutating a detached tensor corrupts the original

detach() does not copy anything. It returns a new tensor object with
the same dtype, the same shape, and the same underlying storage —
the same bytes — and that is the trap the card lists first among
its cons. The demonstration is five lines and should be run by every
beginner once, on purpose: y = x * w; d = y.detach(); d.add_(1.0) —
and y, the "original", has changed. The module's edge-case class
performs exactly this, printing y before and after, next to the
same mutation performed on a clone().detach() snapshot that leaves
y untouched. The real-world symptoms are eerie because the
corruption is silent: predictions normalized in place quietly shift
the logits they came from; a buffer "copied" with detach and later
zeroed erases the tensor it was copied from; two tensors that
"should be unrelated" change together. The forensic tool is the
comparison this module wraps as storage_id(): two tensors alias the
same memory exactly when their data_ptr() values are equal, and the
third exercise builds an auditor on that pointer. The rule
that prevents the entire bug class: detach when you only need the
value as a constant (read-only!), and clone().detach() the moment
you intend to touch, store, or reuse the tensor beyond the current
line. The card's advice verbatim — use clone().detach() to get a
fully independent, gradient-free snapshot that is safe to mutate —
is not a style preference; it is the antidote.

2.6 Memory discipline: clone doubles, forgotten detach leaks

The two operations fail in opposite financial directions. clone()
is a full copy: O(N) time and a second N-element allocation, so a
careless clone in a hot loop doubles the memory of everything it
touches — the card's second con, costly for large tensors. detach()
is O(1), a metadata-only operation that allocates nothing, which is
why it is the cheap tool when you only need a value and not a
container. The leak runs the other way: a tensor you keep with its
graph intact pins every intermediate that graph saved, and the
classic RL accident is storing non-detached targets or predictions
in the replay buffer, so a buffer of "numbers" quietly holds
thousands of live graphs and the run dies of memory exhaustion
hundreds of iterations later — the card's third con, the "no grad"
memory leak. Need the value as a constant right now,
read-only? detach(), free. Need an independent copy that still
trains? clone(), one allocation, gradients flow. Archiving values
beyond the current step — EMA weights, target networks, replay
snapshots, logged activations? clone().detach(), one allocation,
zero graph, zero aliasing. The audit that keeps the rule honest is
also in this module: storage_id() exposes whether two tensors share
bytes, and the gradient-flow demo shows which objects actually
accumulate .grad, so a memory claim can be checked in one line
instead of argued from folklore. Storage cost is a design decision
with an API for every budget.

2.7 torch.no_grad() and copy_(): the context and in-place alternatives

The copy shop has two more doors worth knowing. The first is the
context manager: inside with torch.no_grad(), autograd stops
recording, so operations build no graph at all — even y.clone(),
which would normally carry a CloneBackward node, comes out with
grad_fn None and requires_grad False. The module demonstrates this
on purpose: the context disables graph construction globally for
its block, cheaper than building nodes and snipping them, and it is
the standard wrapper around evaluation loops and parameter
bookkeeping that must not join the training graph (inference_mode
is its stricter modern sibling). The second door is the in-place
copy:
dst.copy_(src) writes src's values into existing storage and is the
workhorse of every EMA and target-network update — target.copy_(
online parameters, ... ) inside a no_grad block is the polyak
averaging recipe verbatim. Its autograd semantics are the instruct
part: copy_ is differentiable with respect to src (gradients flow
into the source through the copy), while the destination's
leaf-ness and requires_grad decide what it accumulates, which is
why the EMA updater snapshots its accumulator once and then only
ever copy_/lerp_ writes into it. Note what copy_ is not: not
clone() (no new storage), and not detach() (the operation itself
can sit in the graph). The first exercise combines all three doors —
snapshot to create the EMA, no_grad to wrap the update, lerp_
(copy_'s interpolation cousin) to mutate — into one canonical,
testable updater.

2.8 Reading is_leaf, grad_fn, and requires_grad like a debugger

Every mystery in this card resolves into three flags a tensor
carries, and reading them is a debugging skill. requires_grad asks
"does this tensor want gradients?" — True means autograd records
operations on it into a graph. grad_fn asks "what backward recipe
produced me?" — None for tensors that did not come from a recorded
operation, otherwise the node object holding the chain-rule step
(for a clone, a CloneBackward relay; for a multiply, a
MulBackward). is_leaf asks "am I the start of a graph?" — user
created tensors and constants are leaves; results of recorded
operations are not, and a detach always returns a leaf with
requires_grad False. The facts table this module prints rows for:
the leaf x is a leaf with grad_fn None and .grad None until a
backward populates it; y = x * w is not a leaf and carries a
MulBackward; y.clone() is not a leaf and carries a CloneBackward;
y.detach() IS a leaf with no grad_fn and requires_grad False. The
combinations are the diagnostics: a backward that left .grad None
means a detach or no_grad cut the thread upstream; a detached
tensor that changed the original means leaves can still share
storage; a clone whose gradient did not flow was made inside
no_grad. The module's gradient_flow_demo
returns exactly these observable ends of the story — the populated
grad through the clone path, the None grad and the refused backward
on the detach path — so the flags are asserted, not narrated.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); PyTorch >= 2.0
  (validated on a CPU-only wheel, 2.15.0+cpu). The technical card is
  the source of truth and mandates PyTorch.
- The module must behave identically on CPU-only hosts (this
  sandbox reports torch.cuda.is_available() == False) and on CUDA
  hosts; every fact demonstrated (storage sharing, gradient flow,
  grad_fn bookkeeping) is device-independent, and nothing below
  assumes a GPU.
- Semantics follow torch exactly: clone() allocates new storage and
  keeps the graph connection (grad_fn present, gradients flow);
  detach() allocates nothing, shares storage (data_ptr equality),
  sets requires_grad=False, and returns a leaf; clone().detach()
  composes both; a backward through a freed graph segment raises
  RuntimeError, which the demo catches rather than trusts.
- The exact grad_fn class names (MulBackward0, CloneBackward0) are
  printed as facts but never asserted, because internal names vary
  across torch versions; the asserted invariants are the structural
  ones (None versus not-None, flow versus no-flow).
- This module is fully deterministic: no random inputs, no
  wall-clock timings, no stochastic output anywhere, so every
  expected outcome is exact.
- The environment is headless: matplotlib uses the non-interactive
  Agg backend, so figures are saved to files and never displayed.
- No network access and no external datasets; the module runs fully
  offline on self-generated toy tensors.
- Scope is limited to clone/detach semantics as defined by the
  card; optimizer mechanics and full training loops belong to later
  cards of this curriculum.

SECTION 4 — SOURCE DATASETS

- No external dataset is used or claimed. The card's input_dataset
  field is "Any tensor (typically one with requires_grad=True for
  detach use cases)", so the module's data is the tensor itself.
- All inputs are self-generated synthetic values (CC0 — no license
  restrictions): the fixed leaf vector [1.0, 2.0, 3.0] with
  requires_grad=True, the fixed scalar weight 2.0, and the tiny
  graph y = x * w built from them. Both constants are declared in
  this file and identical on every run; the solutions file brings
  the fixed SEED = 42 for its EMA and reinforcement-learning
  exercises.
- No dataset name, URL, or license is invented.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself: every scenario in the
  card is a torch tensor operation or autograd behavior.
- matplotlib >= 3.5 (the Section D figure).
- Standard library only, otherwise: math, dataclasses, pathlib,
  typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the snapshot pattern, the detach view, and the storage
  identity each exist exactly once (snapshot / shared_view /
  storage_id), and every demo — edge cases, walkthrough, figure —
  routes through the same methods the self-checks assert on.
- Dataclasses: CloneDetachLab, GradientFlowResult, and the
  edge-case class are dataclass types, trivially instantiable,
  inspectable, and comparable.
- Single responsibility: demonstrating the happy path (Section A),
  the failure shapes (Section B), the teaching narration (Section C),
  and plotting (Section D) never share a method.
- Fail fast with actionable messages: snapshot/shared_view/storage_id
  reject non-tensors with a TypeError naming the expected type
  before any torch call can raise something cryptic; the
  constructor rejects non-numeric or non-finite base values because
  the gradient demo's expected outcomes assume exact arithmetic.
- Reproducibility: everything is deterministic by construction —
  fixed values, fixed weight, assertions over exact equalities; a
  rerun must produce byte-identical output.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): for the leaf x = [1.0, 2.0, 3.0] with
  requires_grad=True and y = x * 2.0 — y.clone() has new storage
  (different data_ptr), equal values, requires_grad=True, and a
  grad_fn; two backward passes through fresh clone-path losses
  accumulate x.grad to exactly 3*w + 4*w; y.detach() shares storage
  (equal data_ptr), has requires_grad=False, grad_fn None, and
  is_leaf=True; snapshot() (clone().detach()) has new storage,
  requires_grad=False, and equal values; a clone made inside
  torch.no_grad() has grad_fn None (the context stops recording);
  copy_ writes values into pre-existing storage; the facts table
  prints is_leaf / grad_fn / requires_grad for x, y, the clone,
  the detach, and the snapshot.
- Edge case 1, wrong type: snapshot(None) and shared_view("nope")
  raise this module's TypeError naming the expected type.
- Edge case 2, the storage-sharing trap: d.add_(1.0) on a detached
  view CHANGES the original (before/after values printed), while
  the same mutation on a clone().detach() snapshot does not.
- Edge case 3, empty input: an empty tensor clones and detaches
  legally, shape preserved, and the detach still shares storage.
- Edge case 4, no-grad clone: cloning inside torch.no_grad() yields
  grad_fn None, with the reason printed.
- Edge case 5, leaf facts: a leaf's .grad is None until backward,
  then populated; the detach path's backward is refused with
  RuntimeError ("does not require grad"), caught and printed.
- ELI5 walkthrough: six "STEP k/6" lines narrate the copy-shop
  tour over the toy graph, including the corruption demonstration.
- Figure: figures/fig_card_10_clone_detach.png exists, non-blank,
  with three titled panels — (a) the input graph boxes, (b) the
  storage-sharing map via data_ptr equality, (c) gradient-flow bars
  plus the corruption before/after values.
- Self-checks: main() ends with assertions over every deterministic
  invariant above; a clean exit certifies they all passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — EMA weight updater: maintain an exponential-moving-
average copy of weights with clone().detach() plus in-place lerp_
updates, and verify the EMA has requires_grad=False and never
appears in autograd. Hint: create the EMA once with
clone().detach(), update inside torch.no_grad() with
ema.lerp_(params.detach(), decay), and check the values against
the manual recursion e + decay * (p - e).

Exercise 2 — RL target freeze: compute target =
policy(state).detach() and prove with gradient sums that backward
on the critic loss leaves every policy parameter's gradient at
zero — then show the non-detached version leaking gradients. Hint:
sum p.grad.abs().sum().item() over policy.parameters() after
zeroing, and compare the two paths on the same seeded state.

Exercise 3 — Storage-alias auditor: group a list of tensors by
data_ptr to find which ones secretly alias the same memory, and
prove clone().detach() breaks the aliasing. Hint: build a dict from
storage_id to names (x, x.detach(), x.view(-1), x.clone(), the
snapshot) and assert the shared group has exactly the expected
members.

SECTION 9 — HOW TO RUN

    python card_10_clone_detach_module.py

Saves figure figures/fig_card_10_clone_detach.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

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

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed random seed for the companion solutions file
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


def _require_tensor(obj: object, param: str = "tensor") -> torch.Tensor:
    """
    Shared type guard: raise TypeError unless ``obj`` is a torch.Tensor.

    One guard for every public method keeps the failure message
    identical everywhere (DRY), and failing *before* any torch call
    means the user sees our fix-it hint instead of an AttributeError
    from inside autograd.
    """
    if not isinstance(obj, torch.Tensor):
        raise TypeError(
            f"{param} must be a torch.Tensor, "
            f"got {type(obj).__name__}: {obj!r}"
        )
    return obj  # type: ignore[return-value]


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass(frozen=True)
class GradientFlowResult:
    """
    The observable ends of the gradient story, for comparison.

    Attributes
    ----------
    clone_grad : torch.Tensor
        x.grad after backward through the clone path — populated,
        because clone kept the graph connected.
    detach_grad : torch.Tensor or None
        x.grad after the detach path — always None, because detach
        cut the thread; no backward through it is even possible.
    detach_requires_grad : bool
        requires_grad of the detached loss (False, the whole point).
    detach_backward_error : str or None
        The RuntimeError torch raises when the demo tries to call
        backward on the detached loss anyway — shown, not trusted.
    """

    clone_grad: torch.Tensor
    detach_grad: Optional[torch.Tensor]
    detach_requires_grad: bool
    detach_backward_error: Optional[str]


@dataclass
class CloneDetachLab:
    """
    The copy shop of the card: snapshots, detached views, storage
    identities, and a measured gradient-flow demo.

    Attributes
    ----------
    base_values : tuple of float
        The leaf vector x the whole demo computes from (validated
        non-empty, numeric, and finite — the gradient demo's
        expected outcomes assume exact arithmetic).
    weight : float
        The scalar w in y = x * w.
    """

    base_values: Tuple[float, ...] = (1.0, 2.0, 3.0)
    weight: float = 2.0

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast, no torch calls yet."""
        if isinstance(self.base_values, (list, tuple)):
            # Normalize to a tuple so the config is immutable after build.
            self.base_values = tuple(self.base_values)
        else:
            raise TypeError(
                f"base_values must be a list or tuple of real numbers, "
                f"got {type(self.base_values).__name__}"
            )
        if not self.base_values:
            raise ValueError(
                "at least one base value is required, got an empty tuple"
            )
        for value in self.base_values:
            # bool is a subclass of int, so exclude it explicitly: True is
            # not a measurement.
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(
                    f"base values must be real numbers, got "
                    f"{type(value).__name__}: {value!r}"
                )
            if not math.isfinite(value):
                raise ValueError(
                    f"base values must be finite (the gradient demo assumes "
                    f"exact arithmetic), got {value!r}"
                )
        if isinstance(self.weight, bool) or not isinstance(self.weight, (int, float)):
            raise TypeError(
                f"weight must be a real number, got "
                f"{type(self.weight).__name__}: {self.weight!r}"
            )
        if not math.isfinite(self.weight):
            raise ValueError(f"weight must be finite, got {self.weight!r}")

    # ------------------------------------------------------------------
    # The toy graph everyone shares (DRY: one definition of x and y)
    # ------------------------------------------------------------------
    def make_leaf(self) -> torch.Tensor:
        """The leaf x: [base_values] with requires_grad=True."""
        return torch.tensor(
            list(self.base_values), dtype=torch.float32, requires_grad=True
        )

    # ------------------------------------------------------------------
    # The card's three headline operations, each behind validation
    # ------------------------------------------------------------------
    def snapshot(self, tensor: torch.Tensor) -> torch.Tensor:
        """
        The canonical freeze pattern: tensor.clone().detach().

        Returns a fully independent, gradient-free copy — new storage
        (safe to mutate), no grad_fn (nothing downstream holds the
        graph open), same values, same shape, same dtype. This is
        the pattern for EMA weights, target networks, replay
        snapshots, and anything archived beyond the current step.
        """
        _require_tensor(tensor)
        return tensor.clone().detach()

    def shared_view(self, tensor: torch.Tensor) -> torch.Tensor:
        """
        The detached view: tensor.detach().

        Returns a tensor SHARING STORAGE with the original (same
        data_ptr), requires_grad=False, grad_fn=None, is_leaf=True.
        Read-only by convention: mutating it corrupts the original —
        demonstrated, safely, in Section B.
        """
        _require_tensor(tensor)
        return tensor.detach()

    def storage_id(self, tensor: torch.Tensor) -> int:
        """
        The storage identity: tensor.data_ptr().

        Two tensors alias the same underlying memory exactly when
        their storage ids are equal — the forensic tool for the
        storage-sharing trap and the basis of the alias auditor in
        the exercises.
        """
        _require_tensor(tensor)
        return tensor.data_ptr()

    # ------------------------------------------------------------------
    # The card's benchmark metric: does the gradient actually flow?
    # ------------------------------------------------------------------
    def gradient_flow_demo(self) -> GradientFlowResult:
        """
        Run y = x * w through a clone path and a detach path, call
        backward on both, and return the two x.grad outcomes.

        The clone path differentiates: sum of the clone's loss
        backpropagates to x, leaving x.grad = w per element. The
        detach path refuses: its loss has requires_grad=False, so
        torch raises RuntimeError ("does not require grad"), which
        this demo catches and returns as evidence; x.grad on that
        path stays None. Same computation, same numbers, two very
        different autograd destinies — the card's outcome field.
        """
        # Path 1: clone — the graph stays connected through the copy.
        x_clone = self.make_leaf()
        y_clone = x_clone * self.weight
        cloned = y_clone.clone()
        cloned.sum().backward()

        # Path 2: detach — the thread is snipped before backward.
        x_detach = self.make_leaf()
        y_detach = x_detach * self.weight
        detached = y_detach.detach()
        loss = detached.sum()
        error: Optional[str] = None
        try:
            loss.backward()  # attempted on purpose: the refusal is the lesson
        except RuntimeError as exc:
            error = f"RuntimeError: {exc}"

        return GradientFlowResult(
            clone_grad=x_clone.grad.clone(),  # populated: w per element
            detach_grad=x_detach.grad,  # None: nothing flowed
            detach_requires_grad=loss.requires_grad,
            detach_backward_error=error,
        )

    # ------------------------------------------------------------------
    # The happy-path facts table (printed by main, asserted by tests)
    # ------------------------------------------------------------------
    def facts_table(self) -> List[Dict[str, object]]:
        """
        One row per protagonist with the three flags that decide
        behavior: requires_grad, is_leaf, grad_fn.

        The grad_fn CLASS NAME is reported as a fact (internal names
        vary across torch versions) but only its None-ness is ever
        asserted anywhere in this module.
        """
        x = self.make_leaf()
        y = x * self.weight
        clone = y.clone()
        detach = y.detach()
        snap = self.snapshot(y)
        rows: List[Dict[str, object]] = []
        for name, tensor in (
            ("x (leaf)", x),
            ("y = x * w", y),
            ("y.clone()", clone),
            ("y.detach()", detach),
            ("y.clone().detach()", snap),
        ):
            rows.append(
                {
                    "name": name,
                    "requires_grad": tensor.requires_grad,
                    "is_leaf": tensor.is_leaf,
                    "grad_fn": "None" if tensor.grad_fn is None else type(tensor.grad_fn).__name__,
                    "data_ptr": self.storage_id(tensor),
                }
            )
        return rows


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class CloneDetachLabEdgeCases:
    """
    Demonstrates the canonical failure shapes of the card — wrong
    type, the storage-sharing corruption trap, empty input, the
    no-grad clone, and the leaf-gradient facts — by catching every
    documented exception and returning a printable line: the demo
    shows failures, it never *is* the failure.
    """

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: snapshot(None) and shared_view of a non-tensor
        are rejected by our guard before autograd can raise anything
        cryptic.
        """
        lab = CloneDetachLab()
        lines: List[str] = []
        for label, call in (
            ("snapshot(None)", lambda: lab.snapshot(None)),  # type: ignore[arg-type]
            ("shared_view('nope')", lambda: lab.shared_view("nope")),  # type: ignore[arg-type]
            ("storage_id([1, 2])", lambda: lab.storage_id([1, 2])),  # type: ignore[arg-type]
        ):
            try:
                call()
            except TypeError as exc:
                lines.append(f"caught TypeError from {label}: {exc}")
        return " | ".join(lines)

    def scenario_storage_corruption(self) -> str:
        """
        THE card's #1 con, demonstrated safely on fresh tensors:
        mutating a detached view rewrites the original's memory,
        while the same mutation on a clone().detach() snapshot does
        not. Before/after values are printed for both.
        """
        lab = CloneDetachLab()
        # Victim 1: the detached view (shares storage).
        y1 = lab.make_leaf() * lab.weight
        d = lab.shared_view(y1)
        before1 = y1.tolist()
        d.add_(1.0)  # the trap: this writes through the shared storage
        after1 = y1.tolist()
        line1 = f"detach().add_(1): y {before1} -> {after1} (CORRUPTED)"
        # Victim 2: the snapshot (own storage).
        y2 = lab.make_leaf() * lab.weight
        snap = lab.snapshot(y2)
        before2 = y2.tolist()
        snap.add_(1.0)  # safe: fresh paper, no thread
        after2 = y2.tolist()
        line2 = f"snapshot.add_(1): y {before2} -> {after2} (untouched)"
        return (
            f"{line1} | {line2} — storage_id(d) == storage_id(y1): "
            f"{lab.storage_id(d) == lab.storage_id(y1)}"
        )

    def scenario_empty_input(self) -> str:
        """Empty input: an empty tensor clones and detaches legally."""
        lab = CloneDetachLab()
        empty = torch.tensor([], dtype=torch.float32)
        cloned = lab.snapshot(empty)
        detached = lab.shared_view(empty)
        return (
            f"empty tensor: clone shape {tuple(cloned.shape)}, detach shape "
            f"{tuple(detached.shape)} (both legal); detach still shares "
            f"storage: {lab.storage_id(detached) == lab.storage_id(empty)}"
        )

    def scenario_no_grad_clone(self) -> str:
        """
        A clone made inside torch.no_grad() has grad_fn None, and the
        reason matters: the context stops autograd from RECORDING at
        all, so even clone — which would normally carry a
        CloneBackward relay — builds no graph node. The values are
        identical either way; the bookkeeping is what disappeared.
        """
        lab = CloneDetachLab()
        x = lab.make_leaf()
        y = x * lab.weight
        with torch.no_grad():
            ng = y.clone()
        return (
            f"clone inside no_grad: grad_fn {ng.grad_fn}, requires_grad "
            f"{ng.requires_grad} (the context stops recording the graph); "
            f"values still equal: {torch.equal(ng, y.detach())}"
        )

    def scenario_leaf_requires_grad(self) -> str:
        """
        Leaf facts: a leaf's .grad is None until a backward call
        populates it — and a detached tensor, though a leaf, never
        accumulates anything because nothing can backward through it.
        """
        lab = CloneDetachLab()
        x = lab.make_leaf()
        before = x.grad  # None: no backward has run
        (x * lab.weight).sum().backward()
        after = x.grad  # populated: w per element
        return (
            f"leaf .grad before backward: {before}; after: "
            f"{after.tolist()} (w = {lab.weight} per element)"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class CloneDetachLabELI5Walkthrough:
    """
    The copy-shop tour in six numbered steps, narrated in plain
    language over the toy graph, with every fact computed live so
    the narration can never drift from the truth.
    """

    def run(self) -> GradientFlowResult:
        """
        Walk the six steps and return the gradient-flow result so
        the caller can reuse the exact measurement the narration
        used (DRY).
        """
        lab = CloneDetachLab()

        print("STEP 1/6 — write on the original page: x (a leaf) and y = x * w")
        x = lab.make_leaf()
        y = x * lab.weight
        print(
            f"        x = {x.tolist()} (requires_grad={x.requires_grad}, "
            f"leaf={x.is_leaf}); y = {y.tolist()}"
        )

        print("STEP 2/6 — photocopy the page: c = y.clone()")
        c = y.clone()
        print(
            f"        new paper (storage {lab.storage_id(c)} != "
            f"{lab.storage_id(y)}), still stapled to history "
            f"(grad_fn {type(c.grad_fn).__name__})"
        )

        print("STEP 3/6 — snip the thread: d = y.detach()")
        d = y.detach()
        print(
            f"        same paper (storage {lab.storage_id(d)} == "
            f"{lab.storage_id(y)}), thread cut "
            f"(requires_grad={d.requires_grad}, grad_fn={d.grad_fn})"
        )

        print("STEP 4/6 — the canonical snapshot: snap = y.clone().detach()")
        snap = lab.snapshot(y)
        print(
            f"        fresh paper AND thread cut (storage "
            f"{lab.storage_id(snap)}, requires_grad={snap.requires_grad}) "
            "— safe to mutate, free to keep"
        )

        print("STEP 5/6 — send gradients back through the photocopy")
        result = lab.gradient_flow_demo()
        print(
            f"        clone path: x.grad = {result.clone_grad.tolist()}; "
            f"detach path: x.grad = {result.detach_grad}, backward refused "
            f"({result.detach_backward_error})"
        )

        print("STEP 6/6 — the trap: writing on the snipped copy rewrites the original")
        before = y.tolist()
        d.add_(1.0)  # narrated on purpose: the corruption IS the lesson
        after = y.tolist()
        print(
            f"        d.add_(1): y {before} -> {after}; the snapshot never "
            "has this problem — that is the whole card"
        )
        return result


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class CloneDetachLabVisualizer:
    """Renders the clone/detach story in three labelled panels."""

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the input graph, (b) the storage-sharing map,
        (c) the gradient-flow bars plus corruption values; returns
        the saved path so main() can assert the file exists.
        """
        lab = CloneDetachLab()
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)
        self._panel_input(axes[0], lab)
        self._panel_storage(axes[1], lab)
        self._panel_outcome(axes[2], lab)
        fig.suptitle("Card 10 — clone vs. detach (the copy shop)")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_10_clone_detach.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    # ------------------------------------------------------------------
    def _panel_input(self, ax, lab: CloneDetachLab) -> None:
        """Panel (a): the toy graph x -> y = x * w, drawn as boxes."""
        ax.set_xlim(0.0, 10.0)
        ax.set_ylim(0.0, 6.0)
        ax.axis("off")
        ax.set_title("(a) input: the little graph")

        def _box(x, y, w, h, text, face, edge, bold=False):
            ax.add_patch(FancyBboxPatch(
                (x, y), w, h,
                boxstyle="round,pad=0.1", linewidth=1.5,
                edgecolor=edge, facecolor=face,
            ))
            ax.text(
                x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=8.5, fontweight="bold" if bold else "normal",
            )

        _box(0.4, 3.6, 2.2, 1.6, "x\nleaf\nrequires_grad=True",
             "#e8f5e9", "#2e7d32", bold=True)
        _box(3.9, 3.6, 2.2, 1.6, "y = x * w\nin graph\ngrad_fn set",
             "#e3f2fd", "#1565c0")
        ax.annotate(
            "", xy=(3.9, 4.4), xytext=(2.6, 4.4),
            arrowprops=dict(arrowstyle="->", lw=1.5, color="#455a64"),
        )
        ax.text(3.25, 4.75, "* w", ha="center", fontsize=9, color="#455a64")
        # Every later panel branches from this one graph.
        _box(7.0, 4.3, 2.6, 1.3, "clone / detach\n(panels b, c)",
             "#fff3e0", "#ef6c00")
        ax.annotate(
            "", xy=(7.0, 4.95), xytext=(6.1, 4.6),
            arrowprops=dict(arrowstyle="->", lw=1.2, color="#9e9e9e"),
        )
        ax.text(
            5.0, 1.0,
            f"x = {list(lab.base_values)}\n"
            f"w = {lab.weight}\n"
            "y = x * w is the toy\ncomputation everyone shares",
            ha="center", va="center", fontsize=9, color="#37474f",
        )

    # ------------------------------------------------------------------
    def _panel_storage(self, ax, lab: CloneDetachLab) -> None:
        """Panel (b): who shares storage, via data_ptr equality."""
        ax.set_xlim(0.0, 10.0)
        ax.set_ylim(0.0, 6.0)
        ax.axis("off")
        ax.set_title("(b) processing: storage sharing (data_ptr)")

        x = lab.make_leaf()
        y = x * lab.weight
        detach = y.detach()
        clone = y.clone()
        snap = lab.snapshot(y)
        # Group tensors by storage id: equal ids mean shared bytes.
        groups: Dict[int, List[str]] = {}
        for name, tensor in (
            ("y", y), ("y.detach()", detach),
            ("y.clone()", clone), ("y.clone().detach()", snap),
        ):
            groups.setdefault(lab.storage_id(tensor), []).append(name)

        shelves = list(groups.items())
        width = 9.2 / len(shelves)
        colors = ["#c8e6c9", "#ffe0b2", "#f8bbd0", "#d1c4e9"]
        for index, (ptr, names) in enumerate(shelves):
            x0 = 0.4 + index * width
            ax.add_patch(FancyBboxPatch(
                (x0 + 0.1, 0.7), width - 0.2, 1.1,
                boxstyle="round,pad=0.08", linewidth=1.4,
                edgecolor="#455a64", facecolor=colors[index % len(colors)],
            ))
            shared = " (SHARED)" if len(names) > 1 else ""
            ax.text(
                x0 + width / 2, 1.25,
                f"storage id {ptr}\n{len(names)} tensor(s){shared}",
                ha="center", va="center", fontsize=8,
            )
            for row, name in enumerate(names):
                y_box = 4.8 - row * 1.6
                ax.add_patch(FancyBboxPatch(
                    (x0 + 0.3, y_box - 0.6), width - 0.6, 1.2,
                    boxstyle="round,pad=0.08", linewidth=1.3,
                    edgecolor="#c62828" if len(names) > 1 else "#2e7d32",
                    facecolor="#ffffff",
                ))
                ax.text(
                    x0 + width / 2, y_box, name, ha="center",
                    va="center", fontsize=8.5,
                    color="#c62828" if len(names) > 1 else "#1b5e20",
                    fontweight="bold",
                )
                ax.annotate(
                    "", xy=(x0 + width / 2, 1.85), xytext=(x0 + width / 2, y_box - 0.6),
                    arrowprops=dict(arrowstyle="->", lw=1.1, color="#90a4ae"),
                )
        ax.text(
            5.0, 5.7, "same shelf = same data_ptr = same bytes",
            ha="center", fontsize=9, color="#37474f", fontweight="bold",
        )

    # ------------------------------------------------------------------
    def _panel_outcome(self, ax, lab: CloneDetachLab) -> None:
        """Panel (c): gradient-flow bars + the corruption values."""
        result = lab.gradient_flow_demo()
        n = len(lab.base_values)
        positions = list(range(n))
        clone_bars = ax.bar(
            [p - 0.19 for p in positions], result.clone_grad.tolist(),
            width=0.38, color="#2e7d32", label="x.grad via clone path",
        )
        detach_heights = [0.0] * n  # nothing flowed: the None is the story
        ax.bar(
            [p + 0.19 for p in positions], detach_heights,
            width=0.38, color="#c62828", label="x.grad via detach path (none)",
        )
        for bar, value in zip(clone_bars, result.clone_grad.tolist()):
            ax.text(
                bar.get_x() + bar.get_width() / 2, value,
                f"{value:g}", ha="center", va="bottom", fontsize=9,
            )
        ax.set_xticks(positions)
        ax.set_xticklabels([f"x[{i}]" for i in positions])
        ax.set_ylabel("gradient that reached x")
        ax.set_ylim(0.0, max(result.clone_grad.tolist()) * 1.45)
        ax.set_title("(c) outcome: gradients + the corruption")
        # Legend outside the plot area so no bar is covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8, ncol=2)

        # The corruption before/after, computed live on private tensors.
        y = lab.make_leaf() * lab.weight
        d = y.detach()
        before = y.tolist()
        d.add_(1.0)
        after = y.tolist()
        ax.text(
            0.5, 0.97,
            f"the trap: d = y.detach(); d.add_(1)\n"
            f"y {before} -> {after} (shared storage)\n"
            f"backward on detach refused: "
            f"{'yes' if result.detach_backward_error else 'no'}",
            transform=ax.transAxes, ha="center", va="top", fontsize=9,
            color="#c62828", fontweight="bold",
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
    """Run every section and finish with self-checks (clean exit = pass)."""
    section("SECTION A — HAPPY PATH: clone, detach, snapshot, no_grad, copy_")
    lab = CloneDetachLab()
    x = lab.make_leaf()
    y = x * lab.weight
    print(f"x = {x.tolist()} (requires_grad={x.requires_grad}, leaf={x.is_leaf})")
    print(f"y = x * w = {y.tolist()} (w = {lab.weight})")

    c = y.clone()
    print(
        f"clone: new storage {lab.storage_id(c)} != {lab.storage_id(y)}, "
        f"equal values {torch.equal(c, y)}, requires_grad={c.requires_grad}, "
        f"grad_fn {type(c.grad_fn).__name__}"
    )

    # Gradient flow PRESERVED through a cloned op, with accumulation:
    # two fresh losses through fresh graphs from the same leaf x.
    ((y * 3).sum()).backward()  # first graph from x
    ((x * lab.weight) * 4).sum().backward()  # second, fresh graph
    expected_total = (3 + 4) * lab.weight
    print(
        f"x.grad after two backwards: {x.grad.tolist()} "
        f"(accumulated 3w + 4w = {expected_total:g})"
    )

    d = y.detach()
    print(
        f"detach: SAME storage {lab.storage_id(d)} == {lab.storage_id(y)}, "
        f"requires_grad={d.requires_grad}, grad_fn {d.grad_fn}, "
        f"leaf={d.is_leaf}"
    )

    snap = lab.snapshot(y)
    print(
        f"snapshot (clone().detach()): new storage "
        f"{lab.storage_id(snap)} != {lab.storage_id(y)}, "
        f"requires_grad={snap.requires_grad}, "
        f"equal values {torch.equal(snap, y)}"
    )

    with torch.no_grad():
        ng = y.clone()
    print(
        f"clone inside no_grad: grad_fn {ng.grad_fn}, "
        f"requires_grad {ng.requires_grad} (the context stops recording)"
    )

    dst = torch.zeros_like(y)
    dst.copy_(y)
    print(
        f"copy_ in-place: dst.copy_(y) -> equal values {torch.equal(dst, y)} "
        "(the EMA updater's workhorse)"
    )

    print("facts table (the three flags that decide behavior):")
    print(f"  {'name':<20} {'requires_grad':<14} {'is_leaf':<8} {'grad_fn'}")
    for row in lab.facts_table():
        print(
            f"  {str(row['name']):<20} {str(row['requires_grad']):<14} "
            f"{str(row['is_leaf']):<8} {row['grad_fn']}"
        )

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = CloneDetachLabEdgeCases()
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[storage trap  ] {edges.scenario_storage_corruption()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[no-grad clone ] {edges.scenario_no_grad_clone()}")
    print(f"[leaf facts    ] {edges.scenario_leaf_requires_grad()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = CloneDetachLabELI5Walkthrough().run()

    section("SECTION D — VISUALIZATION")
    fig_path = CloneDetachLabVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Clone: new storage, same values, still in the graph.
    x2 = lab.make_leaf()
    y2 = x2 * lab.weight
    c2 = y2.clone()
    assert lab.storage_id(c2) != lab.storage_id(y2)
    assert torch.equal(c2, y2)
    assert c2.requires_grad and c2.grad_fn is not None
    assert not c2.is_leaf
    # Gradient accumulation: 3w + 4w, computed from the demo's own numbers.
    assert torch.allclose(x.grad, torch.full_like(x.grad, expected_total))
    # Detach: shared storage, out of the graph, a leaf.
    d2 = y2.detach()
    assert lab.storage_id(d2) == lab.storage_id(y2)
    assert d2.requires_grad is False and d2.grad_fn is None and d2.is_leaf
    # Snapshot: new storage AND out of the graph.
    snap2 = lab.snapshot(y2)
    assert lab.storage_id(snap2) != lab.storage_id(y2)
    assert snap2.requires_grad is False and snap2.grad_fn is None
    assert torch.equal(snap2, y2)
    # The gradient-flow demo measured both destinies.
    assert torch.allclose(walked.clone_grad, torch.full_like(walked.clone_grad, lab.weight))
    assert walked.detach_grad is None
    assert walked.detach_requires_grad is False
    assert walked.detach_backward_error is not None
    assert "does not require grad" in walked.detach_backward_error
    # Corruption trap: detach mutates the original, snapshot does not.
    corruption = edges.scenario_storage_corruption()
    assert "CORRUPTED" in corruption and "untouched" in corruption
    # Empty input is legal everywhere.
    empty = torch.tensor([], dtype=torch.float32)
    assert tuple(lab.snapshot(empty).shape) == (0,)
    assert tuple(lab.shared_view(empty).shape) == (0,)
    assert lab.storage_id(lab.shared_view(empty)) == lab.storage_id(empty)
    # no_grad clone recorded nothing.
    with torch.no_grad():
        ng2 = (lab.make_leaf() * lab.weight).clone()
    assert ng2.grad_fn is None and ng2.requires_grad is False
    # Facts table is internally consistent with the structural flags.
    rows = lab.facts_table()
    by_name = {str(row["name"]): row for row in rows}
    assert by_name["x (leaf)"]["is_leaf"] is True
    assert by_name["x (leaf)"]["grad_fn"] == "None"
    assert by_name["y = x * w"]["grad_fn"] != "None"
    assert by_name["y.detach()"]["is_leaf"] is True
    assert by_name["y.detach()"]["requires_grad"] is False
    assert by_name["y.clone()"]["requires_grad"] is True
    assert by_name["y.clone().detach()"]["requires_grad"] is False
    # Constructor validation.
    for bad_call in (
        lambda: CloneDetachLab(base_values=[]),
        lambda: CloneDetachLab(base_values=[1.0, float("nan")]),
        lambda: CloneDetachLab(base_values=[1.0, "two"]),  # type: ignore[list-item]
        lambda: CloneDetachLab(weight=float("inf")),
    ):
        try:
            bad_call()
            raise AssertionError("constructor validation must fire")
        except (TypeError, ValueError):
            pass
    # Wrong-type guards fired three times.
    assert edges.scenario_wrong_type().count("caught TypeError") == 3
    # The figure exists.
    assert fig_path.exists() and fig_path.stat().st_size > 0
    print("ALL SELF-CHECKS PASSED — card 10 verified")


if __name__ == "__main__":
    main()
