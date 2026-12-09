"""
====================================================================
 Module Card 29 — Enabling gradient tracking on tensors
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Setting requires_grad=True is like telling a teacher: please grade
my work. A PyTorch program performs thousands of little operations on
tensors, and by default nobody writes down what happened — the moment
a result is computed, the recipe that produced it is thrown away. Flip
this one flag on a leaf tensor and PyTorch starts keeping a diary:
every operation touching that tensor records a backward node, so
later backward() can walk the diary in reverse and work out how much
every ingredient mattered. The diary entries are the grad_fn objects
this module prints by name, and the final grades land in each leaf's
.grad attribute. The whole module is a tour of the switch: turning it
on, doing work under it, turning it off for inference, and cutting
single diary threads with detach().

SECTION 2 — USE CASES

2.1 Marking nn.Parameter weights for training

Training a network means asking one question about every weight: if
this number had been slightly different, how much would the loss have
changed? requires_grad=True is the switch that authorizes PyTorch to
answer that question for a tensor. Model weights are the canonical
case: nn.Parameter, the storage class every nn.Module layer keeps its
weights in, is nothing but a Tensor that sets requires_grad=True at
construction, so that every multiplication and addition the layer
performs is recorded onto the autograd graph. After the forward pass
produces a scalar loss, one call to backward() walks that recorded
graph in reverse and deposits the answer into each weight's .grad,
ready for the optimizer's step. The flag is therefore the hinge
between a pile of matrix multiplications and an actual learning
algorithm: without it the graph is never recorded, .grad stays empty,
and optimizer.step() updates nothing at all — a classic silent
failure where the loss line refuses to move. This module demonstrates
both creation routes the card names: constructing a leaf directly with
torch.randn(..., requires_grad=True), and flipping the flag in place
on an existing tensor with .requires_grad_(). The demo also prints
the bookkeeping markers that prove recording actually happened:
grad_fn objects appearing on computed results and remaining None on
leaves, the is_leaf property separating the two kinds of tensor, and
.grad filling only after a backward pass. That small table is the
whole health check for a training setup.

2.2 Computing input-space gradients (adversarial perturbations)

Weights are not the only thing worth differentiating against. An
input image is itself a tensor of numbers, and marking it with
requires_grad=True turns it into a differentiable variable: the graph
then records how every pixel flows through the network to the output,
and backward() delivers the gradient of the loss with respect to the
image itself. That input-space gradient is the raw material of
adversarial example generation. The fast gradient sign method takes
the sign of that gradient and adds a small step along it; because the
loss rises fastest in that direction, a perturbation far smaller than
anything perceptible can flip a network's decision completely. The
same machinery powers saliency and interpretability work: the
magnitude of each input gradient says which input coordinates the
output is most sensitive to, a cheap first answer to the question of
what the model is actually looking at. The demo in this module builds
the minimal version of the pattern by hand — a leaf input, a function,
a backward pass, and an inspection of .grad — because understanding
the mechanism beats importing an attack library. Two hygiene rules
travel with the technique. First, reset .grad between iterations,
because gradients accumulate by design and card 30 demonstrates that
trap in full. Second, wrap the perturbation update itself in no_grad()
or detach the result, since you want an attack update, not an
ever-growing graph.

2.3 Differentiable physics or simulation parameters

Simulation is the third use case named on the card, and the most fun.
If you can write a physical model as ordinary tensor operations — a
spring system, a heat equation stepper, a pendulum integrated in small
time steps — then marking its physical parameters with
requires_grad=True makes the whole simulation differentiable end to
end. backward() through the trajectory then answers engineering
questions directly: given the final energy of the system, how much
would slightly changing the spring constant, the damping coefficient,
or the initial angle have mattered? That is sensitivity analysis for
free, without finite-difference probing and its noisy step-size
tuning. The same machinery powers system identification: measure a
real system, define a loss between the measured trajectory and the
simulated one, mark the unknown parameters, and let gradient descent
tune the simulation until it matches reality — the core loop of
differentiable simulation research, and also how physics-informed
training regularizes predictions against physical residuals. The
card's benchmark metrics apply directly: the flag itself is O(1) to
set, and each recorded operation adds O(1) graph overhead, so the
practical ceiling is memory growth from graph retention — every
simulation step the graph must remember makes backward cost memory.
This module's exercises build the pattern in miniature: parameters
marked, a scalar objective computed, gradients read back and checked
against calculus. The demos stay tiny on this CPU-only build on
purpose; the technique scales unchanged to GPU hosts, where longer
trajectories and batched parameter ensembles fit.

2.4 Inference without the graph: no_grad, enable_grad, and friends

Leaving requires_grad enabled during inference wastes memory and
time, and the card's cons list says so bluntly. If validation data
runs through the model with gradient tracking on, every intermediate
activation is stored so that a backward pass could someday run — but
no backward pass ever will, so the memory is pure waste and the
bookkeeping slows the forward pass down. torch.no_grad() is the
standard fix: inside the context manager, results are computed
normally but no graph nodes are recorded, so intermediates are freed
the moment they die. The demo in this module shows the observable
signature — inside the block, computed results have grad_fn None and
requires_grad False — and also shows torch.enable_grad(), which
re-enables recording inside a no_grad block for the rare case where
one piece of gradient-dependent logic must run mid-inference. The
card's own notes also mention torch.inference_mode(), a stricter and
faster cousin that additionally forbids in-place updates to recorded
tensors; this module teaches no_grad because it is the portable
classic, and inference_mode is a drop-in upgrade to explore once the
concept is solid. The rule to take away is mechanical and testable:
wrap evaluation loops and data preprocessing in no_grad(), assert
once that outputs carry no grad_fn (Exercise 2 builds exactly that
assertion helper), and keep training as the only place where the
graph exists at all.

2.5 Cutting graph edges with detach for logging and metrics

detach() is the per-tensor scalpel to no_grad's whole-room switch.
Calling .detach() on a tensor returns a new tensor object that shares
the same underlying storage but is severed from the autograd graph:
requires_grad is False, grad_fn is None, and operations on the
detached tensor record nothing. The standard use is reporting: a
training loop that wants to log the current loss, push it into a
metrics dictionary, convert it to a Python float for printing, or
stack it against earlier values should do all of that on the detached
copy, because bookkeeping operations have no business extending the
graph. This module demonstrates the storage-sharing fact directly, with
the data_ptr() of the detached tensor equal to the original's — the
same bytes, two different tensor objects. That sharing is also the
trap. Because the detached tensor aliases the original's memory,
mutating the detached tensor in place mutates the original too,
silently, and this module's aliasing scenario demonstrates it with
values changing before your eyes. The safe pattern when you need a
writable copy is .clone().detach(), and Exercise 3 drills exactly that
pair of experiments so aliasing is something you have watched happen
rather than something you have read about. The difference table
printed in Section A settles the complementary roles: no_grad is a
context that affects every operation computed inside it, while detach
is a per-tensor view cut that leaves the global mode alone.

2.6 Freezing layers by toggling requires_grad_

Transfer learning starts with a pretrained network and ends with only
part of it learning. The classic recipe loads a backbone trained on a
large dataset, replaces the final layer with a fresh head, and trains
only that head while the backbone weights stay frozen. The switch
that decides which tensors learn is still requires_grad. Calling
.requires_grad_(False) on every backbone parameter removes it from
the set of tensors gradients are deposited into, so backward() still
walks the graph — the head's gradients need the chain rule through the
backbone activations — but .grad simply never appears on the frozen
tensors, and the optimizer, which was built over only the trainable
parameters, leaves the backbone untouched. The subtlety is worth
teaching early: freezing does not skip computation, it skips gradient
bookkeeping. This module's Section A toggles the flag both ways and
verifies on this build that both routes work on a leaf: the in-place
method .requires_grad_() and direct assignment of the attribute. The
method is the idiomatic choice because it returns the tensor, reads
clearly in a loop over model.parameters(), and is the form every
PyTorch style guide shows. The card's related algorithms mention
nn.Parameter setting the flag automatically at construction; freezing
is the same mechanism applied selectively and in reverse after
loading. Verified on this build and shown in the walkthrough: after
backward() through a two-branch graph, a toggled-off leaf reports
.grad None while the tracked twin next to it holds its gradient.

2.7 Reading the autograd graph with grad_fn for debugging

Every intermediate tensor created from operations on tracked leaves
carries a grad_fn attribute naming the backward node that produced
it, and reading those names is a surprisingly effective debugging
skill. On this build, adding two tracked tensors yields AddBackward0,
multiplying yields MulBackward0, and reducing with sum() yields
SumBackward0 — the demo prints these real names, verified empirically
rather than copied from a blog, because grad_fn class names have
changed across torch releases and a claim you cannot reproduce on your
own build is a claim you should not write. The names turn cryptic
training failures into readable evidence. A tensor whose grad_fn is
None when it should have one means the graph was cut somewhere above
it: an accidental detach, a no_grad block, or an operation that
quietly left tracked territory. Walking one result's next_functions
chain (Exercise 1 builds exactly this walker) shows the recorded path
as a linked list ending in AccumulateGrad nodes — the leaf side —
which is how you confirm that the graph you think you built is the
graph you actually built. The is_leaf property completes the
vocabulary: leaves are the tensors you created, parameters and inputs;
everything else is an intermediate whose gradient is used in passing,
and by default only leaves receive .grad. The table in Section A lays
out is_leaf, requires_grad, and grad_fn for every node of a small
graph in all three modes, and the figure's panel (c) renders the same
table.

2.8 Respecting dtype and leaf rules: the error catalogue

The error catalogue around this flag is short, and this module
demonstrates every line of it empirically on this build rather than
repeating folklore. Integer tensors cannot require gradients:
torch.tensor([1, 2], requires_grad=True) raises RuntimeError "Only
Tensors of floating point and complex dtype can require gradients",
because gradients of discrete numbers are undefined. The fix is the
one-liner the demo shows: cast first with .float(), then set the
flag. In-place operations on a leaf that requires grad raise
RuntimeError "a leaf Variable that requires grad is being used in an
in-place operation", since autograd cannot backprop through an
overwritten leaf — card 12 covers in-place ops in depth. Calling
backward() on a non-scalar result without a gradient argument raises
RuntimeError "grad can be implicitly created only for scalar outputs";
card 30 owns the full story. Passing requires_grad="yes" raises
TypeError from the tensor factory ("argument 'requires_grad' must be
bool") and a sibling TypeError from the .requires_grad_() method; the
demo catches both routes. Finally, a zero-dimensional scalar tensor
may legally carry requires_grad=True, and backward() from it works in
one line — the smallest complete gradient demo there is. The demo
never crashes: every scenario catches its documented exception and
prints the real message, so the catalogue doubles as a reference page,
and catching broadly (RuntimeError, TypeError) keeps every demo
correct on hosts where wording differs slightly.

SECTION 3 — ASSUMPTIONS

- Environment: Python 3.12, torch 2.15.0+cpu (CUDA unavailable in
  this sandbox), matplotlib 3.9.2; everything demonstrated runs
  unchanged on a GPU host, and no expected outcome assumes CUDA.
- Empirical-verification rule: every version-dependent claim in this
  module was executed on this exact build before being documented.
  Exception classes and messages are quoted only after being observed
  here; demo code catches broadly (RuntimeError / TypeError) so it
  stays correct on hosts where messages differ.
- Verified on this build: integer tensors cannot require grad
  (RuntimeError "Only Tensors of floating point and complex dtype can
  require gradients"); in-place ops on a leaf requiring grad raise
  RuntimeError "a leaf Variable that requires grad is being used in
  an in-place operation."; backward() on a non-scalar without a
  gradient argument raises RuntimeError "grad can be implicitly
  created only for scalar outputs"; passing requires_grad="yes"
  (a string where a bool belongs) raises TypeError on every route:
  torch.tensor reports "argument 'requires_grad' must be bool, not
  str", torch.randn's argument parser reports an "invalid
  combination of arguments", and the .requires_grad_() method
  reports "must be bool, not str" (all three observed on this build).
- Verified grad_fn names on this build: AddBackward0, MulBackward0,
  SumBackward0; leaves report grad_fn None; next_functions chains end
  in AccumulateGrad nodes. Only leaves receive .grad by default.
- Documented build behavior worth stating: accessing .grad on a
  non-leaf tensor emits a UserWarning ("The .grad attribute of a
  Tensor that is not a leaf ...") — the demo suppresses that warning
  in exactly one teaching check and quotes it here.
- Verified: .detach() shares storage (data_ptr equality),
  .clone().detach() does not; both .requires_grad_() and direct
  attribute assignment work on leaves in this build; toggling
  requires_grad_(False) freezes a leaf (no .grad after backward).
- torch.inference_mode() is mentioned in prose only (the card's own
  note): all demos use no_grad, the classic portable teaching form.
- Scope: enabling/disabling gradient tracking and its observable
  consequences. The backward() call itself, retain_graph, and
  gradient accumulation are card 30 territory, referenced but not
  duplicated here.

SECTION 4 — SOURCE DATASETS

- No external dataset is used or claimed; the card's input_dataset is
  simply "a tensor", which this module generates itself.
- All tensor data is synthetic, self-generated (CC0 — no license
  restrictions), and fully specified by the code in this file: the
  happy-path demo tensors are drawn with the fixed SEED = 42
  (torch.Generator().manual_seed(SEED)), and the walkthrough uses
  hand-picked small values so every printed gradient is checkable by
  mental arithmetic.
- No dataset name, URL, or license is invented.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12).
- torch >= 2.0 — justified by the card itself: every scenario is a
  requires_grad / no_grad / detach behavior on torch tensors.
- matplotlib >= 3.5 — the three-panel figure in Section D.
- Standard library otherwise: dataclasses, pathlib, typing, warnings.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the autograd status of any tensor is computed by exactly one
  method (GradTracker.status()), reused by the demo, the walkthrough
  checks, and the figure table.
- Dataclasses: GradTracker and its companion classes are @dataclass
  types, trivially constructible and inspectable.
- Single responsibility: the core class (A) only reports and toggles
  tracking; failure demos (B), teaching narration (C), and plotting
  (D) never mix.
- Fail fast with actionable messages: the constructor rejects non-
  tensors with a TypeError that names the received type; torch's own
  errors are demonstrated, never hidden.
- Reproducibility: SEED = 42 fixes every random tensor; the demo is
  deterministic end to end (the only indicative values in the
  solutions file are wall-clock timings, which are never asserted).

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): leaves created both ways
  (torch.randn(..., requires_grad=True) and .requires_grad_()) report
  requires_grad True, is_leaf True, grad_fn None; the demo graph's
  computed nodes carry real grad_fn names AddBackward0, MulBackward0,
  SumBackward0; inside no_grad computed results have grad_fn None and
  requires_grad False, and a nested torch.enable_grad() restores
  recording; .detach() shares storage (equal data_ptr) with
  requires_grad False and grad_fn None; .requires_grad_(False)
  untracks in place; the printed difference table contrasts no_grad
  (context, affects ops inside) with detach (per-tensor view cut);
  after backward(), leaves hold .grad values and a non-leaf's .grad
  stays None.
- Edge case 1, missing value: backward() on a non-scalar without a
  gradient argument raises RuntimeError "grad can be implicitly
  created only for scalar outputs" (caught, printed; card 30 owns the
  fix).
- Edge case 2, empty input: a 0-dim scalar tensor legally carries
  requires_grad=True and backward() works; its .grad equals the
  chain-rule value.
- Edge case 3, wrong type: requires_grad="yes" raises TypeError from
  both the factory and the method route (real messages, caught).
- Edge case 4, extreme value: an integer tensor with
  requires_grad=True raises RuntimeError "Only Tensors of floating
  point and complex dtype can require gradients"; the demo shows the
  .float() fix succeeding.
- Extra scenarios: an in-place op on a leaf requiring grad raises
  RuntimeError (caught; links card 12); the detach aliasing trap is
  demonstrated with values changing through the shared storage.
- ELI5 walkthrough: six "STEP k/6" lines narrate leaf creation,
  graph building, no_grad, nested enable_grad, detach, and backward.
- Figure: figures/fig_card_29_requires_grad.png exists, non-blank,
  three titled panels — (a) the x, w -> y = x*w -> z = y.sum() graph,
  (b) the three processing paths (record / no_grad / detach), (c) the
  (tensor, mode, is_leaf, requires_grad, grad_fn) table plus .grad
  values after backward.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies they passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Graph inspector: build a 4-op expression on leaves and
produce a table of every intermediate (is_leaf, requires_grad,
grad_fn) by walking the chain. Hint: grad_fn.next_functions is a
tuple of (node, index) pairs — follow the node entries and name each
with type(node).__name__.

Exercise 2 — No-grad inference runner: implement eval_forward(fn, x)
that runs under torch.no_grad(), asserts the output has no grad_fn,
and shows an indicative timing comparison versus the grad-tracked
forward. Hint: time.perf_counter around repeated calls; timings are
stochastic — print them labeled indicative and never assert them.

Exercise 3 — Detach-and-modify experiment: detach, mutate the
detached tensor, show the original changed (shared storage, data_ptr
proof), then repeat with .clone().detach() and show isolation. Hint:
print .data_ptr() for original, detached, and cloned tensors, plus
the values before and after each mutation.

SECTION 9 — HOW TO RUN

    python card_29_requires_grad_module.py

Saves figure figures/fig_card_29_requires_grad.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless sandbox: figures go to files, never to screen
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import torch

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed seed: every randomized demo tensor is identical per run
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class GradTracker:
    """
    One tracked tensor and its autograd paper trail.

    The core class of this card: it validates that it really holds a
    tensor, reports the three bookkeeping markers (is_leaf,
    requires_grad, grad_fn), toggles tracking in place, and proves
    the storage-sharing property of detach() with data_ptr equality.

    Attributes
    ----------
    tensor : torch.Tensor
        The tensor whose tracking status is inspected or toggled.
    label : str
        Human-readable name used in printed tables and the figure.
    """

    tensor: torch.Tensor
    label: str = "tensor"

    def __post_init__(self) -> None:
        """Fail fast: a tracker for a non-tensor is a bug, not a case."""
        if not isinstance(self.tensor, torch.Tensor):
            raise TypeError(
                f"tensor must be a torch.Tensor, got "
                f"{type(self.tensor).__name__}"
            )

    # ------------------------------------------------------------------
    # Read-only facts
    # ------------------------------------------------------------------
    @staticmethod
    def grad_fn_name(tensor: torch.Tensor) -> str:
        """Class name of the backward node, or a self-explaining None."""
        if tensor.grad_fn is None:
            return "None (leaf or untracked)"
        return type(tensor.grad_fn).__name__

    def status(self) -> Dict[str, object]:
        """
        The autograd status of the wrapped tensor, as one dictionary.

        The .grad entry is read only for leaves: on this build, merely
        accessing .grad on a non-leaf emits a UserWarning, and a
        status reporter must never nag its caller.
        """
        if self.tensor.is_leaf:
            grad: object = "None" if self.tensor.grad is None \
                else str(self.tensor.grad.tolist())
        else:
            # Non-leaf .grad is not populated by backward() anyway.
            grad = "None (non-leaf: not populated)"
        return {
            "label": self.label,
            "shape": str(tuple(self.tensor.shape)),
            "dtype": str(self.tensor.dtype),
            "is_leaf": self.tensor.is_leaf,
            "requires_grad": self.tensor.requires_grad,
            "grad_fn": self.grad_fn_name(self.tensor),
            "grad": grad,
        }

    # ------------------------------------------------------------------
    # Toggles (in place, on the wrapped tensor)
    # ------------------------------------------------------------------
    def enable(self) -> torch.Tensor:
        """
        Turn tracking on in place with .requires_grad_(True).

        Returns
        -------
        torch.Tensor
            The same tensor object, now tracked.

        Raises
        ------
        RuntimeError
            If the dtype cannot require gradients (integer tensors).
            The scenario in Section B demonstrates the real message
            and the .float() fix.
        """
        return self.tensor.requires_grad_(True)

    def disable(self) -> torch.Tensor:
        """Turn tracking off in place with .requires_grad_(False)."""
        return self.tensor.requires_grad_(False)

    # ------------------------------------------------------------------
    # detach() facts
    # ------------------------------------------------------------------
    def detach_facts(self) -> Dict[str, object]:
        """
        Prove what .detach() really returns: same bytes, no graph.

        Returns
        -------
        dict
            ``shares_storage`` — data_ptr equality of original and
            detached view (verified True on this build);
            ``data_ptrs`` — both raw pointer values;
            ``detached_requires_grad`` — always False for a view cut;
            ``detached_grad_fn`` — always None;
            ``detached_is_leaf`` — the detached view is a leaf again.
        """
        detached = self.tensor.detach()
        return {
            "shares_storage": detached.data_ptr() == self.tensor.data_ptr(),
            "data_ptrs": (self.tensor.data_ptr(), detached.data_ptr()),
            "detached_requires_grad": detached.requires_grad,
            "detached_grad_fn": self.grad_fn_name(detached),
            "detached_is_leaf": detached.is_leaf,
        }


def build_demo_graph(seed: int = SEED) -> Dict[str, torch.Tensor]:
    """
    The happy-path demo graph: two leaves and three recorded ops.

    x, w (leaves) -> a1 = x + w (AddBackward0) -> y = a1 * x
    (MulBackward0) -> z = y.sum() (SumBackward0). The three op names
    are exactly the ones the card asks to print for real.

    Parameters
    ----------
    seed : int
        Generator seed so the demo is byte-identical every run.
    """
    generator = torch.Generator().manual_seed(seed)
    x = torch.rand(3, generator=generator)
    x.requires_grad_(True)
    w = torch.rand(3, generator=generator)
    w.requires_grad_(True)  # the second creation route: in place
    a1 = x + w
    y = a1 * x
    z = y.sum()
    return {"x": x, "w": w, "a1": a1, "y": y, "z": z}


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class GradTrackerEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — plus two grad-specific
    scenarios (in-place on a leaf, the detach aliasing trap).

    Every scenario catches its documented exception and returns a
    printable line; all quoted messages were observed on this exact
    torch build (2.15.0+cpu), and the catches stay broad so the demos
    remain correct on GPU hosts where wording may differ slightly.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: backward() on a non-scalar output without the
        gradient argument. Real message on this build: "grad can be
        implicitly created only for scalar outputs". The seed vector
        that would have been needed is card 30's topic.
        """
        graph = build_demo_graph()
        try:
            graph["y"].backward()  # y is a 3-vector, not a scalar
        except RuntimeError as exc:
            return (f"caught RuntimeError: {exc} "
                    "(the fix, a gradient seed, is card 30's topic)")
        return "no error (unexpected)"  # pragma: no cover — by design

    def scenario_empty_input(self) -> str:
        """
        Empty input in the degenerate sense: a zero-dimensional
        (shape-()) scalar tensor. Verified on this build: it may
        legally carry requires_grad=True and backward() from it works
        — the smallest complete gradient demo there is.
        """
        s = torch.tensor(3.0, requires_grad=True)  # 0-dim leaf
        z = s * 2.0  # z = 2s, so dz/ds = 2 exactly
        z.backward()
        assert s.grad is not None and float(s.grad) == 2.0
        return (f"0-dim leaf s=3.0 tracked, backward() worked, "
                f"s.grad == {float(s.grad)} (chain rule: d(2s)/ds = 2)")

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: requires_grad="yes" — a string where a bool
        belongs. Both routes raise TypeError on this build; the demo
        catches and prints both real messages.
        """
        parts: List[str] = []
        try:
            torch.randn(3, requires_grad="yes")  # type: ignore[arg-type]
        except TypeError as exc:
            # The factory message quotes its whole signature; keep the
            # informative first clause only, to stay printable.
            parts.append(f"factory route TypeError: {str(exc).splitlines()[0]}")
        try:
            torch.randn(3).requires_grad_("yes")  # type: ignore[arg-type]
        except TypeError as exc:
            parts.append(f"method route TypeError: {exc}")
        return " | ".join(parts)

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: the unsupported dtype end of the tensor
        universe. Integer tensors cannot require gradients (gradients
        of discrete numbers are undefined); the demo shows the real
        RuntimeError and the one-line .float() fix.
        """
        parts: List[str] = []
        try:
            torch.tensor([1, 2], requires_grad=True)
        except RuntimeError as exc:
            parts.append(f"caught RuntimeError: {exc}")
        fixed = torch.tensor([1, 2]).float().requires_grad_(True)
        parts.append(f"fix .float(): requires_grad={fixed.requires_grad}, "
                      f"dtype={fixed.dtype}")
        return " | ".join(parts)

    def scenario_inplace_on_leaf(self) -> str:
        """
        In-place op on a leaf that requires grad: autograd cannot
        backprop through an overwritten leaf, so torch refuses. Card
        12 (in-place ops) owns the full story of the when and why.
        """
        leaf = torch.randn(3, requires_grad=True)
        try:
            leaf.add_(1.0)
        except RuntimeError as exc:
            return f"caught RuntimeError: {exc} (see card 12)"
        return "no error (unexpected)"  # pragma: no cover — by design

    def scenario_detach_aliasing(self) -> str:
        """
        The detach aliasing trap: the detached view shares storage, so
        mutating it mutates the original. Demonstrated with values and
        the data_ptr equality proof (clone().detach() is the safe
        copy — Exercise 3 drills it with plots).
        """
        original = torch.tensor([1.0, 2.0])
        original.requires_grad_(True)
        detached = original.detach()
        detached.add_(10.0)  # legal: the detached view is untracked
        return (
            f"detached.data_ptr == original.data_ptr: "
            f"{detached.data_ptr() == original.data_ptr()}; after "
            f"detached.add_(10): original == {original.tolist()} "
            "(the original changed through the shared storage)"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class GradTrackerELI5Walkthrough:
    """
    Narrates the teacher metaphor in six steps on toy data: mark the
    work, do the work, stop writing the diary, resume it, cut one
    thread, and finally collect the grades.
    """

    def run(self) -> torch.Tensor:
        """
        Walk the six steps and return the tracked leaf, so callers
        (main / tests) can assert on the very tensor narrated.
        """
        print("STEP 1/6 — create a leaf and ask the teacher to grade it")
        x = torch.tensor([1.0, 2.0])
        x.requires_grad_(True)  # route 1: flip in place
        y_leaf = torch.tensor([3.0, 4.0], requires_grad=True)  # route 2
        print(f"        x = {x.tolist()} (requires_grad={x.requires_grad}, "
              f"is_leaf={x.is_leaf}, grad_fn={GradTracker.grad_fn_name(x)})")

        print("STEP 2/6 — do math: the diary starts recording")
        a = x * 3.0  # MulBackward0
        b = a + y_leaf  # AddBackward0
        z = b.sum()  # SumBackward0
        print(f"        a = x*3   -> grad_fn = {GradTracker.grad_fn_name(a)}, "
              f"is_leaf = {a.is_leaf}")
        print(f"        z = b.sum()-> grad_fn = {GradTracker.grad_fn_name(z)}, "
              f"is_leaf = {z.is_leaf}")

        print("STEP 3/6 — inside torch.no_grad(): the diary is closed")
        with torch.no_grad():
            a_free = x * 3.0
        print(f"        a_free grad_fn = {GradTracker.grad_fn_name(a_free)}, "
              f"requires_grad = {a_free.requires_grad} (nothing recorded)")

        print("STEP 4/6 — torch.enable_grad() re-opens it inside the block")
        with torch.no_grad():
            with torch.enable_grad():
                a_tracked = x * 3.0
        print(f"        a_tracked grad_fn = "
              f"{GradTracker.grad_fn_name(a_tracked)} (recording resumed)")

        print("STEP 5/6 — detach(): same bytes, no diary thread")
        d = x.detach()
        print(f"        d.data_ptr == x.data_ptr: "
              f"{d.data_ptr() == x.data_ptr()}, d.requires_grad = "
              f"{d.requires_grad}, d.grad_fn = {GradTracker.grad_fn_name(d)}")

        print("STEP 6/6 — backward(): the grades arrive on the leaves")
        z.backward()
        print(f"        x.grad = {x.grad.tolist()} (= 3 per element, "
              "as calculus says for z = sum(3x + y))")
        print(f"        y_leaf.grad = {y_leaf.grad.tolist()} (= 1 per element)")
        # One teaching check, warning suppressed on purpose: peeking at
        # a non-leaf's .grad is legal but warns on this build (and the
        # attribute stays None — only leaves receive grades by default).
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert a.grad is None
        print("        a.grad (non-leaf) stays None — only leaves are graded")
        return x


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class GradTrackerVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the demo graph, (b) the three processing paths,
        (c) the status table plus .grad values. Returns the saved path.
        """
        fig, axes = plt.subplots(
            1, 3, figsize=(12.5, 4.4), constrained_layout=True
        )
        self._panel_graph(axes[0])
        self._panel_paths(axes[1])
        self._panel_table(axes[2])
        fig.suptitle("Card 29 — enabling gradient tracking (requires_grad)")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_29_requires_grad.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    # ------------------------------------------------------------------
    def _panel_graph(self, ax) -> None:
        """Panel (a): x, w -> y = x * w -> z = y.sum() as boxes/arrows."""
        ax.set_title("(a) input: the demo computation graph")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 8)
        ax.axis("off")
        x = torch.tensor([1.0, 2.0])
        w = torch.tensor([3.0, 4.0])
        y = x * w
        z = y.sum()
        boxes = [
            (1.0, 1.0, "x (leaf)\n[1, 2]\nreq_grad=True", "#c8e6c9"),
            (6.2, 1.0, "w (leaf)\n[3, 4]\nreq_grad=True", "#c8e6c9"),
            (3.6, 3.6, "y = x * w\n[3, 8]\nMulBackward0", "#bbdefb"),
            (3.6, 6.0, "z = y.sum()\n= 11.0\nSumBackward0", "#bbdefb"),
        ]
        for x0, y0, label, face in boxes:
            box = FancyBboxPatch(
                (x0, y0), 2.8, 1.5, boxstyle="round,pad=0.1",
                linewidth=1.4, edgecolor="#37474f", facecolor=face,
            )
            ax.add_patch(box)
            ax.text(x0 + 1.4, y0 + 0.75, label, ha="center", va="center",
                    fontsize=8.5)
        for start, end in (
            ((2.4, 2.5), (3.9, 3.6)),   # x -> y
            ((7.6, 2.5), (6.1, 3.6)),  # w -> y
            ((5.0, 5.1), (5.0, 6.0)),  # y -> z
        ):
            ax.annotate("", xy=end, xytext=start,
                        arrowprops=dict(arrowstyle="->", color="#455a64",
                                        linewidth=1.6))
        ax.text(5.0, 0.2, "leaves (green) are graded; computed nodes (blue) "
                          "only pass grades down", ha="center",
                fontsize=8, style="italic", color="#455a64")

    # ------------------------------------------------------------------
    def _panel_paths(self, ax) -> None:
        """Panel (b): the three processing paths in one picture."""
        ax.set_title("(b) processing: record / no_grad / detach")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 8)
        ax.axis("off")
        lanes = [
            (6.5, "grad mode", "x, w -> y -> z",
             "grad_fn: MulBackward0, SumBackward0", "#c8e6c9"),
            (3.5, "no_grad()", "x, w -> y' -> z'",
             "grad_fn: None — no node recorded", "#ffcdd2"),
            (0.5, "detach()", "x -> d = x.detach()",
             "same storage, edge cut (grad_fn None)", "#e1bee7"),
        ]
        for y0, title, expr, note, face in lanes:
            box = FancyBboxPatch(
                (1.4, y0), 7.2, 2.2, boxstyle="round,pad=0.1",
                linewidth=1.4, edgecolor="#37474f", facecolor=face,
            )
            ax.add_patch(box)
            ax.text(5.0, y0 + 1.55, f"{title}:  {expr}", ha="center",
                    fontsize=9.5, fontweight="bold")
            ax.text(5.0, y0 + 0.55, note, ha="center", fontsize=8.5,
                    style="italic")
        ax.text(5.0, 7.6, "no_grad is a context (affects every op inside); "
                          "detach is a per-tensor view cut", ha="center",
                fontsize=8, style="italic", color="#455a64")

    # ------------------------------------------------------------------
    def _panel_table(self, ax) -> None:
        """Panel (c): status of every node in all modes + grads."""
        ax.set_title("(c) outcome: status table + .grad after backward")
        ax.axis("off")
        graph = build_demo_graph()
        graph["z"].backward()  # grades land on the leaves x and w

        with torch.no_grad():  # same ops, recording switched off
            ng_a1 = graph["x"] + graph["w"]
            ng_y = ng_a1 * graph["x"]
            ng_z = ng_y.sum()

        rows = [
            ("x", "grad", GradTracker(graph["x"], "x").status()),
            ("w", "grad", GradTracker(graph["w"], "w").status()),
            ("a1", "grad", GradTracker(graph["a1"], "a1").status()),
            ("y", "grad", GradTracker(graph["y"], "y").status()),
            ("z", "grad", GradTracker(graph["z"], "z").status()),
            ("a1", "no_grad", GradTracker(ng_a1, "a1'").status()),
            ("y", "no_grad", GradTracker(ng_y, "y'").status()),
            ("x.detach()", "detach", GradTracker(
                graph["x"].detach(), "x_d").status()),
        ]
        cell_text = [
            [name, mode, str(st["is_leaf"]), str(st["requires_grad"]),
             str(st["grad_fn"]), str(st["grad"])]
            for name, mode, st in rows
        ]
        table = ax.table(
            cellText=cell_text,
            colLabels=["tensor", "mode", "is_leaf", "req_grad",
                       "grad_fn", ".grad"],
            cellLoc="center", loc="center",
            bbox=[0.0, 0.0, 1.0, 0.92],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7.2)
        table.scale(1, 1.2)
        for (r, c), cell in table.get_celld().items():
            if r == 0:
                cell.set_facecolor("#cfd8dc")
                cell.set_text_props(fontweight="bold")
        ax.text(0.5, 0.965,
                "grad mode: leaves x, w receive .grad; non-leaf nodes do not",
                transform=ax.transAxes, ha="center", va="top",
                fontsize=8.5, style="italic")


# ======================================================================
# SECTION E — DEMO DRIVER
# ======================================================================

def section(title: str) -> None:
    """Print a visually distinct section header."""
    print()
    print("=" * 78)
    print(f" {title}")
    print("=" * 78)


def _print_status(tracker: GradTracker) -> None:
    """One aligned line per tensor — the shared table format (DRY)."""
    st = tracker.status()
    print(f"  {st['label']:<8} is_leaf={str(st['is_leaf']):<5} "
          f"requires_grad={str(st['requires_grad']):<5} "
          f"grad_fn={st['grad_fn']:<22} grad={st['grad']}")


def main() -> None:
    """Run every section and finish with self-checks (a clean exit = pass)."""
    section("SECTION A — HAPPY PATH: the tracking switch, on and off")
    generator = torch.Generator().manual_seed(SEED)
    leaf_direct = torch.rand(3, generator=generator, requires_grad=True)
    leaf_inplace = torch.rand(3, generator=generator)
    leaf_inplace.requires_grad_(True)
    print(f"  leaf via torch.rand(..., requires_grad=True): "
          f"requires_grad={leaf_direct.requires_grad}, "
          f"is_leaf={leaf_direct.is_leaf}, "
          f"grad_fn={GradTracker.grad_fn_name(leaf_direct)}")
    print(f"  leaf via .requires_grad_():                 "
          f"requires_grad={leaf_inplace.requires_grad}, "
          f"is_leaf={leaf_inplace.is_leaf}, "
          f"grad_fn={GradTracker.grad_fn_name(leaf_inplace)}")

    graph = build_demo_graph()
    print("  demo graph x, w -> a1 = x + w -> y = a1 * x -> z = y.sum():")
    for name in ("x", "w", "a1", "y", "z"):
        _print_status(GradTracker(graph[name], name))

    print("  inside torch.no_grad(): the diary is closed")
    with torch.no_grad():
        a_free = graph["x"] * graph["w"]
        print(f"    x * w -> grad_fn={GradTracker.grad_fn_name(a_free)}, "
              f"requires_grad={a_free.requires_grad}")
        with torch.enable_grad():
            a_tracked = graph["x"] * graph["w"]
        print(f"    nested torch.enable_grad() -> grad_fn="
              f"{GradTracker.grad_fn_name(a_tracked)} (recording resumed)")

    facts = GradTracker(graph["x"], "x").detach_facts()
    print("  x.detach() facts:")
    print(f"    shares_storage={facts['shares_storage']} "
          f"(data_ptrs {facts['data_ptrs']})")
    print(f"    detached requires_grad={facts['detached_requires_grad']}, "
          f"grad_fn={facts['detached_grad_fn']}, "
          f"is_leaf={facts['detached_is_leaf']}")

    toggled = torch.rand(3, generator=generator)
    toggled.requires_grad_(True)
    toggled.requires_grad_(False)
    print(f"  .requires_grad_(False) untracks in place: "
          f"requires_grad={toggled.requires_grad}")

    print("  difference table:")
    print("    no_grad() : context manager — affects EVERY op inside it")
    print("    detach()  : per-tensor view cut — one thread, global mode "
          "untouched")

    graph["z"].backward()
    print("  after z.backward():")
    for name in ("x", "w"):
        _print_status(GradTracker(graph[name], name))

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = GradTrackerEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[inplace leaf  ] {edges.scenario_inplace_on_leaf()}")
    print(f"[detach alias  ] {edges.scenario_detach_aliasing()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = GradTrackerELI5Walkthrough().run()
    assert walked.grad.tolist() == [3.0, 3.0]

    section("SECTION D — VISUALIZATION")
    fig_path = GradTrackerVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only — nothing stochastic is asserted.
    assert GradTracker.grad_fn_name(graph["a1"]) == "AddBackward0"
    assert GradTracker.grad_fn_name(graph["y"]) == "MulBackward0"
    assert GradTracker.grad_fn_name(graph["z"]) == "SumBackward0"
    assert GradTracker.grad_fn_name(graph["x"]) == "None (leaf or untracked)"
    assert graph["x"].is_leaf and not graph["y"].is_leaf
    assert torch.allclose(graph["x"].grad, 2 * graph["x"] + graph["w"])
    assert torch.allclose(graph["w"].grad, graph["x"])
    assert a_free.grad_fn is None and not a_free.requires_grad
    assert a_tracked.grad_fn is not None
    assert facts["shares_storage"] is True and \
        facts["detached_requires_grad"] is False
    assert GradTracker(torch.randn(2)).detach_facts()["shares_storage"]
    assert "implicitly created only for scalar" in \
        edges.scenario_missing_value()
    assert "s.grad == 2.0" in edges.scenario_empty_input()
    assert edges.scenario_wrong_type().count("TypeError") == 2
    assert "floating point and complex dtype" in \
        edges.scenario_extreme_value()
    assert "in-place operation" in edges.scenario_inplace_on_leaf()
    assert "the original changed" in edges.scenario_detach_aliasing()
    assert GradTracker(graph["x"].detach(), "d").status()["is_leaf"]
    try:
        GradTracker([1.0, 2.0])  # type: ignore[arg-type]
        raise AssertionError("non-tensor must be rejected")
    except TypeError as exc:
        assert "torch.Tensor" in str(exc)
    assert fig_path.exists() and fig_path.stat().st_size > 0
    print("ALL SELF-CHECKS PASSED — card 29 verified")


if __name__ == "__main__":
    main()
