"""
====================================================================
 Module Card 118 — Using forward and backward hooks for debugging
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Imagine taping tiny microphones inside each floor of a building: you
do not rewire the building, you just listen. A PyTorch hook is a
microphone you tape onto a layer — register_forward_hook hears what
came out, register_forward_pre_hook hears what went in, and
register_full_backward_hook hears the gradients flowing back during
backward (card 30). The layer's own code stays untouched (card 51):
you register a Python function, run the model, and your function is
called with the live tensors. Every register call returns a small
handle whose remove() method peels the microphone off again. This
module tapes microphones on a small MLP (card 56), proves the
recordings match reality, records the exact order in which events
fire, and then uses the same microphones as a debugging instrument —
per-layer activation statistics and a probe that finds the first
layer where NaN appears.

SECTION 2 — USE CASES

2.1 Debugging activation / gradient magnitudes

When a network refuses to train, the numbers inside it tell the
story long before the loss curve does. Vanishing activations,
exploding gradients, dead rectifiers — each has a signature in the
per-layer statistics, and none of them is visible from outside the
model object. Hooks are the instrument panel: a forward hook on a
layer receives its output tensor the instant it is produced, and a
full backward hook receives the gradient flowing back through it,
all without changing a single line of the model's code. This
module's statistics probe registers one forward hook on every linear
layer of a three-layer MLP and collects the mean, standard
deviation, and maximum of the activations per layer. Vanishing
activations show up as a mean collapsing toward zero layer by
layer; exploding ones show up as a maximum growing into the
millions; dead rectifiers show up as an activation statistic of
exactly zero across a whole layer. The same probe answers the
gradient side: register_full_backward_hook captures grad_output, the
gradient of the loss with respect to the layer's output, so a layer
that receives a huge gradient and passes on a tiny one is exposed
immediately. Because every register call returns a removable
handle, the panel is temporary: attach, look, remove, and the
training loop (card 66) runs on untouched. The probe asserts its
statistics match a manual layer-by-layer replay, so the instrument
itself is verified before you trust what it reads.

2.2 Feature extraction for visualization

Interpretability work lives on intermediate tensors: the feature
map a convolution produced, the embedding a model holds just
before its classifier, the hidden state a recurrent cell carries.
Getting those tensors out of a running model is exactly what a
forward hook does best — it hands you the layer's real output
during a real forward pass, with no copies made by hand and no
edits to the model class. The pattern behind card 98's feature-map
visualizations is the one this module demonstrates: register a hook
on the layer of interest, run one input through the model, and keep
the captured tensor. From there the standard toolkit applies —
reduce a feature map to its mean, feed embeddings into a
projection, or dump activations for offline analysis. The approach
also powers embedding extraction at scale: hook the layer before
the classification head, run a dataset through in inference mode
(card 31's no_grad keeps memory flat), and collect one (batch,
features) matrix per batch without rebuilding the model as a
feature extractor by hand. That matrix is the input to similarity
search, clustering, and visualization pipelines. A second, quieter
benefit: because the hook captures the layer's genuine output
rather than a re-implementation, the extracted features stay
consistent through refactors of the surrounding code. This module's
capture probe verifies the property that makes all of this safe —
the captured tensor is bit-for-bit identical to replaying the
captured input through the layer manually, asserted with
torch.equal, not merely approximately.

2.3 Profiling per-layer statistics

Per-layer profiling is the systematic version of ad-hoc debugging:
instead of one suspicious layer, collect the statistics of every
layer, every step, and watch how they evolve. Hooks make the
collection nearly free — the card's own complexity note is
O(callable cost): whatever your hook computes is what you pay, and
a mean, a standard deviation, and a maximum per layer cost
microseconds. The natural shape is a table with one row per layer
and a few columns of statistics, exactly the probe this module
builds on its three-layer MLP; extending it to a production model
means looping over modules and registering one hook each. Logged
across training, the table becomes a health chart: activations
that slowly inflate hint at an over-eager learning rate; standard
deviations that collapse toward zero hint at a saturated
architecture; a layer whose maximum jumps by orders of magnitude
between two steps points at unstable inputs or one bad batch. The
same machinery feeds benchmarking — timing hooks around layers
(wall-clock, printed as indicative because timing is stochastic)
reveal which layer dominates the forward pass. The honest cost
accounting belongs in the profile too: statistics computed on
captured tensors keep references alive, so a profiler that stores
every activation leaks memory, and the disciplined pattern is to
reduce to numbers inside the hook and drop the tensor. This module
asserts the collected table's shape and its agreement with a
manual replay, so the profiler is itself profiled before use.

2.4 Verifying a layer without touching its code

Research code inherits models from everywhere: a checkpoint
downloaded from a paper, a teammate's experiment, a vendor's
packaged encoder. When something behaves oddly, the instinct is to
add print statements — but the model is not yours to edit, and
even read-only edits create a fork nobody maintains. Hooks inspect
from the outside: register a forward hook on the layer in question,
run the input, and capture exactly what entered and what left,
while the module's own code stays byte-identical. The verification
this module performs is the strongest cheap one: replay the
captured input through the same layer and compare — bit-for-bit
equality proves the recorded behavior matches the live behavior,
with no tolerance masking a subtle difference. The same outside-in
instrumentation supports regression testing during refactors:
record a layer's output on a fixed input before the refactor, then
assert the refactored layer reproduces it after — exactly how this
module checks its own capture. For modules with suspicious
gradients, the full backward hook adds the other half of the story:
what gradient arrived and what gradient left. The pattern composes
with card 31's inference mode — a verification pass under no_grad
runs fast and builds no graph, while hooks keep firing regardless
of grad mode. One caution the module also demonstrates: hooks
observe without interpreting — a captured tensor is evidence of
behavior, not an explanation, and pairing the capture with a
manual replay is what turns observation into a verified claim.

2.5 Locating the first NaN in a deep stack

A NaN appearing at the end of a deep network is a needle with the
crime scene destroyed: by the time the loss is computed, one
poisoned value has propagated through every downstream layer, and
the loss tensor says only that something, somewhere, went wrong. A
forward hook per layer reconstructs the crime scene: run one batch
with hooks on every layer, count the NaNs in each output, and the
first layer whose count is nonzero is where the poison entered —
everything before it is clean, everything after it is
contaminated. This module builds that probe and demonstrates it on
a deterministic poison: one weight of the second linear layer of a
three-layer MLP is set to NaN, and the probe correctly reports the
second layer as the first with NaN activations, with the counts
growing as the poison spreads through subsequent layers. The same
probe generalizes: swap the isnan test for an isfinite test and it
finds the first layer where activations overflow to infinity —
this module's deep-stack demo does exactly that on a twelve-layer
stack fed an extreme input. The technique pairs naturally with card
119's anomaly mode, which names the backward op that produced a
bad gradient; hooks give the complementary forward-side view of
where activations first went bad. Neither requires editing the
model, and both cost one forward pass — together they usually
corner a numerical bug in minutes.

2.6 Removing hooks cleanly and the memory-leak caution

Every register call returns a RemovableHandle, and the handle's
remove() method is the end of the hook's contract. The card's cons
list is blunt about the failure mode: hooks hold references, and
forgotten hooks leak memory or quietly alter behavior. A hook that
stores captured tensors keeps every activation alive; a hook that
prints from inside a training loop slows every step; and in a
notebook, re-running a cell registers a fresh hook on top of the
old ones, so output doubles and memory grows until the kernel
dies. The disciplined pattern is mechanical: collect every handle
in a list as it is created, remove them all when the inspection
ends, and treat the list's emptiness afterward as part of the
check. This module's demo registers a hook, counts its firings,
removes the handle, and asserts the counter stops — then removes
the same handle a second time to document the real behavior on
this build: no error, the operation is simply idempotent. Relying
on that leniency is sloppy, but knowing it prevents a defensive
try block from turning into a false bug report. The same session
answers the question people ask next: what happens to a backward
hook when no backward is ever called? The module registers one,
runs a forward-only pass under no_grad, and asserts the hook never
fired — hooks observe events that happen, not events that might
have happened.

2.7 CI assertions on model behavior

Continuous integration is where debugging techniques become
permanent guarantees. A hook-based test is a unit test with X-ray
vision: instead of asserting only what the model returns, register
a forward hook on an interior layer, run a fixed input, and assert
on the captured tensor — its shape, its dtype, its finiteness, its
agreement with a recorded golden value. A refactor that quietly
changes an intermediate activation scale then fails the build at
the layer, not three weeks later as a mysterious quality
regression. The finiteness assertion deserves special mention:
torch.isfinite(captured).all() inside a hook is a miniature
version of card 119's tripwire, and it catches NaN and infinity at
their point of origin rather than at the loss, where they surface
diluted. Because hooks fire on every forward call, the test harness
controls exactly how many firings happen, and a fixed seed keeps
the captured statistics reproducible run after run. The tests for
this very module are a working example: they build the lab's MLP,
capture a layer's output, and assert the capture matches a manual
replay — a CI-grade guarantee that the instrument measures
reality. The same pattern guards performance claims: time a
forward pass with and without the probe attached and compare the
overhead, printed as indicative because wall-clock numbers are
stochastic. Cheap, deterministic, and CPU-only, hook-based
assertions slot into any pipeline without GPU access or long
training runs, and they retire quietly once the handles are
removed.

2.8 The deprecated backward hook and API awareness

Hook APIs evolve, and reading their history makes you a safer user
of the current one. torch.nn.Module gained register_backward_hook
early; it fires when a module's forward creates a single autograd
node, but a module whose forward contains multiple nodes — an
nn.Linear's matmul plus bias, for instance — only lets the old hook
see part of the gradient flow, silently. The modern replacement,
register_full_backward_hook, runs a full backward pass through the
module's subgraph and hands the hook complete grad_input and
grad_output tuples. On this build (verified empirically, not
assumed): the old API still exists, and calling a module with an
old-style hook registered emits a FutureWarning — "Using a non-full
backward hook when the forward contains multiple autograd Nodes is
deprecated and will be removed in future versions. This hook will
be missing some grad_input. Please use register_full_backward_hook
to get the documented behavior." The warning fires at module call
time, not at registration — exactly the kind of detail that
surprises people reading production logs. This module demonstrates
the deprecated call and captures the warning deliberately, so a
reader recognizes it instead of filing a bug. The same awareness
extends to the neighbors this build offers: register_forward_hook
accepts prepend, with_kwargs and always_call;
register_full_backward_hook accepts prepend; tensor-level hooks
(.register_hook on a tensor) fire for that one tensor only; and
the full backward hook warns when the module's inputs never require
gradients. Choosing the right hook is part of the debugging skill.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0
  (validated on 2.15.0+cpu, a CUDA-unavailable build). Every hook
  API claim below was verified empirically on this exact build
  before being documented; the demos catch exceptions broadly
  enough to stay correct on CPU and GPU hosts alike (hooks are
  device-independent; no CUDA is assumed either way).
- register_forward_hook(fn): fn(module, input, output) — for an
  nn.Linear the input is a TUPLE of one tensor with shape (batch,
  in_features) and the output is a plain Tensor with shape (batch,
  out_features). Verified on this build.
- register_forward_pre_hook(fn): fn(module, input) fires BEFORE the
  module's forward, and the input it sees is identical (verified:
  torch.equal) to the input the forward hook sees afterwards.
- register_full_backward_hook(fn): fn(module, grad_input,
  grad_output) with BOTH arguments tuples; grad_output[0] has the
  module output's shape and, under a sum loss, equals ones;
  grad_input[0] matches autograd.grad wrt the input (verified
  allclose). If the module input does not require grad, grad_input
  contains None entries and torch emits a UserWarning ("Full
  backward hook is firing when gradients are computed with respect
  to module outputs since no inputs require gradients").
- register_backward_hook still EXISTS on this build but is
  deprecated: calling a hooked module emits the FutureWarning
  quoted verbatim in use case 2.8 (verified), firing at module
  call time, not at registration. New code uses
  register_full_backward_hook.
- Verified firing order for one module call followed by backward:
  forward_pre_hook -> module forward -> forward hook -> loss ->
  full backward hook. The forward computation itself happens
  between the pre-hook and the forward hook.
- handle.remove() is idempotent on this build: removing the same
  handle twice raises nothing (verified). A hook that raises
  propagates its exception out of the module call (verified), and a
  non-callable "hook" is accepted at registration but raises
  TypeError ("'int' object is not callable") when the module is
  called (verified).
- A backward hook never fires if backward is never called (verified
  counter 0 after a forward-only no_grad pass) and fires once per
  backward pass. Forward hooks fire regardless of grad mode,
  including under no_grad and on empty batches (verified: a
  (0, in) input flows through Linear + hooks with (0, in) -> (0,
  out) shapes and no error).
- All model weights and inputs in this module are drawn under the
  fixed SEED = 42 through local torch.Generator objects, so every
  statistic, count and verdict below is deterministic. The sandbox
  is headless: matplotlib uses the Agg backend; figures go to
  files and nothing is displayed.

SECTION 4 — SOURCE DATASETS

- No external dataset is used or claimed. All inputs are synthetic
  and self-generated (CC0 — no license restrictions): the
  three-layer MLP's weights drawn under SEED = 42 through a local
  torch.Generator, the fixed (batch, in_features) Gaussian inputs
  drawn the same way, the deterministic NaN poison written into one
  weight, and the twelve-layer deep stack with its extreme 1e20
  input. Every number the probes report is a deterministic
  function of these constants.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12).
- torch >= 2.0 — justified by the card itself: torch.nn.Module's
  hook registration APIs and torch.autograd are the subject.
- matplotlib >= 3.5 — the three-panel figure in Section D only.
- Standard library otherwise: warnings, dataclasses, pathlib,
  typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the MLP builder, the seeded input factory and the
  linear-layer index helper each exist exactly once; every demo and
  the solutions file reuse them through the core class.
- Dataclasses: HooksDebuggerLab and HooksDebuggerLabEdgeCases are
  dataclass types, trivially instantiable with their layer
  configuration.
- Single responsibility: Section A instruments, Section B
  demonstrates failure modes, Section C teaches, Section D draws,
  Section E drives.
- Fail fast with actionable messages: the constructor validates
  layer sizes and seed before any module is built; probe indices
  are range-checked with the visible layer count in the message.
- Reproducibility and hygiene: SEED = 42 fixes every weight and
  input; every demo removes its handles before returning, and the
  deep-stack and NaN probes run under no_grad so no graph is
  retained.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): capture_forward returns hook arity facts
  (input: tuple of length 1; output: plain Tensor) and a
  replay_equal of True; capture_pre_and_forward shows the pre-hook
  and forward hook seeing the identical input; capture_backward
  shows grad_output equal to ones under a sum loss and grad_input
  allclose to a manual autograd.grad; event_order returns the
  verified sequence pre_hook -> forward_hook -> (loss) ->
  backward_hook; remove_and_count shows firings stopping at removal
  and no error on the second remove; backward_needs_backward shows
  a forward-only pass leaving the backward counter at 0 and one
  firing after a real backward; probe_activation_stats returns a
  3-row statistics table matching a manual replay; find_first_nan
  reports the poisoned layer as the first NaN layer with growing
  NaN counts; deep_stack_probe returns 12 probed layers with the
  first non-finite layer; deprecated_backward_hook_demo captures
  the verbatim FutureWarning.
- Edge cases (Section B): each scenario returns a printable line —
  missing value (grad_input None + UserWarning), empty input
  (empty batch shapes captured, no error), wrong type (non-callable
  hook -> TypeError at call time), extreme value (deep stack's
  first non-finite layer), raising hook (ValueError propagates).
- ELI5 walkthrough: five "STEP k/5" lines narrate the microphone
  metaphor from building the network to finding the sick layer.
- Figure: figures/fig_card_118_hooks_debugging.png exists and is
  non-blank with three titled panels — (a) the hook firing order,
  (b) the per-layer activation statistics, (c) the NaN-locating
  story.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies they
  passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Capture prover: register a forward hook on one linear
layer of a fresh MLP, run one seeded input, and prove the captured
output is bit-for-bit identical to replaying the captured input
through that layer, and that the hook's input arrives as a 1-tuple
while its output arrives as a plain Tensor. Hint: torch.equal for
exactness; index into input with input[0]; remove the handle before
returning.

Exercise 2 — Grad prover: register a full backward hook and prove
its grad_output equals a manual autograd.grad computation (allclose)
while its grad_input equals autograd.grad with respect to the
input; then prove the firing order pre-hook -> forward hook ->
backward hook with an event counter. Hint: build a FRESH graph for
each manual comparison; append a label from inside every hook and
assert the resulting list's order.

Exercise 3 — Probe builder: build a NaN-finder that registers a
forward hook on every linear layer of an MLP and reports the first
layer whose output contains a NaN; poison two different layers and
assert the finder locates each one. Hint: torch.isnan(out).sum()
inside the hook; poison by writing float("nan") into one weight
under torch.no_grad().

SECTION 9 — HOW TO RUN

    python card_118_hooks_debugging_module.py

Saves figure figures/fig_card_118_hooks_debugging.png (Agg backend —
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
from typing import Dict, List, Optional, Sequence, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# Agg renders figures straight to files — this sandbox is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import torch
import torch.nn as nn

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # the single fixed seed: every weight and input uses it
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# The deep-stack demo: 12 Linear layers fed a 1e20 input, weights at
# scale 350 — deterministic growth that overflows float32 mid-stack.
DEEP_STACK_LAYERS = 12
DEEP_STACK_SCALE = 350.0
DEEP_STACK_INPUT = 1e20


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class HooksDebuggerLab:
    """
    The "microphone taping" lab: instruments a small MLP with forward
    and backward hooks and turns the recordings into debugging evidence.

    Attributes
    ----------
    layer_sizes : tuple of int
        Widths of the MLP: len(layer_sizes) - 1 linear layers with
        rectifiers between them (a 3-layer MLP by default).
    seed : int
        Fixes the MLP's weights and every probe input.
    """

    layer_sizes: Tuple[int, ...] = (4, 6, 5, 3)
    seed: int = SEED

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast, before any module exists."""
        if isinstance(self.layer_sizes, (str, bytes)) or not isinstance(
            self.layer_sizes, (list, tuple)
        ):
            raise TypeError(
                f"layer_sizes must be a list or tuple of ints, got "
                f"{type(self.layer_sizes).__name__}"
            )
        if len(self.layer_sizes) < 2:
            raise ValueError("layer_sizes needs at least two widths (in and out)")
        for size in self.layer_sizes:
            if isinstance(size, bool) or not isinstance(size, int):
                raise TypeError(f"layer widths must be int, got {type(size).__name__}")
            if size < 1:
                raise ValueError(f"layer widths must be >= 1, got {size}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError(f"seed must be int, got {type(self.seed).__name__}")

    # ------------------------------------------------------------------
    # Deterministic factories (DRY: every demo reuses these)
    # ------------------------------------------------------------------
    def build_mlp(self) -> nn.Sequential:
        """
        The instrumented 3-layer MLP with weights fixed by the lab seed.

        A local torch.Generator keeps initialization deterministic
        without touching the global RNG state, so building twice yields
        identical weights (asserted in the tests).
        """
        generator = torch.Generator(device="cpu").manual_seed(self.seed)
        layers: List[nn.Module] = []
        for i in range(len(self.layer_sizes) - 1):
            linear = nn.Linear(self.layer_sizes[i], self.layer_sizes[i + 1])
            with torch.no_grad():  # direct data writes bypass autograd cleanly
                linear.weight.copy_(
                    torch.randn(linear.weight.shape, generator=generator) * 0.5
                )
                linear.bias.copy_(
                    torch.randn(linear.bias.shape, generator=generator) * 0.5
                )
            layers.append(linear)
            if i < len(self.layer_sizes) - 2:
                layers.append(nn.ReLU())
        return nn.Sequential(*layers)

    def linear_indices(self, model: nn.Module) -> List[int]:
        """Positions of the nn.Linear modules inside the built Sequential."""
        return [i for i, m in enumerate(model) if isinstance(m, nn.Linear)]

    def make_input(self, batch: int = 3, offset: int = 1) -> torch.Tensor:
        """
        A deterministic (batch, in_features) Gaussian input.

        ``offset`` separates the input streams of different demos so a
        captured tensor from one probe is never accidentally identical
        to another's (deliberate, documented, deterministic).
        """
        if batch < 1:
            raise ValueError(f"batch must be >= 1, got {batch}")
        generator = torch.Generator(device="cpu").manual_seed(self.seed + offset)
        return torch.randn(batch, self.layer_sizes[0], generator=generator)

    # ------------------------------------------------------------------
    # Forward hooks: capture, arity, pre-hook
    # ------------------------------------------------------------------
    def capture_forward(self, layer_index: int = 0) -> Dict[str, object]:
        """
        Tape a forward microphone on one linear layer and verify it.

        Records the real hook contract on this build (input: a tuple of
        one tensor; output: a plain Tensor) and proves the captured
        output is bit-for-bit identical to replaying the captured input
        through the same layer.
        """
        model = self.build_mlp()
        x = self.make_input(3, offset=1)
        captured: Dict[str, object] = {}
        target = self.linear_indices(model)[layer_index]

        def recorder(module, inputs, output) -> None:
            captured["input"] = inputs
            captured["output"] = output

        handle = model[target].register_forward_hook(recorder)
        with torch.no_grad():  # a capture pass needs no autograd graph (card 31)
            model(x)
        handle.remove()

        with torch.no_grad():
            replay = model[target](captured["input"][0])  # type: ignore[index]
        return {
            "layer_index": layer_index,
            "hook_input_type": type(captured["input"]).__name__,  # tuple
            "hook_input_len": len(captured["input"]),  # type: ignore[arg-type]
            "hook_input_shape": tuple(captured["input"][0].shape),  # type: ignore[index]
            "hook_output_type": type(captured["output"]).__name__,  # Tensor
            "hook_output_shape": tuple(captured["output"].shape),  # type: ignore[index]
            "replay_equal": bool(
                torch.equal(replay, captured["output"])  # type: ignore[arg-type]
            ),
        }

    def capture_pre_and_forward(self) -> Dict[str, object]:
        """
        Tape a microphone before AND after the first layer.

        Verified on this build: the pre-hook fires before the module's
        forward, and the input it sees is identical (torch.equal) to the
        input the forward hook sees afterwards — nothing changed the
        tensor on its way in.
        """
        model = self.build_mlp()
        x = self.make_input(2, offset=2)
        seen: Dict[str, torch.Tensor] = {}
        h_pre = model[0].register_forward_pre_hook(lambda m, inputs: seen.update(pre=inputs[0]))
        h_fwd = model[0].register_forward_hook(lambda m, inputs, out: seen.update(post=inputs[0]))
        with torch.no_grad():
            model(x)
        h_pre.remove()
        h_fwd.remove()
        return {
            "pre_sees_input": bool(torch.equal(seen["pre"], x)),
            "both_see_same_input": bool(torch.equal(seen["pre"], seen["post"])),
            "input_shape": tuple(seen["pre"].shape),
        }

    # ------------------------------------------------------------------
    # Backward hooks
    # ------------------------------------------------------------------
    def capture_backward(self) -> Dict[str, object]:
        """
        Tape a backward microphone and verify it against autograd.grad.

        Two verifiable facts on this build, one per half of the hook
        signature: on the MLP's LAST linear layer grad_output equals
        ones under a sum loss (and allclose to a manual autograd.grad of
        out.sum() wrt out); on a standalone first layer grad_input
        matches autograd.grad with respect to the input.
        """
        model = self.build_mlp()

        # Half 1: the last layer's grad_output under a sum loss.
        captured: Dict[str, object] = {}
        last = self.linear_indices(model)[-1]
        handle = model[last].register_full_backward_hook(
            lambda m, gi, go: captured.update(grad_output=go[0], out_shape=go[0].shape)
        )
        x = self.make_input(2, offset=3)
        out = model(x)  # graph built here; backward hook fires on backward
        loss = out.sum()
        loss.backward()
        handle.remove()
        # Manual truth on a FRESH graph (a second forward would taint the first).
        x2 = self.make_input(2, offset=3)
        out2 = model(x2)
        manual_gout, = torch.autograd.grad(out2.sum(), out2)
        grad_output_ok = bool(
            torch.allclose(captured["grad_output"], manual_gout)  # type: ignore[arg-type]
            and torch.equal(captured["grad_output"], torch.ones_like(out2))  # type: ignore[arg-type]
        )

        # Half 2: a standalone layer's grad_input matches autograd.grad(input).
        standalone = model[self.linear_indices(model)[0]]  # fresh view, same weights
        captured_in: Dict[str, object] = {}
        h2 = standalone.register_full_backward_hook(
            lambda m, gi, go: captured_in.update(grad_input=gi[0])
        )
        x3 = self.make_input(2, offset=4)
        x3.requires_grad_(True)  # grad_input entries are None otherwise
        standalone(x3).sum().backward()
        h2.remove()
        x4 = self.make_input(2, offset=4)
        x4.requires_grad_(True)
        manual_gin, = torch.autograd.grad(standalone(x4).sum(), x4)
        grad_input_ok = bool(
            torch.allclose(captured_in["grad_input"], manual_gin)  # type: ignore[arg-type]
        )
        return {
            "grad_output_shape": tuple(captured["out_shape"]),  # type: ignore[index]
            "grad_output_is_ones_and_matches": grad_output_ok,
            "grad_input_shape": tuple(captured_in["grad_input"].shape),  # type: ignore[index]
            "grad_input_matches_autograd": grad_input_ok,
        }

    # ------------------------------------------------------------------
    # Ordering, removal, and the deprecated API
    # ------------------------------------------------------------------
    def event_order(self) -> List[str]:
        """
        The verified firing order: pre -> forward -> forward hook ->
        (loss) -> backward hook.

        The module's forward computation itself happens between the
        pre-hook and the forward hook; the backward hook fires only
        when backward() runs.
        """
        model = self.build_mlp()
        events: List[str] = []
        h_pre = model[0].register_forward_pre_hook(lambda m, i: events.append("pre_hook"))
        h_fwd = model[0].register_forward_hook(lambda m, i, o: events.append("forward_hook"))
        h_bwd = model[0].register_full_backward_hook(
            lambda m, gi, go: events.append("backward_hook")
        )
        x = self.make_input(2, offset=5)
        x.requires_grad_(True)
        events.append("before_forward")
        loss = model(x).sum()  # pre_hook fires, forward runs, forward_hook fires
        events.append("after_forward(loss)")
        loss.backward()  # backward_hook fires here, and only here
        events.append("after_backward")
        for h in (h_pre, h_fwd, h_bwd):
            h.remove()
        return events

    def remove_and_count(self) -> Dict[str, object]:
        """
        handle.remove() stops the counter; removing twice is harmless.

        Verified on this build: the second remove raises nothing — the
        operation is idempotent. Knowing this prevents a defensive try
        block from becoming a false bug report.
        """
        model = self.build_mlp()
        counter = {"n": 0}
        handle = model[0].register_forward_hook(
            lambda m, i, o: counter.__setitem__("n", counter["n"] + 1)
        )
        x = self.make_input(1, offset=6)
        with torch.no_grad():
            model(x)
            model(x)
        fired_while_attached = counter["n"]
        handle.remove()
        with torch.no_grad():
            model(x)
        fired_after_remove = counter["n"] - fired_while_attached
        second_remove = "no error (idempotent on this build)"
        try:
            handle.remove()
        except Exception as exc:  # broad: report whatever this build does
            second_remove = f"{type(exc).__name__}: {exc}"
        return {
            "fired_while_attached": fired_while_attached,
            "fired_after_remove": fired_after_remove,
            "second_remove": second_remove,
        }

    def backward_needs_backward(self) -> Dict[str, object]:
        """A backward hook never fires unless backward is actually called."""
        model = self.build_mlp()
        counter = {"n": 0}
        handle = model[0].register_full_backward_hook(
            lambda m, gi, go: counter.__setitem__("n", counter["n"] + 1)
        )
        with torch.no_grad():
            model(self.make_input(2, offset=7))  # forward only: no graph exists
        forward_only = counter["n"]
        x = self.make_input(2, offset=7)
        x.requires_grad_(True)
        model(x).sum().backward()
        after_backward = counter["n"]
        handle.remove()
        return {"forward_only": forward_only, "after_backward": after_backward}

    def deprecated_backward_hook_demo(self) -> Dict[str, object]:
        """
        The old register_backward_hook and its FutureWarning, verbatim.

        Verified on this build: the warning fires at module CALL time
        (not at registration), quoting the recommendation to use
        register_full_backward_hook.
        """
        model = self.build_mlp()
        fired = {"n": 0}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            handle = model[0].register_backward_hook(
                lambda m, gi, go: fired.__setitem__("n", fired["n"] + 1)
            )
            registered_quietly = not caught  # no warning at registration
            x = self.make_input(2, offset=8)
            x.requires_grad_(True)
            model(x).sum().backward()
            handle.remove()
        message = str(caught[0].message) if caught else "no warning emitted"
        return {
            "warning_type": caught[0].category.__name__ if caught else None,
            "message": message,
            "registered_quietly": bool(registered_quietly),
            "hook_fired": fired["n"],
            "recommends": "register_full_backward_hook"
            if "register_full_backward_hook" in message
            else "unexpected message",
        }

    # ------------------------------------------------------------------
    # The debugging workflows: statistics probe and NaN finder
    # ------------------------------------------------------------------
    def probe_activation_stats(self) -> Dict[str, object]:
        """
        Per-layer mean/std/max of the MLP's activations, verified.

        Registers one forward hook per linear layer (the "instrument
        panel"), collects the statistics, and then replays the network
        layer by layer manually to assert the panel reads reality.
        """
        model = self.build_mlp()
        x = self.make_input(3, offset=9)
        stats: Dict[int, Dict[str, float]] = {}
        handles = []
        for k, idx in enumerate(self.linear_indices(model)):

            def recorder(module, inputs, output, layer=k) -> None:
                stats[layer] = {
                    "mean": output.mean().item(),
                    "std": output.std().item(),
                    "max": output.max().item(),
                }

            handles.append(model[idx].register_forward_hook(recorder))
        with torch.no_grad():
            model(x)
        for h in handles:
            h.remove()

        # Manual replay: the same math, done by hand, one layer at a time.
        manual: Dict[int, Dict[str, float]] = {}
        with torch.no_grad():
            h = x
            for k, idx in enumerate(self.linear_indices(model)):
                h = model[idx](h)
                manual[k] = {
                    "mean": h.mean().item(),
                    "std": h.std().item(),
                    "max": h.max().item(),
                }
                if idx + 1 < len(model):  # apply the interleaved rectifier
                    h = model[idx + 1](h)
        matches = all(
            abs(stats[k][metric] - manual[k][metric]) < 1e-9
            for k in manual
            for metric in ("mean", "std", "max")
        )
        return {"stats": stats, "n_layers": len(stats), "manual_matches": matches}

    def find_first_nan(self, poison_layer: int = 1) -> Dict[str, object]:
        """
        The NaN-locating probe: which layer's activations turn NaN first.

        Writes one NaN into a chosen linear layer's weights (a
        deterministic poison), runs one batch through hooks on every
        linear layer, and reports the first layer whose output contains
        NaN — plus how the poison spreads through the layers after it.
        """
        model = self.build_mlp()
        lin_idx = self.linear_indices(model)
        if not 0 <= poison_layer < len(lin_idx):
            raise ValueError(
                f"poison_layer must be in [0, {len(lin_idx) - 1}], got {poison_layer}"
            )
        with torch.no_grad():
            poison = model[lin_idx[poison_layer]]
            poison.weight[0, 0] = float("nan")

        x = self.make_input(3, offset=10)
        nan_counts: Dict[int, int] = {}
        handles = []
        for k, idx in enumerate(lin_idx):

            def recorder(module, inputs, output, layer=k) -> None:
                nan_counts[layer] = int(torch.isnan(output).sum())

            handles.append(model[idx].register_forward_hook(recorder))
        with torch.no_grad():
            model(x)
        for h in handles:
            h.remove()
        first = next((k for k in sorted(nan_counts) if nan_counts[k] > 0), None)
        return {
            "first_nan_layer": first,
            "nan_counts": nan_counts,
            "poison_layer": poison_layer,
        }

    def deep_stack_probe(
        self, n_layers: int = DEEP_STACK_LAYERS, scale: float = DEEP_STACK_SCALE
    ) -> Dict[str, object]:
        """
        Hooks on every layer of a deep stack, fed an extreme input.

        The honest "hooks everywhere" demo: n_layers linear layers, a
        hook on each, and a 1e20 input. With weights at the demo scale
        the activations grow about a thousandfold per layer, so a
        deterministic first layer crosses float32's maximum — the probe
        reports it via the isfinite test.
        """
        if isinstance(n_layers, bool) or not isinstance(n_layers, int):
            raise TypeError(f"n_layers must be int, got {type(n_layers).__name__}")
        if n_layers < 2:
            raise ValueError(f"n_layers must be >= 2, got {n_layers}")
        generator = torch.Generator(device="cpu").manual_seed(self.seed)
        stack = nn.Sequential(*[nn.Linear(8, 8) for _ in range(n_layers)])
        with torch.no_grad():
            for m in stack:
                m.weight.copy_(torch.randn(m.weight.shape, generator=generator) * scale)
                m.bias.copy_(torch.randn(m.bias.shape, generator=generator) * scale)
        x = torch.full((2, 8), DEEP_STACK_INPUT)
        maxima: Dict[int, float] = {}
        finite: Dict[int, bool] = {}
        handles = []
        for k, m in enumerate(stack):

            def recorder(module, inputs, output, layer=k) -> None:
                maxima[layer] = output.abs().max().item()
                finite[layer] = bool(torch.isfinite(output).all())

            handles.append(m.register_forward_hook(recorder))
        with torch.no_grad():
            stack(x)
        for h in handles:
            h.remove()
        first_bad = next((k for k in sorted(finite) if not finite[k]), None)
        return {
            "n_layers": n_layers,
            "n_probed": len(maxima),
            "first_nonfinite_layer": first_bad,
            "finite_layers": sum(finite.values()),
        }


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class HooksDebuggerLabEdgeCases:
    """
    Demonstrates the canonical failure shapes of hook debugging —
    missing value, empty input, wrong type, extreme value — plus the
    raising hook, each catching its documented exception (or verified
    no-exception behavior) and returning a printable line: the demo
    shows the failure, it never *is* the failure.
    """

    lab: HooksDebuggerLab = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        """Default to a plainly configured lab when none is injected."""
        if self.lab is None:
            self.lab = HooksDebuggerLab()

    def scenario_missing_value(self) -> str:
        """
        Missing value: grad_input holds None when no input requires grad.

        Verified on this build: torch fills grad_input with None entries
        and emits a UserWarning ("Full backward hook is firing when
        gradients are computed with respect to module outputs since no
        inputs require gradients") — the hook still fires.
        """
        model = self.lab.build_mlp()
        seen: Dict[str, object] = {}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            handle = model[0].register_full_backward_hook(
                lambda m, gi, go: seen.update(entry=gi[0], grad_output=go[0].shape)
            )
            x = self.lab.make_input(2, offset=11)  # requires_grad stays False
            model(x).sum().backward()  # only the layer outputs needed grad
            handle.remove()
            warning = str(caught[0].message).strip() if caught else "none"
        return (
            "input without requires_grad -> grad_input[0] is "
            f"{seen['entry']} (missing value); caught UserWarning: "
            f"{warning[:70]}...; hook still saw grad_output "
            f"{tuple(seen['grad_output'])}"
        )

    def scenario_empty_input(self) -> str:
        """
        Empty input: an empty batch flows through layer and hook.

        Verified on this build: a (0, in_features) input produces a
        (0, out_features) output, the hook fires with those shapes,
        and nothing raises — an honest, useful edge for batch-size-0
        batches at the end of a dataset.
        """
        model = self.lab.build_mlp()
        seen: Dict[str, object] = {}
        handle = model[0].register_forward_hook(
            lambda m, i, o: seen.update(in_shape=tuple(i[0].shape), out_shape=tuple(o.shape))
        )
        with torch.no_grad():
            model(torch.empty(0, self.lab.layer_sizes[0]))
        handle.remove()
        return (
            f"empty batch -> hook fired with input {seen['in_shape']} -> "
            f"output {seen['out_shape']}, no error (verified on this build)"
        )

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: a non-callable "hook" blows up at CALL time.

        Verified on this build: register_forward_hook accepts a plain
        int without complaint — registration performs no type check —
        and the TypeError ("'int' object is not callable") fires when
        the module is next called.
        """
        model = self.lab.build_mlp()
        handle = model[0].register_forward_hook(42)  # type: ignore[arg-type]
        try:
            with torch.no_grad():
                model(self.lab.make_input(1, offset=12))
            outcome = "no error (unexpected)"
        except Exception as exc:
            outcome = f"caught {type(exc).__name__}: {exc}"
        finally:
            handle.remove()
        return f"non-callable hook registered silently; module call -> {outcome}"

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: hooks on every layer of a 12-layer deep stack.

        The verified story on this build: all 12 layers probed, the
        activations grow ~1000x per layer from the 1e20 input, and
        layer index 6 (the seventh of 12) is the first whose output
        leaves the finite range — found by the hook-based isfinite
        probe, not by a crash.
        """
        probe = self.lab.deep_stack_probe()
        return (
            f"12-layer stack fed 1e20: probed {probe['n_probed']} layers "
            f"(count asserted), first non-finite layer = "
            f"{probe['first_nonfinite_layer']} (0-based), "
            f"{probe['finite_layers']} of {probe['n_layers']} layers stayed finite"
        )

    def scenario_raising_hook(self) -> str:
        """
        A hook that raises propagates its exception out of the call.

        Verified on this build: the ValueError raised inside the hook
        surfaces directly from model(x) — hooks run inline in the
        module call, so their failures are the caller's failures.
        """
        model = self.lab.build_mlp()

        def bad_hook(module, inputs, output) -> None:
            raise ValueError("boom from inside the hook")

        handle = model[0].register_forward_hook(bad_hook)
        try:
            with torch.no_grad():
                model(self.lab.make_input(1, offset=13))
            outcome = "no error (unexpected)"
        except Exception as exc:
            outcome = f"caught {type(exc).__name__}: {exc}"
        finally:
            handle.remove()
        return outcome


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class HooksDebuggerLabELI5Walkthrough:
    """
    Narrates the microphone metaphor in five steps, in plain language,
    on the lab's tiny MLP: tape, listen, verify, listen backwards,
    find the sick layer.
    """

    def run(self) -> HooksDebuggerLab:
        """Walk through the five steps and return the lab for reuse."""
        lab = HooksDebuggerLab()

        print("STEP 1/5 — build the tiny 3-layer network (weights fixed by SEED)")
        model = lab.build_mlp()
        print(f"        layers: {[type(m).__name__ for m in model]}")

        print("STEP 2/5 — tape microphones around the first layer")
        pre_seen, post_seen = {}, {}
        h_pre = model[0].register_forward_pre_hook(lambda m, i: pre_seen.update(x=i[0]))
        h_fwd = model[0].register_forward_hook(lambda m, i, o: post_seen.update(x=i[0], y=o))
        with torch.no_grad():
            model(lab.make_input(2, offset=14))
        h_pre.remove()
        h_fwd.remove()
        print(f"        pre-hook heard input shape {tuple(pre_seen['x'].shape)}; "
              f"forward hook heard output shape {tuple(post_seen['y'].shape)}")

        print("STEP 3/5 — check the recording against reality")
        with torch.no_grad():
            replay = model[0](post_seen["x"])
        print(f"        replaying the captured input through the layer gives "
              f"bit-for-bit equal output: {torch.equal(replay, post_seen['y'])}")

        print("STEP 4/5 — tape a backward microphone and listen to gradients")
        events = lab.event_order()
        print(f"        event order: {events}")

        print("STEP 5/5 — use microphones to find the sick layer")
        probe = lab.find_first_nan(poison_layer=1)
        print(f"        NaN counts per linear layer: {probe['nan_counts']}")
        print(f"        the probe reports the FIRST NaN layer is index "
              f"{probe['first_nan_layer']} (poison was planted there)")
        return lab


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class HooksDebuggerLabVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, lab: HooksDebuggerLab, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the firing order, (b) the per-layer statistics,
        (c) the NaN-locating story.

        Returns the saved path so ``main()`` can assert the file exists.
        """
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)
        self._panel_order(axes[0], lab)
        self._panel_stats(axes[1], lab)
        self._panel_nan(axes[2], lab)
        fig.suptitle("Card 118 — Forward and backward hooks for debugging")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_118_hooks_debugging.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_order(self, ax, lab: HooksDebuggerLab) -> None:
        """Panel (a): the verified firing order as a flow diagram."""
        ax.set_title("(a) processing: verified hook firing order")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.axis("off")
        boxes = [
            (0.3, "pre-hook\n(register_\nforward_pre_hook)"),
            (2.25, "module\nforward"),
            (4.2, "forward hook\n(register_\nforward_hook)"),
            (6.15, "loss\ncomputed"),
            (8.1, "backward hook\n(register_full_\nbackward_hook)"),
        ]
        for x_center, label in boxes:
            box = FancyBboxPatch(
                (x_center, 2.6), 1.6, 1.6, boxstyle="round,pad=0.08",
                linewidth=1.5, edgecolor="#37474f", facecolor="#cfd8dc",
            )
            ax.add_patch(box)
            ax.text(x_center + 0.8, 3.4, label, ha="center", va="center", fontsize=7)
        for x_start in (1.9, 3.85, 5.8, 7.75):
            ax.annotate(
                "", xy=(x_start + 0.35, 3.4), xytext=(x_start, 3.4),
                arrowprops=dict(arrowstyle="->", linewidth=1.5, color="#455a64"),
            )
        ax.text(5.0, 5.5, "one model(x) call, then backward()",
                ha="center", fontsize=9, fontweight="bold")
        ax.text(5.0, 1.6, "the forward itself runs between the pre-hook and the\n"
                          "forward hook; the backward hook fires only on backward()",
                ha="center", fontsize=8, style="italic")

    def _panel_stats(self, ax, lab: HooksDebuggerLab) -> None:
        """Panel (b): the probe's per-layer activation statistics."""
        probe = lab.probe_activation_stats()
        stats = probe["stats"]  # type: ignore[index]
        layers = sorted(stats)  # type: ignore[arg-type]
        metrics = ("mean", "std", "max")
        width = 0.26
        colors = {"mean": "#1f77b4", "std": "#ff9800", "max": "#2e7d32"}
        for j, metric in enumerate(metrics):
            values = [stats[k][metric] for k in layers]  # type: ignore[index]
            positions = [k + (j - 1) * width for k in range(len(layers))]
            bars = ax.bar(positions, values, width=width,
                          color=colors[metric], label=metric)
            for bar, value in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                        f"{value:.2f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(range(len(layers)))
        ax.set_xticklabels([f"linear layer {k + 1}" for k in layers])
        ax.set_ylabel("activation statistic")
        ax.set_title("(b) outcome: per-layer probe table (verified vs manual)")
        ax.set_ylim(0, max(stats[k][m] for k in layers for m in metrics) * 1.25)  # type: ignore[index]
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16),
                  ncol=3, fontsize=8)

    def _panel_nan(self, ax, lab: HooksDebuggerLab) -> None:
        """Panel (c): the NaN-locating story — poison at layer 2 of 3."""
        probe = lab.find_first_nan(poison_layer=1)
        counts = probe["nan_counts"]  # type: ignore[index]
        layers = sorted(counts)  # type: ignore[arg-type]
        values = [counts[k] for k in layers]  # type: ignore[index]
        colors = ["#c62828" if counts[k] > 0 else "#90caf9" for k in layers]  # type: ignore[index]
        bars = ax.bar(range(len(layers)), values, color=colors)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{value} NaN", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(len(layers)))
        ax.set_xticklabels([f"linear layer {k + 1}" for k in layers])
        ax.set_ylabel("NaN count in the layer's output")
        ax.set_title("(c) outcome: the probe locates the poison")
        ax.set_ylim(0, max(values) * 1.3)
        ax.text(0.5, 0.92,
                f"first NaN layer: index {probe['first_nan_layer']} "  # type: ignore[index]
                f"(layer {probe['first_nan_layer'] + 1} of {len(layers)})",  # type: ignore[index]
                transform=ax.transAxes, ha="center", fontsize=9, fontweight="bold")
        ax.legend([bars[probe['first_nan_layer']]], ["poisoned layer found by the probe"],  # type: ignore[index]
                  loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8)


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
    lab = HooksDebuggerLab()

    section("SECTION A — HAPPY PATH: tape microphones and verify them")
    capture = lab.capture_forward(layer_index=0)
    print(f"forward hook contract : input is a {capture['hook_input_type']} of "
          f"length {capture['hook_input_len']} shape {capture['hook_input_shape']}")
    print(f"                       output is a plain {capture['hook_output_type']} "
          f"shape {capture['hook_output_shape']}")
    print(f"replay is bit-for-bit equal: {capture['replay_equal']}")
    pre = lab.capture_pre_and_forward()
    print(f"pre-hook sees the input first: {pre['pre_sees_input']}; "
          f"both hooks see the same tensor: {pre['both_see_same_input']}")
    back = lab.capture_backward()
    print(f"backward hook grad_output shape {back['grad_output_shape']}: "
          f"equals ones and manual autograd.grad -> "
          f"{back['grad_output_is_ones_and_matches']}")
    print(f"backward hook grad_input shape {back['grad_input_shape']}: "
          f"matches autograd.grad wrt the input -> "
          f"{back['grad_input_matches_autograd']}")
    print(f"event order  : {lab.event_order()}")
    removed = lab.remove_and_count()
    print(f"hook fired {removed['fired_while_attached']}x attached, "
          f"{removed['fired_after_remove']}x after remove; "
          f"second remove -> {removed['second_remove']}")
    nb = lab.backward_needs_backward()
    print(f"backward hook firings: forward-only pass -> {nb['forward_only']}, "
          f"after a real backward -> {nb['after_backward']}")
    dep = lab.deprecated_backward_hook_demo()
    print(f"register_backward_hook -> {dep['warning_type']} at module call: "
          f"{dep['message'][:70]}...")
    print(f"   registered quietly: {dep['registered_quietly']}; hook fired "
          f"{dep['hook_fired']}x; recommends {dep['recommends']}")

    section("SECTION A2 — THE DEBUGGING WORKFLOWS")
    probe = lab.probe_activation_stats()
    for k in sorted(probe["stats"]):  # type: ignore[index]
        s = probe["stats"][k]  # type: ignore[index]
        print(f"linear layer {k + 1}: mean={s['mean']:+.4f} std={s['std']:.4f} "
              f"max={s['max']:+.4f}")
    print(f"stats table has {probe['n_layers']} rows; matches manual replay: "
          f"{probe['manual_matches']}")
    nan_probe = lab.find_first_nan(poison_layer=1)
    print(f"NaN counts per linear layer: {nan_probe['nan_counts']}")
    print(f"first NaN layer (poison planted at 1): {nan_probe['first_nan_layer']}")
    deep = lab.deep_stack_probe()
    print(f"deep stack: {deep['n_probed']} of {deep['n_layers']} layers probed; "
          f"first non-finite layer: {deep['first_nonfinite_layer']}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = HooksDebuggerLabEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[raising hook  ] {edges.scenario_raising_hook()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = HooksDebuggerLabELI5Walkthrough().run()
    assert walked is lab or walked.layer_sizes == lab.layer_sizes

    section("SECTION D — VISUALIZATION")
    fig_path = HooksDebuggerLabVisualizer().plot(lab)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only — every value asserted was verified on
    # this build with margin, so the checks stay stable on CPU and GPU hosts.
    assert capture["hook_input_type"] == "tuple" and capture["hook_input_len"] == 1
    assert capture["hook_output_type"] == "Tensor"
    assert capture["hook_input_shape"] == (3, 4) and capture["hook_output_shape"] == (3, 6)
    assert capture["replay_equal"] is True, "capture must equal the manual replay"
    assert pre["pre_sees_input"] and pre["both_see_same_input"]
    assert back["grad_output_is_ones_and_matches"] is True
    assert back["grad_input_matches_autograd"] is True
    assert back["grad_output_shape"] == (2, 3) and back["grad_input_shape"] == (2, 4)
    assert lab.event_order() == [
        "before_forward", "pre_hook", "forward_hook",
        "after_forward(loss)", "backward_hook", "after_backward",
    ]
    assert removed["fired_while_attached"] == 2 and removed["fired_after_remove"] == 0
    assert "no error" in str(removed["second_remove"]), "second remove must be safe here"
    assert nb["forward_only"] == 0 and nb["after_backward"] == 1
    assert dep["warning_type"] == "FutureWarning"
    assert "register_full_backward_hook" in dep["message"]
    assert dep["registered_quietly"] is True and dep["hook_fired"] == 1
    assert probe["n_layers"] == 3 and probe["manual_matches"] is True
    assert nan_probe["first_nan_layer"] == 1 and nan_probe["nan_counts"][0] == 0
    assert nan_probe["nan_counts"][1] > 0 and nan_probe["nan_counts"][2] > 0
    assert deep["n_probed"] == deep["n_layers"] == 12
    assert deep["first_nonfinite_layer"] == 6, "verified first overflow layer"
    assert deep["finite_layers"] == 6
    assert edges.scenario_missing_value().startswith("input without requires_grad")
    assert "None" in edges.scenario_missing_value()
    assert "UserWarning" in edges.scenario_missing_value()
    assert "(0, 4)" in edges.scenario_empty_input()
    assert "no error" in edges.scenario_empty_input()
    assert "caught TypeError: 'int' object is not callable" in edges.scenario_wrong_type()
    assert "first non-finite layer = 6" in edges.scenario_extreme_value()
    assert edges.scenario_raising_hook() == "caught ValueError: boom from inside the hook"
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing or empty"
    print("ALL SELF-CHECKS PASSED — card 118 verified")


if __name__ == "__main__":
    main()
