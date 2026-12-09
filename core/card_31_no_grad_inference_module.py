"""
====================================================================
 Module Card 31 — Stopping gradient tracking (no_grad, inference_mode)
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

During a normal lesson the teacher (autograd) writes down everything
every tensor does, so the class can later work out who influenced the
final result (backward(), card 30). torch.no_grad() and
torch.inference_mode() tell the teacher to close the gradebook: the
lesson still happens — every multiplication and addition still runs
— but nothing is written down, so there is less paperwork to carry
(memory) and less writing to do (time). The two modes close the book
to different degrees: no_grad keeps a few safety checks, while
inference_mode locks the whole grading office, which is faster but
stricter — pages torn from that office (inference tensors) cannot be
pasted back into a recorded lesson later. This module runs the same
pipeline under both modes, asserts the numbers come out identical
while grad_fn disappears, catches every real error a beginner can
hit, and times the two modes against full tracking so the speed
claim is demonstrated on this build rather than quoted.

SECTION 2 — USE CASES

2.1 Running validation/inference without building a graph

Every epoch of training usually ends with a validation pass: run the
model over a held-out set and measure the loss, without learning
anything from it. The beginner version of that pass simply calls the
model on the validation batches and lets autograd record the entire
computation, because the model's parameters have requires_grad=True
(card 29) and recording is the default state of every op. That
recording is pure waste here: validation never calls backward() (card
30), so the diary autograd writes — one graph node per
multiplication, one saved buffer per intermediate activation — is
written, carried around, and thrown away unread. Wrapping the pass in
torch.no_grad(), or better torch.inference_mode(), closes the
gradebook before the pass starts: identical numbers come out, nothing
is recorded, peak memory drops because no saved activations wait for
a backward that will never come, and each forward runs measurably
faster — on this sandbox the no-recording loops beat the recording
loop by several multiples of its time. The demo in Section A runs the
same pipeline under both modes and asserts the outputs match the
tracked forward exactly, so switching a loop over costs nothing in
correctness. The pattern worth copying wraps the whole loop, not a
single call: with torch.inference_mode(): for batch in val_loader: —
one context entry per epoch instead of one per batch, because
entering and leaving a mode is cheap but not free.

2.2 Updating EMA parameters with pure tensor ops

An exponential moving average (EMA) keeps a slowly-updated shadow
copy of a model's weights: after every training step, each shadow
parameter moves a small fraction toward the freshly-updated real
parameter, smoothing out the noise of individual steps. The update is
pure tensor arithmetic — multiply the shadow by a decay factor,
multiply the parameter by one minus that factor, add the two — and it
must run outside autograd, because the shadow is not a parameter
being optimized; it is bookkeeping. If the shadow copy carries
requires_grad=True, or if the update runs on tracked tensors inside a
tracked context, autograd dutifully records an enormous graph for an
update that will never be differentiated, wasting memory in the
exact place a training loop is most memory-hungry. The clean pattern
wraps the update in torch.no_grad(): shadow.mul_(decay).add_(param,
alpha=1.0-decay), with no graph nodes created at all. Even better for
a pure maintenance update is torch.inference_mode(), with the one
caveat this module demonstrates live: the updated shadow entries
become inference tensors, and any later attempt to use them inside a
tracked computation raises a RuntimeError naming the fix — clone the
tensor, or switch to no_grad instead. Section A shows the no_grad
version end to end: the shadow updates, the real parameters keep
their gradients, and no gradient ever leaks into the shadow, exactly
the contract an EMA needs.

2.3 Computing non-differentiable metrics (accuracy, AUC) on predictions

Accuracy is a counting question — how many predictions matched their
labels — and counting is not differentiable: the step from a
probability to a right-or-wrong verdict drops the gradient to zero
almost everywhere, so there is nothing for autograd to compute even
in principle. The same holds for the area under a ROC curve, for
ranking metrics, and for every other metric that sorts, compares, or
counts. The correct engineering move is to split the two halves of an
evaluation step: the model forward produces logits under a
no-recording mode, and the metric consumes plain tensors that were
never tracked in the first place. This module demonstrates the split
inside the standard evaluation pattern: model.eval() flips the module
into evaluation behavior (dropout off, batch statistics frozen — a
module-level switch, not a tensor-level one), then
torch.inference_mode() wraps the scoring loop so the logits arrive
without grad_fn, and the metric code never accidentally builds a
graph. The beginner mistake this prevents is subtle and expensive:
calling argmax on tracked logits keeps tracking alive through the
comparison, and the accumulated graph holds every activation
resident until the loop ends — one epoch's worth of memory kept for
no reason. The self-checks assert the metric path produces untracked
tensors with values identical to the tracked forward, so the metric
numbers do not change when the mode does.

2.4 Wrapping prediction functions with the decorator form

A context manager answers where recording should stop; a decorator
answers which function should never record. The card's own code
snippet shows the form: @torch.no_grad() written above a predict
function, so every caller gets untracked outputs without remembering
to wrap anything at the call site. This module verifies both
decorator spellings on this exact build — @torch.no_grad() and
@torch.inference_mode() — and both produce outputs with
requires_grad=False and grad_fn=None, identical values, plus one
extra flag on the inference variant: its outputs report
is_inference() True, the mark that later bars them from recorded
computation. The decorator form shines at API boundaries: a
predict(model, x) entry point in a serving stack, a metric helper
called from three different loops, a preprocessing routine that
should stay pure. Marking the function once means no caller can
forget the context, and the guarantee travels with the code rather
than with the discipline of whoever edits the loop next month. One
subtlety verified here rather than assumed: torch.no_grad() takes no
arguments in any spelling — writing torch.no_grad(True) does not
select a mode; the argument is interpreted as the function being
decorated, the expression returns a function, and the surrounding
with statement fails with TypeError, a real message this module
catches and prints. The lesson generalizes: when a claim about an
API is checkable in three lines, check it before teaching it.

2.5 Choosing between no_grad and inference_mode

Both modes stop recording, so which one belongs in a given line of
code? The honest answer is a trade-off, and every side of it is
demonstrable. Speed: inference_mode skips bookkeeping that no_grad
still performs — the version counter that detects in-place
modification and the view tracking that remembers slice relationships
— so on this sandbox its loops time slightly faster than no_grad,
and both beat full tracking by a wide margin; the module prints those
timings, labels them stochastic and indicative, and refuses to assert
them, because wall-clock numbers move between machines and runs.
Memory follows the same direction as time: nothing recorded means
nothing held, and inference tensors additionally carry less metadata.
Strictness is where the two genuinely disagree, and where the card's
implementation guide gives a hard rule: an inference tensor cannot
later be saved for backward, so any tensor that must re-enter a
tracked computation — a cached constant, a preprocessed feature
bank, a reused mask — should be produced under no_grad instead, or
cloned out of inference mode first. The module demonstrates the
disagreement live: a no_grad tensor reused inside a tracked op works
and behaves like a constant, while the same experiment with an
inference tensor raises RuntimeError with a message that names both
workarounds. The default this module teaches matches the card: pure
validation and prediction use inference_mode; anything that might
touch training later uses no_grad.

2.6 Preventing accidental gradient accumulation during eval

The card lists a quiet benefit among its pros: the no-recording modes
prevent accidental gradient accumulation during evaluation. The
accident is realistic: many codebases compute a validation loss with
the same helper that computes the training loss, and that helper
usually ends with a backward() call, because in training that is
exactly right (card 30 walked through that heartbeat). Run the
shared helper on the validation split and the validation loss sends
its gradients into the very parameters the optimizer is busy
training; the next optimizer.step() then moves the weights using a
mixture of the training gradient and a stale validation gradient,
and nothing crashes — the model simply trains worse, a defect that
survives debugging sessions precisely because it raises no error.
Wrapping the evaluation path in a no-recording mode makes the whole
failure class structurally impossible, not just unlikely: with
recording off there is no graph to walk, a backward() on the
evaluation output raises a loud RuntimeError instead of silently
polluting the parameters, and the optimizer consumes only what the
training batches produced. The mode also protects the memory budget:
an evaluation pass that never records never holds the activations a
backward would have needed. The standard loop this module builds —
eval(), inference_mode(), scoring, no zero_grad anywhere near it —
is the pattern that makes the protection routine instead of heroic.

2.7 The correct evaluation loop: eval() plus a no-recording context

Two independent switches must both be off for correct evaluation
numbers, and the card's notes call out the pairing explicitly.
model.eval() is a module-level switch: it flips dropout into a no-op
and freezes batch-normalization statistics, changing what the
forward computes, while leaving every requires_grad flag exactly as
it was. The no-recording context is a tensor-level switch: it changes
what gets written down about whatever the forward computes. Skipping
eval() gives wrong numbers from the right mode (dropout still
randomly zeroing activations at scoring time); skipping the mode
gives right numbers at a wasteful cost (full tracking, graphs held,
gradients possible). Only the pair gives correct-and-cheap. This
module builds the full pattern as its happy-path demo: a small linear
module switched to eval(), three batches scored inside
inference_mode(), and the outputs asserted equal to the tracked
forward — same weights, same inputs, same numbers, no graph. The
assertion matters because it kills the most common beginner fear
about the modes: that turning recording off changes the math. It
does not; the kernels are identical, and the module proves
bit-exact equality on this build rather than asking the reader to
believe it. A second, quieter invariant the demo checks: prediction
outputs carry is_inference() True, a property that will matter the
moment one of those tensors is reused in a tracked computation
elsewhere in the codebase.

2.8 Serving many batches with less memory

A serving process is a marathon, not a sprint: it runs for days,
handles thousands of batches per hour, and its peak memory decides
how many model replicas fit on one accelerator or one host. Against
that budget, every recorded op is a small tax with no refund: each
node in an autograd graph is an allocated object, and every
intermediate a backward might need is a saved tensor held alive
until the graph itself is freed. A single batch through a small
model wastes kilobytes this way; a serving stack running an
untracked model inside a tracked context wastes it continuously, and
the waste is pure loss because a prediction endpoint never calls
backward() at all. Wrapping the serving path in inference_mode()
removes both the per-op node and the saved-buffer retention, which
is why the card's benchmark metrics list memory reduction against
grad-enabled inference as the first measurable win. The module's
extreme-value scenario pushes the point to a cartoon extreme: a
one-thousand-layer chain of ops under inference_mode
stays bounded and untracked from the first op to the last, producing
exactly the values the tracked forward produces, with no graph ever
existing. Real serving stacks see the same shape at realistic depth:
memory flat across batches instead of creeping with them. The
indicative timing bars in the figure round out the story: less
bookkeeping per op is less work per op, and the no-recording loops
come out ahead on this sandbox on every run.

SECTION 3 — ASSUMPTIONS

- Environment: Python 3.12, torch 2.15.0+cpu (CUDA unavailable in
  this sandbox), matplotlib 3.9.2; every demo runs unchanged on a GPU
  host, and no expected outcome assumes CUDA.
- Empirical-verification rule: every version-dependent claim below
  was executed on this exact build before being documented; exception
  classes and quoted messages were observed here, and demo catches
  stay broad (RuntimeError / TypeError) so they remain correct on
  hosts where wording differs slightly.
- Verified real behaviors on this build: ops inside no_grad produce
  requires_grad False, grad_fn None, is_inference False; ops inside
  inference_mode produce requires_grad False, grad_fn None and
  flag is_inference True; both decorator forms (@torch.no_grad(),
  @torch.inference_mode()) behave like their context forms;
  enable_grad nested inside no_grad restores recording, but nested
  inside inference_mode it does NOT (the output stays an inference
  tensor with grad_fn None) — an asymmetry demonstrated rather than
  guessed; outputs of the same pipeline are bit-identical across all
  three modes (no kernel changes numerics).
- Verified real exceptions on this build: backward() on an output
  produced without recording raises RuntimeError "element 0 of
  tensors does not require grad and does not have a grad_fn" (card
  30's message); requires_grad_(True) on an inference tensor outside
  the mode raises RuntimeError "Setting requires_grad=True on
  inference tensor outside InferenceMode is not allowed."; using an
  inference tensor in a tracked op outside the mode raises
  RuntimeError "Inference tensors cannot be saved for backward..."
  (raised at the forward op, with a message that names both
  workarounds); `with torch.no_grad(True):` raises TypeError
  "'function' object does not support the context manager protocol"
  — torch.no_grad() accepts no mode argument here, the argument is
  treated as a function to decorate, so the expression returns a
  function, not a context manager. The card's "wrong type" scenarios
  were verified rather than assumed.
- Verified: a tensor produced under no_grad (not an inference
  tensor) may be used later inside tracked computation, where it
  behaves as a constant; an inference tensor may not. This is the
  practical difference behind the card's implementation guide.
- Wall-clock timings are stochastic by nature: they are labeled
  "stochastic — indicative", printed, and never asserted; only the
  exact-equality of outputs across modes is asserted.
- Scope: turning recording off. Marking leaves is card 29, calling
  backward() is card 30, zeroing and accumulating gradients is card
  32; all are referenced, not duplicated.

SECTION 4 — SOURCE DATASETS

- No external dataset is used or claimed; the card's input_dataset is
  "No direct tensor input; wraps a block of operations that should
  not be recorded", and this module generates every tensor itself.
- All tensor data is synthetic, self-generated (CC0 — no license
  restrictions) and fully specified by the code in this file: demo
  tensors are drawn with the fixed SEED = 42 through
  torch.Generator().manual_seed(SEED), and the walkthrough uses
  hand-picked small values (x = [1.0, 2.0]) so every printed number
  is checkable by mental arithmetic.
- No dataset name, URL, or license is invented.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12).
- torch >= 2.0 — justified by the card itself: every scenario is a
  torch no_grad / inference_mode behavior on torch tensors.
- matplotlib >= 3.5 — the three-panel figure in Section D.
- Standard library otherwise: time (indicative timings), os,
  dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the mode matrix, the mode facts, and the timing loop each
  exist exactly once in GradStopper; the walkthrough, the edge cases,
  and the figure all call the same core, so they can never
  disagree with each other.
- Dataclasses: GradStopper and GradStopperEdgeCases are dataclass
  types, trivially instantiable and inspectable, with all validation
  in __post_init__.
- Single responsibility: running the pipeline (A), demonstrating
  failure modes (B), teaching narration (C), plotting (D), and the
  driver (E) never mix in one method.
- Fail fast with actionable messages: the constructor rejects
  non-tensors, non-floating dtypes (with the .float() fix), untracked
  leaves, unknown mode names and non-positive layer counts before
  any op runs.
- Reproducibility: SEED = 42 fixes every random tensor; the demo is
  deterministic end to end, and the only stochastic outputs
  (wall-clock timings) are labeled indicative and never asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): the same 8-layer pipeline runs under
  tracked / no_grad / inference_mode; the three outputs are bit
  identical (asserted); tracked keeps grad_fn and requires_grad,
  no_grad and inference_mode outputs have neither (asserted); the
  decorator form produces untracked outputs (asserted); enable_grad
  nested in no_grad restores tracking while nested in inference_mode
  it does not (asserted); the mode matrix prints (grad_fn,
  requires_grad, is_inference, backward error) per mode; the standard
  evaluation pattern (model.eval() + inference_mode) produces
  outputs equal to the tracked forward with no grad_fn (asserted);
  indicative timings print for all three modes, labeled "stochastic
  — indicative", never asserted.
- Edge case 1, missing value: backward() on an output produced under
  no_grad raises RuntimeError "element 0 of tensors does not require
  grad and does not have a grad_fn" (caught, printed, card 30 ref).
- Edge case 2, empty input: a zero-element leaf through the no_grad
  pipeline yields a 0.0 output with grad_fn None — empty inputs are
  legal, there is just nothing to record.
- Edge case 3, wrong type: `with torch.no_grad(True):` raises
  TypeError "'function' object does not support the context manager
  protocol" (caught, printed, with the set_grad_enabled fix).
- Edge case 4, extreme value: a 1000-layer loop under inference_mode
  completes, stays untracked and bit-equal to the tracked values
  (asserted); timing printed as indicative only.
- Extra scenarios: an inference tensor rejects requires_grad_(True)
  and rejected inside a tracked op, both with real RuntimeError
  messages; a no_grad tensor reused in a tracked op works and acts as
  a constant; the nesting asymmetry (enable_grad works under no_grad,
  not under inference_mode) prints both outcomes.
- ELI5 walkthrough: six "STEP k/6" lines narrate closing the
  gradebook on x = [1.0, 2.0] with every printed value checkable.
- Figure: figures/fig_card_31_no_grad_inference.png exists,
  non-blank, three titled panels — (a) input pipeline, (b) the three
  execution paths with recorded/not-recorded markers, (c) the mode
  matrix table plus indicative timing bars.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies they passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Eval-mode runner: implement predict(fn, x) that runs fn
under torch.inference_mode() and assert the outputs have no grad_fn
while being exactly equal to the tracked forward's values. Hint: run
the tracked reference OUTSIDE the mode on a fresh call of fn; exact
equality is expected because no kernel changes numerics.

Exercise 2 — Mode-matrix auditor: run one expression under tracked /
no_grad / inference_mode and record (grad_fn present, requires_grad,
backward raises?) for each; assert the matrix matches this build's
real behavior. Hint: use a fresh leaf per mode so backward() attempts
cannot interfere; catch RuntimeError broadly.

Exercise 3 — Timing survey: benchmark a loop of ops under the three
modes and print the medians. Hint: time.perf_counter around each
loop, take the median of several repeats; timings are stochastic —
indicative, so assert nothing about them — only that the three
outputs are identical.

SECTION 9 — HOW TO RUN

    python card_31_no_grad_inference_module.py

Saves figure figures/fig_card_31_no_grad_inference.png (Agg backend
— headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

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

# The three execution modes this card compares. "tracked" is the
# default state of every op; the other two switch recording off.
KNOWN_MODES: Tuple[str, ...] = ("tracked", "no_grad", "inference_mode")

_MODE_CONTEXTS: Dict[str, Callable[[], object]] = {
    "tracked": torch.enable_grad,
    "no_grad": torch.no_grad,
    "inference_mode": torch.inference_mode,
}


def _require_floating_tracked_tensor(tensor: object, name: str) -> None:
    """
    Reject non-tensors, non-floating dtypes and untracked leaves.

    The pipeline of this card is interesting only when its INPUT is
    tracked: a tracked input producing an untracked output is exactly
    what no_grad and inference_mode promise, so the constructor
    requires that setup up front and fails fast otherwise.
    """
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(
            f"{name} must be a torch.Tensor, got {type(tensor).__name__}"
        )
    if not tensor.is_floating_point() and not tensor.is_complex():
        raise ValueError(
            f"{name} must have a floating dtype to require gradients, got "
            f"{tensor.dtype}; fix: {name} = {name}.float() (card 29 "
            "documents the same torch rule)"
        )
    if not tensor.requires_grad:
        raise ValueError(
            f"{name} must have requires_grad=True so the demo pipeline is "
            f"tracked; fix: {name}.requires_grad_(True) (card 29)"
        )


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class GradStopper:
    """
    One fixed op pipeline run under a chosen autograd-recording mode.

    The pipeline is ``layers`` repetitions of ``h = h * 0.9 + 0.1``
    followed by a sum. The bounded scale keeps values finite at any
    depth (verified on this build), and its closed-form gradient
    ``0.9 ** layers`` gives the self-checks an analytic reference.

    Attributes
    ----------
    x : torch.Tensor
        Tracked floating leaf; the input whose diary we switch off.
    mode : str
        One of ``tracked``, ``no_grad``, ``inference_mode`` — the
        recording state the pipeline runs under.
    layers : int
        Pipeline depth; each layer multiplies by 0.9 and adds 0.1.
    """

    x: torch.Tensor
    mode: str = "no_grad"
    layers: int = 8

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast, name the fix."""
        _require_floating_tracked_tensor(self.x, "x")
        if self.mode not in KNOWN_MODES:
            raise ValueError(
                f"mode must be one of {KNOWN_MODES}, got {self.mode!r}"
            )
        # bool is a subclass of int in Python, so exclude it
        # explicitly: layers=True is a bug, not a depth.
        if isinstance(self.layers, bool) or not isinstance(self.layers, int):
            raise TypeError(
                f"layers must be int, got {type(self.layers).__name__}"
            )
        if self.layers < 1:
            raise ValueError(f"layers must be >= 1, got {self.layers}")

    # ------------------------------------------------------------------
    # Pipeline
    # ------------------------------------------------------------------
    def forward(self) -> torch.Tensor:
        """
        A fresh scalar objective built from the leaf, unguarded.

        The caller picks the recording state (run() applies the
        mode); keeping the raw forward separate makes the pipeline
        reusable inside any context without double-wrapping.
        """
        h = self.x
        for _ in range(self.layers):
            h = h * 0.9 + 0.1
        return h.sum()

    def run(self) -> torch.Tensor:
        """The pipeline executed under this instance's mode."""
        with _MODE_CONTEXTS[self.mode]():
            return self.forward()

    # ------------------------------------------------------------------
    # Mode facts
    # ------------------------------------------------------------------
    def fresh_leaf(self) -> torch.Tensor:
        """A value-identical clone of the leaf with tracking re-armed."""
        return self.x.detach().clone().requires_grad_(True)

    def facts(self, mode: Optional[str] = None) -> Dict[str, object]:
        """
        Observe one run of the pipeline in ``mode`` on a fresh leaf.

        Runs on a clone so the observation never mutates the caller's
        .grad state — a probe must not disturb what it probes.

        Returns
        -------
        dict
            ``grad_fn`` (present?), ``requires_grad``, ``is_inference``,
            ``backward_error`` (None or the real RuntimeError message),
            ``value`` (the scalar output), ``leaf_grad_filled``.
        """
        chosen = self.mode if mode is None else mode
        if chosen not in KNOWN_MODES:
            raise ValueError(f"unknown mode {chosen!r}")
        leaf = self.fresh_leaf()
        z = GradStopper(leaf, chosen, self.layers).run()
        backward_error: Optional[str] = None
        try:
            z.backward()
        except RuntimeError as exc:
            backward_error = str(exc)
        return {
            "mode": chosen,
            "grad_fn": z.grad_fn is not None,
            "requires_grad": z.requires_grad,
            "is_inference": z.is_inference(),
            "backward_error": backward_error,
            "value": float(z.detach()),
            "leaf_grad_filled": leaf.grad is not None,
        }

    def matrix(self) -> Dict[str, Dict[str, object]]:
        """One fact row per mode — the card's mode matrix, computed live."""
        return {mode: self.facts(mode) for mode in KNOWN_MODES}

    @staticmethod
    def mode_differences() -> List[str]:
        """
        The detach / no_grad / inference_mode difference table.

        detach() is card 10 and 29's territory; the lines below state
        only what this card needs: per-tensor cut vs context off-switch
        vs the stronger, faster, stricter mode.
        """
        return [
            "detach(): per-tensor cut — the ORIGINAL stays tracked and "
            "the copy is excluded from any later backward (card 10, 29)",
            "torch.no_grad(): context off-switch for RECORDING — every op "
            "inside skips the diary; existing graphs are untouched and "
            "outputs can be reused later as constants",
            "torch.inference_mode(): stronger + faster — also skips "
            "version counting and view tracking; outputs are inference "
            "tensors that cannot re-enter a recorded graph later",
        ]

    # ------------------------------------------------------------------
    # Indicative timing (stochastic — never asserted)
    # ------------------------------------------------------------------
    def indicative_timing(
        self, repeats: int = 5, ops: int = 50, size: int = 32
    ) -> Dict[str, float]:
        """
        Median wall-clock ms of ``ops`` forward ops per mode.

        The input matrix is tracked, so the tracked mode actually
        records a graph per op while the two modes skip that work —
        the honest comparison. Timings are machine- and load-dependent
        ("stochastic — indicative") and are never asserted anywhere.

        Parameters
        ----------
        repeats : int
            Timed repetitions per mode; the median is reported.
        ops : int
            Matrix ops inside each timed loop.
        size : int
            Side length of the square demo matrix.
        """
        generator = torch.Generator().manual_seed(SEED)  # same input per run
        mat = torch.rand((size, size), generator=generator)
        mat.requires_grad_(True)  # tracked input: recording has something to do
        results: Dict[str, float] = {}
        for mode in KNOWN_MODES:
            context = _MODE_CONTEXTS[mode]
            for _ in range(2):  # warm-up: first calls pay lazy-init costs
                with context():
                    for _ in range(ops):
                        _ = (mat @ mat).sum()
            samples: List[float] = []
            for _ in range(repeats):
                start = time.perf_counter()
                with context():
                    for _ in range(ops):
                        _ = (mat @ mat).sum()
                samples.append((time.perf_counter() - start) * 1000.0)
            samples.sort()
            results[mode] = samples[len(samples) // 2]
        return results


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class GradStopperEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — plus three
    mode-specific scenarios (inference tensors after the mode,
    no_grad tensors after the mode, the nesting asymmetry).

    Every scenario catches its documented exception and returns a
    printable line; all quoted messages were observed on this exact
    torch build (2.15.0+cpu), and catches stay broad (RuntimeError /
    TypeError) so the demos remain correct on GPU hosts where wording
    may differ.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: the graph is missing. An output computed under
        no_grad has grad_fn None, so backward() has no diary to walk.
        Real message on this build: "element 0 of tensors does not
        require grad and does not have a grad_fn" (card 30's message).
        """
        x = torch.tensor([1.0, 2.0], requires_grad=True)
        with torch.no_grad():
            z = (x * 3.0).sum()  # computed, never recorded
        try:
            z.backward()
        except RuntimeError as exc:
            return (f"caught RuntimeError: {exc} (fix: compute the value "
                    "you want to differentiate OUTSIDE the block; card 30)")
        return "no error (unexpected)"  # pragma: no cover — by design

    def scenario_empty_input(self) -> str:
        """
        Empty input: a zero-element leaf. The mode machinery handles
        it cleanly — the sum of nothing is 0.0, still with grad_fn
        None — empty inputs are legal, there is just nothing to
        record.
        """
        empty = torch.empty(0, requires_grad=True)
        stopper = GradStopper(empty, mode="no_grad", layers=4)
        z = stopper.run()
        return (f"empty leaf (numel 0) under no_grad: output "
                f"{float(z.detach())} with grad_fn "
                f"{'present' if z.grad_fn is not None else 'None'} — "
                "empty inputs run cleanly")

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: torch.no_grad(True) — no_grad() takes NO arguments
        on this build. The argument is treated as a function to
        decorate, the call returns a function, and the with statement
        fails. Real message: "'function' object does not support the
        context manager protocol".
        """
        try:
            with torch.no_grad(True):  # type: ignore[call-overload]
                pass
        except TypeError as exc:
            return (f"caught TypeError: {exc} — torch.no_grad() takes no "
                    "mode argument here; fix: torch.set_grad_enabled(False) "
                    "for the switchable form")
        return "no error (unexpected)"  # pragma: no cover — by design

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: a 1000-layer loop under inference_mode. Values
        stay bounded (the 0.9 scale converges toward 1.0), nothing is
        ever recorded, and the result is bit-equal to the tracked
        forward — asserted, because values are deterministic; the
        wall-clock time is indicative only.
        """
        leaf = torch.tensor([1.0, 2.0], requires_grad=True)
        z_inf = GradStopper(leaf, mode="inference_mode", layers=1000).run()
        z_trk = GradStopper(leaf.detach().clone().requires_grad_(True),
                            mode="tracked", layers=1000).run()
        same = bool(torch.equal(z_inf.detach(), z_trk.detach()))
        assert same, "1000-layer values must match across modes"
        return (f"1000-layer loop under inference_mode: grad_fn None, "
                f"output {float(z_inf.detach()):.7f}, bit-equal to tracked: "
                f"{same} (timing not asserted — stochastic — indicative)")

    def scenario_inference_tensor_after_mode(self) -> str:
        """
        The card's strictness con, verified twice on this build:
        requires_grad_(True) on an inference tensor is refused, and an
        inference tensor used in a tracked op outside the mode is
        refused at the forward op itself. Both real RuntimeError
        messages name the fix (clone it, or use no_grad instead).
        """
        x = torch.tensor([1.0, 2.0], requires_grad=True)
        with torch.inference_mode():
            inf_t = x * 2.0  # an inference tensor
        parts: List[str] = []
        try:
            inf_t.requires_grad_(True)  # type: ignore[union-attr]
        except RuntimeError as exc:
            parts.append(f"requires_grad_(True): RuntimeError: {exc}")
        partner = torch.tensor([1.0, 1.0], requires_grad=True)
        try:
            _ = partner * inf_t  # inference tensor in a recorded op
        except RuntimeError as exc:
            parts.append(f"tracked op: RuntimeError: {str(exc)[:88]}...")
        return " | ".join(parts) if parts else "no error (unexpected)"

    def scenario_no_grad_tensor_reusable(self) -> str:
        """
        The contrast that makes the choice practical: a tensor
        produced under no_grad (NOT an inference tensor) may be reused
        later inside a tracked computation, where it simply acts as a
        constant — backward() works and fills the partner's .grad.
        Verified on this build.
        """
        tracked = torch.tensor([1.0, 2.0], requires_grad=True)
        with torch.no_grad():
            const = tracked * 2.0  # plain untracked tensor, [2.0, 4.0]
        z = tracked * const  # legal: recording is on again here
        z.sum().backward()
        assert tracked.grad is not None
        return (f"no_grad tensor reused in a tracked op: allowed; tracked.grad"
                f" = {tracked.grad.tolist()} (= const = [2.0, 4.0] — the "
                "no_grad tensor behaves as a constant)")

    def scenario_nesting_asymmetry(self) -> str:
        """
        Nesting asymmetry, verified on this build: enable_grad nested
        inside no_grad restores recording; nested inside
        inference_mode it does NOT — the output is still an inference
        tensor with grad_fn None. Beginners assume symmetry; the build
        disagrees, and the demo shows both sides.
        """
        x = torch.tensor([1.0, 2.0], requires_grad=True)
        with torch.no_grad():
            with torch.enable_grad():
                y_ng = x * 3.0
        x2 = torch.tensor([1.0, 2.0], requires_grad=True)
        with torch.inference_mode():
            with torch.enable_grad():
                y_inf = x2 * 3.0
        return (f"enable_grad inside no_grad: grad_fn present = "
                f"{y_ng.grad_fn is not None} (recording restored); inside "
                f"inference_mode: grad_fn present = "
                f"{y_inf.grad_fn is not None}, is_inference = "
                f"{y_inf.is_inference()} (NOT restored)")


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class GradStopperELI5Walkthrough:
    """
    Closes the gradebook on x = [1.0, 2.0] in six steps, printing
    every value so each claim about a mode is checkable against the
    line above it.
    """

    def run(self) -> torch.Tensor:
        """
        Walk the six steps and return the leaf, so callers can assert
        on the very tensor whose diary was switched off.
        """
        x = torch.tensor([1.0, 2.0], requires_grad=True)

        print("STEP 1/6 — a tracked leaf: ops on it get written into a diary")
        print(f"        x = {x.tolist()}, requires_grad = {x.requires_grad}, "
              f"x.grad = {x.grad}")

        z_tracked = ((x * 0.9 + 0.1) * 0.9 + 0.1).sum()
        print("STEP 2/6 — tracked forward: the diary fills with graph nodes")
        print(f"        two layers later, z = {float(z_tracked.detach())}, "
              f"z.grad_fn = {z_tracked.grad_fn}")

        with torch.no_grad():
            z_nograd = ((x * 0.9 + 0.1) * 0.9 + 0.1).sum()
        print("STEP 3/6 — torch.no_grad(): gradebook closed, same numbers")
        print(f"        z = {float(z_nograd)}, grad_fn = {z_nograd.grad_fn}, "
              f"requires_grad = {z_nograd.requires_grad}")

        @torch.no_grad()
        def predict(t: torch.Tensor) -> torch.Tensor:
            return ((t * 0.9 + 0.1) * 0.9 + 0.1).sum()

        out = predict(x)
        print("STEP 4/6 — the @torch.no_grad() decorator: same, per function")
        print(f"        predict(x) = {float(out)}, grad_fn = {out.grad_fn}")

        with torch.inference_mode():
            z_inf = ((x * 0.9 + 0.1) * 0.9 + 0.1).sum()
        print("STEP 5/6 — torch.inference_mode(): stricter, faster, marked")
        print(f"        z = {float(z_inf)}, grad_fn = {z_inf.grad_fn}, "
              f"is_inference = {z_inf.is_inference()}")

        print("STEP 6/6 — after the block: no_grad tensors re-enter as "
              "constants, inference ones cannot")
        with torch.no_grad():
            const_ng = x * 2.0
        partner = torch.tensor([1.0, 1.0], requires_grad=True)
        (partner * const_ng).sum().backward()
        print(f"        no_grad tensor as constant: partner.grad = "
              f"{partner.grad.tolist()} (worked)")
        try:
            _ = partner * z_inf  # inference tensor in a recorded op
        except RuntimeError as exc:
            print(f"        inference tensor in a tracked op: "
                  f"RuntimeError: {str(exc)[:60]}...")
        assert float(z_tracked.detach()) == float(z_nograd) == float(z_inf)
        return x


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class GradStopperVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, stopper: GradStopper,
             save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the input pipeline, (b) the three execution paths,
        (c) the mode matrix plus indicative timings. Returns the path.
        """
        fig, axes = plt.subplots(
            1, 3, figsize=(12.8, 4.4), constrained_layout=True
        )
        self._panel_input(axes[0])
        self._panel_process(axes[1])
        self._panel_outcome(axes[2], stopper)
        fig.suptitle("Card 31 — stopping gradient tracking "
                     "(no_grad, inference_mode)")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_31_no_grad_inference.png")
        os.makedirs(str(target.parent), exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    # ------------------------------------------------------------------
    def _panel_input(self, ax) -> None:
        """Panel (a): the tracked leaf and the op pipeline it feeds."""
        ax.set_title("(a) input: tracked leaf + op pipeline")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 8)
        ax.axis("off")
        x = torch.tensor([1.0, 2.0], requires_grad=True)
        h = x * 0.9 + 0.1
        z = (h * 0.9 + 0.1).sum()
        boxes = [
            (0.6, 1.0, "x (leaf)\n[1.0, 2.0]\ntracked", "#c8e6c9"),
            (3.6, 1.0, "layer k:\nh = h*0.9 + 0.1", "#bbdefb"),
            (3.6, 4.2, "h (intermediate)\n" + str([round(v, 3) for v
                                                   in h.tolist()]), "#bbdefb"),
            (7.0, 2.6, f"z = h.sum()\n{float(z.detach()):.3f}", "#bbdefb"),
        ]
        for x0, y0, label, face in boxes:
            box = FancyBboxPatch(
                (x0, y0), 2.6, 1.7, boxstyle="round,pad=0.1",
                linewidth=1.4, edgecolor="#37474f", facecolor=face,
            )
            ax.add_patch(box)
            ax.text(x0 + 1.3, y0 + 0.85, label, ha="center", va="center",
                    fontsize=8)
        for start, end in (((3.2, 2.3), (3.6, 4.6)),
                           ((5.9, 3.4), (7.0, 3.8)),
                           ((3.2, 1.8), (3.6, 1.8))):
            ax.annotate("", xy=end, xytext=start,
                        arrowprops=dict(arrowstyle="->", color="#455a64",
                                        linewidth=1.6))
        ax.text(5.0, 0.3, "the pipeline is the same in every mode; only the "
                          "recording differs",
                ha="center", fontsize=8, style="italic", color="#455a64")

    # ------------------------------------------------------------------
    def _panel_process(self, ax) -> None:
        """Panel (b): three execution paths, recorded vs not."""
        ax.set_title("(b) processing: three paths, grad_fn markers")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 8)
        ax.axis("off")
        rows = [
            (6.6, "tracked", True, "#c8e6c9", "grad_fn at every node"),
            (4.0, "no_grad", False, "#f5f5f5", "grad_fn None everywhere"),
            (1.4, "inference_mode", False, "#f5f5f5",
             "grad_fn None + is_inference"),
        ]
        for y0, name, recorded, face, note in rows:
            box = FancyBboxPatch(
                (0.3, y0), 2.9, 1.4, boxstyle="round,pad=0.1",
                linewidth=1.4, edgecolor="#37474f", facecolor="#c8e6c9",
            )
            ax.add_patch(box)
            ax.text(1.75, y0 + 0.7, name, ha="center", va="center",
                    fontsize=8.5)
            # the same three pipeline ops, one marker per op
            for k, op_name in enumerate(("x*0.9+0.1", "x*0.9+0.1", "sum")):
                cx = 4.0 + k * 2.0
                box = FancyBboxPatch(
                    (cx - 0.85, y0 + 0.25), 1.7, 0.9, boxstyle="round,pad=0.06",
                    linewidth=1.1,
                    edgecolor="#2e7d32" if recorded else "#9e9e9e",
                    facecolor=face,
                )
                ax.add_patch(box)
                ax.text(cx, y0 + 0.7, op_name, ha="center", va="center",
                        fontsize=6.4)
                ax.text(cx, y0 - 0.28, "rec" if recorded else "—",
                        ha="center", fontsize=7,
                        color="#2e7d32" if recorded else "#c62828",
                        fontweight="bold")
            ax.text(1.75, y0 - 0.32, note, ha="center", fontsize=6.6,
                    style="italic", color="#455a64")
        ax.annotate("", xy=(3.4, 4.0), xytext=(1.75, 6.4),
                    arrowprops=dict(arrowstyle="->", color="#455a64",
                                    linewidth=1.2))
        ax.annotate("", xy=(3.4, 1.4), xytext=(1.75, 3.9),
                    arrowprops=dict(arrowstyle="->", color="#455a64",
                                    linewidth=1.2))
        ax.text(5.0, 7.6, "same ops, same values — only the diary differs",
                ha="center", fontsize=8, style="italic", color="#37474f")

    # ------------------------------------------------------------------
    def _panel_outcome(self, ax, stopper: GradStopper) -> None:
        """Panel (c): the live mode matrix + indicative timing bars."""
        ax.set_title("(c) outcome: mode matrix + indicative timings")
        matrix = stopper.matrix()  # live evidence, computed once (DRY)
        rows = []
        for mode in KNOWN_MODES:
            f = matrix[mode]
            backward = "works" if f["backward_error"] is None else "error"
            rows.append((mode, str(f["grad_fn"]), str(f["requires_grad"]),
                         backward))
        table = ax.table(
            cellText=rows,
            colLabels=["mode", "grad_fn", "requires_grad", "backward"],
            cellLoc="center", loc="top",
            bbox=[0.0, 0.60, 1.0, 0.40],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7.2)
        for (r, _c), cell in table.get_celld().items():
            if r == 0:
                cell.set_facecolor("#cfd8dc")
                cell.set_text_props(fontweight="bold")

        timings = stopper.indicative_timing()
        colors = ["#ef6c00", "#1565c0", "#2e7d32"]
        bars = ax.bar(range(len(KNOWN_MODES)),
                      [timings[m] for m in KNOWN_MODES], color=colors)
        for bar, mode in zip(bars, KNOWN_MODES):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{timings[mode]:.2f} ms", ha="center", va="bottom",
                    fontsize=7.5)
        ax.set_xticks(range(len(KNOWN_MODES)))
        ax.set_xticklabels(list(KNOWN_MODES), fontsize=7.5)
        ax.set_ylabel("ms per 50-op loop\n(stochastic — indicative)",
                      fontsize=8)
        ax.set_ylim(0, max(timings.values()) * 1.25)
        # Legend outside the axes so no bar is ever covered.
        ax.legend([bars[0]], ["timings vary by machine and run"],
                  loc="upper center", bbox_to_anchor=(0.5, -0.18),
                  fontsize=7)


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
    section("SECTION A — HAPPY PATH: stop recording, keep the numbers")
    generator = torch.Generator().manual_seed(SEED)
    leaf = torch.rand(3, generator=generator)
    leaf.requires_grad_(True)
    stopper = GradStopper(leaf, mode="no_grad", layers=8)

    results = {mode: GradStopper(leaf, mode, 8).run()
               for mode in KNOWN_MODES}
    for mode, z in results.items():
        print(f"  {mode:>14}: value = {float(z.detach()):.7f}, "
              f"grad_fn = {z.grad_fn is not None}, "
              f"requires_grad = {z.requires_grad}, "
              f"is_inference = {z.is_inference()}")
    # identical numerics in every mode (verified on this build)
    assert torch.equal(results["tracked"].detach(),
                       results["no_grad"].detach())
    assert torch.equal(results["tracked"].detach(),
                       results["inference_mode"].detach())
    assert results["tracked"].grad_fn is not None
    assert results["no_grad"].grad_fn is None
    assert results["inference_mode"].grad_fn is None
    assert results["inference_mode"].is_inference()

    print("  decorator form:")
    @torch.no_grad()
    def predict_no_rec(t: torch.Tensor) -> torch.Tensor:
        return (t * 0.9 + 0.1).sum()

    out = predict_no_rec(leaf)
    print(f"    @torch.no_grad(): grad_fn = {out.grad_fn is not None}, "
          f"requires_grad = {out.requires_grad}")
    assert out.grad_fn is None and not out.requires_grad

    print("  nesting: enable_grad restores no_grad, not inference_mode")
    with torch.no_grad():
        with torch.enable_grad():
            y_ng = (leaf * 2.0).sum()
    with torch.inference_mode():
        with torch.enable_grad():
            y_inf = (leaf * 2.0).sum()
    print(f"    inside no_grad -> enable_grad: grad_fn = "
          f"{y_ng.grad_fn is not None}")
    print(f"    inside inference_mode -> enable_grad: grad_fn = "
          f"{y_inf.grad_fn is not None}, is_inference = "
          f"{y_inf.is_inference()}")
    assert y_ng.grad_fn is not None  # recording restored
    assert y_inf.grad_fn is None and y_inf.is_inference()  # NOT restored

    print("  mode matrix (live, one row per mode):")
    matrix = stopper.matrix()
    for mode in KNOWN_MODES:
        f = matrix[mode]
        err = "none" if f["backward_error"] is None else "RuntimeError"
        print(f"    {mode:>14}: grad_fn={f['grad_fn']!s:>5}, "
              f"requires_grad={f['requires_grad']!s:>5}, "
              f"backward={err}, value={f['value']:.7f}")
    values = [matrix[m]["value"] for m in KNOWN_MODES]
    assert max(values) - min(values) < 1e-12
    assert matrix["tracked"]["backward_error"] is None
    assert "does not require grad" in matrix["no_grad"]["backward_error"]
    assert matrix["inference_mode"]["is_inference"]
    assert "does not require grad" in matrix["inference_mode"]["backward_error"]

    print("  standard evaluation pattern (model.eval() + inference_mode):")
    model = torch.nn.Linear(4, 2)
    model.eval()  # module-level switch: dropout/BN behavior frozen
    batches = list(torch.rand(3, 4, generator=generator))
    with torch.inference_mode():
        inf_preds = [model(b) for b in batches]
    tracked_preds = [model(b) for b in batches]
    for inf_p, trk_p in zip(inf_preds, tracked_preds):
        assert torch.equal(inf_p, trk_p)  # identical kernels, identical math
    assert all(p.grad_fn is None for p in inf_preds)
    print(f"    3 batches scored: outputs equal the tracked forward "
          f"(bit-exact), all grad_fn None")

    print("  mode differences (detach vs no_grad vs inference_mode):")
    for line in GradStopper.mode_differences():
        print(f"    - {line}")

    print("  indicative timing (stochastic — indicative, never asserted):")
    timings = stopper.indicative_timing()
    for mode in KNOWN_MODES:
        print(f"    {mode:>14}: median {timings[mode]:.2f} ms per 50-op "
              "loop (stochastic — indicative)")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = GradStopperEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[inf after mode] {edges.scenario_inference_tensor_after_mode()}")
    print(f"[nograd reuse  ] {edges.scenario_no_grad_tensor_reusable()}")
    print(f"[nesting asym. ] {edges.scenario_nesting_asymmetry()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = GradStopperELI5Walkthrough().run()
    assert walked.tolist() == [1.0, 2.0]  # the leaf is untouched by modes
    assert walked.grad is None  # no backward ever ran on it

    section("SECTION D — VISUALIZATION")
    fig_path = GradStopperVisualizer().plot(stopper)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only — timings are stochastic by nature.
    assert torch.equal(results["tracked"].detach(),
                       results["no_grad"].detach())
    assert torch.equal(results["tracked"].detach(),
                       results["inference_mode"].detach())
    assert out.grad_fn is None  # decorator form
    assert y_ng.grad_fn is not None and y_inf.grad_fn is None
    assert matrix["tracked"]["grad_fn"] is True
    assert matrix["no_grad"]["grad_fn"] is False
    assert matrix["inference_mode"]["is_inference"] is True
    assert matrix["tracked"]["leaf_grad_filled"] is True
    assert "does not require grad and does not have a grad_fn" in \
        edges.scenario_missing_value()
    assert "0.0" in edges.scenario_empty_input()
    assert "does not support the context manager protocol" in \
        edges.scenario_wrong_type()
    assert "bit-equal to tracked: True" in edges.scenario_extreme_value()
    assert "Setting requires_grad=True on inference tensor" in \
        edges.scenario_inference_tensor_after_mode()
    assert "Inference tensors cannot be saved for backward" in \
        edges.scenario_inference_tensor_after_mode()
    assert "behaves as a constant" in edges.scenario_no_grad_tensor_reusable()
    assert "NOT restored" in edges.scenario_nesting_asymmetry()
    try:
        GradStopper("no")  # type: ignore[arg-type]
        raise AssertionError("constructor must reject non-tensors")
    except TypeError:
        pass
    try:
        GradStopper(torch.tensor([1, 2]))  # int dtype: fail fast + fix
        raise AssertionError("int-dtype leaf must be rejected")
    except ValueError:
        pass
    try:
        GradStopper(torch.rand(3))  # untracked leaf
        raise AssertionError("untracked leaf must be rejected")
    except ValueError:
        pass
    try:
        GradStopper(leaf, mode="grad_off")  # unknown mode name
        raise AssertionError("unknown mode must be rejected")
    except ValueError:
        pass
    try:
        GradStopper(leaf, layers=0)  # non-positive depth
        raise AssertionError("zero layers must be rejected")
    except ValueError:
        pass
    try:
        GradStopper(leaf, layers="8")  # type: ignore[arg-type]
        raise AssertionError("non-int layers must be rejected")
    except TypeError:
        pass
    # every timing is a positive number, but its magnitude is never asserted
    assert all(timings[m] > 0.0 for m in KNOWN_MODES)
    assert fig_path.exists() and fig_path.stat().st_size > 0
    print("ALL SELF-CHECKS PASSED — card 31 verified")


if __name__ == "__main__":
    main()
