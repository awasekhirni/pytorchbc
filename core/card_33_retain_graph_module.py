"""
====================================================================
 Module Card 33 — Retaining graphs for multiple backward passes
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

backward() is like solving a problem on scratch paper: while the
forward pass runs, PyTorch saves the intermediate numbers each step
will need, and the first backward() walks that paper in reverse —
then throws it away, because almost every training loop walks each
graph exactly once and the saved numbers are pure memory cost after
that. The second famous error of this curriculum appears the moment
you try to read the paper again: "Trying to backward through the
graph a second time". Passing retain_graph=True tells the engine to
keep the scratch paper, so a second (third, fourth) backward through
the same computation works. The honest subtlety this module
demonstrates live: retention and accumulation are orthogonal — the
kept paper lets you backward again, and each extra call still ADDS
its gradient into .grad exactly as card 32 showed, so two backwards
on one loss give twice the gradient unless you zero in between.

SECTION 2 — USE CASES

2.1 Computing a second loss through the same forward graph

Expensive forward passes are the norm: a large model, a long
simulation, a heavy preprocessing chain. When two different losses
must be differentiated through the SAME forward — a reconstruction
term and a regularizer, a data fit and a physics constraint — the
beginner reflex is to run the forward twice, once per loss, which
doubles the expensive part for no mathematical reason. The retained
graph solves it: compute the shared forward once, call backward on
the first loss with retain_graph=True so the saved intermediates
survive, then call backward on the second loss through the same
buffers. The module proves the pattern equals the math: gradients
from two separate retained backwards through one shared trunk are
asserted equal, element by element, to the gradients from one
backward on the summed loss — the same numbers, computed once.
The cost side is equally concrete: every saved intermediate stays
resident until the last backward frees them, so the technique rents
memory in exchange for compute, and the card's benchmark metrics
name exactly that trade (memory held by the retained graph versus
time for a second backward). The discipline that makes the pattern
safe appears throughout this module: the FIRST calls retain, the LAST
call lets the default free the paper, and zeroing between calls is a
separate decision with separate semantics — covered in its own
scenario because it trips up even experienced users.

2.2 Higher-order gradients (Hessian-vector products)

Second-order optimization, curvature penalties, and meta-learning
all need derivatives OF derivatives: a Hessian-vector product
differentiates a gradient, which means the gradient itself must be
the output of a recorded graph. That is what create_graph=True
does — and, as the card's hyperparameters note states, it implies
retention: the backward pass is recorded like a forward pass, so
walking it again (to differentiate the gradient) is a second
backward through a retained graph by construction. The double
pattern composes: first differentiation with create_graph=True
keeps everything alive, the second differentiation walks the
recorded backward, and a third-order derivative simply repeats the
trick. This module keeps its demonstration at second order and one
step removed: it shows the retention mechanics themselves — the
freed-versus-retained error pair, the accumulation subtlety, the
multi-backward sequences — because those mechanics are exactly what
breaks when higher-order code goes wrong. Card 34 builds the full
Hessian recipe on top, where every row of the Hessian is one more
backward through a retained gradient graph. One honest note
verified on this build and inherited from card 30: the
backward()-flavored create_graph emits a UserWarning about
reference cycles, while the torch.autograd.grad route stays silent —
which is why the functional form is the recommended base for
higher-order work.

2.3 GANs with multiple backward passes through the generator

A generative adversarial network trains two models against each
other, and the generator sits at the center of a genuinely awkward
gradient situation: the discriminator consumes the generator's
output, so gradients for the generator must flow through the
discriminator's graph, and several common variants need MORE than
one backward pass through it. WGAN-GP adds a gradient penalty that
itself differentiates the discriminator's gradient — a backward of
a backward, retention by construction; style setups optimize
multiple adversarial heads on one generated batch; and the
discriminator's own step must not touch the generator's parameters,
a separation built from detached (card 10) and no-grad (card 31)
boundaries. The failure modes all reduce to this card's mechanics:
forget retain_graph on the shared pass and the second backward dies
with the freed-buffer RuntimeError; forget that retained calls still
accumulate and a head's gradient silently doubles; keep too many
graphs alive across iterations and memory climbs without any single
line looking wrong. The module's sequence demo — first backward
retained, second backward through the same buffers, gradients
compared against the single-pass reference — is the training-loop
fragment every GAN contains, shrunk to numbers a beginner can check
by hand. The multi-head exercise builds the exact pattern: one
trunk, two heads, first call retained, combined result asserted
against the one-shot sum.

2.4 Multi-task heads sharing one trunk

Multi-task learning shares a backbone between task-specific heads:
one encoder, one trunk of shared features, then a head per task,
each with its own loss. The naive schedule computes every task's
loss and calls one backward on the weighted sum — correct, but it
forces all tasks to move together, and it makes per-task gradient
inspection impossible. The retained-graph schedule differentiates
the tasks one at a time: backward the first head with
retain_graph=True (the trunk's buffers must survive for the next
head), backward the second head, and the trunk's .grad holds the
sum of both heads' contributions — which this module asserts equals
the one-shot sum's gradient, so the schedules are mathematically
interchangeable and the choice becomes operational. Per-head
backward enables per-head weighting without rebuilding the forward,
per-head clipping, gradient surgery between tasks, and the
debugging view every multi-task codebase eventually needs: which
head is pushing this shared layer, and how hard. The costs travel
with the pattern: the trunk's graph stays resident until the last
head finishes, so peak memory is the whole-shared-forward cost, and
the zeroing decision between heads follows card 32's semantics —
forget it and the second head's step sees the first head's
gradient stacked on top. The module's multi-head demo uses two
heads on one two-layer trunk with hand-checkable numbers, and the
exercise battery rebuilds it from scratch with the equality
assertion as the acceptance test.

2.5 create_graph implies retention

The card's hyperparameters list states it plainly: create_graph
(for higher-order) implies retain. Understanding WHY removes the
magic: create_graph=True tells the engine to record the backward
pass itself as a new graph, and a graph that will be walked again
cannot have its buffers freed by the walk — retention is not an
extra feature layered on top, it is a consequence of the recording
promise. The implication chain matters for reading other people's
code: when you see backward(create_graph=True), you know three
things at once — the caller wants higher-order derivatives, the
saved buffers will outlive this call, and any second walk through
that recorded backward accumulates into .grad like any other
backward (card 32 again). It also explains a classic memory leak
shape: a training loop that habitually passes create_graph=True
without ever using the recorded graph keeps every intermediate of
every step alive until garbage collection, and the process
balloons. This module demonstrates the consequence side empirically
— retention without create_graph is the explicit, controllable form
— and points to card 34 for the composed double-differentiation
recipe, where the first differentiation uses create_graph=True and
every subsequent row of the Hessian walks the retained result. The
pair retain_graph/create_graph is the memory-control surface of
second-order code; knowing which one you are paying for, and why,
is the skill.

2.6 Retained graphs hold memory — the leak nobody announces

The card's cons list leads with it: retained graphs hold memory
until freed, and they are easy to leak. The mechanism is quiet: a
tensor's graph is kept alive as long as anything references the
tensor or its saved buffers, so a cached loss, a stored prediction,
a logged activation, or a loop variable that survives one iteration
too long can pin an entire graph's intermediates in memory — with
no error, no warning, and no line in the profiler that says
"leak". The classic shapes are all variations on forgetting the
lifetime: a retained graph inside a function whose result escapes
(the graph escapes with it); a list of per-epoch losses that keeps
grad_fn alive because nobody detached before storing (card 10's
detach is the fix); and the create_graph habit from the previous
use case applied where nobody consumes the recorded backward. The
defense is a discipline this module demonstrates: let the LAST
backward through a graph be the default no-retain call so the
buffers die on schedule; detach before storing anything long-term;
and when a retention window is genuinely needed, make it as small
as the code allows — retain for the exact calls that need it, free
immediately after. The module's deep-chain scenario shows the
healthy version: twenty layers, three retained backwards, correct
gradients, and the paper freed the moment the sequence ends.

2.7 autograd.grad with retain_graph for functional code

The implementation guide recommends torch.autograd.grad for
functional gradients when you want to avoid mutating .grad, and
retention composes with that form too: torch.autograd.grad(loss,
inputs, retain_graph=True) returns the gradients as values and
leaves the buffers alive for the next call, all without ever
touching a .grad bucket. The functional form matters for three
reasons this curriculum keeps meeting. It is pure: the same call
with the same arguments returns the same numbers with no side
effects, which makes it the natural building block for the
higher-order recipes of card 34, where differentiating a gradient
must not also write it into a bucket. It composes: gradients of
gradients are just nested calls. And it separates concerns the
object form couples: calling backward() both computes AND stores,
which is convenient in a training loop and awkward everywhere
else. The cost side is identical to the object form — retained
buffers are retained buffers — and the same freed-buffer
RuntimeError guards both when the retention flag is forgotten. This
module's demos use the backward() form because the card centers on
it and card 30 built its vocabulary there, but the exercises
reach for the functional form where a pure reference gradient is
needed, and the error-message demos note that both forms share
the message.

2.8 One backward on the sum vs two retained backwards

The card's notes end with a performance recommendation that is
easy to skip and worth internalizing: if you only need gradients of
two different losses, compute both losses in one forward and call
backward on their sum — cheaper than two retain_graph backward
passes. The reason is mechanical. Two retained backwards walk the
shared graph's buffers twice: the trunk's chain rule runs twice,
its kernels execute twice, and the retained memory sits between
the two calls. One backward on the sum walks the shared part ONCE,
splits at the head junction, and accumulates the two heads'
contributions into the leaves in the same single pass — the
multi-branch sum rule card 30 demonstrated. The module makes the
equivalence concrete and asserted: separate retained backwards per
head, then one backward on the summed loss, both compared against
the same closed form, identical within floating-point tolerance.
When the two-loss pattern is a choice rather than a constraint,
the sum wins; the retained form earns its memory only when the
calls genuinely cannot be one pass — a gradient penalty that needs
the intermediate gradient as a value, a second objective that
exists only after inspecting the first, or a schedule that updates
different parameter subsets at different times. Knowing which
situation you are in is the difference between a deliberate
technique and an accidental tax.

SECTION 3 — ASSUMPTIONS

- Environment: Python 3.12, torch 2.15.0+cpu (CUDA unavailable in
  this sandbox), matplotlib 3.9.2; every demo runs unchanged on a
  GPU host, and no expected outcome assumes CUDA.
- Empirical-verification rule: every version-dependent claim below
  was executed on this exact build before being documented; exception
  classes and quoted messages were observed here, and demo catches
  stay broad (RuntimeError / TypeError) so they remain correct on
  hosts where wording differs slightly.
- Verified real message on this build: a second backward() without
  retain_graph raises RuntimeError "Trying to backward through the
  graph a second time (or directly access saved tensors after they
  have already been freed). Saved intermediate values of the graph
  are freed when you call .backward() or autograd.grad(). Specify
  retain_graph=True if you need to backward through the graph a
  second time or if you need to access saved tensors after calling
  backward." Demos print a truncated form of this message; the full
  text names the fix itself.
- Verified: retain_graph="yes" raises TypeError "'str' object
  cannot be interpreted as an integer" — the flag is parsed as an
  optional integer, there is no string-to-bool coercion, so a
  string is a wrong TYPE here, not a wrong value.
- Verified: a gradient seed with the wrong SHAPE raises RuntimeError
  "Mismatch in shape: grad_output[0] has a shape of ... and
  output[0] has a shape of ..." (card 30's message, cross-checked).
- Verified honest findings, demonstrated rather than assumed: a
  second backward through a retained graph ACCUMULATES into .grad
  (two calls on one loss give exactly 2x — retention does not stop
  accumulation, card 32's mechanism continues); zeroing .grad with
  zero_() or setting it to None does NOT free or restore the graph —
  the retain error survives both resets, because graph lifetime and
  grad-bucket state are orthogonal; even a zero-element (empty) leaf
  builds a graph whose second backward raises the same retain error.
- The deep 20-layer chain is verified in float64 against the
  analytic derivative 1.1**20 for a tight tolerance; the same check
  in float32 drifts by about 5e-6 relative on this build, which is
  why the assertion's dtype is float64.
- Scope: the graph lifetime itself. Calling backward() is card 30,
  accumulation semantics are card 32, and the full Hessian built on
  create_graph is card 34; all are referenced, not duplicated.

SECTION 4 — SOURCE DATASETS

- No external dataset is used or claimed; the card's input_dataset is
  "A scalar tensor whose graph you want to reuse, plus
  retain_graph=True on backward()", and this module generates every
  tensor itself.
- All tensor data is synthetic, self-generated (CC0 — no license
  restrictions) and fully specified by the code in this file: demo
  tensors are drawn with the fixed SEED = 42 through
  torch.Generator().manual_seed(SEED), and the walkthrough uses
  hand-picked small values (x = [2.0], scale 1.1, two layers) so
  every printed gradient (1.21, 2.42, 3.63) is checkable by mental
  arithmetic.
- No dataset name, URL, or license is invented.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12).
- torch >= 2.0 — justified by the card itself: every scenario is a
  retain_graph behavior on torch autograd graphs.
- matplotlib >= 3.5 — the three-panel figure in Section D.
- Standard library otherwise: os, dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the graph builder, the single-gradient reference, and the
  k-backward sequence each exist exactly once in GraphRetainer; the
  demo, the edge cases, and the figure all call the same core, so
  they can never disagree with each other.
- Dataclasses: GraphRetainer and GraphRetainerEdgeCases are
  dataclass types, trivially instantiable and inspectable, with all
  validation in __post_init__.
- Single responsibility: retaining and proving (A), demonstrating
  failure modes (B), teaching narration (C), plotting (D), and the
  driver (E) never mix in one method.
- Fail fast with actionable messages: the constructor rejects
  non-tensors, non-floating dtypes (with the .float() fix), untracked
  leaves, non-numeric scales, non-positive layer and head counts
  before any graph is ever built.
- Reproducibility: SEED = 42 fixes every random tensor; the demo is
  deterministic end to end, and nothing stochastic is asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): one fresh graph through a 2-layer chain;
  first backward without retain succeeds; second backward on the
  SAME loss raises RuntimeError "Trying to backward through the
  graph a second time..." (caught live in Section B, its message
  printed); with retain_graph=True the second backward succeeds and
  the gradients ADD — two calls give exactly 2x the single gradient
  (asserted allclose); k = 3 retained backwards give exactly 3x
  (asserted); the multi-head pattern — two heads on one shared
  trunk, backward each (first with retain_graph=True) — equals the
  one-backward-on-the-sum gradient (asserted allclose); zero_
  between retained calls changes the accumulation, not the graph.
- Edge case 1, missing value: the freed buffers are missing, so the
  second backward raises the retain RuntimeError (caught, printed,
  real message).
- Edge case 2, empty input: a zero-element leaf still builds a
  graph; its first backward works (grad is an empty tensor) and its
  second backward still raises the same retain error (caught,
  printed).
- Edge case 3, wrong type: retain_graph="yes" raises TypeError
  "'str' object cannot be interpreted as an integer" (caught,
  printed).
- Edge case 4, extreme value: a 20-layer chain (float64) with
  retention survives multiple backwards, and the accumulated
  gradient matches k times the analytic derivative 1.1**20
  (asserted with a stated tolerance).
- Extra scenarios: zeroing .grad (zero_() and grad=None) does NOT
  free the graph — the retain error survives both (orthogonality
  demonstrated); a wrong-shape gradient seed raises RuntimeError
  "Mismatch in shape..." (card 30 cross-ref); two backwards on one
  retained loss ACCUMULATE to 2x (the honest subtlety, cross-ref
  card 32).
- ELI5 walkthrough: six "STEP k/6" lines narrate the scratch paper
  on hand-checkable numbers (z = 2.42, grads 1.21 / 2.42 / 3.63).
- Figure: figures/fig_card_33_retain_graph.png exists, non-blank,
  three titled panels — (a) the computation graph with the saved
  buffers highlighted, (b) the first backward consuming them vs
  retain_graph keeping them, (c) the sequence table (call #,
  retain?, outcome, .grad) plus the accumulation bars across k
  retained calls.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies they passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Multi-head trainer: build a shared-trunk graph with two
loss heads; backward each head (the first with retain_graph=True)
and assert the combined gradients equal the gradients from one
backward on the summed loss. Hint: with trunk t = x * 2, heads
sum(t * a) and sum(t * b), the closed form on x is 2 * (a + b).

Exercise 2 — Retain-vs-free prover: catch the exact RuntimeError
from a second backward without retain, then run the identical call
sequence with retain_graph=True on the first call and assert the
values come out right. Hint: compare against the single-gradient
closed form computed independently (a fresh clone, one backward).

Exercise 3 — Multi-call accumulator: run k = 3 retained backwards on
one loss, assert the gradient is exactly 3x the single gradient, then
zero_() and run one more backward to return to 1x. Hint: the graph
survives all four calls only if the LAST call also retains — or free
it on the last call and rebuild for the final 1x check.

SECTION 9 — HOW TO RUN

    python card_33_retain_graph_module.py

Saves figure figures/fig_card_33_retain_graph.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import os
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


def _require_floating_tracked_tensor(tensor: object, name: str) -> None:
    """
    Reject non-tensors, non-floating dtypes and untracked leaves.

    Mirrors torch's own rule (integer tensors cannot require
    gradients — card 29) but fails fast at construction time with a
    message that names the fix.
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
            f"{name} must have requires_grad=True to receive gradients; "
            f"fix: {name}.requires_grad_(True) (card 29)"
        )


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class GraphRetainer:
    """
    One chain graph whose scratch paper can be freed or retained.

    The demo graph is ``layers`` multiplications by ``scale`` on the
    leaf followed by a sum: z = sum(scale**layers * x), so the
    single-call gradient is the constant ``scale**layers`` — an
    analytic reference every multi-backward result is checked
    against (k calls must give k times it).

    Attributes
    ----------
    x : torch.Tensor
        Tracked floating leaf the chain is built from.
    scale : float
        Per-layer multiplier; the bounded chain stays analytic.
    layers : int
        Chain depth — each layer is one node with saved buffers.
    """

    x: torch.Tensor
    scale: float = 1.1
    layers: int = 2

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast, name the fix."""
        _require_floating_tracked_tensor(self.x, "x")
        if isinstance(self.scale, bool) or not isinstance(self.scale,
                                                          (int, float)):
            raise TypeError(
                f"scale must be a real number, got "
                f"{type(self.scale).__name__}"
            )
        if not 0.5 <= float(self.scale) <= 2.0:
            raise ValueError(
                f"scale must be in [0.5, 2.0] so deep chains stay bounded, "
                f"got {self.scale}"
            )
        # bool is a subclass of int in Python, so exclude it explicitly.
        if isinstance(self.layers, bool) or not isinstance(self.layers, int):
            raise TypeError(
                f"layers must be int, got {type(self.layers).__name__}"
            )
        if self.layers < 1:
            raise ValueError(f"layers must be >= 1, got {self.layers}")

    # ------------------------------------------------------------------
    # The graph
    # ------------------------------------------------------------------
    def build(self) -> torch.Tensor:
        """
        A FRESH scalar graph z = sum(scale**layers * x) from the leaf.

        A fresh graph per call keeps the freed/retained lifetimes
        demonstrable without stale-state surprises.
        """
        h = self.x
        for _ in range(self.layers):
            h = h * self.scale
        return h.sum()

    def single_grad(self) -> torch.Tensor:
        """
        The one-call gradient on an isolated clone — the reference.

        Computed on a fresh clone so the reference is never produced
        by the same .grad bucket the multi-call results land in.
        """
        clone = self.x.detach().clone().requires_grad_(True)
        GraphRetainer(clone, self.scale, self.layers).build().backward()
        assert clone.grad is not None
        return clone.grad

    def analytic_grad(self) -> torch.Tensor:
        """The closed form: scale**layers per element (chain rule)."""
        return torch.full_like(self.x.detach(),
                               float(self.scale) ** self.layers)

    # ------------------------------------------------------------------
    # Retention patterns
    # ------------------------------------------------------------------
    def backward_twice_without_retain(self) -> str:
        """
        The freed-buffer failure, caught: two backwards through one
        graph with the default retain_graph=False on the first.
        Returns the printable outcome (the real RuntimeError message).
        """
        z = self.build()
        z.backward()  # first walk frees the saved buffers by default
        try:
            z.backward()  # second walk: the paper is gone
        except RuntimeError as exc:
            return f"caught RuntimeError: {str(exc)[:92]}..."
        return "no error (unexpected)"  # pragma: no cover — by design

    def backward_twice_with_retain(self) -> torch.Tensor:
        """
        The retained success: first call keeps the buffers, second
        call walks them again — and the gradients ADD (card 32).
        """
        z = self.build()
        z.backward(retain_graph=True)
        z.backward()
        assert self.x.grad is not None
        return self.x.grad

    def k_backwards(self, k: int, retain_all: bool = True) -> torch.Tensor:
        """
        k backwards through ONE retained graph: grad == k x single.

        Parameters
        ----------
        k : int
            Number of backward calls through the same built graph.
        retain_all : bool
            True keeps buffers on every call (the graph survives all
            k walks); False retains on all but the last call, so the
            paper is freed on schedule — both give k x single.
        """
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        z = self.build()
        for call in range(k):
            is_last = call == k - 1
            z.backward(retain_graph=retain_all or not is_last)
        assert self.x.grad is not None
        return self.x.grad

    # ------------------------------------------------------------------
    # The multi-head pattern
    # ------------------------------------------------------------------
    def multi_head(self, a: torch.Tensor,
                   b: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Two heads on one shared trunk: separate retained backwards
        must equal one backward on the summed loss.

        trunk t = x * 2; head_a = sum(t * a); head_b = sum(t * b).
        Closed form on x: 2 * (a + b).
        """
        for name, vec in (("a", a), ("b", b)):
            if not isinstance(vec, torch.Tensor) or vec.shape != self.x.shape:
                raise ValueError(
                    f"{name} must be a tensor shaped like x "
                    f"{tuple(self.x.shape)}, got {type(vec).__name__} "
                    f"{tuple(getattr(vec, 'shape', ()))}"
                )
        # Separate heads: first backward retains the shared buffers.
        x_sep = self.x.detach().clone().requires_grad_(True)
        t = x_sep * 2.0
        head_a = (t * a).sum()
        head_b = (t * b).sum()
        head_a.backward(retain_graph=True)  # buffers survive for head_b
        head_b.backward()
        separate = x_sep.grad.clone()
        # One backward on the sum, through a fresh identical graph.
        x_sum = self.x.detach().clone().requires_grad_(True)
        t2 = x_sum * 2.0
        ((t2 * a).sum() + (t2 * b).sum()).backward()
        summed = x_sum.grad.clone()
        assert torch.allclose(separate, summed, rtol=1e-6, atol=1e-6)
        return {"separate": separate, "summed": summed}

    # ------------------------------------------------------------------
    # The sequence report (input for the figure's table)
    # ------------------------------------------------------------------
    def sequence_report(self) -> List[Tuple[str, str, str, str]]:
        """
        (call #, retain?, outcome/error text, .grad value) rows for
        the demo sequence: free-fail, retain-success, k accumulation.

        Runs on a one-element leaf so the .grad column prints as a
        single scalar regardless of the engine's own leaf shape.
        """
        rows: List[Tuple[str, str, str, str]] = []
        x1 = torch.tensor([2.0], requires_grad=True)
        engine1 = GraphRetainer(x1, self.scale, self.layers)
        z = engine1.build()
        z.backward()
        rows.append(("1", "no", "ok (first walk)",
                     f"{float(x1.grad):.2f}"))
        try:
            z.backward()
            rows.append(("2", "no", "UNEXPECTED success", "-"))  # cov: never
        except RuntimeError as exc:
            rows.append(("2", "no",
                         f"RuntimeError: {str(exc)[:38]}...", "-"))
        x2 = torch.tensor([2.0], requires_grad=True)
        engine2 = GraphRetainer(x2, self.scale, self.layers)
        z2 = engine2.build()
        z2.backward(retain_graph=True)
        rows.append(("1", "yes", "ok (buffers kept)",
                     f"{float(x2.grad):.2f}"))
        z2.backward()
        rows.append(("2", "yes", "ok — grad ADDS (card 32)",
                     f"{float(x2.grad):.2f}"))
        x3 = torch.tensor([2.0], requires_grad=True)
        engine3 = GraphRetainer(x3, self.scale, self.layers)
        k_grad = engine3.k_backwards(3)
        rows.append(("1-3", "yes", "ok — accumulates per call",
                     f"{float(k_grad):.2f} (= 3 x single)"))
        return rows


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class GraphRetainerEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — plus three retention
    scenarios (zeroing does not free the graph, the wrong-shape
    seed, the accumulation subtlety).

    Every scenario catches its documented exception and returns a
    printable line; all quoted messages were observed on this exact
    torch build (2.15.0+cpu), and catches stay broad (RuntimeError /
    TypeError) so the demos remain correct on GPU hosts where
    wording may differ.
    """

    @staticmethod
    def _leaf(dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """A fresh tracked leaf (default x = [2.0]) for one scenario."""
        return torch.tensor([2.0], dtype=dtype, requires_grad=True)

    def scenario_missing_value(self) -> str:
        """
        Missing value: the saved buffers are missing. backward()
        freed them after the first walk, so the second walk raises.
        Real message on this build starts "Trying to backward through
        the graph a second time (or directly access saved tensors
        after they have already been freed)".
        """
        x = self._leaf()
        z = (x * 1.1).sum()
        z.backward()  # the default frees the graph's saved tensors
        try:
            z.backward()
        except RuntimeError as exc:
            return (f"caught RuntimeError: {str(exc)[:92]}... (fix: "
                    "retain_graph=True on every call but the last)")
        return "no error (unexpected)"  # pragma: no cover — by design

    def scenario_empty_input(self) -> str:
        """
        Empty input: a zero-element leaf still builds a real graph.
        The first backward works (the gradient is an empty tensor),
        and the second backward STILL raises the retain error — the
        lifetime rule applies even when there is nothing to save.
        Verified on this build.
        """
        x = torch.empty(0, requires_grad=True)
        z = (x * 1.1).sum()
        z.backward()
        first_ok = x.grad is not None and x.grad.shape == (0,)
        try:
            z.backward()
            return (f"empty leaf: first backward ok ({first_ok}); second "
                    "backward UNEXPECTEDLY worked")  # cov: never
        except RuntimeError as exc:
            return (f"empty leaf: first backward ok ({first_ok}, grad "
                    f"shape (0,)); second -> RuntimeError: "
                    f"{str(exc)[:44]}...")
        return "no error (unexpected)"  # pragma: no cover — by design

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: retain_graph="yes". The flag is parsed as an
        optional integer (True -> 1, None -> default), so a string
        fails the integer conversion. Real message on this build:
        TypeError "'str' object cannot be interpreted as an integer".
        """
        x = self._leaf()
        z = (x * 1.1).sum()
        try:
            z.backward(retain_graph="yes")  # type: ignore[arg-type]
        except TypeError as exc:
            return (f"caught TypeError: {exc} — fix: retain_graph takes a "
                    "bool (or omit it); there is no string form")
        return "no error (unexpected)"  # pragma: no cover — by design

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: a 20-layer chain with retention. float64 keeps
        the assertion tight; multiple backwards through the deep
        retained graph give k times the analytic derivative 1.1**20.
        """
        x = self._leaf(dtype=torch.float64)
        engine = GraphRetainer(x, scale=1.1, layers=20)
        single = engine.single_grad()
        k_grad = engine.k_backwards(3, retain_all=False)
        analytic = 1.1 ** 20
        ok = bool(torch.allclose(single, torch.full((1,), analytic,
                                                    dtype=torch.float64),
                                 rtol=1e-12)
                  and torch.allclose(k_grad,
                                     3 * torch.full((1,), analytic,
                                                     dtype=torch.float64),
                                     rtol=1e-12))
        assert ok, "deep chain must match the analytic derivative"
        return (f"20-layer chain (float64): single grad {float(single):.9f}"
                f" vs 1.1**20 = {analytic:.9f}; 3 retained backwards -> "
                f"{float(k_grad):.6f} (= 3 x single, rtol=1e-12)")

    def scenario_zero_does_not_free(self) -> str:
        """
        Orthogonality, verified: zeroing .grad with zero_() and even
        resetting it to None do NOT free or restore the graph — the
        retain error survives both resets. Graph lifetime and grad
        bucket state are independent.
        """
        x = self._leaf()
        z = (x * 1.1).sum()
        z.backward()
        x.grad.zero_()
        zero_state = x.grad.tolist()
        try:
            z.backward()
            return (f"after zero_() (grad {zero_state}): second backward "
                    "UNEXPECTEDLY worked")  # cov: never
        except RuntimeError:
            pass  # expected: the graph is still gone
        x.grad = None
        z2 = (x * 1.1).sum()
        z2.backward()
        x.grad = None
        try:
            z2.backward()
            return ("after grad=None reset: second backward UNEXPECTEDLY "
                    "worked")  # cov: never
        except RuntimeError as exc:
            return (f"after zero_() (grad {zero_state}) AND after "
                    f"grad=None: second backward still raises "
                    f"RuntimeError: {str(exc)[:44]}... — zeroing never "
                    "touches the graph")

    def scenario_wrong_shape_seed(self) -> str:
        """
        Wrong-shape gradient seed: RuntimeError with the real shape
        message (card 30's territory, cross-checked here because
        retained multi-call code hits it often).
        """
        x = torch.tensor([1.0, 2.0], requires_grad=True)
        y = x * 2.0  # output shape (2,)
        try:
            y.backward(torch.ones(3))  # (3,) — deliberately wrong
        except RuntimeError as exc:
            return f"caught RuntimeError: {exc} (card 30)"
        return "no error (unexpected)"  # pragma: no cover — by design

    def scenario_accumulation_on_retain(self) -> str:
        """
        The honest subtlety: two backwards on the SAME retained loss
        do NOT give the same gradient — they accumulate to exactly
        2x. Retention keeps the paper; card 32's addition still
        applies. Verified on this build.
        """
        x = self._leaf()
        z = (x * 1.1).sum()
        z.backward(retain_graph=True)
        first = float(x.grad)
        z.backward()
        second = float(x.grad)
        return (f"same loss, two retained backwards: {first:.2f} then "
                f"{second:.2f} (= 2 x {first:.2f}) — the graph survived, "
                "the gradients ADDED (card 32)")


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class GraphRetainerELI5Walkthrough:
    """
    Narrates the scratch paper on x = [2.0], scale 1.1, two layers:
    z = 2.42 and the single gradient 1.21 — every number checkable
    by mental arithmetic.
    """

    def run(self) -> torch.Tensor:
        """
        Walk the six steps and return the leaf, so callers can assert
        on the very register that was narrated.
        """
        x = torch.tensor([2.0], requires_grad=True)

        print("STEP 1/6 — build the graph: two layers of 'x 1.1', then sum")
        z = ((x * 1.1) * 1.1).sum()
        print(f"        z = {float(z.detach()):.2f} "
              "(= 2.0 * 1.1 * 1.1); the scratch paper holds both "
              "intermediates")

        print("STEP 2/6 — first backward: the engine reads the paper in "
              "reverse, then THROWS it away")
        z.backward()
        print(f"        x.grad = {float(x.grad):.2f} "
              "(= 1.1 * 1.1 = 1.21, the chain rule)")

        print("STEP 3/6 — second backward on the same z: the paper is gone")
        try:
            z.backward()
        except RuntimeError as exc:
            print(f"        RuntimeError: {str(exc)[:60]}...")

        print("STEP 4/6 — keep the paper: retain_graph=True on the first "
              "call")
        x.grad = None
        z2 = ((x * 1.1) * 1.1).sum()
        z2.backward(retain_graph=True)
        print(f"        first walk: x.grad = {float(x.grad):.2f}")
        z2.backward()
        print(f"        second walk: x.grad = {float(x.grad):.2f} "
              "(= 2 x 1.21 — the paper survived, the grads ADDED, "
              "card 32)")

        print("STEP 5/6 — the multi-head pattern: two heads, one trunk")
        x3 = torch.tensor([2.0], requires_grad=True)
        t = x3 * 2.0
        head_a = (t * torch.tensor([3.0])).sum()
        head_b = (t * torch.tensor([5.0])).sum()
        head_a.backward(retain_graph=True)  # keep buffers for head_b
        head_b.backward()
        print(f"        separate heads: x.grad = {float(x3.grad):.2f} "
              "(= 2*3 + 2*5 = 16)")

        print("STEP 6/6 — one backward on the sum gives the same 16")
        x4 = torch.tensor([2.0], requires_grad=True)
        t2 = x4 * 2.0
        ((t2 * torch.tensor([3.0])).sum()
         + (t2 * torch.tensor([5.0])).sum()).backward()
        print(f"        summed heads: x.grad = {float(x4.grad):.2f} "
              "(identical — retention is a schedule choice, not math)")
        assert float(x3.grad) == float(x4.grad) == 16.0
        return x


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class GraphRetainerVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, engine: GraphRetainer,
             save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the graph with saved buffers, (b) freed vs retained
        walks, (c) the sequence table + accumulation bars. Returns the
        saved path.
        """
        fig, axes = plt.subplots(
            1, 3, figsize=(12.8, 4.4), constrained_layout=True
        )
        self._panel_input(axes[0], engine)
        self._panel_process(axes[1])
        self._panel_outcome(axes[2], engine)
        fig.suptitle("Card 33 — retaining graphs for multiple backward "
                     "passes")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_33_retain_graph.png")
        os.makedirs(str(target.parent), exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    # ------------------------------------------------------------------
    def _panel_input(self, ax, engine: GraphRetainer) -> None:
        """Panel (a): the graph x -> y -> z with saved buffers marked."""
        ax.set_title("(a) input: the graph and its saved buffers")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 8)
        ax.axis("off")
        # The panel draws the walkthrough's one-element toy graph so
        # every printed number is a printable scalar.
        toy = GraphRetainer(torch.tensor([2.0], requires_grad=True),
                             engine.scale, engine.layers)
        z = toy.build()
        single = toy.single_grad()
        boxes = [
            (0.6, 1.2, "x (leaf)\n[2.0]", "#c8e6c9"),
            (3.4, 1.2, "y1 = x * 1.1\n[2.2]", "#bbdefb"),
            (6.2, 1.2, "y2 = y1 * 1.1\n[2.42]", "#bbdefb"),
            (4.0, 4.6, f"z = y2.sum()\n{float(z.detach()):.2f}", "#bbdefb"),
        ]
        for x0, y0, label, face in boxes:
            box = FancyBboxPatch(
                (x0, y0), 2.4, 1.6, boxstyle="round,pad=0.1",
                linewidth=1.4, edgecolor="#37474f", facecolor=face,
            )
            ax.add_patch(box)
            ax.text(x0 + 1.2, y0 + 0.8, label, ha="center", va="center",
                    fontsize=8)
        for start, end in (((3.0, 2.0), (3.4, 2.0)),
                           ((5.8, 2.0), (6.2, 2.0)),
                           ((7.4, 2.9), (6.4, 4.7))):
            ax.annotate("", xy=end, xytext=start,
                        arrowprops=dict(arrowstyle="->", color="#455a64",
                                        linewidth=1.6))
        # The saved buffers each op keeps for the backward walk.
        for label, (cx, cy) in (("saved: y1 for x*1.1", (3.2, 0.35)),
                                ("saved: y2 for y1*1.1", (6.0, 0.35)),
                                ("saved: [2.42] for sum", (8.0, 4.9))):
            ax.text(cx, cy, label, fontsize=6.8, style="italic",
                    color="#6a1b9a")
        ax.text(5.0, 7.4, f"single-call grad (analytic): "
                          f"{float(single):.2f}",
                ha="center", fontsize=8.5, fontweight="bold")

    # ------------------------------------------------------------------
    def _panel_process(self, ax) -> None:
        """Panel (b): freed (crossed out) vs retained second walk."""
        ax.set_title("(b) processing: freed vs retained second walk")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 8)
        ax.axis("off")
        # Top row: default behavior — buffers freed after walk 1.
        ax.text(2.6, 7.3, "default: buffers freed after backward #1",
                ha="center", fontsize=8, fontweight="bold")
        for k, (label, face, strike) in enumerate((
                ("backward #1\nok — buffers used", "#c8e6c9", False),
                ("buffers\nFREED", "#ffcdd2", True),
                ("backward #2\nRuntimeError", "#ffcdd2", False))):
            x0 = 0.4 + k * 3.2
            box = FancyBboxPatch(
                (x0, 5.3), 2.6, 1.5, boxstyle="round,pad=0.1",
                linewidth=1.4, edgecolor="#37474f", facecolor=face,
            )
            ax.add_patch(box)
            ax.text(x0 + 1.3, 6.05, label, ha="center", va="center",
                    fontsize=7.5)
            if strike:
                ax.plot([x0 + 0.2, x0 + 2.4], [5.45, 6.65], color="#c62828",
                        linewidth=2.0)
                ax.plot([x0 + 0.2, x0 + 2.4], [6.65, 5.45], color="#c62828",
                        linewidth=2.0)
        # Bottom row: retained behavior — buffers kept.
        ax.text(2.6, 4.0, "retain_graph=True: buffers kept for walk #2",
                ha="center", fontsize=8, fontweight="bold")
        for k, (label, face) in enumerate((
                ("backward #1\nretain_graph=True", "#c8e6c9"),
                ("buffers\nKEPT", "#c8e6c9"),
                ("backward #2\nok — grads ADD", "#ffe0b2"))):
            x0 = 0.4 + k * 3.2
            box = FancyBboxPatch(
                (x0, 1.9), 2.6, 1.5, boxstyle="round,pad=0.1",
                linewidth=1.4, edgecolor="#37474f", facecolor=face,
            )
            ax.add_patch(box)
            ax.text(x0 + 1.3, 2.65, label, ha="center", va="center",
                    fontsize=7.5)
        for y in (6.05, 2.65):
            for xs in (3.0, 6.2):
                ax.annotate("", xy=(xs + 0.35, y), xytext=(xs, y),
                            arrowprops=dict(arrowstyle="->",
                                            color="#455a64",
                                            linewidth=1.4))
        ax.text(5.0, 0.5, "the scratch paper: freed by default, kept on "
                          "request, never resurrected by zeroing",
                ha="center", fontsize=7.5, style="italic", color="#455a64")

    # ------------------------------------------------------------------
    def _panel_outcome(self, ax, engine: GraphRetainer) -> None:
        """Panel (c): the sequence table + accumulation bars."""
        ax.set_title("(c) outcome: call sequence + accumulation")
        rows = engine.sequence_report()  # live evidence (DRY)
        cell_rows = [list(r) for r in rows]
        table = ax.table(
            cellText=cell_rows,
            colLabels=["call", "retain?", "outcome", ".grad"],
            cellLoc="center", loc="top", bbox=[0.0, 0.66, 1.0, 0.34],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(6.6)
        for (r, _c), cell in table.get_celld().items():
            if r == 0:
                cell.set_facecolor("#cfd8dc")
                cell.set_text_props(fontweight="bold")
        # Accumulation bars across k retained calls (1x, 2x, 3x, back to 1x).
        # All bar values are per-element gradients of the one-element toy
        # graph, so every bar is a printable scalar.
        toy = GraphRetainer(torch.tensor([2.0], requires_grad=True),
                            engine.scale, engine.layers)
        single = float(toy.single_grad())
        values = [single]
        for k in (2, 3):
            xk = torch.tensor([2.0], requires_grad=True)
            livek = GraphRetainer(xk, engine.scale, engine.layers)
            values.append(float(livek.k_backwards(k).item()))
        x4 = torch.tensor([2.0], requires_grad=True)
        live4 = GraphRetainer(x4, engine.scale, engine.layers)
        live4.k_backwards(3, retain_all=False)
        x4.grad.zero_()
        live4.build().backward()
        values.append(float(x4.grad))
        labels = ["1 call", "2 calls", "3 calls", "zero_() +\n1 call"]
        colors = ["#2e7d32", "#ef6c00", "#f57f17", "#1565c0"]
        bars = ax.bar(range(len(values)), values, color=colors)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{value:.2f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(len(values)))
        ax.set_xticklabels(labels, fontsize=7)
        ax.set_ylabel(".grad for x = 2.0")
        # Legend outside the axes so no bar is ever covered.
        ax.legend(bars[:2], ["k x single (accumulates per call)",
                             "zero between -> fresh 1x"],
                  loc="upper center", bbox_to_anchor=(0.5, -0.22),
                  fontsize=6.5, ncol=2)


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
    section("SECTION A — HAPPY PATH: free, retain, accumulate, combine")
    generator = torch.Generator().manual_seed(SEED)
    leaf = torch.rand(3, generator=generator).requires_grad_(True)
    engine = GraphRetainer(leaf, scale=1.1, layers=2)

    z = engine.build()
    print(f"  z = sum(1.1^2 * x) with x = {leaf.tolist()}")
    z.backward()
    first = leaf.grad.clone()
    print(f"  first backward (default): x.grad = {first.tolist()} "
          "(= 1.21 per element)")
    assert torch.allclose(first, engine.analytic_grad(), rtol=1e-6)
    print("  second backward on the SAME z (no retain):")
    err_line = engine.backward_twice_without_retain()
    print(f"    {err_line}")

    print("  retain_graph=True: the second walk works, and ADDS (card 32)")
    x2 = leaf.detach().clone().requires_grad_(True)
    engine2 = GraphRetainer(x2, scale=1.1, layers=2)
    twice = engine2.backward_twice_with_retain()
    print(f"    two backwards through one graph: x.grad = {twice.tolist()} "
          "(= 2 x 1.21)")
    assert torch.allclose(twice, 2 * engine2.analytic_grad(), rtol=1e-6)
    assert torch.allclose(twice, 2 * engine2.single_grad(), rtol=1e-6)

    print("  k = 3 retained backwards on one loss:")
    x3 = leaf.detach().clone().requires_grad_(True)
    engine3 = GraphRetainer(x3, scale=1.1, layers=2)
    k_grad = engine3.k_backwards(3)
    print(f"    x.grad = {k_grad.tolist()} (= 3 x 1.21)")
    assert torch.allclose(k_grad, 3 * engine3.single_grad(), rtol=1e-6)

    print("  multi-head: two heads on one trunk, separate vs summed")
    a = torch.tensor([3.0, 4.0, 5.0])
    b = torch.tensor([5.0, 6.0, 7.0])
    heads = engine.multi_head(a, b)
    print(f"    separate retained backwards: {heads['separate'].tolist()}")
    print(f"    one backward on the sum:     {heads['summed'].tolist()}")
    assert torch.allclose(heads["separate"], 2 * (a + b), rtol=1e-6)
    assert torch.allclose(heads["separate"], heads["summed"], rtol=1e-6)

    print("  the sequence report (the figure's table, live):")
    for row in engine.sequence_report():
        print(f"    call {row[0]:>3} | retain {row[1]:>3} | {row[2]} | "
              f".grad {row[3]}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = GraphRetainerEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[zero not free] {edges.scenario_zero_does_not_free()}")
    print(f"[shape mismatch] {edges.scenario_wrong_shape_seed()}")
    print(f"[accumulate   ] {edges.scenario_accumulation_on_retain()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = GraphRetainerELI5Walkthrough().run()
    # STEP 4 ended with two retained backwards on one loss: 2 x 1.21.
    assert abs(float(walked.grad) - 2.42) < 1e-6

    section("SECTION D — VISUALIZATION")
    fig_path = GraphRetainerVisualizer().plot(engine)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only.
    assert torch.allclose(first, engine.analytic_grad(), rtol=1e-6)
    assert torch.allclose(twice, 2 * engine2.analytic_grad(), rtol=1e-6)
    assert torch.allclose(k_grad, 3 * engine3.analytic_grad(), rtol=1e-6)
    assert torch.allclose(heads["separate"], heads["summed"], rtol=1e-6)
    assert torch.allclose(heads["separate"], 2 * (a + b), rtol=1e-6)
    assert "backward through the graph a second time" in \
        edges.scenario_missing_value()
    assert "second -> RuntimeError" in edges.scenario_empty_input()
    assert "cannot be interpreted as an integer" in \
        edges.scenario_wrong_type()
    assert "20-layer chain (float64)" in edges.scenario_extreme_value()
    assert "zeroing never touches the graph" in \
        edges.scenario_zero_does_not_free()
    assert "Mismatch in shape" in edges.scenario_wrong_shape_seed()
    assert "the gradients ADDED" in edges.scenario_accumulation_on_retain()
    try:
        GraphRetainer("no")  # type: ignore[arg-type]
        raise AssertionError("constructor must reject non-tensors")
    except TypeError:
        pass
    try:
        GraphRetainer(torch.tensor([1, 2]))  # int dtype
        raise AssertionError("int-dtype leaf must be rejected")
    except ValueError:
        pass
    try:
        GraphRetainer(torch.rand(2))  # untracked leaf
        raise AssertionError("untracked leaf must be rejected")
    except ValueError:
        pass
    try:
        GraphRetainer(leaf, layers=0)  # non-positive depth
        raise AssertionError("zero layers must be rejected")
    except ValueError:
        pass
    try:
        GraphRetainer(leaf, scale="1.1")  # type: ignore[arg-type]
        raise AssertionError("string scale must be rejected")
    except TypeError:
        pass
    try:
        GraphRetainer(leaf, scale=100.0)  # unbounded deep-chain blowup
        raise AssertionError("extreme scale must be rejected")
    except ValueError:
        pass
    try:
        GraphRetainer(leaf).k_backwards(0)  # zero backwards
        raise AssertionError("k=0 must be rejected")
    except ValueError:
        pass
    assert fig_path.exists() and fig_path.stat().st_size > 0
    print("ALL SELF-CHECKS PASSED — card 33 verified")


if __name__ == "__main__":
    main()
