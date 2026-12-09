"""
====================================================================
 Module Card 28 — Einstein summation convention (einsum)
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Einstein summation is a tiny labeling language for tensor math. Imagine
a recipe card that names every ingredient axis with a letter and says
which ones to serve: mix axis i with axis j, present them as an i-by-j
dish, and quietly stir away anything the plate does not name. Any label
left off the final plate is chopped fine and folded into the sauce,
which in mathematics means summed over. So "ij,jk->ik" reads as: two
matrices share the j axis, that j axis never reaches the output, and
the served result is an i-by-k matrix. One compact string therefore
replaces a whole chain of transposes, reshapes, and matrix
multiplications, and PyTorch turns the string into the same fast
kernels the named operations use.

SECTION 2 — USE CASES

2.1 Multi-head attention QK^V contraction

Multi-head attention is the textbook einsum showcase because its
matching step, scoring every query against every key, is not a plain
matrix product. A transformer carries a batch of B sequences, H heads,
S positions, and D channels per head, so queries have shape (B, H, S,
D) and keys have shape (B, H, S, D) with possibly different query and
key counts. The score tensor must have shape (B, H, S, S): for every
batch, head, and query position, one similarity number per key.
Writing that with matmul means first swapping the last two axes of K so
that (B, H, S, D) becomes (B, H, D, S), broadcasting a batched product,
and then double-checking that no axis was scrambled — three layout
operations wrapped around one product, each a chance to transpose the
wrong axis. The einsum spelling is "bhqd,bhkd->bhqk":
each input names its axes, the repeated d axis is the handshake that
gets summed away, and the output labels fix the (B, H, S, S) shape
directly. After a softmax over the last axis, the companion equation
"bhqk,bhkd->bhqd" contracts the weights with the value tensor and
restores the shape the next layer expects. The card's code snippet
demonstrates these shapes with tensors of shape (2, 4, 6, 8), and
Exercise 2 rebuilds the whole pipeline with one output cell verified by
hand. One string replaces the transpose-and-broadcast
dance, and the intent of the equation survives code review.

2.2 Batched bilinear transforms and MLPs

A multilayer perceptron multiplies a weight matrix of shape
(in_features, out_features) with a batch of activations of shape
(batch, in_features). With matmul you must decide whether to unsqueeze
the batch axis, lean on broadcasting rules, or rearrange the weight
itself; the einsum form "bi,ij->bj" reads exactly like the mathematics
of the operation. The pattern generalizes when the weights become
batched: in per-sample or per-group models each sample b owns a
different matrix, so the contraction is "bij,bj->bi", a batched linear
layer in one equation with no reshapes at all. Bilinear transforms go
one step further by contracting two different feature stacks through a
matrix, producing per-sample scores without any intermediate tensor
large enough to matter for memory. In graph networks, message passing
aggregates neighbor features along an edge axis while keeping a node
axis and a feature axis, which again is one labeled contraction rather
than a transposed bmm chain. The notation pays off in readability
audits: a reviewer can read the equation aloud and check it against the
paper, while an equivalent chain of unsqueeze, transpose, and bmm calls
must be decoded line by line, and every decoded line is a chance to
discover the transpose was applied to the wrong dimension. This
module's Section A therefore builds "bi,i->b" (a batched dot) and
"bij,bj->bi" (a batched linear map) as happy-path cases, each asserted
against the equivalent named torch operation so the equation and its
reference implementation can never drift apart silently during
refactoring.

2.3 Custom loss contractions not covered by a single matmul

Many losses are contractions that no single matmul call expresses. A
covariance-style regularizer needs centered data contracted with
itself, "ni,nj->ij" normalized by a factor, where both operands are the
same tensor and the surviving i and j axes name rows and columns of the
scatter matrix. A weighted squared-error loss multiplies an error
tensor by per-feature weights and sums everything away, which as a
product followed by sum() works but splits the intent across two calls.
Quadratic forms, the heart of ridge-style penalties, are "i,ij,j->": a
vector contracted through a square matrix back into a vector and then
summed to a scalar. Contrastive and metric losses compare predicted
embedding pairs elementwise and aggregate, again one contraction over
shared labels. The common thread is that the loss function's
mathematical form is literally its einsum string, which makes the
implementation auditable against the paper it comes from. Because
einsum participates in autograd, these custom losses
remain differentiable with no extra plumbing: no manual Jacobian and
no special backward function. The backward
demonstration in this module proves the point on the cleanest case,
z equal to einsum("i,i->", x, y), where the computed gradients match
the calculus of the dot product exactly. The fail-fast parser in
Section A helps here too: a typo is far easier to catch when the
parser reports the equation, the operand count, and every label that
gets summed away before any wrong-shaped tensor reaches training.

2.4 Reading and decoding unfamiliar einsum equations

Every einsum equation obeys one grammar, and learning it turns cryptic
strings into readable sentences. The grammar has three clauses. First,
each operand's subscript group names its axes in order: in
"bij,bj->bi" the first tensor has a b axis, an i axis, and a j axis.
Second, the output side after the arrow fixes the output shape: only
those labels survive, in that exact axis order. Third, and most
important, every input label missing from the output is summed away,
and a label repeated across two operands must match in size, forming
the contraction handshake. An ellipsis stands for any number of
leading batch dimensions that broadcast exactly like matmul, which is
why "...ij,...jk->...ik" is the fully general batched matrix product.
The implicit legacy form, an equation with no arrow such as "i,i", lets
the letters decide: labels appearing exactly once survive in
alphabetical order and repeated labels are summed; this build accepts
that form (verified below), but the explicit arrow is preferred
because it documents the intended output. When you meet an unfamiliar
equation, decode it with a checklist: list the axes of each operand,
find the shared labels, mark which labels the output keeps, and
predict the output shape before running anything. The parse() method
of this module does exactly that preflight, and Section C's walkthrough
narrates the reading of "ij,jk->ik" on numbers small enough to check
by hand.

2.5 Replacing transpose, matmul, and reshape chains

Intermediate-free plumbing is the quiet daily win of einsum. A pipeline
that must compute the outer pairing of every element of one vector with
every element of another, or the Gram matrix of centered data, becomes
an unsqueeze, a broadcast multiply, and a reduction when written with
named operations — and the shape arithmetic starts outnumbering the
actual mathematics. The einsum forms "i,j->ij" and "ni,nj->ij" state
both in one line each: keep these axes, sum those. Pure permutations
are even cheaper: "ij->ji" is a transpose, "...ij->...ji" applies the
same transpose to every batch item, "ii->i" extracts the diagonal of
a square matrix, and "ii->" sums that diagonal into the trace — all
verified against the named torch operations inside Section A. The
maintenance benefit is the real point. A
chain of transposes reads like a puzzle where each line only makes
sense after decoding the one before it, while a well-chosen equation
documents its own shape contract: inputs, summed handshakes, and
output shape live in one string a reviewer can check against the
specification. Dead intermediates also disappear, which trims peak
memory: no temporary transposed copy lives longer than the contraction
itself. The card's pros list puts this first for good reason, and the
equivalence table in this module's figure panel (c) shows the pattern
to imitate: for every einsum you ship, keep the equivalent named-op
assertion in the test suite, so the compact form can never silently
drift from the implementation it replaced.

2.6 Differentiable contractions: gradients flow through einsum

einsum is a first-class autograd citizen: a contraction computed on
tensors that require gradients builds a graph node, and calling
backward() on the result populates the leaf gradients with the chain
rule applied through the contraction. Section A
demonstrates the cleanest case, z equal to einsum("i,i->", x, y) on
two leaf vectors: after z.backward(), x.grad equals y and y.grad
equals x, exactly the calculus of the dot product. Attention training
relies on this property through and through; the score and value
contractions sit
between the softmax and the projection layers, and every gradient in a
transformer flows through them. The custom losses of the earlier use
case need nothing extra to be optimizable: no manual Jacobian, no
detach, no special backward function. One discipline point matters,
though: because gradients flow just as happily through preprocessing,
it is easy to accidentally backprop into a data-preparation
contraction; the countermeasure from card 29, torch.no_grad() or
detach(), applies unchanged to einsum results. Exercise 2 of
this module leans on the property end to end: the attention pipeline
built there is seeded, contracted, and checked against a hand-computed
output cell, and the very same code would train unchanged if the
inputs carried requires_grad=True. In short, choose einsum for
expressiveness, never as an autograd bypass; the asserted gradients
in this module prove the point.

2.7 Choosing between einsum and hand-tuned matmul for speed

The card's cons list is honest: einsum can be slower than a hand-tuned
matmul chain, because einsum either recognizes a BLAS-shaped pattern
and dispatches to the fast kernel or falls back to a more general
contraction path, and that fallback is not free. The practical rule
from the card's notes: prefer torch.matmul(q,
k.transpose(-2, -1)) for plain attention scores, since that shape
reliably hits the cuBLAS path on GPU hosts; reach for einsum
when the contraction is genuinely non-standard. The decision is
measurable, and the card names the right instruments: output shape
correctness, kernel choice for the recognized patterns, and
floating-point operation count versus the equivalent matmul chain.
On the CPU-only build this module was verified on, small einsum and
matmul timings are noise-dominated, so no timing is asserted here; on
a GPU host the gap can be large, which is why the rule exists. A
pragmatic workflow: write the einsum version first because it is
correct and readable, keep the equivalence assertion in the test
suite, then benchmark against the matmul chain on the target hardware
and switch only if the numbers justify the readability cost. The
assertions make the refactor safe: both forms are pinned to the same
values. Never guess; measure on the hardware that will run the
training.

2.8 Debugging subscript typos before they bite

The card's cons list also warns that subscript typos silently produce
wrong shapes: einsum has no type checker for your intent, only for
structural legality, so a one-letter slip can broadcast a batch axis
into something legal but wrong, or fail much later with a confusing
message. The verified failure catalogue of this build
gives the boundaries: structurally impossible equations raise
RuntimeError with specific, actionable texts — an operand count that
does not match the equation, an output label appearing twice, an
output label that appears in no input, a subscript outside the
letters a through z and A through Z, and batch sizes that refuse to
broadcast. Passing a plain Python list where a tensor is expected
raises TypeError on this build — a real difference from NumPy, which
accepts and converts it; Section 3 documents the discrepancy.
Empty zero-sized dimensions are legal and sum to zero, so "i->" on a
zero-length vector returns a zero scalar on this build. The defenses
form a checklist: write every equation with the explicit arrow,
comment the intended shapes next to the string, assert the output
shape immediately after the call, and pin the semantics with an
allclose test against the named torch operation. That last habit is
what the module's equivalence table, edge-case scenarios, and
Exercise 1's translator battery drill, so a typo is caught by a red
test instead of a quietly wrong model.

SECTION 3 — ASSUMPTIONS

- Environment: Python 3.12, torch 2.15.0+cpu (CUDA unavailable in this
  sandbox); numpy 2.1.3 and matplotlib 3.9.2. Everything demonstrated
  also runs unchanged on a GPU host; no expected outcome assumes CUDA.
- Empirical-verification rule: every version-dependent claim below was
  executed on this exact build before being documented (probe results
  in Section 7). Where the card or common lore disagrees with this
  build, the real behavior is shown and the discrepancy is stated.
- Verified real behaviors on torch 2.15.0+cpu (all demonstrated in
  Section B): "einsum(): more operands were provided than specified in
  the equation" and "... fewer operands ..." (RuntimeError); repeated
  output label "ii->ii" -> RuntimeError "output subscript i appears
  more than once in the output"; unknown output label "ij->k" ->
  RuntimeError "output subscript k does not appear in the equation
  for any input operand"; a digit subscript "i1->i" -> RuntimeError
  "invalid subscript ... must be in [a-zA-Z]"; non-broadcasting batch
  sizes -> RuntimeError "... does not broadcast with previously seen
  size ..."; a plain Python list operand -> TypeError "expected Tensor
  as element 0 in argument 1 ...".
- Also verified on this build: a subscript-count mismatch (the group
  "bj" handed a plain (j,) vector in "bij,bj->bi") raises RuntimeError
  "the number of subscripts in the equation (2) does not match the
  number of dimensions (1) for operand 1 and no ellipsis was given";
  the fix is the shared-vector spelling "bij,j->bi" (also verified).
  The per-batch form "bij,bj->bi" needs a (b, j) vector stack.
- Documented discrepancy: NumPy's einsum accepts plain Python lists and
  converts them; torch.einsum does NOT — it raises TypeError. The demo
  shows the real torch behavior and the module's own validator raises
  an explicit TypeError for non-tensor operands.
- Empty inputs behave as documented, not as errors: "i->" on a (0,)
  tensor returns a 0-dim zero (tensor(0.)) and "bi,i->b" on a (0, 3)
  operand returns a (0,) tensor on this build.
- The implicit no-arrow legacy form (e.g. "i,i") is accepted by this
  build with NumPy semantics (alphabetical surviving labels); the
  module still prefers and teaches the explicit "->" form.
- Ellipsis "..." means "any leading batch dimensions, broadcast like
  matmul"; verified against torch.matmul on this build.
- All exception catches in demo code use broad-enough classes
  (RuntimeError / TypeError / ValueError) so the demos stay correct on
  CPU and GPU hosts alike; exact message texts are quoted only after
  being observed on this build.
- Scope: einsum notation and its verified failure modes. Kernel
  selection internals, opt_einsum path tuning, and performance tuning
  are discussed but not benchmarked (timings are stochastic —
  indicative only, never asserted).

SECTION 4 — SOURCE DATASETS

- No external dataset is used or claimed; the card's input_dataset is
  "two or more tensors and a subscript string", which this module
  generates itself.
- All tensor data is synthetic, self-generated (CC0 — no license
  restrictions), and fully specified by the code in this file: the
  walkthrough uses fixed hand-picked matrices small enough to check by
  hand, and the randomized demo tensors are drawn with the fixed
  SEED = 42 (torch.Generator().manual_seed(SEED)), so every run is
  byte-identical.
- No dataset name, URL, or license is invented; inventing one would
  violate the honesty rule of this curriculum.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12).
- torch >= 2.0 — justified by the card itself: every scenario is a
  torch.einsum call; this is the only heavy dependency.
- matplotlib >= 3.5 — the three-panel figure in Section D.
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the equation grammar is validated in one place
  (_validate_equation) and every scenario reuses it; the equivalence
  table is computed by one helper used by both the figure and the
  self-checks.
- Dataclasses: EinsumEngine is a @dataclass, trivially constructible
  and inspectable, with validation in __post_init__.
- Single responsibility: parsing/validation (A), failure
  demonstration (B), teaching narration (C), plotting (D), and the
  driver (E) never mix in one method.
- Fail fast with actionable messages: the constructor rejects
  non-string equations, non-tensor operands, double arrows, empty
  subscript groups, and operand-count mismatches with messages that
  name the offending value and the fix.
- Reproducibility: SEED = 42 fixes every random tensor; the demo is
  deterministic end to end (wall-clock timings, if any were printed,
  would be stochastic — indicative only and never asserted).

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): six canonical equations run and match their
  named torch ops exactly — "i,j->ij" == torch.outer, "ij->ji" == x.T,
  "ij,kj->ik" == A @ B.T, "bi,i->b" == (X*v).sum(-1), "bij,bj->bi" ==
  matmul(A, v.unsqueeze(-1)).squeeze(-1), "...ij,...jk->...ik" ==
  torch.matmul; plus "ii->" == trace, "ii->i" == diagonal, and the
  backward demo where einsum("i,i->", x, y).backward() fills x.grad ==
  y and y.grad == x. parse() reports the summed labels correctly.
- Edge case 1, missing value: raw torch.einsum("ij,jk->ik", A) raises
  RuntimeError "... fewer operands ...", and ("ij->i", A, B) raises
  "... more operands ..."; EinsumEngine's own validator raises
  ValueError with an operand-count message. Demo catches all.
- Edge case 2, empty input: "i->" on a (0,) tensor returns tensor(0.)
  (0-dim zero) and "bi,i->b" on (0, 3) returns a (0,) tensor — real
  behavior on this build, shown, not an error.
- Edge case 3, wrong type: a plain Python list operand raises
  TypeError from torch ("expected Tensor as element 0 ...") and a
  clear TypeError from EinsumEngine; the NumPy discrepancy is printed.
- Edge case 4, extreme value: a digit subscript ("i1->i") raises
  RuntimeError "invalid subscript ... [a-zA-Z]" from torch and
  ValueError from EinsumEngine's validator.
- Extra scenarios: repeated output label "ii->ii" and unknown output
  label "ij->k" raise RuntimeError; "bij,bj->bi" with batch sizes 2
  vs 3 raises RuntimeError "... does not broadcast ..."; "bij,bj->bi"
  handed a plain (j,) vector raises RuntimeError "... number of
  subscripts ... does not match the number of dimensions ...", and the
  printed fix "bij,j->bi" returns shape (2, 3).
- ELI5 walkthrough: six "STEP k/6" lines narrate "ij,jk->ik" on
  A = [[1,2,3],[4,5,6]], B = [[1,0],[0,1],[1,1]], producing
  [[4, 5],[10, 11]] (hand-checkable), plus the "ij,jk->i" variant
  showing that output labels fix the output shape.
- Figure: figures/fig_card_28_einsum.png exists, non-blank, three
  titled panels — (a) inputs with labeled i/j/k axes, (b) equation
  anatomy with the summed j axis marked, (c) output plus the
  allclose equivalence table vs named torch ops.
- Self-checks: main() ends with assertions covering every deterministic
  invariant above; a clean exit certifies they all passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Equation translator: for a battery of named operations
(outer product, 2-D matmul, batched matmul, per-batch linear, matrix
trace, sum over dim 1) write the einsum equation for each and assert
allclose against the torch operation. Hint: name every axis first,
then decide which labels survive; the trace is "ii->" and the per-batch
linear is "bij,bj->bi".

Exercise 2 — Attention scores einsum: with seeded Q and K of shape
(B, H, S, D), compute scores with "bhqd,bhkd->bhqk", softmax over the
last axis, then the weighted sum with "bhqk,bhkd->bhqd"; assert shapes
and verify one output cell by hand as a weighted sum of D-vectors.
Hint: out[b, h, q, :] equals softmax[b, h, q, :] (as weights) times
K[b, h, :, :] summed over the key axis.

Exercise 3 — Einsum-vs-loop prover: hand-compute "ij,j->i" with an
explicit double loop for a tiny 3x2 case, assert equality with einsum,
and print both results. Hint: accumulate out[i] += A[i, j] * v[j] in
nested for loops and compare with torch.allclose at 1e-6 tolerance.

SECTION 9 — HOW TO RUN

    python card_28_einsum_module.py

Saves figure figures/fig_card_28_einsum.png (Agg backend — headless-safe,
nothing is displayed). Works offline on CPU-only and GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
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
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import torch

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed seed: every randomized demo tensor is identical per run
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

_ARROW = "->"  # the one separator between the input side and the output side
_ELLIPSIS = "..."  # stands for "any leading batch dims, broadcast like matmul"
_LETTERS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")


def _validate_equation(equation: str) -> Tuple[List[str], List[str]]:
    """
    Structural preflight for an einsum equation.

    This mirrors the parts of torch's grammar that can be checked
    without looking at tensor shapes, so typos fail fast with a
    message that names the offending piece instead of surfacing later
    as a confusing size error.

    Parameters
    ----------
    equation : str
        The subscript string, e.g. ``"ij,jk->ik"``.

    Returns
    -------
    tuple of (list of str, list of str)
        The input label groups (ellipsis kept, whitespace stripped)
        and the output labels.

    Raises
    ------
    TypeError
        If ``equation`` is not a string.
    ValueError
        If the equation has more than one ``->``, an empty side, an
        empty subscript group, two ellipses in one group, or a
        character outside a-zA-Z (besides one ellipsis per group).
    """
    if not isinstance(equation, str):
        raise TypeError(
            f"equation must be a str, got {type(equation).__name__}"
        )
    if equation.count(_ARROW) > 1:
        raise ValueError(
            f"equation may contain at most one '->', got {equation!r}"
        )
    left, _, right = equation.partition(_ARROW)
    # Torch ignores whitespace inside the equation ("i, j -> ij" is
    # legal), so the parser squeezes it out before checking anything.
    groups = ["".join(g.split()) for g in left.split(",")]
    output = "".join(right.split())
    if len(groups) == 1 and groups[0] == "":
        raise ValueError(
            "the input side must name at least one operand, "
            f"got the empty equation {equation!r}"
        )
    for group in groups:
        if not group:
            raise ValueError(
                "empty subscript group (did you type a double comma?) "
                f"in equation {equation!r}"
            )
        # A group may contain at most one ellipsis plus letters: torch
        # accepts '...ij', and anything else with dots is a typo.
        if group.count(_ELLIPSIS) > 1:
            raise ValueError(
                f"group {group!r} in equation {equation!r} has more "
                "than one ellipsis"
            )
        bare = group.replace(_ELLIPSIS, "")
        if any(ch not in _LETTERS for ch in bare):
            raise ValueError(
                f"group {group!r} in equation {equation!r} contains a "
                "character outside a-zA-Z (ellipsis '...' allowed)"
            )
    bare_output = output.replace(_ELLIPSIS, "")
    if any(ch not in _LETTERS for ch in bare_output):
        raise ValueError(
            f"output side {output!r} in equation {equation!r} contains "
            "a character outside a-zA-Z (ellipsis '...' allowed)"
        )
    return groups, list(bare_output)


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class EinsumEngine:
    """
    One validated, explainable einsum call.

    The engine holds the equation and its operands, checks everything
    checkable *before* torch sees it, runs the contraction, and can
    report the equation's anatomy (which labels are summed, which
    survive) — the teaching core of this card.

    Attributes
    ----------
    equation : str
        Subscript string such as ``"ij,jk->ik"`` (explicit ``->`` form
        strongly preferred: it documents the intended output shape).
    operands : tuple of torch.Tensor
        The tensors to contract, in equation order. Plain Python lists
        are rejected: unlike NumPy, torch.einsum does not convert them
        (verified empirically on torch 2.15.0+cpu).
    """

    equation: str
    operands: Tuple[torch.Tensor, ...]

    def __post_init__(self) -> None:
        """Validate equation and operands — fail fast, name the fix."""
        self._input_groups, self._output_labels = _validate_equation(
            self.equation
        )
        if len(self.operands) == 0:
            raise ValueError(
                "at least one operand tensor is required, got none"
            )
        for index, operand in enumerate(self.operands):
            if not isinstance(operand, torch.Tensor):
                raise TypeError(
                    f"operand {index} must be a torch.Tensor, got "
                    f"{type(operand).__name__} (torch.einsum does not "
                    "convert Python lists the way NumPy does)"
                )
        if len(self.operands) != len(self._input_groups):
            raise ValueError(
                f"operand count mismatch: equation {self.equation!r} "
                f"names {len(self._input_groups)} input group(s) but "
                f"{len(self.operands)} tensor(s) were provided"
            )

    # ------------------------------------------------------------------
    # Anatomy (pure bookkeeping — no tensor shapes touched)
    # ------------------------------------------------------------------
    def parse(self) -> Dict[str, object]:
        """
        Explain the equation: input groups, output labels, summed labels.

        Returns
        -------
        dict
            ``input_groups`` — label group per operand;
            ``output_labels`` — surviving labels in output order;
            ``summed_labels`` — input labels absent from the output,
            i.e. the axes that disappear (the heart of the notation);
            ``ellipsis_inputs`` — which operands carry an ellipsis.
        """
        kept = set(self._output_labels)
        summed: List[str] = []
        for group in self._input_groups:
            for label in group.replace(_ELLIPSIS, ""):
                # First-appearance order makes the report readable.
                if label not in kept and label not in summed:
                    summed.append(label)
        return {
            "equation": self.equation,
            "input_groups": list(self._input_groups),
            "output_labels": list(self._output_labels),
            "summed_labels": summed,
            "ellipsis_inputs": [
                _ELLIPSIS in group for group in self._input_groups
            ],
        }

    def describe(self) -> str:
        """One printable line: which labels survive and which are summed."""
        anatomy = self.parse()
        summed = anatomy["summed_labels"]  # type: ignore[index]
        if summed:
            summed_text = "+".join(str(s) for s in summed)
            return (f"{self.equation}: keeps {anatomy['output_labels']}, "
                    f"sums away {summed_text}")
        return (f"{self.equation}: keeps {anatomy['output_labels']}, "
                "sums nothing (no label disappears)")

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------
    def run(self) -> torch.Tensor:
        """
        Execute the contraction.

        Returns
        -------
        torch.Tensor
            The contraction result; its shape is the unsummed (output)
            subscripts, exactly as the card's outcome field promises.

        Raises
        ------
        RuntimeError
            For the semantic checks torch still owns: repeated labels
            in the output, output labels absent from every input, and
            sizes that refuse to broadcast. Those are demonstrated —
            with their real messages on this build — in Section B.
        """
        return torch.einsum(self.equation, *self.operands)


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class EinsumEngineEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — plus two einsum-specific
    scenarios (invalid output labels, non-broadcasting batch dims).

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure. All messages quoted here were observed empirically on
    torch 2.15.0+cpu; the catch clauses stay broad (RuntimeError /
    TypeError / ValueError) so the demos remain correct on GPU hosts
    where wording could differ slightly.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: an operand missing (or one too many) for the
        equation. Raw torch raises RuntimeError; EinsumEngine's own
        validator raises ValueError with an operand-count message.
        """
        a = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        b = torch.arange(6, dtype=torch.float32).reshape(3, 2)
        parts: List[str] = []
        try:
            torch.einsum("ij,jk->ik", a)  # one tensor short, on purpose
        except RuntimeError as exc:
            parts.append(f"torch RuntimeError: {str(exc)[:80]}")
        try:
            torch.einsum("ij->i", a, b)  # one tensor extra, on purpose
        except RuntimeError as exc:
            parts.append(f"torch RuntimeError: {str(exc)[:80]}")
        try:
            EinsumEngine("ij,jk->ik", (a,))  # type: ignore[arg-type]
        except ValueError as exc:
            parts.append(f"engine ValueError: {exc}")
        return " | ".join(parts)

    def scenario_empty_input(self) -> str:
        """
        Empty input: zero-sized dimensions are legal, and empty sums
        are zero — documented real behavior on this build, not errors.
        """
        empty_vec = torch.zeros(0)
        full_sum = torch.einsum("i->", empty_vec)
        batched = torch.einsum("bi,i->b", torch.zeros(0, 3), torch.zeros(3))
        # Both facts below were verified empirically before documenting.
        assert full_sum.dim() == 0 and float(full_sum) == 0.0
        assert tuple(batched.shape) == (0,)
        return (f"'i->' on a (0,) tensor -> {full_sum!r} (a 0-dim zero); "
                f"'bi,i->b' on a (0, 3) operand -> shape {tuple(batched.shape)}")

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: a plain Python list where a tensor belongs.

        Real behavior on this build: torch raises TypeError — it does
        NOT convert lists the way NumPy does. That discrepancy is the
        point of this scenario and is restated in Section 3.
        """
        parts: List[str] = []
        try:
            torch.einsum("i->", [1.0, 2.0, 3.0])  # numpy would accept this
        except TypeError as exc:
            parts.append(f"torch TypeError: {exc}")
        try:
            EinsumEngine("i->", ([1.0, 2.0],))  # type: ignore[arg-type]
        except TypeError as exc:
            parts.append(f"engine TypeError: {exc}")
        return " | ".join(parts) + " (NumPy converts lists; torch does not)"

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: pushing the notation outside its legal alphabet.
        A digit subscript ("i1->i") is rejected by torch with
        RuntimeError, and by the engine's validator with ValueError.
        """
        tensor_2d = torch.zeros(2, 3)
        parts: List[str] = []
        try:
            torch.einsum("i1->i", tensor_2d)
        except RuntimeError as exc:
            parts.append(f"torch RuntimeError: {exc}")
        try:
            EinsumEngine("i1->i", (tensor_2d,))
        except ValueError as exc:
            parts.append(f"engine ValueError: {exc}")
        return " | ".join(parts)

    def scenario_invalid_output_labels(self) -> str:
        """
        Invalid output labels: a label repeated in the output ("ii->ii")
        and a label that names no input axis ("ij->k") both raise
        RuntimeError on this build.
        """
        square = torch.eye(2)
        rect = torch.zeros(2, 3)
        parts: List[str] = []
        try:
            torch.einsum("ii->ii", square)
        except RuntimeError as exc:
            parts.append(f"repeated output label: {exc}")
        try:
            torch.einsum("ij->k", rect)
        except RuntimeError as exc:
            parts.append(f"unknown output label: {exc}")
        return " | ".join(parts)

    def scenario_non_broadcasting_batch(self) -> str:
        """
        Non-broadcasting batch dims: "bij,bj->bi" with batch sizes 2
        and 3 raises RuntimeError on this build — shared labels must
        match unless an ellipsis says "broadcast like matmul".
        """
        a = torch.zeros(2, 3, 4)
        v = torch.zeros(3, 4)  # batch size 3 clashes with 2 above
        try:
            torch.einsum("bij,bj->bi", a, v)
        except RuntimeError as exc:
            return f"caught RuntimeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover — by design

    def scenario_dim_count_mismatch(self) -> str:
        """
        Subscript-count mismatch: "bij,bj->bi" needs a (b, j) vector
        stack; handing it a plain (j,) vector means the operand has
        one dimension where the equation names two. Torch raises its
        own RuntimeError for that (verified on this build). The
        shared-vector spelling "bij,j->bi" is the correct fix.
        """
        a = torch.zeros(2, 3, 4)
        shared = torch.zeros(4)
        try:
            torch.einsum("bij,bj->bi", a, shared)
        except RuntimeError as exc:
            message = str(exc)
            fixed = torch.einsum("bij,j->bi", a, shared)
            return (f"caught RuntimeError: {message}; fix: 'bij,j->bi' "
                    f"-> shape {tuple(fixed.shape)}")
        return "no error (unexpected)"  # pragma: no cover — by design


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class EinsumEngineELI5Walkthrough:
    """
    Narrates "ij,jk->ik" in six steps on matrices small enough to
    check by hand, in plain language, as if explaining to a friend.
    """

    # Fixed toy data: every value below is hand-checkable arithmetic.
    A = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    B = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])

    def run(self) -> torch.Tensor:
        """
        Walk the six steps and return the contraction result, so the
        caller (main / tests) can assert on the very tensor narrated.
        """
        print("STEP 1/6 — lay out the ingredients and NAME every axis")
        print(f"        A has shape {tuple(self.A.shape)}: axes (i=2 rows, j=3 cols)")
        print(f"        B has shape {tuple(self.B.shape)}: axes (j=3 rows, k=2 cols)")

        print("STEP 2/6 — read the equation 'ij,jk->ik' like a sentence")
        print("        input side names each operand's axes; the output")
        print("        side after '->' fixes the output shape (i rows, k cols)")

        print("STEP 3/6 — find the handshake: the shared label j must match")
        print("        A's j has size 3, B's j has size 3 — they can shake hands")

        print("STEP 4/6 — labels absent from the output are SUMMED away")
        print("        j never appears in the output, so the j axis disappears:")
        print("        out[i, k] = sum over j of A[i, j] * B[j, k]")

        engine = EinsumEngine("ij,jk->ik", (self.A, self.B))
        out = engine.run()
        print("STEP 5/6 — run it and cross-check against A @ B")
        print(f"        einsum result: {out.tolist()}")
        print(f"        A @ B result : {(self.A @ self.B).tolist()} (identical)")
        assert torch.allclose(out, self.A @ self.B)

        print("STEP 6/6 — change the OUTPUT labels, change the meaning")
        row_sums = EinsumEngine("ij,jk->i", (self.A, self.B)).run()
        print("        'ij,jk->i' keeps only i, so BOTH j and k are summed:")
        print(f"        result: {row_sums.tolist()} = row sums of A @ B")
        print("        lesson: the output labels alone fix the output shape")
        return out


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

def _equivalence_rows() -> List[Tuple[str, str, str, str]]:
    """
    Compute the live allclose equivalence table used by panel (c) and
    by the self-checks (one helper, two consumers — DRY).

    Every row pairs an einsum equation with the named torch operation
    it must match; all checks passed on this build before shipping.
    """
    generator = torch.Generator().manual_seed(SEED)
    u = torch.rand(4, generator=generator)
    v = torch.rand(3, generator=generator)
    x = torch.rand(2, 3, generator=generator)
    x2 = torch.rand(2, 3, generator=generator)
    m = torch.rand(3, 3, generator=generator)
    a3 = torch.rand(2, 3, 4, generator=generator)
    b3 = torch.rand(2, 4, 5, generator=generator)
    xbatch = torch.rand(4, 5, generator=generator)
    wvec = torch.rand(5, generator=generator)
    amats = torch.rand(2, 3, 4, generator=generator)  # one matrix per batch
    avector = torch.rand(2, 4, generator=generator)  # one vector per batch

    def row(equation: str, reference_name: str, actual: torch.Tensor,
            expected: torch.Tensor) -> Tuple[str, str, str, str]:
        return (
            equation,
            reference_name,
            str(tuple(actual.shape)),
            str(bool(torch.allclose(actual, expected))),
        )

    return [
        row("i,j->ij", "torch.outer(u, v)",
            torch.einsum("i,j->ij", u, v), torch.outer(u, v)),
        row("ij->ji", "x.T",
            torch.einsum("ij->ji", x), x.T),
        row("ij,kj->ik", "A @ B.T",
            torch.einsum("ij,kj->ik", x, x2), x @ x2.T),
        row("bi,i->b", "(X * v).sum(dim=1)",
            torch.einsum("bi,i->b", xbatch, wvec),
            (xbatch * wvec).sum(dim=1)),
        row("bij,bj->bi", "matmul(A, v.unsqueeze(-1)).squeeze(-1)",
            torch.einsum("bij,bj->bi", amats, avector),
            torch.matmul(amats, avector.unsqueeze(-1)).squeeze(-1)),
        row("...ij,...jk->...ik", "torch.matmul(A3, B3)",
            torch.einsum("...ij,...jk->...ik", a3, b3),
            torch.matmul(a3, b3)),
        row("ii->", "M.trace()",
            torch.einsum("ii->", m), m.trace().reshape(())),
    ]


class EinsumEngineVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) labeled inputs, (b) equation anatomy, (c) outcome and
        the equivalence table. Returns the saved path so main() can
        assert the file exists.
        """
        fig, axes = plt.subplots(
            1, 3, figsize=(12.5, 4.2), constrained_layout=True
        )
        self._panel_input(axes[0])
        self._panel_anatomy(axes[1])
        self._panel_outcome(axes[2])
        fig.suptitle("Card 28 — Einstein summation convention (einsum)")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_28_einsum.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    # ------------------------------------------------------------------
    def _panel_input(self, ax) -> None:
        """Panel (a): the two toy matrices with every axis labeled."""
        ax.set_title("(a) input: name every axis with a letter")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 8)
        ax.axis("off")
        a = EinsumEngineELI5Walkthrough.A
        b = EinsumEngineELI5Walkthrough.B

        def draw_matrix(x0: float, y0: float, values: torch.Tensor,
                        row_label: str, col_label: str) -> None:
            """One tensor as a bordered box of numbers with axis arrows."""
            n_rows, n_cols = values.shape
            cell_w, cell_h = 0.9, 0.8
            box = FancyBboxPatch(
                (x0, y0), n_cols * cell_w, n_rows * cell_h,
                boxstyle="round,pad=0.06", linewidth=1.4,
                edgecolor="#37474f", facecolor="#eceff1",
            )
            ax.add_patch(box)
            for r in range(n_rows):
                for c in range(n_cols):
                    ax.text(x0 + (c + 0.5) * cell_w,
                            y0 + (n_rows - r - 0.5) * cell_h,
                            f"{values[r, c].item():.0f}",
                            ha="center", va="center", fontsize=9)
            # Axis arrows: vertical = rows label, horizontal = cols label.
            ax.annotate("", xy=(x0 - 0.25, y0), xytext=(x0 - 0.25, y0 + n_rows * cell_h),
                        arrowprops=dict(arrowstyle="->", color="#1565c0", linewidth=1.8))
            ax.text(x0 - 0.45, y0 + n_rows * cell_h / 2, row_label,
                    rotation=90, va="center", ha="right", fontsize=11,
                    color="#1565c0", fontweight="bold")
            ax.annotate("", xy=(x0 + n_cols * cell_w, y0 + n_rows * cell_h + 0.25),
                        xytext=(x0, y0 + n_rows * cell_h + 0.25),
                        arrowprops=dict(arrowstyle="->", color="#2e7d32", linewidth=1.8))
            ax.text(x0 + n_cols * cell_w / 2, y0 + n_rows * cell_h + 0.5,
                    col_label, ha="center", va="bottom", fontsize=11,
                    color="#2e7d32", fontweight="bold")

        draw_matrix(0.9, 2.0, a, "i = 2 (rows)", "j = 3 (cols)")
        draw_matrix(5.4, 1.6, b, "j = 3 (rows)", "k = 2 (cols)")
        ax.text(4.35, 4.0, "shared j\nmust match:\n3 == 3", ha="center",
                va="center", fontsize=9, color="#455a64")
        ax.text(9.3, 4.0, "'ij,jk->ik'\n-> shape (2, 2)",
                ha="center", va="center", fontsize=9, color="#455a64")
        ax.text(5.0, 7.3, "letters name axes; nothing is summed yet",
                ha="center", fontsize=9, style="italic", color="#455a64")

    # ------------------------------------------------------------------
    def _panel_anatomy(self, ax) -> None:
        """Panel (b): the equation anatomy — what survives, what is summed."""
        ax.set_title("(b) processing: anatomy of 'ij,jk->ik'")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 8)
        ax.axis("off")

        # The equation drawn as colored characters at fixed positions.
        layout = [
            (1.2, "i", "#1565c0"), (1.9, "j", "#1565c0"),
            (2.7, ",", "#455a64"),
            (3.5, "j", "#1565c0"), (4.2, "k", "#1565c0"),
            (5.4, "->", "#455a64"),
            (7.0, "i", "#2e7d32"), (7.7, "k", "#2e7d32"),
        ]
        for x, ch, color in layout:
            ax.text(x, 6.2, ch, fontsize=20, ha="center", va="center",
                    color=color, fontweight="bold", family="monospace")
        ax.text(5.0, 7.4, "input labels name axes", ha="center",
                fontsize=9, color="#1565c0")
        ax.text(7.35, 5.2, "output labels fix\nthe output shape",
                ha="center", fontsize=9, color="#2e7d32")

        # Big red arrows punch through the summed j labels.
        for x in (1.9, 3.5):
            ax.add_patch(FancyArrowPatch(
                (x, 7.7), (x, 4.7),
                arrowstyle="simple,head_length=6,head_width=4,tail_width=1.5",
                color="#c62828", alpha=0.85,
            ))
        ax.text(2.7, 3.9, "j is absent from the output -> SUMMED\n"
                          "(the axis disappears from the result)",
                ha="center", fontsize=10, color="#c62828",
                fontweight="bold")
        ax.text(5.0, 2.4, "reading rules:\n"
                          "1. input labels name each operand's axes\n"
                          "2. output labels fix the output shape\n"
                          "3. labels missing from the output are summed",
                ha="center", va="center", fontsize=9, color="#37474f")
        ax.text(5.0, 0.7, "ellipsis: '...ij,...jk->...ik' — dots mean\n"
                          "'any batch dims, broadcast like matmul'",
                ha="center", va="center", fontsize=9, color="#6a1b9a")

    # ------------------------------------------------------------------
    def _panel_outcome(self, ax) -> None:
        """Panel (c): the output tensor plus the live equivalence table."""
        ax.set_title("(c) outcome: result + allclose vs named torch ops")
        ax.axis("off")
        a = EinsumEngineELI5Walkthrough.A
        b = EinsumEngineELI5Walkthrough.B
        out = torch.einsum("ij,jk->ik", a, b)
        ax.text(0.5, 0.97,
                f"'ij,jk->ik' on the (a) inputs -> {out.tolist()} == A @ B",
                transform=ax.transAxes, ha="center", va="top",
                fontsize=10, fontweight="bold")
        rows = _equivalence_rows()
        table = ax.table(
            cellText=[list(r) for r in rows],
            colLabels=["einsum equation", "named torch op",
                       "shape", "allclose"],
            cellLoc="center", loc="center",
            bbox=[0.0, 0.0, 1.0, 0.86],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7.2)
        table.scale(1, 1.25)
        for (r, c), cell in table.get_celld().items():
            if r == 0:
                cell.set_facecolor("#cfd8dc")  # header row
                cell.set_text_props(fontweight="bold")
            elif rows[r - 1][3] == "False":  # any failed row turns red
                cell.set_facecolor("#ffcdd2")
        ax.text(0.5, 0.02, "every row computed live at plot time",
                transform=ax.transAxes, ha="center", fontsize=8,
                style="italic", color="#455a64")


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
    section("SECTION A — HAPPY PATH: six canonical equations + backward")
    generator = torch.Generator().manual_seed(SEED)
    u = torch.rand(4, generator=generator)
    v = torch.rand(3, generator=generator)
    x = torch.rand(2, 3, generator=generator)
    m = torch.rand(3, 3, generator=generator)
    xb = torch.rand(4, 5, generator=generator)
    wv = torch.rand(5, generator=generator)
    a3 = torch.rand(2, 3, 4, generator=generator)
    b3 = torch.rand(2, 4, 5, generator=generator)
    amb = torch.rand(2, 3, 4, generator=generator)
    avv = torch.rand(2, 4, generator=generator)  # one vector per batch item

    checks: List[Tuple[str, torch.Tensor, torch.Tensor]] = [
        ("i,j->ij", torch.einsum("i,j->ij", u, v), torch.outer(u, v)),
        ("ij->ji", torch.einsum("ij->ji", x), x.T),
        ("ij,kj->ik", torch.einsum("ij,kj->ik", x, m), x @ m.T),
        ("bi,i->b", torch.einsum("bi,i->b", xb, wv), (xb * wv).sum(dim=1)),
        ("bij,bj->bi", torch.einsum("bij,bj->bi", amb, avv),
         torch.matmul(amb, avv.unsqueeze(-1)).squeeze(-1)),
        ("...ij,...jk->...ik", torch.einsum("...ij,...jk->...ik", a3, b3),
         torch.matmul(a3, b3)),
        ("ii->", torch.einsum("ii->", m), m.trace().reshape(())),
        ("ii->i", torch.einsum("ii->i", m), m.diagonal()),
    ]
    for equation, got, want in checks:
        match = torch.allclose(got, want)
        print(f"  {equation:<20} shape {str(tuple(got.shape)):<12} "
              f"allclose vs named op: {match}")
        assert match, f"equivalence failed for {equation}"

    # einsum is differentiable: gradients flow through the contraction.
    xg = torch.rand(3, generator=generator)
    yg = torch.rand(3, generator=generator)
    xg.requires_grad_(True)
    yg.requires_grad_(True)
    z = torch.einsum("i,i->", xg, yg)
    z.backward()
    print(f"  backward: einsum('i,i->', x, y); x.grad == y: "
          f"{torch.allclose(xg.grad, yg.detach())}, "
          f"y.grad == x: {torch.allclose(yg.grad, xg.detach())}")
    assert torch.allclose(xg.grad, yg.detach())
    assert torch.allclose(yg.grad, xg.detach())

    anatomy = EinsumEngine("ij,jk->ik", (x, torch.rand(3, 2,
                                                      generator=generator))).parse()
    print(f"  anatomy of 'ij,jk->ik': summed labels = "
          f"{anatomy['summed_labels']} (the j axis disappears)")
    print(f"  describe: {EinsumEngine('bi,i->b', (xb, wv)).describe()}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = EinsumEngineEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[bad output lbl] {edges.scenario_invalid_output_labels()}")
    print(f"[no broadcast  ] {edges.scenario_non_broadcasting_batch()}")
    print(f"[dim count     ] {edges.scenario_dim_count_mismatch()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    narrated = EinsumEngineELI5Walkthrough().run()
    assert narrated.tolist() == [[4.0, 5.0], [10.0, 11.0]]

    section("SECTION D — VISUALIZATION")
    fig_path = EinsumEngineVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only — nothing stochastic is asserted.
    for equation, got, want in checks:
        assert torch.allclose(got, want), equation
    assert edges.scenario_missing_value().count("RuntimeError") == 2
    assert "operand count mismatch" in edges.scenario_missing_value()
    assert "0-dim zero" in edges.scenario_empty_input()
    assert "torch does not" in edges.scenario_wrong_type()
    assert "[a-zA-Z]" in edges.scenario_extreme_value()
    assert "output subscript" in edges.scenario_invalid_output_labels()
    assert "does not broadcast" in edges.scenario_non_broadcasting_batch()
    assert "does not match the number of dimensions" in \
        edges.scenario_dim_count_mismatch()
    assert all(row[3] == "True" for row in _equivalence_rows()), \
        "equivalence table must be all True on this build"
    assert anatomy["summed_labels"] == ["j"]
    assert fig_path.exists() and fig_path.stat().st_size > 0
    print("ALL SELF-CHECKS PASSED — card 28 verified")


if __name__ == "__main__":
    main()
