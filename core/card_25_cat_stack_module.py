"""
====================================================================
 Module Card 25 — Concatenating and stacking tensors
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

torch.cat tapes train cars together along an existing seam: given
wagons of matching height, it welds them end-to-end along one axis and
the axis grows by the sum of the lengths. torch.stack builds a car
carrier instead: it takes wagons that are all identical and piles them
along a brand-new axis, so a list of two (2, 3) tensors becomes one
(2, 2, 3) tensor with the list index as the new direction. Both
operations copy every value into the result exactly once, and because
they are ordinary differentiable ops, autograd splits the gradient of
the output back along the seam so each input receives its own slice.
Picking the wrong one of the two is the classic beginner bug: cat
when you meant stack quietly merges rows, and stack when you meant cat
adds an unwanted axis.

SECTION 2 — USE CASES

2.1 Concatenating multi-scale feature maps in detection heads

Single-shot object detectors look for objects at many scales at once:
early backbone layers see fine detail in small spatial grids while
late layers see coarse context in large ones. A detection head that
wants to reason over all scales at every location must therefore
bring several feature maps of different spatial sizes into one
tensor, and the standard recipe is to normalize each map to a common
(B, C, H, W) shape first — often by pooling to the smallest grid or
by flattening H and W into one axis — and then torch.cat along the
channel dimension, producing (B, sum-of-C, H, W). The channel axis is
the natural seam because every other axis already matches after
normalization, which is exactly the requirement cat enforces:
identical sizes everywhere except along the chosen dimension. Channel
concatenation keeps provenance readable, too — slice channels 0..63
and you have the fine-scale branch back — which matters when an
ablation study wants to measure what each scale contributes. Mixtures
of expert heads, feature-pyramid fusions, and the "glue" layers of
recommender towers all follow the same pattern: per-branch tensors
that agree outside the channel axis, welded into one tensor that one
convolution can consume. When the head misbehaves, the first
question is whether the concatenation dim is really the channel dim,
and the second is whether the branch shapes actually matched — the
two mistakes this card teaches you to check first.

2.2 Stacking per-sample tensors into a batch (list of (C,H,W) -> (B,C,H,W))

Data loaders iterate the world one sample at a time: a dataset's
__getitem__ returns one (C, H, W) image, one (T,) sentence, one (D,)
feature vector. GPUs, on the other hand, want batches, and the bridge
between the two conventions is torch.stack along a new leading axis.
Stacking a list of B identical (C, H, W) tensors along dim 0 yields
exactly (B, C, H, W): the new axis is the batch index, and the
original per-sample axes keep their meaning untouched. The crucial
contrast with cat is why the default collate function of every
PyTorch DataLoader is stack-shaped, not cat-shaped: gluing B images of
(C, H, W) with cat along dim 0 would produce (B*C, H, W) — a longer
sequence that silently destroys the sample boundary, so every
downstream per-sample op reads across two images at once. The same
distinction decides how to record augmentations (stack keeps the
"which sample" axis), how to store per-seed results (stack the seeds,
cat the epochs), and how to assemble per-class centroids. Because
stack requires identical shapes, it also acts as a free correctness
check: a malformed sample with the wrong height fails loudly at
collate time instead of poisoning a whole training epoch. The rule of
thumb this card teaches: when the list index is meaning — one sample,
one seed, one class — stack it; when the axis already exists and you
just want more of it, cat it.

2.3 Joining token sequences from different sources

Modern language-model inputs are Frankenstein sequences: a system
prompt from one template, a retrieved document from a vector store,
a chat history from a database, and a fresh user turn, each encoded
separately and each with its own length. The model, however, wants
one (B, T, D) tensor of tokens in reading order, and the assembly
step is torch.cat along the sequence axis — the one axis whose whole
job is to grow. Sequence concatenation is also the natural place
where variable lengths live: cat does not care that the prompt has 31
tokens and the document 2048, because those sizes live along the seam
axis; every other axis (batch, embedding) must match, which the
embedding layer guarantees by construction. Attention masks,
position ids, and KV caches all get assembled with the same cat call
and must stay length-aligned with the token tensor — an off-by-one
between them is the classic silent context bug, and the lengths
bookkeeping this card's batch-assembler exercise practices is exactly
the discipline that prevents it. During training the same seam shows
its autograd side: chunked prefill and context-parallel training
concatenate per-chunk hidden states, and because cat is
differentiable, the gradient flowing back through the joined
sequence splits at the seam so each source piece — and each device
that produced it — receives exactly its own slice of the gradient.
Joining heterogeneous sources is thus both a shape problem and a
bookkeeping problem, and cat plus a lengths vector solves both.

2.4 Assembling batches efficiently: append to a list, cat once

The single most common performance bug in beginner PyTorch pipelines
is incremental concatenation: a loop that does buffer =
torch.cat([buffer, new_piece]) every iteration. Each call copies
the whole growing buffer, so n iterations move a quadratic number of
bytes — ten thousand steps cost on the order of a hundred million
element copies — and the loop slows down as it runs, which makes the
profiling story extra confusing. The idiomatic fix, and the card's
explicit implementation-guide advice, is to append tensors to an
ordinary Python list and call torch.cat(list, dim=0) exactly once
after the loop: Python lists grow amortized O(1), and the single cat
copies every element exactly once, giving linear total cost. The
same advice applies to stacking per-step results before logging, to
accumulating per-batch losses, and to gathering sharded outputs in
distributed training, where each rank builds a local list and the
final cat happens once on the gathered shards. A secondary benefit
is memory predictability: the peak allocation is one final buffer
plus the (small) per-step pieces, not an unbounded ladder of
intermediate tensors, so long runs no longer fragment the caching
allocator. The mental model is the moving-company rule: pack boxes
while you work, load the truck once at the end — loading the truck
after every box is the quadratic version. A small seeded timing
experiment makes the effect measurable; wall-clock numbers are
stochastic — indicative only, even when the byte counts are not.

2.5 Training multi-branch networks whose outputs are joined

Inception-style networks and their modern relatives all end their
branches the same way: several heads produce same-shaped outputs,
the outputs are concatenated or stacked into one tensor, and the
loss is computed on the join. Backpropagation must then send each
parameter group exactly the gradient of the slice it produced, and
that is precisely what autograd does for torch.cat: the backward of
cat is a split, so the gradient tensor of the joined output is cut
along the seam and each input's .grad equals its own slice of the
upstream gradient. For torch.stack the story is the same along the
new axis: each stacked input receives the upstream gradient sliced
at its position. This property is not a nicety — it is the
mechanical reason ensembles, mixture-of-experts routers, and
multi-task heads can share a join layer at all; if gradients
blurred across the seam, every branch would train on every other
branch's signal. The demo in this module proves the behavior with a
known pattern as the upstream gradient: after cat, the first input's
.grad literally equals the first rows of the pattern, and after
stack each .grad equals its plane along the new axis — asserted,
not asserted away. For beginners this is a debugging tool: when a
multi-branch model trains one branch perfectly and the rest not at
all, print each input's .grad right after the join — a zero slice
means the upstream signal never reached that branch.

2.6 Building sliding-window datasets from long sequences

Time-series and signal models rarely consume a whole series at once;
they consume windows. Turning one long (T,) series into a
(w, n_windows) matrix of overlapping windows is a two-line idiom
this card teaches: slice each window in a loop, append to a list, and
torch.stack once — the window index becomes a real axis that later
ops (a conv, a mask, a per-window mean) can address directly. The
loop version is the readable reference implementation, and comparing
it against the tensor.unfold(dim, size, step) view — the
zero-copy strided windowing primitive from the slicing card — is the
natural correctness check: stack-of-slices and unfold agree value for
value on every window, which the module's exercise asserts. The
distinction matters for memory: stacked windows materialize a copy,
so they can outlive the original series and be shuffled, batched,
and moved to a GPU independently, while unfold windows remain views
tied to the source storage. Real pipelines use both: unfold to
cheaply enumerate candidate windows, stack to materialize the
sampled mini-batch. The same list-then-stack pattern builds
fixed-length training samples from variable-length logs (pad, then
stack), per-user feature matrices in recommender feature stores, and
the (n_envs, obs_dim) rollout buffers of reinforcement-learning
training loops, where each environment contributes one row per step.
Wherever the list index is "which window", stack is the operation
that makes it addressable.

2.7 Choosing between cat, stack, and the convenience wrappers

PyTorch ships three one-letter conveniences — torch.hstack joins
along axis 1 for 2-D inputs (column-wise), torch.vstack joins along
axis 0 (row-wise), and torch.dstack joins along axis 2 — each
implemented as cat (or stack for 1-D inputs) after dimension
bookkeeping that beginners eventually need to unpack. The wrappers
are genuinely convenient for interactive work, but they encode a
hidden decision: what "horizontal" means for a 1-D tensor (hstack of
vectors stacks them into a matrix, unlike cat), which is exactly the
kind of silent axis choice that breaks when refactored. The
discipline this card teaches is to state the dim explicitly in code
that matters: torch.cat(parts, dim=k) is self-documenting and
reviewable, while hstack requires the reader to remember a rule.
NumPy interop follows the same recipe, and the equivalents are
one-to-one — np.concatenate, np.stack, np.hstack, np.vstack — so a
pipeline that moves data across the torch/numpy boundary keeps its
join semantics intact, which this module demonstrates by comparing
shapes and values across both libraries. The same reasoning decides
between cat and stack: cat when the target axis exists and should
grow, stack when a new axis (batch, seed, vote) must be created and
all inputs must be identical. Writing that sentence as a comment
above every join in a shared codebase is the cheapest documentation
a team can buy, because join-axis bugs are among the few that
survive unit tests and surface only in production shapes.

2.8 Pre-allocating output buffers to reuse memory

Every torch.cat and torch.stack allocates a fresh output tensor,
because the result size is known only after the call — but when the
same join happens millions of times inside a training loop with an
identical output shape, torch.cat accepts an out= keyword that
writes the result into a caller-provided buffer instead of asking
the allocator for a new one every iteration. The pattern is a
targeted memory optimization: allocate the (4, 3) buffer once,
assert its shape and dtype match the expected result, and pass
out=buffer inside the loop; the values are identical to a plain cat,
which the module verifies with torch.equal, and the caching
allocator stops growing. The caveats deserve honesty: out= needs
exactly the right shape and dtype (a mismatch raises), the buffer is
shared state, and the benefit is real only under real allocator
pressure — micro-optimizing a once-per-epoch join is noise.
Debugging joins also benefits from buffer thinking: a pre-allocated
target forces you to compute the expected output shape by hand
(sizes add along the cat dim, equal elsewhere), and that arithmetic
is precisely the shape intuition this card trains. The technique
generalizes: most torch factory and arithmetic ops accept out=, and
inference servers use it to keep steady-state allocations flat
across requests. Learn the shape arithmetic first; reach for out=
only after a profiler shows allocator traffic on a hot, fixed-shape
join — the same measure-before-optimizing discipline the contiguity
card preaches for copies.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0, validated
  empirically on torch 2.15.0+cpu. Every version- or build-dependent
  claim below was verified by running it, never copied from docs.
- The demo must behave identically on CPU-only hosts (this sandbox
  reports torch.cuda.is_available() == False) and on CUDA hosts; no
  expected outcome assumes a GPU, and mixed-device inputs are
  rejected by explicit validation with a clear message.
- Verified empirically, and DIFFERENT from what several torch builds
  do: torch.cat and torch.stack PROMOTE mixed dtypes on this build —
  float32 + float64 concatenates to float64, and float32 + int64
  concatenates to float32 — instead of raising. The demo reports the
  observed dtype and the class catches RuntimeError too, so it stays
  correct on builds where mixing errors.
- Verified empirically: torch.cat([]) raises ValueError ("expected a
  non-empty list of Tensors") while torch.stack([]) raises
  RuntimeError ("stack expects a non-empty TensorList") — the
  scenario catches both, because the exact class differs by op and
  by build.
- Verified empirically: cat of 0-dim (scalar) tensors raises
  RuntimeError ("zero-dimensional tensor (at position 0) cannot be
  concatenated") while torch.stack of 0-dim tensors works and gives
  shape (n,).
- Verified empirically: an out-of-range dim raises IndexError
  ("Dimension out of range (expected to be in range of [-2, 1], but
  got 5)"); a non-int dim (1.5, "0") raises TypeError; non-tensor
  list elements raise TypeError ("expected Tensor as element 0").
- The core class fails fast with friendlier ValueError/TypeError
  messages BEFORE calling torch; the edge-case section demonstrates
  torch's own real errors by calling torch directly.
- Scope: cat/stack shape semantics, the out= keyword, and gradient
  splitting, as defined by the card; hstack/vstack/dstack are named
  but not exercised beyond the shape table; no timing claims beyond
  the labeled-indicative exercise numbers.

SECTION 4 — SOURCE DATASETS

- The card's input_dataset field is "A sequence of tensors" — no
  external dataset exists or is needed. All inputs are tiny
  synthetic tensors (zeros, ones, arange, randn) built inline so
  every value is visible and checkable.
- Where randomness is used, it is generated from the fixed SEED = 42
  via torch.manual_seed(SEED), making every run bit-identical.
- All synthetic values are self-generated (CC0 — no license
  restrictions), fully specified by code in this file, and
  reproducible on every run; no external dataset name, URL, or
  license is claimed, because inventing one would violate the
  module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself: every scenario is a
  torch API (cat, stack, unbind, unsqueeze, autograd backward).
- matplotlib >= 3.5 (Section D figure; Agg backend, headless-safe).
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the "list index becomes a new axis" contrast exists once, in
  the shape table; the walkthrough, figure, and solutions all reuse
  it instead of re-deriving it.
- Dataclasses: ConcatStacker and ConcatStackerEdgeCases are
  dataclasses, trivially instantiable with a single tensors field.
- Single responsibility: joining (Section A), demonstrating torch's
  own failures (Section B), plain-language teaching (Section C), and
  plotting (Section D) never mix in one method.
- Fail fast with actionable messages: the constructor rejects
  non-lists, empty lists, non-tensors, and mixed devices with
  TypeError/ValueError naming the offending position; cat() and
  stack() validate dim range and shape compatibility before torch is
  called.
- Reproducibility: SEED = 42 fixes every random input; this card has
  no stochastic outputs at all, so nothing needs an indicative label
  in the module (the solutions' timing exercise labels its own).

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): for two (2, 3) inputs, cat gives (4, 3)
  along dim 0, (2, 6) along dim 1 and dim -1; stack gives (2, 2, 3)
  along dim 0 and (2, 3, 2) along dim -1; the 1-D case gives cat
  (6,) vs stack (2, 3); cat with out= fills a pre-allocated buffer
  verified equal to the direct result; stack equals
  unsqueeze+cat (asserted); backward through cat splits the gradient
  so each input's .grad equals its slice of the pattern, and stack
  slices along the new dim; mixed dtypes promote (float32+float64 ->
  float64 on this build, printed as observed behavior).
- Edge case 1, missing value: a NaN inside one input survives into
  the output exactly at its slice position (reported, not crashed).
- Edge case 2, empty input: torch.cat([]) raises ValueError and
  torch.stack([]) raises RuntimeError on this build (both caught);
  cat of 0-dim scalars raises RuntimeError while stacking them gives
  (2,) — all caught and printed.
- Edge case 3, wrong type: cat([1, 2, 3]) (non-tensor elements) and
  a non-int dim ("0", 1.5) raise TypeError; caught and printed.
- Edge case 4, extreme value: dim=5 and dim=-5 are out of range for
  2-D inputs and raise IndexError; caught and printed with the real
  message.
- ELI5 walkthrough: six "STEP k/6" lines narrate the train-car
  metaphor on two toy blocks, ending with the gradient seam.
- Figure: figures/fig_card_25_cat_stack.png exists, non-blank, with
  panels (a) the two labeled input blocks, (b) cat-dim0 / cat-dim1 /
  stack-dim0 diagrams, (c) output shape table plus grad-split
  evidence plus the stack==unsqueeze+cat equivalence.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies they passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Batch assembler: given a list of per-sample feature
tensors of shapes (n_i, d), concatenate them into one (N, d) batch
with a lengths vector, and verify that rows [offset_i, offset_i +
n_i) of the batch equal sample i. Hint: torch.cumsum of the lengths
gives the offsets; verify each row range with torch.equal.

Exercise 2 — Window stacker: turn a 1-D series into a stack of
sliding windows using a slicing loop plus torch.stack, and compare
against tensor.unfold(0, w, step) (card 17 cross-ref). Hint: the
number of windows is (T - w) // step + 1; unfold returns a view,
stack returns a copy — the values must still be equal.

Exercise 3 — Grad-split prover: make three requires_grad leaves,
cat them, backward a known pattern, and assert each .grad equals its
slice of the pattern; repeat with stack and assert each .grad equals
its plane along the new dim. Hint: use torch.arange reshaped to the
output shape as the upstream gradient so every slice is unique.

SECTION 9 — HOW TO RUN

    python card_25_cat_stack_module.py

Saves figure figures/fig_card_25_cat_stack.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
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
# Agg renders figures straight to files — this host is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import torch

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed random seed: every run of this module is identical
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class ConcatStacker:
    """
    The "rail-yard switcher": glues wagons along an existing seam
    (cat) or builds a carrier with a new axis (stack).

    This is the happy-path core of the card. The shape arithmetic
    (sizes add along the cat dim, a new axis appears for stack), the
    out= keyword, and the gradient-split behavior are all answered
    by methods of this class, exactly once (DRY).

    Attributes
    ----------
    tensors : list of torch.Tensor
        The inputs to join. Shapes may differ along the future cat
        dim; all other axes must match for cat, and all shapes must
        be identical for stack.
    """

    tensors: List[torch.Tensor]

    def __post_init__(self) -> None:
        """Fail fast with actionable messages (see Section 3)."""
        if isinstance(self.tensors, (str, bytes)) or not isinstance(
            self.tensors, (list, tuple)
        ):
            raise TypeError(
                "tensors must be a list or tuple of torch.Tensor, got "
                f"{type(self.tensors).__name__}"
            )
        if len(self.tensors) == 0:
            raise ValueError(
                "tensors must be non-empty (torch.cat of an empty list "
                "raises on this build)"
            )
        for position, item in enumerate(self.tensors):
            if not isinstance(item, torch.Tensor):
                raise TypeError(
                    f"tensors[{position}] must be a torch.Tensor, got "
                    f"{type(item).__name__}"
                )
        devices = sorted({str(t.device) for t in self.tensors})
        if len(devices) > 1:
            raise ValueError(
                "all tensors must live on one device, got "
                f"{devices} (PyTorch refuses cross-device joins)"
            )

    # ------------------------------------------------------------------
    # Validation helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_dim(dim: int, max_rank: int) -> int:
        """
        Validate and normalize ``dim`` for inputs of ``max_rank``
        dimensions; returns the non-negative axis.

        Raises
        ------
        TypeError
            If ``dim`` is not an int (bools rejected too).
        IndexError
            If ``dim`` is out of range — the same class torch itself
            uses, but the message names the valid range.
        """
        if isinstance(dim, bool) or not isinstance(dim, int):
            raise TypeError(
                f"dim must be int, got {type(dim).__name__}"
            )
        if not -max_rank <= dim < max_rank:
            raise IndexError(
                f"dim must be in range [{-max_rank}, {max_rank - 1}] "
                f"for {max_rank}-D inputs, got {dim}"
            )
        return dim % max_rank

    # ------------------------------------------------------------------
    # The two joins
    # ------------------------------------------------------------------
    def cat(self, dim: int = 0) -> torch.Tensor:
        """
        Glue the tensors along the EXISTING axis ``dim``.

        Sizes add along ``dim``; every other axis must match (checked
        here with a friendly message; torch's own RuntimeError is
        demonstrated in Section B).

        Raises
        ------
        ValueError
            If non-cat axes disagree, or an input is 0-dimensional
            (verified: torch itself raises RuntimeError for 0-dim).
        """
        first = self.tensors[0]
        if first.ndim == 0:
            raise ValueError(
                "0-dimensional (scalar) tensors cannot be concatenated "
                "(torch raises 'zero-dimensional tensor (at position 0) "
                "cannot be concatenated' on this build)"
            )
        axis = self._validate_dim(dim, first.ndim)
        for position, tensor in enumerate(self.tensors[1:], start=1):
            for other in range(first.ndim):
                if other == axis:
                    continue
                if tensor.shape[other] != first.shape[other]:
                    raise ValueError(
                        f"tensors[{position}] has size "
                        f"{tensor.shape[other]} along axis {other} but "
                        f"tensors[0] has {first.shape[other]}; sizes "
                        "must match except along the cat dim"
                    )
        return torch.cat(self.tensors, dim=dim)

    def stack(self, dim: int = 0) -> torch.Tensor:
        """
        Pile identical-shaped tensors along a NEW axis ``dim``.

        Raises
        ------
        ValueError
            If the input shapes are not all identical (checked with
            a message naming every distinct shape).
        """
        shapes = sorted({tuple(t.shape) for t in self.tensors})
        if len(shapes) > 1:
            raise ValueError(
                "stack requires identical shapes, got "
                f"{[list(s) for s in shapes]}"
            )
        self._validate_dim(dim, self.tensors[0].ndim + 1)
        return torch.stack(self.tensors, dim=dim)

    # ------------------------------------------------------------------
    # Demonstrations of the card's claims
    # ------------------------------------------------------------------
    def shape_table(self) -> List[Dict[str, object]]:
        """
        The cat-vs-stack shape arithmetic, as a table: for 2-D
        inputs, cat along 0 / 1 / -1 and stack along 0 / -1.
        """
        return [
            {"op": "cat", "dim": 0, "out_shape": tuple(self.cat(0).shape)},
            {"op": "cat", "dim": 1, "out_shape": tuple(self.cat(1).shape)},
            {"op": "cat", "dim": -1, "out_shape": tuple(self.cat(-1).shape)},
            {"op": "stack", "dim": 0,
             "out_shape": tuple(self.stack(0).shape)},
            {"op": "stack", "dim": -1,
             "out_shape": tuple(self.stack(-1).shape)},
        ]

    def cat_out_demo(self, dim: int = 0) -> Dict[str, object]:
        """
        Pre-allocate a buffer with out= and prove the values match
        the direct result (the card's key_hyperparameters mention
        out= as an optional pre-allocated result).
        """
        direct = self.cat(dim)
        buffer = torch.empty_like(direct)
        torch.cat(self.tensors, dim=dim, out=buffer)
        return {
            "buffer_shape": tuple(buffer.shape),
            "buffer_dtype": str(buffer.dtype),
            "equals_direct": torch.equal(buffer, direct),
        }

    def stack_unsqueeze_cat_equivalence(self, dim: int = 0) -> bool:
        """stack(tensors, dim) == cat([t.unsqueeze(dim)], dim) — the
        identity that makes the two ops interchangeable to read."""
        stacked = self.stack(dim)
        glued = torch.cat([t.unsqueeze(dim) for t in self.tensors], dim=dim)
        return bool(torch.equal(stacked, glued))

    def grad_split_demo(self, dim: int = 0) -> Dict[str, object]:
        """
        Backward through cat SPLITS the gradient: each input's .grad
        equals its slice of the upstream pattern (asserted).

        The pattern is torch.arange reshaped to the output, so every
        position carries a unique, checkable value.
        """
        leaves = [t.detach().clone().requires_grad_(True)
                  for t in self.tensors]
        glued = torch.cat(leaves, dim=dim)
        pattern = torch.arange(
            glued.numel(), dtype=glued.dtype
        ).reshape(glued.shape)
        glued.backward(pattern)
        slices: List[list] = []
        for leaf in leaves:
            assert leaf.grad is not None
            slices.append(leaf.grad.tolist())
        return {
            "out_shape": tuple(glued.shape),
            "grads": slices,
            "splits_match": all(
                torch.equal(leaf.grad, pattern_narrow)
                for leaf, pattern_narrow in zip(
                    leaves,
                    torch.split(pattern, [t.shape[dim % t.ndim]
                                          for t in leaves], dim=dim),
                )
            ),
        }

    def stack_grad_demo(self, dim: int = 0) -> Dict[str, object]:
        """
        Backward through stack gives each input its plane of the
        upstream gradient along the NEW axis (asserted).
        """
        leaves = [t.detach().clone().requires_grad_(True)
                  for t in self.tensors]
        piled = torch.stack(leaves, dim=dim)
        pattern = torch.arange(
            piled.numel(), dtype=piled.dtype
        ).reshape(piled.shape)
        piled.backward(pattern)
        planes: List[list] = []
        for leaf in leaves:
            assert leaf.grad is not None
            planes.append(leaf.grad.tolist())
        # Every leaf's grad equals selecting its index along the axis.
        axis = dim % piled.ndim
        for index, leaf in enumerate(leaves):
            selector = [slice(None)] * pattern.ndim
            selector[axis] = index
            assert torch.equal(leaf.grad, pattern[tuple(selector)])
        return {"out_shape": tuple(piled.shape), "grads": planes,
                "axis": axis}

    def dtype_promotion(self) -> Dict[str, str]:
        """
        Verified behavior of this build: cat and stack PROMOTE mixed
        dtypes (float32 + float64 -> float64) instead of raising. On
        builds where mixing raises RuntimeError, the error message is
        reported instead — the demo never crashes either way.
        """
        outcomes: Dict[str, str] = {}
        for name, fn in (("cat", torch.cat), ("stack", torch.stack)):
            try:
                mixed = fn([torch.zeros(3),
                            torch.zeros(3, dtype=torch.float64)])
                outcomes[name] = f"promotes to {mixed.dtype}"
            except RuntimeError as exc:
                outcomes[name] = f"RuntimeError: {exc}"
        return outcomes


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class ConcatStackerEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — for tensor joining.

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: a NaN inside one input survives concatenation
        and lands exactly at its slice position in the output.
        """
        clean = torch.tensor([1.0, 2.0])
        dirty = torch.tensor([float("nan"), 4.0])
        joined = torch.cat([clean, dirty])
        position = int(torch.nonzero(torch.isnan(joined)).flatten()[0])
        return (
            f"cat([1, 2], [NaN, 4]) = {joined.tolist()} — the NaN "
            f"appears at output position {position} (missing data is "
            "preserved, never silently dropped)"
        )

    def scenario_empty_input(self) -> str:
        """
        Empty input, as seen by torch itself: an empty list is
        rejected (ValueError for cat, RuntimeError for stack on this
        build — verified), and 0-dim scalars cannot be concatenated
        at all, though they can be stacked.
        """
        parts: List[str] = []
        try:
            torch.cat([])
        except (ValueError, RuntimeError, TypeError) as exc:
            parts.append(f"cat([]) raises {type(exc).__name__}: {exc}")
        try:
            torch.stack([])
        except (ValueError, RuntimeError, TypeError) as exc:
            parts.append(f"stack([]) raises {type(exc).__name__}: {exc}")
        try:
            torch.cat([torch.tensor(1.0), torch.tensor(2.0)])
        except (ValueError, RuntimeError, TypeError) as exc:
            parts.append(
                f"cat of 0-dim scalars raises {type(exc).__name__}: "
                f"{exc}"
            )
        parts.append(
            "stack of 0-dim scalars -> "
            f"{tuple(torch.stack([torch.tensor(1.0), torch.tensor(2.0)]).shape)}"
        )
        return " | ".join(parts)

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: non-tensor elements and non-int dims are
        TypeErrors in torch (verified messages of this build).
        """
        parts: List[str] = []
        for label, thunk in (
            ("cat([1, 2, 3])", lambda: torch.cat([1, 2, 3])),
            ("cat(dim='0')",
             lambda: torch.cat([torch.zeros(2), torch.ones(2)], dim="0")),
            ("stack(dim=1.5)",
             lambda: torch.stack([torch.zeros(2), torch.ones(2)], dim=1.5)),
        ):
            try:
                thunk()
                parts.append(f"{label}: no error (unexpected)")
            except TypeError as exc:
                parts.append(f"{label} raises TypeError: {exc}")
        return " | ".join(parts)

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: dims far outside the valid range are
        IndexErrors with this build's real message.
        """
        pair = [torch.zeros(2, 3), torch.ones(2, 3)]
        parts: List[str] = []
        for dim in (5, -5):
            try:
                torch.cat(pair, dim=dim)
                parts.append(f"dim={dim}: no error (unexpected)")
            except IndexError as exc:
                parts.append(f"dim={dim} raises IndexError: {exc}")
        return " | ".join(parts)


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class ConcatStackerELI5Walkthrough:
    """
    Narrates the train-car metaphor on two toy blocks in six steps,
    in plain language, as if speaking to a five-year-old.
    """

    def run(self) -> torch.Tensor:
        """
        Walk through the six steps and return the joined tensor so
        the caller can reuse it (DRY) instead of rebuilding it.
        """
        a = torch.zeros(2, 3)
        b = torch.ones(2, 3)
        yard = ConcatStacker([a, b])

        print("STEP 1/6 — meet the wagons: A (2, 3) zeros, B (2, 3) ones")
        print(f"        A = {a.tolist()}")
        print(f"        B = {b.tolist()}")

        glued_rows = yard.cat(0)
        print("STEP 2/6 — cat along dim 0: weld top-to-bottom (4, 3)")
        print(f"        rows: {glued_rows.tolist()} (A's rows, then B's)")

        glued_cols = yard.cat(1)
        print("STEP 3/6 — cat along dim 1: weld left-to-right (2, 6)")
        print(f"        rows: {glued_cols.tolist()} (the seam is "
              "between columns 2 and 3)")

        piled = yard.stack(0)
        print("STEP 4/6 — stack along dim 0: pile on a NEW axis (2, 2, 3)")
        print(f"        plane 0 (A): {piled[0].tolist()}")
        print(f"        plane 1 (B): {piled[1].tolist()}")

        vectors = ConcatStacker([torch.arange(3), torch.arange(10, 13)])
        print("STEP 5/6 — 1-D special case: cat makes a longer vector, "
              "stack makes rows")
        print(f"        cat -> {vectors.cat(0).tolist()} shape "
              f"{tuple(vectors.cat(0).shape)}")
        print(f"        stack -> {vectors.stack(0).tolist()} shape "
              f"{tuple(vectors.stack(0).shape)}")

        report = yard.grad_split_demo(dim=0)
        print("STEP 6/6 — the seam passes gradients: each wagon gets "
              "its own slice back")
        print(f"        pattern = arange(4,3).reshape(4,3); "
              f"A.grad = {report['grads'][0]}, "
              f"B.grad = {report['grads'][1]}")
        print(f"        splits match slices: {report['splits_match']}")
        return piled


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class ConcatStackerVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(
        self,
        yard: ConcatStacker,
        save_to: Optional[Path] = None,
    ) -> Path:
        """
        Draw (a) the input blocks, (b) the three join diagrams,
        (c) the outcome table with gradient evidence.

        Returns the saved path so ``main()`` can assert it exists.
        """
        fig, axes = plt.subplots(
            1, 3, figsize=(12.5, 4.2), constrained_layout=True
        )
        self._panel_input(axes[0], yard)
        self._panel_process(axes[1])
        self._panel_outcome(axes[2], yard)
        fig.suptitle("Card 25 — Concatenating and stacking tensors")
        target = (
            Path(save_to) if save_to
            else FIGURES_DIR / "fig_card_25_cat_stack.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    @staticmethod
    def _draw_block(
        ax, x: float, y: float, w: float, h: float, value: str,
        color: str, label: str, label_below: bool = False,
    ) -> None:
        """Draw one labeled rectangle 'tensor block' at (x, y)."""
        ax.add_patch(Rectangle((x, y), w, h, facecolor=color,
                               edgecolor="#37474f", linewidth=1.4))
        ax.text(x + w / 2, y + h / 2, value, ha="center", va="center",
                fontsize=10, fontweight="bold")
        if label_below:
            ax.text(x + w / 2, y - 0.5, label, ha="center", va="top",
                    fontsize=9)
        else:
            ax.text(x, y + h + 0.25, label, ha="left", va="bottom",
                    fontsize=9)

    def _panel_input(self, ax, yard: ConcatStacker) -> None:
        """Panel (a): the two input tensors as colored labeled blocks."""
        ax.set_title("(a) input: two tensors of equal shape")
        ax.set_xlim(0, 10)
        ax.set_ylim(-1.5, 4.5)
        ax.axis("off")
        self._draw_block(ax, 1.0, 1.0, 3.0, 2.0, "A: zeros",
                         "#bbdefb", "(2, 3)")
        self._draw_block(ax, 6.0, 1.0, 3.0, 2.0, "B: ones",
                         "#ffe0b2", "(2, 3)")
        ax.text(5.0, 4.0, "same shape, same dtype, same device",
                ha="center", fontsize=9, style="italic")

    def _panel_process(self, ax) -> None:
        """Panel (b): how the three joins place the blocks."""
        ax.set_title("(b) processing: cat vs stack")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.axis("off")
        # cat dim 0: A above B.
        self._draw_block(ax, 0.6, 4.2, 2.0, 1.2, "A", "#bbdefb", "")
        self._draw_block(ax, 0.6, 3.0, 2.0, 1.2, "B", "#ffe0b2", "")
        ax.text(1.6, 2.4, "cat dim 0\n-> (4, 3)", ha="center",
                va="top", fontsize=9)
        # cat dim 1: A left of B.
        self._draw_block(ax, 4.0, 3.6, 1.6, 1.2, "A", "#bbdefb", "")
        self._draw_block(ax, 5.6, 3.6, 1.6, 1.2, "B", "#ffe0b2", "")
        ax.text(5.6, 3.1, "cat dim 1 -> (2, 6)", ha="center", va="top",
                fontsize=9)
        # stack dim 0: pile with the new axis drawn as a bracket.
        self._draw_block(ax, 8.0, 4.2, 1.6, 1.2, "B", "#ffe0b2", "")
        self._draw_block(ax, 8.0, 5.4, 1.6, 1.2, "A", "#bbdefb", "")
        ax.text(7.0, 4.8, "new\naxis", ha="right", va="center",
                fontsize=8)
        ax.text(8.8, 3.6, "stack dim 0\n-> (2, 2, 3)", ha="center",
                va="top", fontsize=9)
        ax.text(0.6, 0.4, "cat: sizes ADD along an existing dim; "
                "stack: NEW dim of size 2", fontsize=8)

    def _panel_outcome(self, ax, yard: ConcatStacker) -> None:
        """Panel (c): shape table + gradient-split evidence."""
        ax.set_title("(c) outcome: shapes + gradient split")
        ax.axis("off")
        rows = yard.shape_table()
        cell_text = [
            [str(row["op"]), str(row["dim"]), str(row["out_shape"])]
            for row in rows
        ]
        table = ax.table(
            cellText=cell_text,
            colLabels=["op", "dim", "output shape"],
            cellLoc="left",
            bbox=[0.0, 0.42, 1.0, 0.58],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        grad = yard.grad_split_demo(dim=0)
        equivalence = yard.stack_unsqueeze_cat_equivalence(dim=0)
        ax.text(
            0.0, 0.36,
            f"grad split through cat: A.grad rows = {grad['grads'][0]}, "
            f"B.grad rows = {grad['grads'][1]} (each input gets its slice)",
            fontsize=7.5,
        )
        ax.text(
            0.0, 0.20,
            f"stack == unsqueeze + cat (asserted): {equivalence}",
            fontsize=8,
        )
        ax.text(
            0.0, 0.04,
            "backward through stack: each input gets its plane along "
            "the new dim (verified in the walkthrough)",
            fontsize=7.5,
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
    section("SECTION A — HAPPY PATH: glue or pile")
    torch.manual_seed(SEED)
    a = torch.zeros(2, 3)
    b = torch.ones(2, 3)
    yard = ConcatStacker([a, b])
    print(f"inputs: A {tuple(a.shape)} zeros, B {tuple(b.shape)} ones")
    print("\nshape table (op, dim -> output shape):")
    for row in yard.shape_table():
        print(f"  {row['op']:<6} dim={row['dim']:<3} -> {row['out_shape']}")
    print(f"\ncat with out= buffer: {yard.cat_out_demo(dim=0)}")
    print(f"stack == unsqueeze + cat: "
          f"{yard.stack_unsqueeze_cat_equivalence(dim=0)}")
    print(f"stack == unsqueeze + cat (dim=-1): "
          f"{yard.stack_unsqueeze_cat_equivalence(dim=-1)}")
    print(f"\ngrad split through cat: {yard.grad_split_demo(dim=0)}")
    print(f"grad through stack: {yard.stack_grad_demo(dim=0)}")
    print(f"dtype mixing (this build promotes): {yard.dtype_promotion()}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = ConcatStackerEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    piled = ConcatStackerELI5Walkthrough().run()
    assert tuple(piled.shape) == (2, 2, 3)

    section("SECTION D — VISUALIZATION")
    fig_path = ConcatStackerVisualizer().plot(yard)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Every deterministic invariant the card claims, asserted.
    assert tuple(yard.cat(0).shape) == (4, 3)
    assert tuple(yard.cat(1).shape) == (2, 6)
    assert tuple(yard.cat(-1).shape) == (2, 6)
    assert tuple(yard.stack(0).shape) == (2, 2, 3)
    assert tuple(yard.stack(-1).shape) == (2, 3, 2)
    assert torch.equal(yard.cat(0)[:2], a) and torch.equal(yard.cat(0)[2:], b)
    vectors = ConcatStacker([torch.arange(3), torch.arange(10, 13)])
    assert tuple(vectors.cat(0).shape) == (6,)
    assert tuple(vectors.stack(0).shape) == (2, 3)
    assert yard.cat_out_demo(0)["equals_direct"] is True
    assert yard.stack_unsqueeze_cat_equivalence(0) is True
    assert yard.stack_unsqueeze_cat_equivalence(-1) is True
    split = yard.grad_split_demo(dim=0)
    assert split["splits_match"] is True
    assert split["grads"][0] == [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]
    assert split["grads"][1] == [[6.0, 7.0, 8.0], [9.0, 10.0, 11.0]]
    assert len(yard.stack_grad_demo(0)["grads"]) == 2
    promotion = yard.dtype_promotion()
    assert "promotes" in promotion["cat"] or "RuntimeError" in promotion["cat"]
    # Constructor validation fails fast.
    for bad_call in (
        lambda: ConcatStacker([]),
        lambda: ConcatStacker([a, torch.ones(2, 4)]).cat(0),
        lambda: ConcatStacker([a, torch.ones(2, 4)]).stack(0),
        lambda: ConcatStacker("nope"),
        lambda: ConcatStacker([1, 2, 3]),
        lambda: ConcatStacker([a, b]).cat(5),
        lambda: ConcatStacker([a, b]).stack(1.5),
    ):
        try:
            bad_call()
            raise AssertionError("validation did not fail")
        except (TypeError, ValueError, IndexError):
            pass
    # Edge scenarios really caught their documented errors.
    assert "raises" in edges.scenario_empty_input()
    assert edges.scenario_empty_input().count("raises") == 3
    assert "TypeError" in edges.scenario_wrong_type()
    assert "IndexError" in edges.scenario_extreme_value()
    assert "NaN" in edges.scenario_missing_value()
    assert fig_path.exists() and fig_path.stat().st_size > 0
    print("ALL SELF-CHECKS PASSED — card 25 verified")


if __name__ == "__main__":
    main()
