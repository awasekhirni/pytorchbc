"""
====================================================================
 Module Card 26 — Splitting and chunking tensors
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

torch.split is a saw with a cutting list: you hand it either one board
length (every piece gets that length, the last offcut may be shorter)
or a whole list of lengths (each piece is cut to order), and it cuts a
tensor along one dimension into exactly those pieces. torch.chunk is
the "cut into k roughly equal pieces" service: you say how many
pieces you want, it computes one length by rounding up n / k, and the
final piece absorbs the remainder. Both saws are pure views — no wood
is copied, each piece still points into the original plank — so
cutting is instant and torch.cat glues the pieces back into a bit-
identical original. Because pieces are views, autograd also flows
straight through them: backprop from any piece paints gradient into
exactly that piece's stretch of the source tensor.

SECTION 2 — USE CASES

2.1 Splitting features into query/key/value for attention

The heart of every transformer is one big linear projection whose
output secretly holds three tensors: the query, the key, and the value
heads. The efficient recipe — and the card's explicit engineering
note — is to run a single (B, T, 3*D) projection and then call
q, k, v = fused.split(D, dim=-1) instead of three separate linear
layers: one matmul is faster than three and saves parameters. The
split itself costs
nothing but metadata, because split returns views into the fused
activation buffer, and the downstream attention math (scaled dot
products, softmax) reads those views exactly like freshly allocated
tensors. The round-trip property this card asserts is the property
that makes the fused layout trustworthy: concatenating the pieces back
along the same dim reproduces the fused activation bit for bit, so a
debugger can always verify the three thirds. During training the view semantics pay off again in
the backward pass: the gradient of each piece lands in its own
stretch of the fused gradient, so one autograd walk serves all three
heads. The section-list flavor — split(sizes_list, dim=-1) — is the
clearer variant when head widths deliberately differ, because the
list names every piece's width explicitly. The beginner's rule to
remember: the dim argument is the axis
being cut (here the feature axis, dim=-1), not the number of pieces.

2.2 Chunking a long sequence for gradient checkpointing

Activation checkpointing trades compute for memory: instead of keeping
every intermediate activation of the forward pass, it stores a few
carefully chosen ones and recomputes the rest during the backward
pass. The unit of that recomputation is almost always a chunk: modern
implementations split a (B, T, D) activation along the sequence axis
into pieces of a fixed step size, checkpoint each piece separately,
and re-run one piece at a time when its gradient is needed — which is
exactly the split-with-int-size pattern, with the last piece smaller
whenever T does not divide the step (the behavior this module
verifies empirically). Gradient accumulation over micro-batches is
the same idea on the batch axis: a batch of 64 that exceeds memory
becomes four chunks of 16, four forward/backward passes, and one
optimizer step, with the smaller-last-piece rule deciding what happens
to a 42-sample batch. The performance contract is the one the card's
computational-complexity field states: the split itself is O(1) —
views, no copies — so choosing chunk boundaries can sit inside the
training loop without measurable cost, and the recomputation that
follows is ordinary kernel work on each piece. The tuning knob is the
chunk size: smaller chunks cap peak memory harder but recompute more
overhead and lose batch efficiency; the right value is found by
profiling, not by guessing. Understanding that chunk boundaries are
pure metadata also explains why changing the step size does not
change any number the model computes — only how the work is
scheduled.

2.3 Splitting a batch across GPUs for data parallelism

Classical data-parallel training copies the model onto every GPU and
feeds each replica a different slice of the batch. The distribution
step is a literal split: the trainer takes a (B, ...) batch, chunks it
into num_replicas pieces, scatters piece i to GPU i, and every replica
computes gradients on its own slice before an all-reduce averages
them. The two splitting styles map onto two real requirements. chunk
is right when pieces should be as even as possible and the caller
accepts the documented rounding: the piece length is computed by
rounding up, and the LAST piece takes the remainder — a batch of 10
over 4 GPUs becomes three pieces of 3 and one of 1. split with an
explicit sizes list is
right when the imbalance is deliberate: heterogeneous GPUs are fed
proportional sizes by hand, and the list must sum exactly to B — this
build's real error message when it does not is demonstrated in the
edge cases below. The gather side is the mirror image: each replica's
outputs are concatenated back along the batch dim, and the round-trip
guarantee makes the whole device dance verifiable. When B is not divisible by the
replica count, the standard fix is drop_last: the sampler trims the
batch to a multiple of the replica count so every replica gets the
same length — a one-line application of the exact arithmetic this
card teaches.

2.4 Building reproducible train/validation/test splits

Every supervised pipeline needs the same three-way cut of its data:
train to fit, validation to tune, test to report. The discipline that
separates a credible split from a leaky one is the pair of properties
this module's exercise asserts: the pieces must be disjoint (no row
appears twice — duplicated patients or duplicated product reviews are
the classic silent leak), and their union sorted must equal the
original index set (no row silently dropped). The reproducible recipe
is: seed a torch.Generator with a fixed value, draw one random
permutation of the indices, take the first n_train of the shuffled
order, the next n_val, and the last n_test. The permutation is where
the seed lives, which is why two runs with the same seed produce
identical splits and two runs with different seeds produce different
but equally valid ones. The split call that follows is where beginners
stumble: torch.split with a sizes list enforces that the sizes sum
exactly to the dataset length — a 1000-row dataset with sizes for
1000 rows but a length typo of 100 raises the loud, precise error this
module demonstrates, rather than silently training on 90 percent of
the data. Reporting the realized sizes (1000 rows became 700 / 150 /
150, never "roughly 70 percent") turns the split into an auditable
artifact, and asserting disjointness and coverage in a unit test keeps
it that way for the lifetime of the pipeline.

2.5 Streaming long arrays in fixed-size chunks

Some tensors are simply too large to process at once: a hundred-
million-row feature store, a multi-hour sensor log, an inference
backlog measured in gigabytes. The standard shape for processing them
is a fixed-size chunk loop — split the leading dimension into pieces
of, say, 4096 rows, run the model or the statistic on each piece,
accumulate, and let the last, shorter piece close the loop. The
property that makes this pattern cheap is the one in the card's
complexity note: splitting is a view operation, so building the piece
list costs nothing, and memory stays bounded by one piece plus the
accumulator rather than the whole array. The smaller-last-piece rule
is not an edge case here — it is the steady state of every real
backlog, since data lengths are almost never multiples of the chunk
size, and code that assumes otherwise crashes on the final partial
batch. Per-piece statistics are the natural companion: means, norms,
and extrema computed chunk by chunk and combined afterwards reproduce
whole-array statistics exactly when the combiner is associative and
exact (sum and count), or to within tolerance when it is a mean of
means. The chunk iterator in the exercise implements exactly this
loop over a seeded series, checks its per-chunk means against manual
slicing, and times the loop — printed as indicative only, never
asserted. The same skeleton powers batched inference servers where
the last chunk of every request is, by construction, partial.

2.6 Round-trip integrity: cat(split(x)) == x

The most valuable debugging property of split and chunk is that they
are exact inverses of cat: gluing the pieces back along the same
dimension must reproduce the original tensor bit for bit, and this
module asserts that identity for both split styles and for chunk.
The identity is the workhorse of pipeline verification: split a
batch by length boundaries, process each piece, cat them back, and
assert the round trip to catch off-by-one boundary bugs before they
become model-quality regressions. The same identity
justifies the view semantics: because the pieces are views of one
storage, the round trip touches no data at all — there is nothing to
get wrong — so the assertion is effectively free and can even ship in
production sanity checks. The inverse family is worth learning
together, because each pairing answers a different question:
cat(split(x)) == x verifies cutting, torch.stack(torch.unbind(x)) ==
x verifies that unbind lists the views along a dim (the exact inverse
of stack, card 25), and split(x, sizes) after cat(parts, dim=0)
verifies the recorded lengths match the data. When a round trip DOES
fail, the bug is almost never in the split — it is in sizes that do
not sum (which this build rejects loudly at split time), a cat along
the wrong dim (which shape checks catch), or pieces mutated in place
between cut and glue — the one failure mode that corrupts silently.

2.7 Understanding the view semantics and their contiguity cost

The card's cons list warns that split pieces are "non-contiguous
along the split dim" — and the empirical picture, verified on this
build, is sharper and worth internalizing. Splitting a contiguous
(4, 6) tensor along dim 0 yields pieces with strides (6, 1): still
contiguous, because the leading dimension is the one that shrank.
Splitting the same tensor along dim 1 (the last axis) yields (4, 3)
pieces with strides (6, 1): non-contiguous, because each piece's rows
now skip through the parent's storage. The general rule the probe
confirms: a piece stays contiguous exactly when every dim BEFORE the
split dim has size 1 (dim 0 always qualifies), and splitting a
non-leading dim of a tensor whose earlier dims exceed 1 hands
non-contiguous views to whatever runs next. That matters because
downstream kernels — the card's implementation guide says it plainly —
may assume contiguous memory, and the remedy is the one card 24
teaches: call .contiguous() on the piece, paying one copy, only when
the consumer actually needs the layout. The view side has a second
consequence beginners meet early: writing through a piece writes
into the source, because there is only one storage — brilliant for
in-place pipelines, surprising when a "copy" was intended, and the
reason detached copies need .clone() rather than a split. The
data_ptr evidence in this module's demo shows the sharing directly:
each piece's pointer equals the source pointer plus its offset, the
arithmetic signature of a view.

2.8 Choosing among split, chunk, tensor_split, and unbind

PyTorch ships four saws, and picking the right one by intent — not by
trial and error — is what this card trains. torch.split answers "cut
to this length" (one int, pieces of that length, last shorter) or
"cut to these lengths" (a list, each piece exact, the list must sum to
the dim size). torch.chunk answers "I want k pieces, roughly equal":
the piece length is computed by rounding the division up, and the
last piece takes the remainder — three pieces of a length-10 axis are
4, 4, and 2, not 3, 3, and 4. torch.tensor_split answers "cut at
these positions": it takes index boundaries (or an even count) and
returns the spans between them, which is the natural tool for "first
70 percent, next 15, last 15" style cuts where boundaries, not
lengths, are what you know. torch.unbind answers "give me the list":
it returns one view per index along a dim — the exact inverse of
stack, card 25 — and is the idiom for looping over batch elements.
The error messages are
part of the decision record too, because each tool fails differently:
split with a non-summing list and chunk with a zero count raise
before any data moves, while a wrong dim raises an IndexError naming
the valid range — verified on this build. A one-line comment stating
the intent above each call keeps the choice readable long after it
was made.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0, validated
  empirically on torch 2.15.0+cpu. Every version- or build-dependent
  claim below was verified by running it, never copied from docs.
- The demo must behave identically on CPU-only hosts (this sandbox
  reports torch.cuda.is_available() == False) and on CUDA hosts; no
  expected outcome assumes a GPU.
- Verified empirically, and MORE PRECISE than the card's cons claim
  that split views are "non-contiguous along the split dim": a piece
  of a contiguous source stays contiguous exactly when every dim
  BEFORE the split dim has size 1 (splitting dim 0 always qualifies);
  splitting a non-leading dim of a tensor with earlier dims > 1
  yields non-contiguous views. Demonstrated in the happy path with
  data_ptr and stride evidence.
- Verified empirically: chunk computes piece length as ceil(n / k)
  and the last piece takes the remainder (10 / 3 -> 4, 4, 2); when
  k exceeds n it returns n pieces of size 1 (chunk(3, 7) -> 1, 1, 1).
- Verified empirically, and DIFFERENT from a natural guess that an
  empty dim yields zero parts: on a (0, 4) tensor, split with an int
  size returns ONE empty part, while chunk with k=3 returns THREE
  parts each (0, 4); split with a sizes list returns one part per
  list entry. The demo documents this real behavior.
- Verified empirically: split with an int size larger than the dim
  returns a single part holding everything (no error, no empty
  parts); split sizes that do not sum to the dim size raise
  RuntimeError ("split_with_sizes expects split_sizes to sum exactly
  to 10 ..."); an out-of-range dim raises IndexError; non-int sizes
  or list entries raise TypeError; chunk with chunks=0 raises
  RuntimeError ("chunk expects `chunks` to be greater than 0") — the
  core class mirrors it with an early ValueError carrying that
  message.
- Verified empirically: split pieces are views (each part's data_ptr
  equals the source pointer plus its row offset), and the round trip
  torch.cat(torch.split(x, ...), dim) == x holds for both split
  styles and for chunk.
- Wall-clock timing of the chunk iterator in the solutions is the
  only stochastic output; it is labeled "stochastic — indicative"
  and never asserted.
- Scope: split/chunk/tensor_split/unbind as defined by the card; the
  distributed-collective machinery that usually accompanies batch
  splitting is out of scope.

SECTION 4 — SOURCE DATASETS

- The card's input_dataset field is "A tensor, a dim, and either a
  size (split) or a chunk count (chunk)" — no external dataset
  exists or is needed. All inputs are tiny synthetic tensors
  (arange, randn) built inline so every number is visible and
  checkable.
- Where randomness is used (the exercise's long series), it is
  generated from the fixed SEED = 42 via torch.Generator(), making
  every run bit-identical.
- All synthetic values are self-generated (CC0 — no license
  restrictions), fully specified by code in this file, and
  reproducible on every run; no external dataset name, URL, or
  license is claimed, because inventing one would violate the
  module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself: every scenario is a
  torch API (split, chunk, cat, unbind, autograd backward).
- matplotlib >= 3.5 (Section D figure; Agg backend, headless-safe).
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the ceil-division chunk rule exists once, in
  SplitChunker.predicted_chunk_sizes; the demo, the figure, and the
  solutions all call it instead of re-deriving it.
- Dataclasses: SplitChunker and SplitChunkerEdgeCases are dataclasses,
  trivially instantiable with a single tensor field.
- Single responsibility: cutting (Section A), demonstrating torch's
  own failures (Section B), plain-language teaching (Section C), and
  plotting (Section D) never mix in one method.
- Fail fast with actionable messages: the constructor rejects
  non-tensors with TypeError; split rejects non-int sizes and negative
  entries; chunk rejects non-positive counts with the real message
  this build's RuntimeError carries; dims are range-checked with the
  class torch itself uses (IndexError).
- Reproducibility: SEED = 42 fixes every random input; nothing in
  the module is stochastic, and the solutions' only timing loop is
  printed as indicative and never asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): on a length-10 float32 series, split
  with int size 3 gives parts 3, 3, 3, 1 (last smaller); split with
  the list [2, 5, 3] gives exactly 2, 5, 3; chunk with k=3 gives 4,
  4, 2 per the verified ceil rule; every round trip
  torch.cat(parts, dim) == x is asserted True; pieces are views
  (data_ptr equals source pointer plus offset); backprop from one
  part paints gradient into exactly that part's slice of the source
  ([1, 1, 1, 0, 0, 0] for the first of three parts of six); the
  contiguity demo shows dim-0 pieces contiguous and last-dim pieces
  non-contiguous, both with strides.
- Edge case 1, missing value: a zero-size section split(x, [0, n])
  is legal and yields an (0,) empty part plus the full remainder —
  reported, not crashed.
- Edge case 2, empty input: on a (0, 4) tensor, split with int size
  yields ONE empty part and chunk with k=3 yields THREE empty parts
  on this build (verified; both caught and printed with the real
  part counts).
- Edge case 3, wrong type: chunk(x, 2.5), split(x, 2.5) and
  split(x, [2, 3.5]) raise TypeError with this build's real
  messages; caught and printed.
- Edge case 4, extreme value: sizes [2, 5] on a length-10 axis
  raise RuntimeError ("expects split_sizes to sum exactly to 10");
  an oversize int split (100 on 10) yields one part; chunk(3, 7)
  yields three parts of 1; an out-of-range dim raises IndexError —
  all caught and printed.
- ELI5 walkthrough: six "STEP k/6" lines narrate the sawmill
  metaphor on a length-10 log, ending with the gradient flowing
  through a view.
- Figure: figures/fig_card_26_split_chunk.png exists, non-blank,
  with panels (a) the labeled input strip, (b) the three cut-point
  diagrams with the ceil arithmetic, (c) the part-size table with
  the round-trip and gradient evidence.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies they passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Uneven splitter: split a (12, d) tensor by a ratios
list such as [5, 4, 3] (scaled to row counts) and by an invalid
ratios list whose sizes do not sum to 12; assert the part shapes,
the total row count, and the cat round trip. Hint: sizes must sum
exactly to the dim size on this build — catch the RuntimeError and
print its real message.

Exercise 2 — Chunk iterator: process a long seeded series in
fixed-size chunks (for example the mean per chunk) and verify every
chunk statistic against manual slicing; time the loop and label the
timing stochastic — indicative. Hint: the last chunk is shorter —
handle it before computing the mean; use time.perf_counter and never
assert the elapsed value.

Exercise 3 — Train/val/test splitter: seed a generator, shuffle the
index range of a 30-row dataset, then split the shuffled indices by
counts [16, 8, 6]; assert the three sets are pairwise disjoint, the
sizes match the counts, and that the sorted union equals the
original index set. Hint: torch.randperm(n, generator=g) is the
seeded shuffle; pairwise disjoint means every index appears in
exactly one split.

SECTION 9 — HOW TO RUN

    python card_26_split_chunk_module.py

Saves figure figures/fig_card_26_split_chunk.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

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
class SplitChunker:
    """
    The "sawmill": cuts one tensor along one dimension with either a
    cutting length (split int), a cutting list (split sizes), or a
    piece count (chunk).

    This is the happy-path core of the card. The cutting rules (ceil
    division for chunk, exact sum for split lists), the view
    semantics, the round-trip guarantee, and the gradient flow are
    all answered by methods of this class, exactly once (DRY).

    Attributes
    ----------
    tensor : torch.Tensor
        The tensor to cut. Never copied: all pieces are views.
    """

    tensor: torch.Tensor

    def __post_init__(self) -> None:
        """Fail fast: only tensors can be cut."""
        if not isinstance(self.tensor, torch.Tensor):
            raise TypeError(
                "tensor must be a torch.Tensor, got "
                f"{type(self.tensor).__name__}"
            )

    # ------------------------------------------------------------------
    # Validation helpers
    # ------------------------------------------------------------------
    def _validate_dim(self, dim: int) -> None:
        """
        Range-check ``dim`` for this tensor.

        Raises
        ------
        TypeError
            If ``dim`` is not an int (bools rejected too).
        IndexError
            If ``dim`` is out of range — the same class torch itself
            uses, but the message names the valid range.
        """
        if isinstance(dim, bool) or not isinstance(dim, int):
            raise TypeError(f"dim must be int, got {type(dim).__name__}")
        rank = self.tensor.dim()
        if not -rank <= dim < rank:
            raise IndexError(
                f"dim must be in range [{-rank}, {rank - 1}] for a "
                f"{rank}-D tensor, got {dim}"
            )

    # ------------------------------------------------------------------
    # The two saws
    # ------------------------------------------------------------------
    def split(
        self,
        size_or_sections: Union[int, Sequence[int]],
        dim: int = 0,
    ) -> Tuple[torch.Tensor, ...]:
        """
        Cut along ``dim`` by one length (int) or a list of lengths.

        Raises
        ------
        TypeError
            If the size is neither an int nor a sequence of ints.
        ValueError
            If a sizes entry is negative (torch itself raises
            RuntimeError for sizes that do not sum to the dim size —
            demonstrated in Section B with the real message).
        """
        self._validate_dim(dim)
        if isinstance(size_or_sections, bool) or not isinstance(
            size_or_sections, int
        ):
            if isinstance(size_or_sections, (str, bytes)) or not hasattr(
                size_or_sections, "__iter__"
            ):
                raise TypeError(
                    "size_or_sections must be an int or a sequence of "
                    f"ints, got {type(size_or_sections).__name__}"
                )
            for position, entry in enumerate(size_or_sections):
                if isinstance(entry, bool) or not isinstance(entry, int):
                    raise TypeError(
                        f"sizes[{position}] must be int, got "
                        f"{type(entry).__name__}"
                    )
                if entry < 0:
                    raise ValueError(
                        f"sizes[{position}] must be >= 0, got {entry}"
                    )
        return torch.split(self.tensor, size_or_sections, dim=dim)

    def chunk(self, chunks: int, dim: int = 0) -> Tuple[torch.Tensor, ...]:
        """
        Cut along ``dim`` into up to ``chunks`` near-equal pieces.

        The piece length is ceil(n / k) and the last piece takes the
        remainder — verified empirically on this build (see
        predicted_chunk_sizes).

        Raises
        ------
        TypeError
            If ``chunks`` is not an int.
        ValueError
            If ``chunks`` < 1 (torch itself raises RuntimeError with
            "chunk expects `chunks` to be greater than 0" — the same
            message this early check carries).
        """
        self._validate_dim(dim)
        if isinstance(chunks, bool) or not isinstance(chunks, int):
            raise TypeError(
                f"chunks must be int, got {type(chunks).__name__}"
            )
        if chunks < 1:
            raise ValueError(
                "chunks must be >= 1 (torch raises RuntimeError "
                "'chunk expects `chunks` to be greater than 0, got: 0' "
                "on this build)"
            )
        return torch.chunk(self.tensor, chunks, dim=dim)

    # ------------------------------------------------------------------
    # Demonstrations of the card's claims
    # ------------------------------------------------------------------
    @staticmethod
    def predicted_chunk_sizes(n: int, k: int) -> List[int]:
        """
        The verified chunk rule, in closed form: piece length is
        ceil(n / k); the count of pieces is ceil(n / piece); the last
        piece takes the remainder. A size-0 axis yields k empty
        pieces on this build (verified with chunk(empty(0, 4), 3)).

        Raises
        ------
        ValueError
            If n < 0 or k < 1; TypeError for non-int inputs.
        """
        if isinstance(n, bool) or not isinstance(n, int) or isinstance(
            k, bool
        ) or not isinstance(k, int):
            raise TypeError("n and k must be int")
        if n < 0:
            raise ValueError(f"n must be >= 0, got {n}")
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        if n == 0:
            return [0] * k  # verified: k empty parts on this build
        piece = -(-n // k)  # ceil division
        n_pieces = -(-n // piece)
        sizes = [piece] * (n_pieces - 1) + [n - piece * (n_pieces - 1)]
        return sizes

    def part_shapes(
        self, parts: Tuple[torch.Tensor, ...]
    ) -> List[Tuple[int, ...]]:
        """The shape of every piece, as a list of tuples."""
        return [tuple(part.shape) for part in parts]

    def round_trip(
        self,
        size_or_sections: Union[int, Sequence[int]],
        dim: int = 0,
    ) -> bool:
        """cat(split(x, ...), dim) == x — the exact-inverse guarantee."""
        parts = self.split(size_or_sections, dim=dim)
        return bool(torch.equal(torch.cat(parts, dim=dim), self.tensor))

    def chunk_round_trip(self, chunks: int, dim: int = 0) -> bool:
        """cat(chunk(x, k), dim) == x for the chunk saw too."""
        parts = self.chunk(chunks, dim=dim)
        return bool(torch.equal(torch.cat(parts, dim=dim), self.tensor))

    def view_check(self) -> Dict[str, object]:
        """
        Prove the pieces are views: each part's data_ptr equals the
        source pointer plus its row offset, and the contiguity
        evidence for the two split dims (dim 0 pieces contiguous;
        last-dim pieces non-contiguous — the verified refinement of
        the card's cons claim).
        """
        base = torch.arange(4 * 6, dtype=torch.float32).reshape(4, 6)
        parts = torch.split(base, 2, dim=0)
        item = base.element_size()
        ptr_rows = [
            parts[i].data_ptr() == base.data_ptr() + (2 * i) * 6 * item
            for i in range(2)
        ]
        by_last = torch.split(base, 3, dim=1)
        return {
            "shares_storage": all(ptr_rows),
            "dim0_piece": {
                "shape": tuple(parts[0].shape),
                "strides": tuple(parts[0].stride()),
                "contiguous": parts[0].is_contiguous(),
            },
            "last_dim_piece": {
                "shape": tuple(by_last[0].shape),
                "strides": tuple(by_last[0].stride()),
                "contiguous": by_last[0].is_contiguous(),
            },
        }

    def grad_flow_demo(self, size: int = 3) -> Dict[str, object]:
        """
        Backward from ONE piece paints gradient into exactly that
        piece's slice of the source (the view semantics on the
        autograd side), leaving the other slices at zero.
        """
        source = torch.arange(
            2 * size, dtype=torch.float32, requires_grad=True
        )
        parts = torch.split(source, size, dim=0)
        parts[0].sum().backward()
        assert source.grad is not None
        return {
            "source_shape": tuple(source.shape),
            "n_parts": len(parts),
            "source_grad": source.grad.tolist(),
            "nonzero_only_in_first_part": bool(
                all(g != 0 for g in source.grad[:size].tolist())
                and all(g == 0 for g in source.grad[size:].tolist())
            ),
        }


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class SplitChunkerEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — for tensor cutting.

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: a zero-size section is legal — split(x, [0, n])
        yields an empty (0,) part plus the full remainder, and the
        round trip still holds. An empty part is missing data
        documented, never a crash.
        """
        log = torch.arange(10, dtype=torch.float32)
        parts = torch.split(log, [0, 10])
        round_trips = torch.equal(torch.cat(parts), log)
        return (
            f"split(x, [0, 10]) -> sizes "
            f"{[tuple(p.shape) for p in parts]} — the (0,) part is "
            f"legal empty data; round trip holds: {round_trips}"
        )

    def scenario_empty_input(self) -> str:
        """
        Empty input, as torch really answers it on this build: a
        (0, 4) tensor split by an int size yields ONE empty part,
        while chunk with k=3 yields THREE parts each (0, 4); a sizes
        list yields one part per entry. (A natural but wrong guess
        would be zero parts — the verified counts below are real.)
        """
        empty = torch.empty(0, 4)
        split_parts = torch.split(empty, 2, dim=0)
        chunk_parts = torch.chunk(empty, 3, dim=0)
        listed = torch.split(empty, [0, 0], dim=0)
        return (
            f"empty (0, 4): split size 2 -> {len(split_parts)} part(s) "
            f"{[tuple(p.shape) for p in split_parts]}; chunk k=3 -> "
            f"{len(chunk_parts)} parts "
            f"{[tuple(p.shape) for p in chunk_parts]}; split [0, 0] -> "
            f"{len(listed)} parts (verified on this build)"
        )

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: chunk expects an int count and split expects an
        int size or a list of ints; floats and strings are
        TypeErrors with this build's real messages.
        """
        log = torch.arange(10, dtype=torch.float32)
        cases = (
            ("chunk(x, 2.5)", lambda: torch.chunk(log, 2.5)),
            ("split(x, 2.5)", lambda: torch.split(log, 2.5)),
            ("split(x, [2, 3.5])",
             lambda: torch.split(log, [2, 3.5])),
        )
        parts: List[str] = []
        for label, thunk in cases:
            try:
                thunk()
                parts.append(f"{label}: no error (unexpected)")
            except TypeError as exc:
                parts.append(f"{label} raises TypeError: {exc}")
        return " | ".join(parts)

    def scenario_extreme_value(self) -> str:
        """
        Extreme values, as torch really answers them on this build:
        sizes that do not sum (RuntimeError with the real message),
        an oversize int split (ONE part, not an error), chunk count
        above the dim size (n parts of size 1), and an out-of-range
        dim (IndexError).
        """
        log = torch.arange(10, dtype=torch.float32)
        parts: List[str] = []
        try:
            torch.split(log, [2, 5])
            parts.append("sizes [2, 5]: no error (unexpected)")
        except RuntimeError as exc:
            parts.append(f"split(x, [2, 5]) raises RuntimeError: {exc}")
        oversize = torch.split(log, 100)
        parts.append(f"split(x, 100) -> {len(oversize)} part(s), sizes "
                     f"{[tuple(p.shape) for p in oversize]}")
        many = torch.chunk(torch.arange(3), 7)
        parts.append(f"chunk(3, 7) -> {len(many)} parts, sizes "
                     f"{[tuple(p.shape) for p in many]}")
        try:
            torch.split(log, 3, dim=5)
            parts.append("dim=5: no error (unexpected)")
        except IndexError as exc:
            parts.append(f"split dim=5 raises IndexError: {exc}")
        return " | ".join(parts)


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class SplitChunkerELI5Walkthrough:
    """
    Narrates the sawmill metaphor on a length-10 toy log in six
    steps, in plain language, as if speaking to a five-year-old.
    """

    def run(self) -> torch.Tensor:
        """
        Walk through the six steps and return the log so the caller
        can reuse it (DRY) instead of rebuilding it.
        """
        log = torch.arange(10, dtype=torch.float32)
        saw = SplitChunker(log)

        print("STEP 1/6 — meet the log: ten cells, numbered 0 to 9")
        print(f"        x = {log.tolist()} (shape {tuple(log.shape)})")

        parts = saw.split(3)
        print("STEP 2/6 — saw by ONE length: every piece 3 cells, "
              "last offcut shorter")
        print(f"        sizes {[p.shape[0] for p in parts]} — "
              f"10 = 3 + 3 + 3 + 1")

        listed = saw.split([2, 5, 3])
        print("STEP 3/6 — saw by a LENGTH LIST: cut exactly to order")
        print(f"        sizes {[p.shape[0] for p in listed]} — 10 = "
              "2 + 5 + 3, no offcut at all")

        pieces = saw.chunk(3)
        print("STEP 4/6 — ask for 3 NEAR-EQUAL pieces: ceil(10 / 3) = 4")
        print(f"        sizes {[p.shape[0] for p in pieces]} — 10 = "
              "4 + 4 + 2 (the last piece absorbs the remainder)")

        check = saw.view_check()
        print("STEP 5/6 — no wood is copied: every piece POINTS into "
              "the same plank")
        print(f"        pieces share one storage: "
              f"{check['shares_storage']}")
        print(f"        gluing back with cat reproduces x: "
              f"{saw.round_trip(3) and saw.chunk_round_trip(3)}")

        grad = saw.grad_flow_demo(size=3)
        print("STEP 6/6 — gradients flow through views: backprop from "
              "the first piece only")
        print(f"        source.grad = {grad['source_grad']} — nonzero "
              f"only in the first 3 cells "
              f"({grad['nonzero_only_in_first_part']})")
        return log


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class SplitChunkerVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(
        self,
        saw: SplitChunker,
        save_to: Optional[Path] = None,
    ) -> Path:
        """
        Draw (a) the input strip, (b) the three cut diagrams,
        (c) the part-size table with round-trip and grad evidence.

        Returns the saved path so ``main()`` can assert it exists.
        """
        fig, axes = plt.subplots(
            1, 3, figsize=(12.5, 4.2), constrained_layout=True
        )
        self._panel_input(axes[0], saw)
        self._panel_process(axes[1])
        self._panel_outcome(axes[2], saw)
        fig.suptitle("Card 26 — Splitting and chunking tensors")
        target = (
            Path(save_to) if save_to
            else FIGURES_DIR / "fig_card_26_split_chunk.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    @staticmethod
    def _draw_strip(
        ax, y: float, height: float, sizes: Sequence[int],
        label: str, colors: Sequence[str],
    ) -> None:
        """Draw one cut diagram: a strip split into labeled pieces."""
        x = 0.0
        for size, color in zip(sizes, colors):
            ax.add_patch(Rectangle((x, y), size, height,
                                   facecolor=color, alpha=0.85,
                                   edgecolor="#37474f", linewidth=1.0))
            if size >= 1:
                ax.text(x + size / 2, y + height / 2, str(size),
                        ha="center", va="center", fontsize=10,
                        fontweight="bold")
            x += size
        ax.text(-0.3, y + height / 2, label, ha="right", va="center",
                fontsize=9)

    def _panel_input(self, ax, saw: SplitChunker) -> None:
        """Panel (a): the input strip along the split dim, ticked."""
        ax.set_title("(a) input: length-10 strip along dim 0")
        values = saw.tensor.tolist()
        row = [[v for v in values]]
        ax.imshow(row, cmap="Blues", aspect="auto", vmin=0, vmax=9)
        for i, v in enumerate(values):
            ax.text(i, 0, str(int(v)), ha="center", va="center",
                    fontsize=9, fontweight="bold",
                    color="white" if v > 5 else "black")
        ax.set_xticks(range(10))
        ax.set_xticklabels([f"cell {i}" for i in range(10)], fontsize=6)
        ax.set_yticks([])
        ax.set_xlabel("value stored in each cell")
        ax.text(
            4.5, 0.62,
            f"x = arange(10), shape {tuple(saw.tensor.shape)}, "
            "dtype float32",
            transform=ax.transData if False else ax.transAxes,
            ha="center", va="center", fontsize=8.5,
        )

    def _panel_process(self, ax) -> None:
        """Panel (b): cut-point diagrams for the three cutting styles."""
        ax.set_title("(b) processing: cut points per style")
        ax.set_xlim(-3.6, 11)
        ax.set_ylim(-0.8, 3.6)
        ax.axis("off")
        palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
        self._draw_strip(ax, 2.6, 0.7, [3, 3, 3, 1],
                         "split(x, 3)", palette)
        self._draw_strip(ax, 1.4, 0.7, [2, 5, 3],
                         "split(x, [2, 5, 3])", palette)
        self._draw_strip(ax, 0.2, 0.7, [4, 4, 2],
                         "chunk(x, 3)", palette)
        ax.text(
            -3.4, -0.5,
            "chunk piece length = ceil(10 / 3) = 4; the last piece "
            "absorbs the remainder (verified)",
            fontsize=8,
        )

    def _panel_outcome(self, ax, saw: SplitChunker) -> None:
        """Panel (c): part-size table + round-trip + grad evidence."""
        ax.set_title("(c) outcome: sizes + round trip + grads")
        ax.axis("off")
        rows = [
            ["split(x, 3)",
             str([p.shape[0] for p in saw.split(3)]), "yes"],
            ["split(x, [2, 5, 3])",
             str([p.shape[0] for p in saw.split([2, 5, 3])]), "yes"],
            ["chunk(x, 3)",
             str([p.shape[0] for p in saw.chunk(3)]), "yes"],
        ]
        table = ax.table(
            cellText=rows,
            colLabels=["cut", "part sizes along dim 0", "cat == x?"],
            cellLoc="left",
            bbox=[0.0, 0.44, 1.0, 0.56],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        grad = saw.grad_flow_demo(size=3)
        check = saw.view_check()
        ax.text(
            0.0, 0.36,
            f"grad flow: backward from part 0 only gives source.grad = "
            f"{grad['source_grad']}",
            fontsize=7.5,
        )
        ax.text(
            0.0, 0.22,
            f"views: pieces share one storage "
            f"({check['shares_storage']}); dim-0 piece strides "
            f"{check['dim0_piece']['strides']} contiguous="
            f"{check['dim0_piece']['contiguous']}",
            fontsize=7.5,
        )
        ax.text(
            0.0, 0.08,
            f"last-dim piece strides "
            f"{check['last_dim_piece']['strides']} contiguous="
            f"{check['last_dim_piece']['contiguous']} (splitting a "
            "non-leading dim breaks contiguity — verified)",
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
    section("SECTION A — HAPPY PATH: split by length, list, or count")
    torch.manual_seed(SEED)
    log = torch.arange(10, dtype=torch.float32)
    saw = SplitChunker(log)
    print(f"x = arange(10), shape {tuple(log.shape)}")

    print("\nsplit int 3:", [p.shape[0] for p in saw.split(3)])
    print("split list [2, 5, 3]:",
          [p.shape[0] for p in saw.split([2, 5, 3])])
    print("chunk 3:", [p.shape[0] for p in saw.chunk(3)])
    print("\nchunk rule battery (predicted vs torch, verified):")
    for n, k in [(10, 3), (7, 3), (6, 3), (5, 2), (10, 10), (1, 1), (3, 7)]:
        real = [p.shape[0] for p in
                torch.chunk(torch.arange(n), k)]
        predicted = SplitChunker.predicted_chunk_sizes(n, k)
        print(f"  n={n:<3} k={k:<3} predicted {predicted} == torch "
              f"{real} -> {predicted == real}")

    print("\nround trips (cat(parts, dim) == x, asserted):")
    print(f"  split int 3:   {saw.round_trip(3)}")
    print(f"  split [2,5,3]: {saw.round_trip([2, 5, 3])}")
    print(f"  chunk 3:       {saw.chunk_round_trip(3)}")
    print(f"  split dim=-1 on a (2, 3): "
          f"{SplitChunker(torch.arange(6).reshape(2, 3)).round_trip(2, dim=-1)}")

    print(f"\nview evidence: {saw.view_check()}")
    print(f"grad flow: {saw.grad_flow_demo(size=3)}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = SplitChunkerEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = SplitChunkerELI5Walkthrough().run()
    assert torch.equal(walked, log)

    section("SECTION D — VISUALIZATION")
    fig_path = SplitChunkerVisualizer().plot(saw)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Every deterministic invariant the card claims, asserted.
    assert [p.shape[0] for p in saw.split(3)] == [3, 3, 3, 1]
    assert [p.shape[0] for p in saw.split([2, 5, 3])] == [2, 5, 3]
    assert [p.shape[0] for p in saw.chunk(3)] == [4, 4, 2]
    for n, k in [(10, 3), (7, 3), (6, 3), (5, 2), (10, 10), (1, 1),
                 (3, 7), (12, 5)]:
        predicted = SplitChunker.predicted_chunk_sizes(n, k)
        real = [p.shape[0] for p in torch.chunk(torch.arange(n), k)]
        assert predicted == real, f"chunk rule mismatch at n={n}, k={k}"
    assert saw.round_trip(3) and saw.round_trip([2, 5, 3])
    assert saw.chunk_round_trip(3)
    grad = saw.grad_flow_demo(size=3)
    assert grad["source_grad"] == [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    assert grad["nonzero_only_in_first_part"] is True
    check = saw.view_check()
    assert check["shares_storage"] is True
    assert check["dim0_piece"]["contiguous"] is True
    assert check["last_dim_piece"]["contiguous"] is False
    # Validation fails fast.
    for bad in (
        lambda: SplitChunker("nope"),
        lambda: saw.split(2.5),
        lambda: saw.split([2, -1]),
        lambda: saw.chunk(0),
        lambda: saw.chunk(2.5),
        lambda: saw.split(3, dim=5),
        lambda: SplitChunker.predicted_chunk_sizes(10, 0),
    ):
        try:
            bad()
            raise AssertionError("validation did not fail")
        except (TypeError, ValueError, IndexError):
            pass
    # Edge scenarios really caught their documented errors.
    assert "raises RuntimeError" in edges.scenario_extreme_value()
    assert "IndexError" in edges.scenario_extreme_value()
    assert edges.scenario_wrong_type().count("raises TypeError") == 3
    assert "1 part(s)" in edges.scenario_empty_input()
    assert "3 parts" in edges.scenario_empty_input()
    assert "legal empty data" in edges.scenario_missing_value()
    assert fig_path.exists() and fig_path.stat().st_size > 0
    print("ALL SELF-CHECKS PASSED — card 26 verified")


if __name__ == "__main__":
    main()
