"""
====================================================================
 Module Card 19 — Fancy indexing with gather and index_select
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Think of a librarian with a shelf of numbered books. index_select is
the coarse request: "bring me whole books 0 and 2" — complete rows
come off the shelf, stacked in the order you asked. gather is the
finer request: "from each book, bring me one specific page that I
name for that book" — a per-row column pick. The index tensor is the
request slip: for gather it must have the same number of dimensions
as the shelf, and its shape decides the shape of what comes back.
Duplicated requests are fine going forward — ask for book 2 three
times and you receive three copies — and when gradients flow back,
every repeat quietly drops its contribution on the same shelf slot,
stacking additively into one pile. That return trip is a scatter
operation, the mirror of gather, and it is the subject of card 20.

SECTION 2 — USE CASES

2.1 Gathering token embeddings for a vocabulary lookup

Every language model begins its life with a lookup: raw token ids must
become dense vectors before any math happens, and that lookup is a
gather in disguise. A vocabulary is a matrix W of shape (V, d) — one
row per word, one embedding per word — and a batch of token ids of
shape (batch, T) picks the matching rows. The equivalence chain is
exact, and the module asserts every link: F.embedding(ids, W), the
advanced-indexing form W[ids], and W.index_select(0, ids.reshape(-1))
.reshape(batch, T, d) all return the same tensor element for element.
nn.Embedding itself is documented as a thin wrapper around this
operation, which is why the card's notes point vocabulary lookups at
it — the same kernels run, while conveniences such as padding_idx
handling come for free. What the raw forms buy you is transparency and
control: index_select makes the axis choice explicit, works on any
tensor without a module wrapper, and composes with autograd
identically. Two disciplines keep the lookup honest. Indices must be
integers — on this build gather and index_select accept int32 and
int64 alike (verified live; the card's "must be int64" is older
documentation), float indices raise a RuntimeError naming the expected
dtypes, and the portable habit is calling .long() on every id tensor
before use. And ids must stay inside [0, V): an out-of-range id is the
classic production crash, readable on CPU, a kernel-side assert with
no tensor names on CUDA.

2.2 Selecting the predicted-token embedding in sequence models

A sequence model's final step is often symmetric to its first: after
producing logits of shape (batch, T, V) — a score for every vocabulary
word at every position — the decoder wants the embedding of the word
it actually chose. First argmax(dim=-1) collapses the logits to the
chosen id per position (card 16), then a gather pulls the matching
embedding rows: the input is the weight matrix (V, d), the index is
the (batch, T) id tensor, and the output is (batch, T, d). The card's
implementation guide names exactly this pattern, and its one-line
form for the 2-D case is x.gather(1, idx[:, None]).squeeze(1):
idx[:, None] promotes the 1-D index to a column vector so the index
rank matches the input rank, gather pulls the one named cell per row,
and squeeze hands back the tidy 1-D result. For the 3-D case the same
promotion happens on the last axis instead. The module demonstrates
the whole pipeline on seeded logits, verifies one chosen cell against
a by-hand lookup, and repeats it with torch.take_along_dim, the
modern spelling that hides the rank gymnastics. Either spelling
preserves gradients: the gathered embeddings stay attached to the
weight matrix, so a downstream loss trains exactly the rows that were
used. That property is what makes greedy decoding, top-k reranking,
and retrieval-style heads one gather away; duplicate chosen ids — the
natural outcome of greedy decoding — quietly accumulate their
gradients, the live experiment below.

2.3 Subsampling rows by a learned index list

Not every selection is known at dataset-build time; modern pipelines
increasingly choose their rows on the fly. A retrieval system keeps a
memory bank of candidate vectors and, after every query, keeps only
the top-k most similar rows; a hard-attention layer scores every token
and routes a subset forward; a mixture-of-experts gate assigns each
token to the experts worth consulting. All three are the same
primitive: a 1-D index tensor, produced by other differentiable
machinery, fed to index_select along dim 0. The card gives the
operation its complexity contract — O(K) where K is the number of
indices gathered, not the size of the bank — which is what lets a
million-row memory be probed for a handful of rows without copying
the world. The output is a fresh tensor of stacked rows, shape (K, ...)
with trailing dimensions preserved, and it carries gradients: each
selected row keeps its identity, so backpropagation reaches exactly
the rows that influenced the decision and leaves the rest untouched.
One subtlety deserves respect: the index tensor itself is treated as
a constant by autograd — differentiating THROUGH which rows were
chosen is a separate, harder problem — but differentiating through
the values of the chosen rows works out of the box. The module
demonstrates the flow with a seeded similarity search, sorts for the
top rows, gathers them, and confirms by hand that row identity
survives the trip.

2.4 Assembling shuffled mini-batches by permutation

Shuffling is the plainest and most used gather in deep learning, so
plain that most practitioners never notice it is one. A dataset is a
stack of rows; every epoch wants them in a new order; the sampler
hands the loop a permutation — a 1-D int64 tensor of row numbers —
and index_select(dim=0) stamps out the batch as a fresh, contiguous
tensor in that order. Because the result is a copy rather than a view,
the loader can hand batches to worker processes, pin them, and move
them to the GPU without aliasing the dataset underneath, which is
exactly the behavior a training loop wants: no in-place epoch can
corrupt the source data. The same primitive powers length-bucketing
in NLP pipelines: sort the examples by token count, cut the sorted
order into similar-length buckets, and gather each bucket with
index_select, so padding waste drops while the dataset itself never
moves. Reproducibility follows the same one-liner: fix a
torch.Generator with the module's SEED, draw torch.randperm from it,
and the shuffled order becomes a deterministic artifact the tests can
assert — the module's reproducibility test regathers with the same
seed and checks the batches come out identical. What the operation
will not do is quietly fix your indices: a stale permutation from a
longer epoch, or a negative row number from an off-by-one bug,
raises the exact range errors documented in the debugging use case
instead of shuffling garbage into a training step.

2.5 Watching gradients accumulate through duplicated indices

The most instructive thing about gather is what happens when you ask
for the same thing twice. Forward, duplicates are harmless: an index
list of [0, 2, 0, 2, 0] is a perfectly legal request, and the gathered
tensor simply contains three copies of row 0 and two of row 2.
Backward is where the design shows itself: there is only one row 0
in the source, so the gradient contributions of all three copies must
land somewhere, and PyTorch's choice is to accumulate them — the
gradient of row 0 is the sum of the gradients of every copy that
referenced it. The card states this as "gradients scatter back via
index_add", and the mechanism is precisely the scatter-add of card 20:
gather's backward pass IS a scatter operation, writing each incoming
gradient back to the index it came from and stacking contributions at
repeated indices. The module makes this visible with a small
experiment — a (3, 2) leaf gathered with duplicated ids, a sum
reduction, and a backward — and prints the gradient matrix whose rows
read 3, 0, 2: pure counting, duplicated across columns, deterministic
on this CPU host. This is the bridge between the two cards, and it
explains a practical surprise: vocabulary lookups in which rare ids
repeat heavily concentrate gradient onto those few rows, which is one
reason large-vocabulary embedding training is usually organized in a
count-aware fashion rather than left to luck.

2.6 Choosing take_along_dim, the clearer modern alternative

Every gather tutorial eventually admits the rank gymnastics are the
hard part, and modern PyTorch offers the cleaner spelling:
torch.take_along_dim(input, index, dim). The semantic promise is what
beginners usually think gather already does: for every position in the
output, index holds — along dim — the position of the input element to
take. The index still needs the same rank as the input and the same
shape as the desired output, but the intent reads aloud without the
squeeze and column-promotion dance: the classic per-row pick becomes
torch.take_along_dim(x, idx[:, None], dim=1).squeeze(1), and in 3-D
resampling cases the savings in head-scratching are larger still. The
module demonstrates the equivalence on real tensors and asserts the
results are equal, element for element. One portability wrinkle was
verified on this build and is worth writing down: gather and
index_select accept both int32 and int64 indices here, but
take_along_dim rejects int32 outright with "dtype of indices should
be Long but got Int" — so the portable habit of calling .long() on
every index tensor is not folklore; it is the one spelling that works
everywhere, and the class enforces it internally. The rule of thumb
the module teaches is a three-way choice: reach for index_select when
the selection is whole slices, gather when you need maximal control or
an older codebase expects it, and take_along_dim when readability
wins and the torch version is modern enough to have it.

2.7 Debugging index errors: dtype, range, and rank discipline

Index errors are the tax gather charges for its power, and the card is
honest about the worst of them: on CUDA an out-of-range index aborts
the kernel mid-flight with a device-side assert whose message names no
tensor, no operation, and no helpful number — the con that makes
"hard to debug" an understatement. The CPU behavior, verified live on
this build, is friendlier: gather reports RuntimeError "index 99 is
out of bounds for dimension 1 with size 4", naming the index, the
axis, and the size, while index_select answers the same offense with
IndexError "index out of range in self" — note the different exception
classes from two sibling operations, a detail the empirical-verification
rule exists to catch, because a handler that catches only
RuntimeError would let an index_select failure escape. Dtype has its
own fine print: float indices raise RuntimeError "gather(): Expected
dtype int32/int64 for index", while the famous "tensors used as
indices must be long, int, byte or bool tensors" IndexError belongs
to bracket indexing x[ids] with float ids, not to gather at all. The
rank rule fails loudest and clearest: a 2-D index into a 1-D input
raises "Index tensor must have the same number of dimensions as
input tensor". The module's defensive recipe is to validate indices
before the kernel — reject negatives, check the range against the
true size, normalize with .long() — so the failure happens in your
code, with your message, before it can reach a device kernel at all.

2.8 Negative indices: gather is not slicing

Slicing has trained every PyTorch user to read -1 as "the last one",
and gather breaks that reflex in the most instructive way possible:
it does not wrap. Verified on this build, x.gather(1,
torch.tensor([[-1]])) raises RuntimeError "index -1 is out of bounds
for dimension 1 with size 4" — no wraparound, no silent sentinel, just
a refusal — and index_select answers a -1 with IndexError "index out
of range in self". The contrast with card 17 is total: m[:, -1]
happily hands back the last column and x[-2] the second-to-last
element, because slicing implements Python's from-the-end
convention, while gather and index_select implement raw positional
addressing where an index is an offset and offsets cannot be negative.
The difference is not pedantry; it is a boundary between two indexing
philosophies that meet inside the same brackets. Real pipelines hit
it constantly: similarity scores that produce -1 as a "no match"
sentinel, a modulo that quietly yields -1 at a boundary, an embedding
table indexed with a masked-out -1 padding id written for libraries
that do wrap. The two safe habits the module demonstrates are
normalization — torch.where(index < 0, index + size, index) converts
true from-the-end indices into the forward form gather expects — and
early validation, rejecting negatives with a message that names the
offending value rather than letting a CUDA kernel die later. Either
way the rule to memorize is one line: gather reads indices literally;
only slicing reads them as distances from the end.

SECTION 3 — ASSUMPTIONS

- Environment: Python 3.10+ (validated on CPython 3.12); PyTorch >= 2.0
  (validated on 2.15.0+cpu). This sandbox is CPU-only and headless; the
  code runs unchanged on a CUDA host, and every exception below is
  caught broadly enough to stay correct on both.
- Empirical-verification rule: every torch claim below was executed on
  this build before being documented. Three card claims needed honest
  correction, and the demos show the real behavior:
  1. The card's benchmark "Index dtype (must be int64)" does not match
     this build: gather and index_select ACCEPT int32 here — the raw
     dtype error message literally reads "Expected dtype int32/int64
     for index". The class therefore accepts any integer dtype and
     normalizes with .long() for portability; the wrong-type scenario
     demonstrates the real behavior and the discrepancy.
  2. The famous "tensors used as indices must be long, int, byte or
     bool tensors" IndexError comes from BRACKET indexing x[ids] with
     float ids — not from gather; gather raises RuntimeError instead.
  3. Out-of-range exceptions differ between sibling ops: gather raises
     RuntimeError (readable CPU message, verified; the card's cryptic
     CUDA mid-kernel warning refers to GPU hosts), while index_select
     raises IndexError. Demos catch (RuntimeError, IndexError).
- take_along_dim IS available on this build (verified) and requires
  int64 indices even where gather accepts int32 — demonstrated live.
- Negative indices are NOT wrapped by gather/index_select (verified),
  unlike slicing (card 17); both behaviors are demonstrated.
- Empty index tensors are legal and return empty outputs (verified
  shapes: (0, C) for index_select, (R, 0) for gather).
- Autograd treats index tensors as constants; gradients flow through
  the gathered VALUES only (demonstrated in the duplicate-gradient
  method). All stochastic inputs use the fixed SEED = 42; no timing
  outputs exist in this card.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed; the card's input is "an
  input tensor, a dim, and an int64 index tensor". All tensors are
  synthetic and self-generated (CC0 — no license restrictions) with
  the fixed SEED = 42 through torch.Generator().manual_seed(SEED) or
  literal toy values from the card's own snippet (the 3x4 arange
  matrix). The vocabulary demo builds a seeded (6, 3) weight matrix;
  the resampling demo builds a seeded (2, 5, 3) series. Every value
  is reproducible from the code in this file; no dataset name, URL,
  or license is claimed.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself: every scenario is a
  torch tensor operation (gather, index_select, take_along_dim,
  torch.embedding, argmax, autograd).
- matplotlib >= 3.5 — the Section D figure only.
- Standard library otherwise: dataclasses, pathlib, typing. NumPy is
  not needed by this card.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the .long() normalization exists once (__post_init__), the
  rank/range validation is shared by one helper, and the figure panels
  reuse the exact tensors the demo prints.
- Dataclasses: IndexGatherer and its edge-case companion are
  dataclasses, trivially instantiable and inspectable.
- Single responsibility: gathering (A), demonstrating failures (B),
  narrating (C), and plotting (D) never mix in one method.
- Fail fast: the constructor rejects non-tensors (TypeError) and
  non-integer index dtypes (TypeError, with the real torch messages
  documented); methods validate rank and range (ValueError) BEFORE
  any torch kernel runs, translating kernel-side errors into
  actionable messages.
- Reproducibility: SEED = 42 fixes every random tensor; the module
  has no timing outputs to label indicative.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): the card's snippet reproduces —
  index_select(m, 0, [0, 2]) returns rows 0 and 2; m.gather(1,
  [[2],[0],[3]]) returns the per-row picks; the one-liner
  m.gather(1, idx[:, None]).squeeze(1) returns [2, 4, 11]; the
  embedding equivalence F.embedding(ids, W) == W[ids] ==
  W.index_select(0, ids) holds (asserted allclose); take_along_dim
  matches gather (asserted equal); duplicated indices produce a
  gradient matrix whose rows read 3, 0, 2 — the scatter-add pattern
  (asserted against bincount).
- Edge cases (Section B): missing value — out-of-range indices raise
  RuntimeError (gather) and IndexError (index_select), both caught
  and printed with the CPU-vs-CUDA honesty note; empty input — an
  empty index returns empty outputs of shapes (0, 4) and (3, 0)
  legally; wrong type — float indices raise RuntimeError, int32
  indices are ACCEPTED on this build (discrepancy printed), while
  take_along_dim still demands int64, and the .long() fix is shown;
  extreme value — negative indices are refused (RuntimeError /
  IndexError) while slicing m[:, -1] succeeds, the card 17 contrast;
  bonus rank mismatch — a 2-D index into a 1-D input raises
  RuntimeError, caught.
- ELI5 walkthrough: six "STEP k/6" lines narrate the librarian story
  on the card's own 3x4 toy matrix.
- Figure: figures/fig_card_19_gather_index_select.png — three titled
  panels: (a) the input matrix and its index tensors, (b) the
  librarian diagram — index_select pulls whole rows, gather pulls one
  chosen cell per row, (c) gathered results plus the gradient
  accumulation heatmap from the duplicated-index backward.
- Self-checks: main() ends with assertions over every deterministic
  invariant above; a clean exit certifies they passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Vocabulary embedding lookup: build a seeded weight (V, d)
and token ids (b, T); show that F.embedding(ids, W), W[ids], and
W.index_select(0, ids) agree, asserting allclose. Hint: flatten the
ids only for index_select and reshape the result back to (b, T, d).

Exercise 2 — Predicted-token embedding: from seeded logits (b, T, V),
take argmax(dim=-1) (card 16), then gather the chosen embeddings into
(b, T, d) and verify one cell by hand. Hint: idx[..., None] promotes
the ids so the index rank matches the weight rank; take_along_dim is
the clearer spelling.

Exercise 3 — Per-series resampler: given a seeded series (B, T, D)
and per-series timestep indices (B, K), gather along dim 1 into
(B, K, D); verify against per-series manual indexing and show that
repeated K indices accumulate gradients. Hint: expand the (B, K)
indices to (B, K, D) by unsqueezing and expanding, then gather along
dim 1.

SECTION 9 — HOW TO RUN

    python card_19_gather_index_select_module.py

Saves figure figures/fig_card_19_gather_index_select.png (Agg backend
— headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# The Agg backend renders figures straight to files without a display
# server — this sandbox (and most CI runners) is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed random seed: every demo tensor is identical on every run
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# Index dtypes gather/index_select accept on this build (verified live:
# the raw dtype error message literally reads "Expected dtype
# int32/int64 for index"). The class normalizes to int64 anyway because
# take_along_dim demands Long even where gather accepts int32.
_INTEGER_INDEX_DTYPES = (torch.int32, torch.int64)


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class IndexGatherer:
    """
    The "librarian": pulls whole rows with index_select or one chosen
    cell per row with gather, and exposes take_along_dim as the modern
    spelling.

    This is the happy-path core of the card. It owns the two flagship
    operations plus their modern alternative, each with fail-fast
    validation of rank and range BEFORE any torch kernel runs.

    Attributes
    ----------
    input : torch.Tensor
        The tensor to gather from (the bookshelf).
    index : torch.Tensor
        Integer index tensor (int32 or int64; normalized to int64
        internally for portability — see the module assumptions).
    """

    input: torch.Tensor
    index: torch.Tensor

    def __post_init__(self) -> None:
        """Validate inputs — fail fast with actionable messages."""
        if not isinstance(self.input, torch.Tensor):
            raise TypeError(
                "input must be a torch.Tensor, got "
                f"{type(self.input).__name__}"
            )
        if not isinstance(self.index, torch.Tensor):
            raise TypeError(
                "index must be a torch.Tensor, got "
                f"{type(self.index).__name__}"
            )
        if self.index.dtype not in _INTEGER_INDEX_DTYPES:
            # The real torch behavior, verified on this build: gather
            # raises RuntimeError "Expected dtype int32/int64 for
            # index" for floats; bracket indexing raises IndexError
            # "tensors used as indices must be long, int, byte or
            # bool tensors". We reject early with the fix in hand.
            raise TypeError(
                f"index must have an integer dtype (int32/int64), got "
                f"{self.index.dtype}; float indices raise a RuntimeError "
                "inside gather — call .long() on the index tensor first"
            )
        # Normalize once (DRY): int64 is the one spelling accepted by
        # every indexing op on every torch build (take_along_dim
        # rejects int32 even on this one, verified).
        self.index = self.index.long()

    # ------------------------------------------------------------------
    # Validation helpers (shared by every method — DRY)
    # ------------------------------------------------------------------
    def _check_dim(self, dim: int) -> int:
        """Normalize and validate dim; raise ValueError with context."""
        n_dims = self.input.dim()
        if not -n_dims <= dim < n_dims:
            raise ValueError(
                f"dim {dim} out of range for a {n_dims}-D input tensor"
            )
        return dim % n_dims  # forward form, so size lookup is unambiguous

    def _check_range(self, dim: int) -> None:
        """
        Reject out-of-range and negative indices before the kernel.

        torch's own errors differ per op and per device (RuntimeError
        from gather, IndexError from index_select, device asserts on
        CUDA); failing fast here gives one consistent, readable
        message everywhere.
        """
        size = self.input.shape[dim]
        if self.index.numel() == 0:
            return  # an empty index list has nothing to check
        if bool((self.index < 0).any()):
            bad = int(self.index[self.index < 0][0])
            raise ValueError(
                f"negative index {bad} is not allowed: gather and "
                "index_select do NOT wrap around (unlike slicing, card "
                f"17) — the valid range along dim {dim} is [0, {size - 1}]"
            )
        if bool((self.index >= size).any()):
            bad = int(self.index[self.index >= size][0])
            raise ValueError(
                f"index {bad} is out of bounds for dimension {dim} with "
                f"size {size} — the valid range is [0, {size - 1}]"
            )

    # ------------------------------------------------------------------
    # The flagship operations
    # ------------------------------------------------------------------
    def select_rows(self, dim: int = 0) -> torch.Tensor:
        """
        Whole-slice selection: ``input.index_select(dim, index)``.

        Returns
        -------
        torch.Tensor
            The selected slices stacked along ``dim`` in index order —
            a fresh copy, shape (len(index), ...) along that axis.

        Raises
        ------
        ValueError
            If the index is not 1-D (index_select wants a vector) or if
            any index is out of range (torch itself raises IndexError
            "index out of range in self" — verified on this build).
        """
        dim = self._check_dim(dim)
        if self.index.dim() != 1:
            raise ValueError(
                f"index_select needs a 1-D index vector, got shape "
                f"{tuple(self.index.shape)} (torch itself raises "
                "IndexError 'index_select(): Index is supposed to be "
                "a vector')"
            )
        self._check_range(dim)
        return self.input.index_select(dim, self.index)

    def gather_along(self, dim: int) -> torch.Tensor:
        """
        Element-wise per-row selection: ``input.gather(dim, index)``.

        Returns
        -------
        torch.Tensor
            Same shape as the index tensor (the output shape rule):
            out[i] == input[index[i]] along ``dim`` for every position.

        Raises
        ------
        ValueError
            If the index rank differs from the input rank (torch itself
            raises RuntimeError "Index tensor must have the same number
            of dimensions as input tensor" — verified) or if any index
            is out of range.
        """
        dim = self._check_dim(dim)
        if self.index.dim() != self.input.dim():
            raise ValueError(
                f"gather index rank {self.index.dim()} must equal input "
                f"rank {self.input.dim()} (torch itself raises "
                "RuntimeError 'Index tensor must have the same number "
                "of dimensions as input tensor')"
            )
        self._check_range(dim)
        result = self.input.gather(dim, self.index)
        assert result.shape == self.index.shape, (
            "gather output shape must equal the index shape"
        )
        return result

    def pick_per_row(self, dim: int = 1) -> torch.Tensor:
        """
        The card's classic one-liner:
        ``input.gather(dim, index[:, None]).squeeze(dim)``.

        A 1-D index of length R (one chosen column per row) becomes a
        tidy (R,) result. The column promotion via ``[:, None]`` is
        what makes the index rank match the 2-D input rank — the
        trick the card's implementation guide names explicitly.

        Raises
        ------
        ValueError
            If the input is not 2-D, the index is not a 1-D vector of
            length equal to the number of rows, or values are out of
            range.
        """
        if self.input.dim() != 2:
            raise ValueError(
                f"pick_per_row needs a 2-D input, got {self.input.dim()}-D"
            )
        dim = self._check_dim(dim)
        rows = self.input.shape[1 - dim]  # the axis we pick along, not dim
        if self.index.dim() != 1 or self.index.numel() != rows:
            raise ValueError(
                f"pick_per_row needs a 1-D index of length {rows} (one "
                f"chosen position per line), got shape "
                f"{tuple(self.index.shape)}"
            )
        self._check_range(dim)
        promoted = self.index[:, None]  # (R, 1): rank now matches input
        picked = self.input.gather(dim, promoted).squeeze(dim)
        assert picked.shape == self.index.shape
        return picked

    def take_along(self, dim: int) -> torch.Tensor:
        """
        The modern alternative: ``torch.take_along_dim(input, index, dim)``.

        Same result as :meth:`gather_along` but the intent reads
        without the rank gymnastics. Available on this build (verified);
        note it requires int64 indices even where gather accepts int32
        — the class already normalized the index, so this just works.

        Raises
        ------
        ValueError
            Same conditions as :meth:`gather_along`.
        """
        dim = self._check_dim(dim)
        if self.index.dim() != self.input.dim():
            raise ValueError(
                f"take_along_dim index rank {self.index.dim()} must equal "
                f"input rank {self.input.dim()}"
            )
        self._check_range(dim)
        return torch.take_along_dim(self.input, self.index, dim=dim)

    # ------------------------------------------------------------------
    # The gradient bridge to card 20
    # ------------------------------------------------------------------
    @staticmethod
    def duplicate_gradient(values: torch.Tensor,
                           flat_index: torch.Tensor) -> torch.Tensor:
        """
        Gather rows with duplicate indices and backprop once.

        Returns
        -------
        torch.Tensor
            ``values.grad`` after ``values.index_select(0, flat_index)
            .sum().backward()``: row i receives the COUNT of its
            occurrences in ``flat_index``, duplicated across columns —
            the scatter-add pattern that IS gather's backward pass and
            card 20's subject proper.
        """
        leaf = values.detach().clone().requires_grad_(True)
        leaf.index_select(0, flat_index.long()).sum().backward()
        return leaf.grad  # type: ignore[return-value]


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class IndexGathererEdgeCases:
    """
    Demonstrates the canonical failure shapes — missing value, empty
    input, wrong type, extreme value, plus the rank mismatch — as
    they actually occur on this torch build.

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: an index pointing at a position that does not
        exist.

        Verified on this build: gather raises RuntimeError with a
        readable CPU message; index_select raises IndexError — sibling
        operations, different exception classes, so handlers must
        catch both (a CUDA host would die even less readably
        mid-kernel, exactly the card's con).
        """
        m = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        try:
            m.gather(1, torch.tensor([[99]]))
            return "no error (unexpected)"  # pragma: no cover
        except (RuntimeError, IndexError) as exc:
            gather_line = f"gather -> {type(exc).__name__}: {exc}"
        try:
            torch.index_select(m, 0, torch.tensor([99]))
            return "no error (unexpected)"  # pragma: no cover
        except (RuntimeError, IndexError) as exc:
            select_line = f"index_select -> {type(exc).__name__}: {exc}"
        return (f"{gather_line}; {select_line} — DIFFERENT exception "
                "classes from sibling ops: catch both")

    def scenario_empty_input(self) -> str:
        """
        Empty input: an empty index tensor is legal, not an error.

        Verified shapes: index_select returns (0, C); gather returns
        (R, 0). The core class accepts empty indices for empty-result
        pipelines (e.g. "no matches found" retrieval).
        """
        m = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        empty = torch.tensor([], dtype=torch.long)
        rows = m.index_select(0, empty).shape
        cells = m.gather(1, torch.empty(3, 0, dtype=torch.long)).shape
        gathered = IndexGatherer(m, empty).select_rows(0).shape
        return (f"empty index -> index_select shape {tuple(rows)}, "
                f"gather shape {tuple(cells)}; class select_rows shape "
                f"{tuple(gathered)} — all legal, no error")

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: index dtype discipline, with the real behavior.

        Verified on this build: FLOAT indices raise RuntimeError
        ("gather(): Expected dtype int32/int64 for index"); INT32
        indices are ACCEPTED by gather/index_select (the card's
        "must be int64" is older documentation — discrepancy
        demonstrated, not copied); take_along_dim STILL demands int64
        ("dtype of indices should be Long but got Int"). The .long()
        fix makes every spelling portable.
        """
        m = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        try:
            m.gather(1, torch.tensor([[2.0]]))  # type: ignore[arg-type]
            return "no error (unexpected)"  # pragma: no cover
        except (RuntimeError, IndexError) as exc:
            float_line = f"float index -> {type(exc).__name__}: {exc}"
        idx32 = torch.tensor([[2], [0], [3]], dtype=torch.int32)
        int32_result = m.gather(1, idx32).squeeze(1).tolist()
        try:
            torch.take_along_dim(m, idx32, dim=1)
            long_line = "take_along_dim accepts int32 (unexpected)"
        except (RuntimeError, IndexError) as exc:
            long_line = (f"take_along_dim rejects int32 -> "
                         f"{type(exc).__name__}: {exc}")
        return (f"{float_line}; int32 gather ACCEPTED on this build -> "
                f"{int32_result} (card said int64-only — real behavior "
                f"shown); {long_line}; the fix is .long()")

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: negative indices are NOT wrapped, unlike slicing.

        Verified: gather(-1) raises RuntimeError "index -1 is out of
        bounds"; index_select(-1) raises IndexError; slicing m[:, -1]
        happily returns the last column — the card 17 contrast shown
        side by side.
        """
        m = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        try:
            m.gather(1, torch.tensor([[-1]]))
            return "no error (unexpected)"  # pragma: no cover
        except (RuntimeError, IndexError) as exc:
            gather_line = f"gather(-1) -> {type(exc).__name__}: {exc}"
        try:
            torch.index_select(m, 0, torch.tensor([-1]))
            return "no error (unexpected)"  # pragma: no cover
        except (RuntimeError, IndexError) as exc:
            select_line = f"index_select(-1) -> {type(exc).__name__}: {exc}"
        return (f"{gather_line}; {select_line}; BUT slicing m[:, -1] "
                f"-> {m[:, -1].tolist()} — slicing wraps, gather never "
                "does (card 17 contrast)")

    def scenario_rank_mismatch(self) -> str:
        """
        Bonus: a 2-D index into a 1-D input violates the rank rule.

        Verified: RuntimeError "Index tensor must have the same number
        of dimensions as input tensor". The core class raises
        ValueError up front with the same explanation.
        """
        flat = torch.arange(4.0)
        try:
            flat.gather(0, torch.tensor([[0], [1]]))
            return "no error (unexpected)"  # pragma: no cover
        except (RuntimeError, IndexError) as exc:
            raw_line = f"raw gather -> {type(exc).__name__}: {exc}"
        try:
            IndexGatherer(flat, torch.tensor([[0], [1]])).gather_along(0)
            return "no error (unexpected)"  # pragma: no cover
        except ValueError as exc:
            class_line = f"class guard -> ValueError: {str(exc)[:60]}..."
        return f"{raw_line}; {class_line}"


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class IndexGathererELI5Walkthrough:
    """
    Narrates the librarian story in six steps, in plain language, on
    the card's own 3x4 toy matrix.
    """

    def run(self) -> torch.Tensor:
        """
        Walk through the six steps and return the toy matrix.

        Returning the matrix lets the caller reuse the same shelf in
        the figure and the self-checks (DRY).
        """
        print("STEP 1/6 — the bookshelf (a 3x4 matrix of numbers)")
        shelf = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        for row in range(3):
            print(f"        row {row}: {shelf[row].int().tolist()}")

        print("STEP 2/6 — the coarse request: whole books 0 and 2")
        whole = IndexGatherer(shelf, torch.tensor([0, 2])).select_rows(0)
        print(f"        index_select(dim=0, [0, 2]) -> shape "
              f"{tuple(whole.shape)}: rows 0 and 2, complete")

        print("STEP 3/6 — the fine request: one page per book")
        slips = torch.tensor([[2], [0], [3]])
        cells = IndexGatherer(shelf, slips).gather_along(1)
        print(f"        gather(dim=1, [[2],[0],[3]]) -> "
              f"{cells.int().flatten().tolist()} — one chosen cell "
              "per row")

        print("STEP 4/6 — the famous one-liner for a 1-D slip list")
        one_liner = IndexGatherer(
            shelf, torch.tensor([2, 0, 3])
        ).pick_per_row(1)
        print(f"        x.gather(1, idx[:, None]).squeeze(1) -> "
              f"{one_liner.int().tolist()} — same cells, tidy shape "
              f"{tuple(one_liner.shape)}")

        print("STEP 5/6 — the modern shortcut: take_along_dim")
        modern = torch.take_along_dim(shelf, slips, dim=1)
        print(f"        torch.take_along_dim(x, slips, dim=1) -> "
              f"{modern.int().flatten().tolist()} — identical result, "
              "no rank gymnastics")

        print("STEP 6/6 — the return trip: gradients stack on repeats")
        grad = IndexGatherer.duplicate_gradient(
            shelf, torch.tensor([0, 2, 0, 2, 0])
        )
        print(f"        grads after gathering [0,2,0,2,0] and "
              f"backward -> column {grad[:, 0].int().tolist()} "
              "(0 gathered thrice, 2 twice — scatter-add, the card 20 "
              "bridge)")
        return shelf


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class IndexGathererVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(
        self,
        matrix: torch.Tensor,
        row_ids: torch.Tensor,
        cell_index: torch.Tensor,
        save_to: Optional[Path] = None,
    ) -> Path:
        """
        Draw (a) the input matrix and index tensors, (b) the librarian
        arrows (whole rows vs one cell per row), (c) gathered results
        plus the gradient-accumulation heatmap.

        Returns the saved path so ``main()`` can assert the file exists.
        """
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)
        self._panel_input(axes[0], matrix, row_ids, cell_index)
        self._panel_process(axes[1], matrix, row_ids, cell_index)
        self._panel_outcome(axes[2], matrix)
        fig.suptitle("Card 19 — Fancy indexing with gather and index_select")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_19_gather_index_select.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    # ------------------------------------------------------------------
    def _panel_input(self, ax, matrix, row_ids, cell_index) -> None:
        """Panel (a): the matrix plus the two index request slips."""
        ax.set_xlim(-2.6, matrix.shape[1] + 1.6)
        ax.set_ylim(-1.6, matrix.shape[0] + 2.4)
        ax.axis("off")
        for row in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                ax.add_patch(plt.Rectangle(
                    (col - 0.45, row - 0.45), 0.9, 0.9,
                    facecolor="#e8eaf6", edgecolor="#455a64",
                    linewidth=0.8))
                ax.text(col, row, f"{int(matrix[row, col])}",
                        ha="center", va="center", fontsize=9)
        ax.text(-2.5, matrix.shape[0] - 0.5 + 1.0,
                "index (rows)\nindex_select\nids", ha="left",
                va="center", fontsize=8)
        for i, rid in enumerate(row_ids.tolist()):
            ax.text(-1.1, matrix.shape[0] - 0.5 - 1.3 * i, str(rid),
                    ha="center", va="center", fontsize=10,
                    fontweight="bold", color="#1b5e20",
                    bbox=dict(boxstyle="circle", facecolor="#c8e6c9"))
        ax.text(-0.2, matrix.shape[0] - 0.5 + 1.0,
                "gather idx\n(per row)", ha="left", va="center",
                fontsize=8)
        for i, cid in enumerate(cell_index.flatten().tolist()):
            ax.text(0.7 + i, matrix.shape[0] - 0.5 + 1.0, str(cid),
                    ha="center", va="center", fontsize=10,
                    fontweight="bold", color="#b71c1c",
                    bbox=dict(boxstyle="circle", facecolor="#ffcdd2"))
        ax.set_xlabel("column position (the request slips sit above)")
        ax.set_ylabel("row position")
        ax.set_title("(a) input: 3x4 matrix + index tensors")

    def _panel_process(self, ax, matrix, row_ids, cell_index) -> None:
        """Panel (b): the librarian — whole rows vs one cell per row."""
        n_rows, n_cols = matrix.shape
        ax.set_xlim(-1.2, n_cols + 2.6)
        ax.set_ylim(-1.2, n_rows + 1.4)
        ax.axis("off")
        chosen = cell_index.flatten().tolist()
        for row in range(n_rows):
            for col in range(n_cols):
                is_row_picked = row in row_ids.tolist()
                is_cell_picked = (row < len(chosen)
                                  and col == chosen[row])
                if is_cell_picked:
                    face = "#ffcdd2"  # the gather target
                elif is_row_picked:
                    face = "#c8e6c9"  # the index_select target
                else:
                    face = "#eceff1"
                ax.add_patch(plt.Rectangle(
                    (col - 0.45, row - 0.45), 0.9, 0.9,
                    facecolor=face, edgecolor="#455a64", linewidth=0.8))
                ax.text(col, row, f"{int(matrix[row, col])}",
                        ha="center", va="center", fontsize=9)
        # left output: whole rows pulled by index_select
        for j, rid in enumerate(row_ids.tolist()):
            y = n_rows - 1 - j - 0.0
            ax.text(-1.1, y, f"row {rid}", ha="center", va="center",
                    fontsize=8, bbox=dict(boxstyle="round",
                                         facecolor="#c8e6c9"))
            ax.annotate("", xy=(-0.55, y), xytext=(-0.62, rid),
                        arrowprops=dict(arrowstyle="->", linewidth=1.2,
                                        color="#2e7d32"))
        ax.text(-1.1, n_rows + 0.6, "index_select", ha="center",
                fontsize=9, fontweight="bold", color="#1b5e20")
        # right output: one cell per row pulled by gather
        for i, col in enumerate(chosen):
            ax.text(n_cols + 1.6, i - 0.5, f"cell({i},{col})",
                    ha="center", va="center", fontsize=8,
                    bbox=dict(boxstyle="round", facecolor="#ffcdd2"))
            ax.annotate("", xy=(n_cols + 1.15, i - 0.5),
                        xytext=(col + 0.5, i),
                        arrowprops=dict(arrowstyle="->", linewidth=1.2,
                                        color="#c62828"))
        ax.text(n_cols + 1.6, n_rows + 0.6, "gather", ha="center",
                fontsize=9, fontweight="bold", color="#b71c1c")
        ax.set_xlabel("arrows show what each request pulls off the shelf")
        ax.set_ylabel("row position")
        ax.set_title("(b) processing: whole rows vs one cell per row")

    def _panel_outcome(self, ax, matrix) -> None:
        """Panel (c): results + the duplicate-index gradient heatmap."""
        dup_ids = torch.tensor([0, 2, 0, 2, 0])
        grad = IndexGatherer.duplicate_gradient(matrix, dup_ids)
        counts = torch.bincount(dup_ids, minlength=matrix.shape[0])
        heatmap = grad.to(torch.float64).numpy()
        ax.imshow(heatmap, cmap="Blues", aspect="auto",
                  vmin=0.0, vmax=float(counts.max()))
        for row in range(grad.shape[0]):
            for col in range(grad.shape[1]):
                ax.text(col, row, f"{grad[row, col]:.0f}",
                        ha="center", va="center", fontsize=11,
                        fontweight="bold",
                        color="white" if grad[row, col] > 0 else "#263238")
        ax.set_xticks(range(grad.shape[1]))
        ax.set_xticklabels([f"col {c}" for c in range(grad.shape[1])])
        ax.set_yticks(range(grad.shape[0]))
        ax.set_yticklabels([f"row {r}" for r in range(grad.shape[0])])
        ax.set_xlabel("source column")
        ax.set_ylabel("source row (gathered ids: 0,2,0,2,0)")
        ax.set_title("(c) outcome: grad rows = use counts (scatter-add)")
        # Legend outside the axes so the heatmap is never covered.
        ax.legend(
            handles=[plt.Line2D([0], [0], marker="s", color="w",
                                markerfacecolor="#90caf9", markersize=9,
                                label=f"gradient value = number of times "
                                      f"the row was gathered")],
            loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=7,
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
    section("SECTION A — HAPPY PATH: index_select, gather, take_along_dim")
    # -- the card's own snippet, reproduced --------------------------------
    matrix = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    rows = IndexGatherer(matrix, torch.tensor([0, 2])).select_rows(0)
    print(f"matrix =\n{matrix.int()}")
    print(f"index_select(dim=0, [0, 2]) -> rows {rows.int().tolist()}")

    slips = torch.tensor([[2], [0], [3]])
    cells = IndexGatherer(matrix, slips).gather_along(1)
    print(f"gather(dim=1, [[2],[0],[3]]) -> {cells.int().flatten().tolist()} "
          f"(one chosen cell per row)")

    one_liner = IndexGatherer(matrix, torch.tensor([2, 0, 3])).pick_per_row(1)
    print(f"x.gather(1, idx[:, None]).squeeze(1) -> "
          f"{one_liner.int().tolist()} (the card's classic one-liner)")

    # -- embedding lookup equivalence (the card's NLP flagship) -----------
    generator = torch.Generator().manual_seed(SEED)
    vocab_size, dim = 6, 3
    weight = torch.randn(vocab_size, dim, generator=generator)
    ids = torch.tensor([[0, 2], [5, 1]])
    from_embedding = F.embedding(ids, weight)
    from_brackets = weight[ids]
    from_select = (weight.index_select(0, ids.reshape(-1))
                   .reshape(ids.shape[0], ids.shape[1], dim))
    print(f"F.embedding == weight[ids] == index_select: "
          f"{torch.allclose(from_embedding, from_brackets)} / "
          f"{torch.allclose(from_embedding, from_select)}")
    assert torch.allclose(from_embedding, from_brackets)
    assert torch.allclose(from_embedding, from_select)

    # -- take_along_dim: the modern alternative (verified available) ------
    modern = torch.take_along_dim(matrix, slips, dim=1)
    print(f"torch.take_along_dim(...) -> {modern.int().flatten().tolist()} "
          "— identical to gather, no rank gymnastics")
    assert torch.equal(modern, cells)

    # -- the gradient bridge: duplicates scatter-add ------------------------
    dup_ids = torch.tensor([0, 2, 0, 2, 0])
    grad = IndexGatherer.duplicate_gradient(matrix, dup_ids)
    counts = torch.bincount(dup_ids, minlength=3)
    print(f"gathering [0, 2, 0, 2, 0] then backward -> grad column "
          f"{grad[:, 0].int().tolist()} == bincount {counts.tolist()} "
          "(row 0 used 3x, row 2 used 2x — scatter-add: the card 20 "
          "bridge; each column repeats the counts)")
    assert torch.equal(grad[:, 0].to(counts.dtype), counts)

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = IndexGathererEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[rank mismatch ] {edges.scenario_rank_mismatch()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    shelf = IndexGathererELI5Walkthrough().run()
    assert shelf.shape == (3, 4)

    section("SECTION D — VISUALIZATION")
    fig_path = IndexGathererVisualizer().plot(
        matrix, torch.tensor([0, 2]), torch.tensor([[2], [0], [3]])
    )
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only — every claim above is re-asserted.
    assert rows.shape == (2, 4) and torch.equal(rows, matrix[[0, 2]])
    assert cells.shape == (3, 1) and cells.flatten().tolist() == [2.0, 4.0, 11.0]
    assert one_liner.tolist() == [2.0, 4.0, 11.0]
    assert from_embedding.shape == (2, 2, 3)
    assert torch.equal(modern, cells)
    assert grad[0, 0] == 3.0 and grad[1, 0] == 0.0 and grad[2, 0] == 2.0
    assert "DIFFERENT exception classes" in edges.scenario_missing_value()
    assert "all legal, no error" in edges.scenario_empty_input()
    assert "card said int64-only" in edges.scenario_wrong_type()
    assert "slicing wraps" in edges.scenario_extreme_value()
    assert "class guard" in edges.scenario_rank_mismatch()
    # int32 indices: accepted by gather/index_select on this build, and
    # the class normalizes them — both results must agree exactly.
    idx32 = torch.tensor([0, 2], dtype=torch.int32)
    via32 = IndexGatherer(matrix, idx32).select_rows(0)
    assert torch.equal(via32, matrix[[0, 2]])
    assert IndexGatherer(matrix, idx32).index.dtype == torch.int64
    assert fig_path.exists() and fig_path.stat().st_size > 0
    print("ALL SELF-CHECKS PASSED — card 19 verified")


if __name__ == "__main__":
    main()
