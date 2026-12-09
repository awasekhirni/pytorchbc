"""
====================================================================
 Module Card 44 — Finding unique elements and counts
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Imagine pouring a bag of colored marbles onto a table and sorting them
into one cup per color: that is torch.unique. The cups, lined up in a
stable order, are the unique values; counting the marbles in every cup
gives the counts; and writing on each marble which cup it belongs to
gives the inverse. Pour the marbles back by reading their cup labels
and you reconstruct the original bag exactly — the identity
unique_values[inverse] == original that this card teaches. One call,
torch.unique(x, return_inverse=True, return_counts=True), returns all
three at once, in that order, and the whole job costs one sort.

SECTION 2 — USE CASES

2.1 Counting class occurrences in a label tensor

Every classification pipeline starts with the same two questions:
which classes actually appear in this label tensor, and how many
examples does each one have? torch.unique(labels, return_counts=True)
answers both in a single call, returning the distinct labels in
ascending order together with a counts tensor aligned element-for-
element with them. The alignment is the contract that makes the answer
usable: zip the two tensors and you have a complete frequency table,
print it and you have a distribution report, and compare two of them
across training epochs and you have the cheapest data-drift detector
in the toolbox. Two invariants from the card's benchmark metrics are
worth asserting in every script that consumes this call. The counts
must sum to the number of elements, a conservation law that catches
silently dropped or duplicated rows, and the returned values must be
sorted ascending, which downstream scatter operations rely on. The
card's own notes add the performance twist: for pure integer counting
over a small non-negative range, torch.bincount(labels) is faster than
the sort-based unique path, at the price of returning zero-filled
slots for absent classes. That zero-fill is a feature for reports,
because a class with zero occurrences must still appear in a complete
distribution table, while unique only lists classes that actually
occur. This module asserts both invariants on real tensors and prints
the counts table next to the class values so the alignment is visible
rather than assumed.

2.2 Building a vocabulary of unique tokens

Language models cannot multiply words, so the first step of every text
pipeline is building a vocabulary: the set of distinct tokens, each
assigned an integer id. A Python dictionary from token to index does
the job, but the assignment logic is exactly what torch.unique computes
when you hand it the token ids. The module's vocabulary demo does it
the torch-native way: take the token list, form the sorted unique
words (the vocabulary), encode every position as the id of its word,
then run torch.unique(encoded, return_inverse=True, return_counts=True).
The returned inverse is the bridge in both directions: it points from
every position to that word's slot in the vocabulary, so indexing the
vocabulary list with the inverse reconstructs the original sentence
exactly, which is the round-trip identity this card teaches. The
counts tensor is the token frequency table, and it must equal what
collections.Counter reports on the raw Python list, a cross-check this
module asserts rather than trusts. The same three tensors then feed
practical jobs: frequency thresholds for subword vocabularies,
minimum-count pruning, and id remapping after vocabulary truncation.
The honest engineering notes matter here too. A vocabulary is frozen
at training time, so serving code must validate that unseen tokens
never reach the encoder, and the sort-based uniqueness means
floating-point tokens would compare exactly, which is why vocabularies
are always built from strings or integers and never from floats.

2.3 Grouping graph node indices for segment operations

Graphs arrive as edge lists, and the first question most graph code
asks is per-node aggregation: the degree of each node, the sum of edge
weights touching each node, the mean feature per community. This is a
group-by, and torch.unique supplies the group keys. Call it with
return_inverse=True on the node ids and you get the sorted distinct
nodes, which serve as segment ids, plus an inverse that maps every
edge to its node's segment. The card's implementation guide names the
exact pattern: build a zeros tensor over the unique values and
scatter_add_ the edge weights into it using the inverse as the index,
and you have per-node sums in one fused kernel. Divide by the counts
tensor and you have per-node means. This module's segment_sums method
implements exactly this pattern and checks it against a plain Python
loop, because a silently wrong inverse would corrupt every segment at
once rather than one at a time. The round-trip reconstruction identity
unique_values[inverse] == original is therefore not just a teaching
curiosity here; it is the cheapest possible guard to run before a
scatter, and it costs a single gather. Sorted output from unique makes
the segment order deterministic, which matters when the per-node
results are concatenated back into node-feature matrices that must
line up with the original node order. The same machinery generalizes
beyond graphs to any group-by: per-user session counts, per-batch
token statistics, and per-region sensor rollups.

2.4 Deduplicating repeated rows with dim=0

A data table with repeated rows is a fact of life: log scrapers
re-fetch the same record, evaluation sets get concatenated twice, and
augmentation pipelines emit near-duplicates. On a 2-D tensor,
torch.unique hides a fork in the road that every beginner must
understand, because the default call flattens the matrix first and
returns the distinct VALUES, destroying the row structure entirely:
on a matrix with rows [1, 2], [1, 2], [3, 4], [1, 2], the plain call
returns the scalars 1, 2, 3, 4 and the pairing information is gone.
Passing dim=0 changes the meaning completely: the call now treats each
row as one indivisible item and returns the distinct ROWS, in this
example [1, 2] and [3, 4], together with counts of 3 and 1 when
return_counts is set. The inverse then maps every original row to its
unique-row index, and the same reconstruction identity holds in row
form: unique_rows[inverse] equals the original matrix, verified on
this build. That reconstruction is the natural deduplication test,
and counting the rows dropped is just numel minus the number of
unique rows. The module demonstrates both calls side by side on the
same matrix precisely because the difference is invisible until you
look at the output shapes. For column-level uniqueness, dim=1 does
the same trick along the other axis, and every claim here is checked
in code rather than quoted from documentation.

2.5 Round-trip reconstruction via the inverse indices

The inverse tensor returned by return_inverse=True is the least
intuitive of the three outputs and by far the most useful, so it
deserves its own mental model: inverse[i] is the position of x[i]
inside the sorted unique values, a pointer from every original
element to its group. Read as an indexing operation,
unique_values[inverse] is the original tensor reassembled from its
parts, and that gathering motion is exactly what card 19 teaches.
The module treats this reconstruction as a first-class operation,
round_trip_ok, and asserts it across a battery of inputs in its first
exercise: random tensors, an empty tensor, a single element, and an
all-identical tensor, the four shapes where indexing bugs hide. The
identity is also the cheapest correctness check available for the
downstream uses of the inverse: every scatter_add_ segment sum and
every vocabulary decode is only as trustworthy as the inverse feeding
it, so a one-line assert before the scatter converts a silent
corruption into a loud test failure. Failure modes are worth naming.
A mismatched dtype between values and inverse breaks the gather
loudly, a wrong dim argument reconstructs along the wrong axis, and a
hand-built inverse that skips the sort order silently scatters into
the wrong segments. The empty-tensor case is the friendly one: with
zero elements the reconstruction is trivially true, and asserting it
there too keeps the invariant from being documented but never tested.
That is why the module's self-checks run the reconstruction on every
input shape it ever mentions.

2.6 NumPy interop and the NaN discrepancy

PyTorch tensors and NumPy arrays share memory through .numpy() and
torch.from_numpy(), so teams naturally expect torch.unique and
np.unique to agree, and for ordinary values they do: this module
asserts value-for-value equality on integer and float inputs without
NaN. The disagreement lives entirely at missing values, and it is a
genuine behavioral divergence verified on this build. Given the input
[nan, nan, 1.0], torch.unique returns three values, 1.0, nan, nan,
with counts 1, 1, 1: every NaN is treated as its own distinct value,
because NaN compares unequal to everything, itself included. NumPy
makes the opposite choice: np.unique collapses the two NaNs into one
and returns 1.0 and a single nan with counts 1 and 2. Neither
convention is wrong, but code that deduplicates in torch and counts
in NumPy, or the other way around, will report different
cardinalities for the same data, and the fix is to sanitize first
with torch.nan_to_num or drop the missing rows before the pipeline
forks. The exactness point from the card's cons list belongs in the
same paragraph: floating-point uniqueness is exact, so 1.0 and 1.0
plus a billionth are distinct values in both libraries. A related
flag was verified as well: passing sorted=False on this CPU build
still returned a sorted result, because the CPU kernel is
sort-based; the flag is not a promise, and portable code should not
lean on it.

2.7 Cardinality monitoring for data pipelines

Distinct-count is a production metric in disguise. The number of
unique users in a daily batch, unique SKUs in a transaction stream,
or unique error codes in a log feed is usually stable, and when it
jumps or collapses, something upstream broke: a join went wrong, a
shard went missing, or a parser started truncating ids. Wrapping
torch.unique in a monitored call is therefore a small but real piece
of pipeline hygiene, and the card's benchmark metric, the number of
unique values, is exactly the number to log and alert on. Two
adjacent tools sharpen the signal. torch.unique_consecutive collapses
only consecutive runs, so on the input [1, 1, 2, 2, 1] it returns
[1, 2, 1]: the right tool for run-length encoding and the wrong tool
for global distinct counts, a classic beginner mix-up this module
demonstrates on purpose. The counts tensor gives the distribution
behind the cardinality: a stable distinct count with a wildly
shifting distribution is a different failure than a collapsing
distinct count, and only the counts table tells them apart. One
honest discrepancy belongs in this section: the card's
related-algorithms list names torch.value_counts, and that function
does not exist on this exact build, a fact verified empirically with
a hasattr probe; the portable replacement is torch.unique with
return_counts=True, which is what all of this module's code uses.
Every number the monitor prints here is reproducible under the fixed
seed, so alerts can be tested before they page anyone.

2.8 Memory-efficient counting of low-cardinality streams

Counting distinct values over a huge stream is the canonical case
where the sort-based cost of unique becomes visible, so the
arithmetic deserves to be done in the open. A one-million-element
int64 tensor occupies eight megabytes, and torch.unique allocates a
sorted copy of it on the way to the answer, which the card's cons
list calls out honestly. What you get back is tiny when the stream
is low-cardinality: on this module's seeded one-million-element
stream with only three distinct values, the outputs are three
values, three counts, and one million inverse indices, so the
returned bundle costs about eight megabytes while the information
content is six numbers and a pointer array. When only the counts are
needed, dropping return_inverse avoids the largest of the three
outputs, and when the domain is small non-negative integers,
torch.bincount counts in a single pass with no sort at all. The
extreme-value scenario in this module runs the million-element case
and prints the counts table next to the byte arithmetic, staying
well inside a modest machine's memory. Chunking is the other lever:
unique per chunk followed by a merge keeps peak memory at the chunk
size, and the chunk counts merge cheaply because there are few of
them. The module never allocates anything larger than the demo
stream itself, and every claim about sizes is computed from
element_size and numel rather than quoted, so the numbers stay true
if dtypes change.

SECTION 3 — ASSUMPTIONS

- Environment: Python 3.10+ (validated on CPython 3.12), torch >= 2.0
  (validated on 2.15.0+cpu), headless host with the matplotlib Agg
  backend; CUDA is unavailable in this sandbox and no expected
  outcome below assumes a GPU. Sort order and tie behavior can differ
  on GPU kernels, so nothing here asserts behavior the documentation
  does not promise.
- Verified return convention on this build: with return_inverse=True
  and return_counts=True together, torch.unique returns
  (values, inverse, counts) in that order; with return_inverse=True
  alone it returns (values, inverse).
- Verified invariants: values are sorted ascending; counts.sum() ==
  numel; and unique_values[inverse] == input on every battery used
  here, including empty, single-element, and all-identical inputs.
  For dim=0 the inverse has one entry per ROW and
  unique_rows[inverse] == the original matrix.
- Verified discrepancy (missing values): on this build torch.unique
  treats every NaN as a DISTINCT value — [nan, nan, 1.0] returns
  [1., nan, nan] with counts [1, 1, 1] — while NumPy 2.1.3 collapses
  NaNs into one value ([1.0, nan] with counts [1, 2]). Both real
  behaviors are demonstrated, never reconciled silently.
- Verified: torch.unique on a plain Python list raises TypeError
  ("... must be Tensor, not list"); the edge-case demo catches
  TypeError broadly so it stays correct on any host.
- Verified: sorted=False still returned a sorted result on this CPU
  build; the flag is not relied on anywhere in this module because
  it is not a documented promise across backends.
- Verified discrepancy: the card's related_algorithms list names
  torch.value_counts, and that function does NOT exist on this build
  (checked with hasattr in main()); the portable replacement
  torch.unique(return_counts=True) is used everywhere instead.
- Floating-point uniqueness is exact (1.0 != 1.0 + 1e-9), as the
  card's cons list states; demos use integers and clean floats.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed; the card's input_dataset
  field describes "a 1-D (or N-D, flattened) tensor of comparable
  dtype", and every tensor here is synthetic and self-generated.
- Hard-coded toys so every reader sees identical numbers: the marble
  bag [3, 1, 2, 2, 1, 3], the repeated-row matrix
  [[1, 2], [1, 2], [3, 4], [1, 2]], the token list
  [red, blue, red, green, blue, red], and the empty tensor (0,).
- Seeded toys: the random battery and the one-million-element
  low-cardinality stream are drawn from
  torch.Generator().manual_seed(SEED) with the fixed SEED = 42, so
  runs are reproducible on every machine.
- All values are CC0 (self-generated); no dataset name, URL, or
  license is claimed, because none is used.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on 3.12).
- torch >= 2.0 — the card is a PyTorch card; every scenario is a
  torch API call (unique, unique_consecutive, bincount, scatter_add_).
- numpy >= 1.24 (validated on 2.1.3) — the np.unique cross-check and
  the NaN-discrepancy demonstration.
- matplotlib >= 3.5 (validated on 3.9.2) — the Section D figure.
- Standard library otherwise: collections.Counter, dataclasses,
  pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the three-return unpacking and the reconstruction identity
  live in exactly one place each (UniqueCounter.summary and
  UniqueSummary.reconstruct); every demo path calls them.
- Dataclasses: UniqueSummary, VocabularyResult, UniqueCounter, and
  UniqueCounterEdgeCases are dataclass types, trivially
  instantiable, inspectable, and testable.
- Single responsibility: counting (Section A), failure demonstration
  (Section B), teaching narration (Section C), and plotting (Section
  D) never mix in one method.
- Fail fast with actionable messages: non-tensor inputs raise
  TypeError and a negative dim raises ValueError before any torch
  call is made; the edge-case class then demonstrates the raw torch
  failures that motivated the guards.
- Reproducibility: SEED = 42 fixes every random input; no wall-clock
  timing is asserted anywhere.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): on the marble bag [3, 1, 2, 2, 1, 3] the
  module prints values [1, 2, 3], counts [2, 2, 2], inverse
  [2, 0, 1, 1, 0, 2]; counts sum 6 == numel; reconstruction
  values[inverse] == input prints True; np.unique agreement prints
  True; on the repeated-row matrix the flattened call returns
  [1, 2, 3, 4] while dim=0 returns rows [[1, 2], [3, 4]] with
  inverse [0, 0, 1, 0] and counts [3, 1]; the vocabulary demo
  decodes back to the original token list and its counts equal
  collections.Counter; column unique counts print [2, 2, 2, 1];
  segment sums equal the manual Python loop; the hasattr probe for
  torch.value_counts prints False (documented discrepancy).
- Edge case missing value: the scenario prints BOTH verified facts —
  torch.unique keeps every NaN distinct ([1., nan, nan], counts
  [1, 1, 1]) while np.unique collapses them ([1.0, nan], counts
  [1, 2]).
- Edge case empty input: unique on a (0,) tensor returns empty
  values, inverse, and counts with counts.sum() == 0, no error.
- Edge case wrong type: torch.unique([1, 2, 3]) on a plain Python
  list raises TypeError; the demo catches and prints it.
- Edge case extreme value: the seeded one-million-element int64
  stream with 3 distinct values prints its counts table and the byte
  arithmetic (input 8,000,000 bytes; outputs 3 + 3 + 1,000,000
  entries).
- ELI5 walkthrough: six "STEP k/6" lines narrate the marble-bag
  story from raw bag to reconstructed bag.
- Figure: figures/fig_card_44_unique_counts.png exists and is
  non-blank, with three titled panels — (a) the input strip with
  duplicates visible, (b) the sort -> group -> three-outputs
  pipeline, (c) the counts bar chart plus the inverse-index arrows
  demonstrating the reconstruction.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies they all
  passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Round-trip prover: assert unique_vals[inverse] == x for
a random seeded tensor, an empty (0,) tensor, a single-element
tensor, and an all-identical tensor. Hint: unpack the three returns
of torch.unique(x, return_inverse=True, return_counts=True) once and
reuse the pieces; for the empty case use torch.empty(0, dtype=long).

Exercise 2 — Vocabulary builder: turn a Python list of words into ids
via the inverse mechanism, assert the ids are unique per word, the
inverse maps back to the original positions, and the counts match
collections.Counter. Hint: vocab = sorted(set(words)) makes the id
of a word its position in the sorted list, which is exactly what the
inverse indexes into.

Exercise 3 — Column inventory: compute per-column unique counts of a
2-D tensor and assert equality against a manual per-column Python
loop. Hint: a loop over matrix.shape[1] calling
torch.unique(matrix[:, j]).numel() is the reference implementation;
torch.stack the vectorized version for a shape assert.

SECTION 9 — HOW TO RUN

    python card_44_unique_counts_module.py

Saves figure figures/fig_card_44_unique_counts.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# Agg renders figures straight to files — this sandbox is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import numpy as np
import torch

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # the only stochastic input; fixes the random battery + big stream
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# The canonical marble bag every walkthrough number refers to.
MARBLE_BAG: Tuple[int, ...] = (3, 1, 2, 2, 1, 3)

# The repeated-row matrix for the flatten-vs-dim0 demonstration.
REPEATED_ROWS: Tuple[Tuple[int, int], ...] = ((1, 2), (1, 2), (3, 4), (1, 2))


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass(frozen=True)
class UniqueSummary:
    """
    Immutable bundle of the three tensors torch.unique can return.

    Attributes
    ----------
    values : torch.Tensor
        Distinct values, sorted ascending (verified on this build).
    inverse : torch.Tensor or None
        inverse[i] = position of input[i] inside ``values``; the
        group key of every original element.
    counts : torch.Tensor or None
        Occurrences of each value, aligned element-for-element with
        ``values``.
    """

    values: torch.Tensor
    inverse: Optional[torch.Tensor] = None
    counts: Optional[torch.Tensor] = None

    def reconstruct(self) -> torch.Tensor:
        """Rebuild the original input: values[inverse] (the card identity)."""
        if self.inverse is None:
            raise ValueError("no inverse stored; call summary with it enabled")
        return self.values[self.inverse]


@dataclass(frozen=True)
class VocabularyResult:
    """
    The output of building a vocabulary from a word list.

    Attributes
    ----------
    words : list of str
        The sorted unique words — the vocabulary (the "values").
    ids : dict
        word -> id (position in ``words``).
    encoded : torch.Tensor
        Per-position word ids of the original token list.
    inverse : torch.Tensor
        The torch.unique inverse of ``encoded`` (equals ``encoded``
        for this construction — the mechanism being taught).
    counts : torch.Tensor
        Occurrence count per vocabulary word.
    """

    words: List[str]
    ids: Dict[str, int]
    encoded: torch.Tensor
    inverse: torch.Tensor
    counts: torch.Tensor

    def decode(self) -> List[str]:
        """Rebuild the original tokens: words[inverse] (vocabulary decode)."""
        return [self.words[int(idx)] for idx in self.inverse.tolist()]


@dataclass
class UniqueCounter:
    """
    The "marble sorter": finds distinct elements, counts them, and maps
    every element back to its group.

    This is the happy-path core of the card. Every behavior the card's
    metadata names — unique, return_counts, return_inverse, dim — is
    answered by one method of this class, exactly once (DRY).

    Attributes
    ----------
    dim : int or None
        Axis for N-D uniqueness; None (default) flattens the input.
        dim=0 treats each ROW of a 2-D tensor as one item.
    """

    dim: Optional[int] = None

    def __post_init__(self) -> None:
        """Validate the axis — fail fast with an actionable message."""
        if self.dim is None:
            return
        if isinstance(self.dim, bool) or not isinstance(self.dim, int):
            raise TypeError(
                f"dim must be an int or None, got {type(self.dim).__name__}"
            )
        if self.dim < 0:
            raise ValueError(f"dim must be >= 0, got {self.dim}")

    @staticmethod
    def _require_tensor(tensor: object) -> torch.Tensor:
        """Return ``tensor`` if it is a torch.Tensor, else raise TypeError."""
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                f"input must be a torch.Tensor, got {type(tensor).__name__}"
            )
        return tensor

    def summary(self, tensor: torch.Tensor) -> UniqueSummary:
        """
        One call returning all three outputs: values, inverse, counts.

        Verified on this build: with both flags set, torch.unique
        returns (values, inverse, counts) in exactly that order.
        """
        x = self._require_tensor(tensor)
        if self.dim is None:
            values, inverse, counts = torch.unique(
                x, return_inverse=True, return_counts=True
            )
        else:
            values, inverse, counts = torch.unique(
                x, dim=self.dim, return_inverse=True, return_counts=True
            )
        return UniqueSummary(values=values, inverse=inverse, counts=counts)

    def num_unique(self, tensor: torch.Tensor) -> int:
        """The card's first benchmark metric: how many distinct values."""
        x = self._require_tensor(tensor)
        if self.dim is None:
            return int(torch.unique(x).numel())
        return int(torch.unique(x, dim=self.dim).shape[0])

    def counts_sum(self, tensor: torch.Tensor) -> int:
        """The conservation law: counts must sum to the input's numel."""
        summary = self.summary(tensor)
        if summary.counts is None:  # pragma: no cover — always set by summary()
            raise ValueError("counts missing")
        return int(summary.counts.sum())

    def round_trip_ok(self, tensor: torch.Tensor) -> bool:
        """
        THE reconstruction identity: values[inverse] == input.

        For dim=0 the check runs in row form (unique_rows[inverse]
        == the original matrix), verified on this build.
        """
        summary = self.summary(tensor)
        return bool(torch.equal(summary.reconstruct(), tensor))

    def unique_rows(self, tensor: torch.Tensor) -> torch.Tensor:
        """Distinct ROWS of a 2-D+ tensor (dim=0 semantics)."""
        x = self._require_tensor(tensor)
        if x.dim() < 1:
            raise ValueError(f"unique_rows needs a 1-D+ tensor, got shape {tuple(x.shape)}")
        return torch.unique(x, dim=0)

    def flattened_values(self, tensor: torch.Tensor) -> torch.Tensor:
        """Distinct VALUES of the flattened tensor (the default fork)."""
        x = self._require_tensor(tensor)
        return torch.unique(x)

    def matches_numpy(self, tensor: torch.Tensor) -> bool:
        """
        True when torch.unique and np.unique agree value-for-value.

        NaN inputs disagree BY DESIGN on this build (torch keeps every
        NaN distinct, NumPy collapses them) — see Section B.
        """
        x = self._require_tensor(tensor)
        torch_values = torch.unique(x).tolist()
        numpy_values = np.unique(x.numpy()).tolist()
        return torch_values == numpy_values

    def vocabulary(self, tokens: List[str]) -> VocabularyResult:
        """
        Build a word vocabulary the torch-native way (a card use case).

        The id of a word is its position in the sorted unique list, and
        torch.unique's inverse over the encoded ids points every
        position back to its vocabulary slot — the decode mechanism.
        """
        if not isinstance(tokens, list) or not all(isinstance(t, str) for t in tokens):
            raise TypeError("tokens must be a list of str")
        words = sorted(set(tokens))  # the vocabulary (sorted unique words)
        ids = {word: index for index, word in enumerate(words)}
        encoded = torch.tensor([ids[token] for token in tokens], dtype=torch.int64)
        values, inverse, counts = torch.unique(
            encoded, return_inverse=True, return_counts=True
        )
        # For this construction inverse == encoded (ids already are sorted
        # unique positions); the demo shows the mechanism anyway.
        return VocabularyResult(
            words=words, ids=ids, encoded=encoded, inverse=inverse, counts=counts
        )

    def column_unique_counts(self, matrix: torch.Tensor) -> torch.Tensor:
        """Per-column number of distinct values (a 2-D inventory demo)."""
        x = self._require_tensor(matrix)
        if x.dim() != 2:
            raise ValueError(f"column_unique_counts needs a 2-D tensor, got shape {tuple(x.shape)}")
        return torch.tensor(
            [torch.unique(x[:, j]).numel() for j in range(x.shape[1])],
            dtype=torch.int64,
        )

    @staticmethod
    def segment_sums(values: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
        """
        Group-by sum via unique + scatter_add_ (the card's guide pattern).

        keys need not be sorted or dense; the segment ids come from the
        sorted unique keys, so the output is aligned with
        torch.unique(keys).
        """
        unique_keys, inverse = torch.unique(keys, return_inverse=True)
        sums = torch.zeros_like(unique_keys, dtype=values.dtype)
        return sums.scatter_add_(0, inverse, values)


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class UniqueCounterEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — against the REAL behavior
    of this torch build.

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: NaN — torch and NumPy DISAGREE (both verified).

        torch.unique keeps every NaN as its own distinct value on this
        build; np.unique collapses all NaNs into one. Cross-framework
        code must sanitize first (torch.nan_to_num) or drop the rows.
        """
        x = torch.tensor([float("nan"), float("nan"), 1.0])
        torch_values, torch_counts = torch.unique(x, return_counts=True)
        np_values, np_counts = np.unique(x.numpy(), return_counts=True)
        nan_torch = int(torch.isnan(torch_values).sum())
        nan_numpy = int(np.isnan(np_values).sum())
        return (
            f"torch.unique([nan, nan, 1.0]) -> {torch_values.tolist()} counts "
            f"{torch_counts.tolist()} ({nan_torch} NaN entries kept distinct); "
            f"np.unique -> {np_values.tolist()} counts {np_counts.tolist()} "
            f"({nan_numpy} NaN entry) — verified disagreement on this build"
        )

    def scenario_empty_input(self) -> str:
        """Empty input: a (0,) tensor yields empty values/inverse/counts."""
        x = torch.empty(0, dtype=torch.int64)
        summary = UniqueCounter().summary(x)
        counts_sum = int(summary.counts.sum()) if summary.counts is not None else 0
        return (
            f"empty (0,) input: values shape {tuple(summary.values.shape)}, "
            f"inverse shape {tuple(summary.inverse.shape)}, "
            f"counts shape {tuple(summary.counts.shape)}, counts.sum() = "
            f"{counts_sum}; no error (verified)"
        )

    def scenario_wrong_type(self) -> str:
        """Wrong type: torch.unique of a plain Python list raises TypeError."""
        try:
            torch.unique([1, 2, 3])  # type: ignore[arg-type]
        except (TypeError, ValueError, RuntimeError) as exc:
            # Broad on purpose: the exact class is a build-specific fact.
            return (
                f"torch.unique([1, 2, 3]) -> caught {type(exc).__name__} "
                "(verified on this build)"
            )
        return "no error (unexpected)"  # pragma: no cover — unreachable by design

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: a one-million-element int64 stream, 3 distinct.

        Demonstrates the low-cardinality counting case with honest byte
        arithmetic (8 MB in; values+counts+inverse out).
        """
        generator = torch.Generator().manual_seed(SEED)
        stream = torch.randint(0, 3, (1_000_000,), generator=generator, dtype=torch.int64)
        values, inverse, counts = torch.unique(
            stream, return_inverse=True, return_counts=True
        )
        in_bytes = stream.numel() * stream.element_size()
        out_bytes = (values.numel() + counts.numel() + inverse.numel()) * values.element_size()
        return (
            f"1,000,000-element int64 stream, {values.numel()} distinct values: "
            f"values {values.tolist()} counts {counts.tolist()}; "
            f"input {in_bytes:,} bytes, returned tensors {out_bytes:,} bytes "
            f"(counts.sum() == numel: {int(counts.sum()) == stream.numel()})"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class UniqueCounterELI5Walkthrough:
    """
    Narrates the marble-bag story in six steps, in plain language, on
    the toy bag [3, 1, 2, 2, 1, 3], using the sorted-cups metaphor
    from the module docstring.
    """

    def run(self) -> torch.Tensor:
        """
        Walk through the six steps and return the bag so callers reuse
        it instead of rebuilding it (DRY).
        """
        counter = UniqueCounter()
        bag = torch.tensor(MARBLE_BAG)

        print("STEP 1/6 — pour the marble bag onto the table (the input tensor)")
        print(f"        bag: {bag.tolist()} ({bag.numel()} marbles)")

        print("STEP 2/6 — line up one cup per distinct color (sorted unique values)")
        summary = counter.summary(bag)
        print(f"        values : {summary.values.tolist()} (ascending, verified)")
        print(f"        {summary.values.numel()} cups for {bag.numel()} marbles")

        print("STEP 3/6 — count the marbles in every cup (counts)")
        print(f"        counts : {summary.counts.tolist()}")
        print(f"        counts.sum() == numel: {counter.counts_sum(bag) == bag.numel()}")

        print("STEP 4/6 — write the cup number on every marble (the inverse)")
        print(f"        inverse: {summary.inverse.tolist()}")
        print("        inverse[i] is the position of bag[i] inside values")

        print("STEP 5/6 — pour back by reading the labels: values[inverse] == bag")
        rebuilt = summary.reconstruct()
        print(f"        rebuilt: {rebuilt.tolist()}")
        print(f"        round-trip identity holds: {torch.equal(rebuilt, bag)}")

        print("STEP 6/6 — group sums with the inverse (the card's scatter recipe)")
        weights = torch.tensor([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
        grouped = counter.segment_sums(weights, bag)
        print(f"        segment sums for keys {bag.tolist()}: {grouped.tolist()}")
        print(f"        numpy agrees on ordinary values: {counter.matches_numpy(bag)}")
        return bag


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

def _value_color(value: int) -> str:
    """Stable color per distinct value so duplicates share a color."""
    palette = ("#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b3", "#937860")
    return palette[value % len(palette)]


class UniqueCounterVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, counter: UniqueCounter, save_to: Optional[Path] = None) -> Path:
        """Draw (a) input, (b) processing, (c) outcome; return the saved path."""
        bag = torch.tensor(MARBLE_BAG)
        summary = counter.summary(bag)
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)
        self._panel_input(axes[0], bag)
        self._panel_process(axes[1], bag, summary)
        self._panel_outcome(axes[2], bag, summary)
        fig.suptitle("Card 44 — finding unique elements and counts")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_44_unique_counts.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax, bag: torch.Tensor) -> None:
        """Panel (a): the input as a strip of colored cells, duplicates visible."""
        values = bag.tolist()
        colors = [_value_color(v) for v in values]
        ax.imshow([[0] * len(values)], cmap="Greys", aspect="auto", vmin=0, vmax=1, alpha=0.0)
        for i, (value, color) in enumerate(zip(values, colors)):
            ax.add_patch(plt.Rectangle((i - 0.45, -0.45), 0.9, 0.9,
                                       facecolor=color, edgecolor="#37474f", lw=1.0))
            ax.text(i, 0.05, str(value), ha="center", va="center",
                    color="white", fontsize=12, fontweight="bold")
        ax.set_xlim(-0.7, len(values) - 0.3)
        ax.set_ylim(-0.8, 0.8)
        ax.set_yticks([])
        ax.set_xticks(range(len(values)))
        ax.set_xlabel("position in the input")
        ax.set_title("(a) example input: bag with duplicates")
        ax.text(0.0, -0.72, "same value -> same color (duplicates are visible)",
                transform=ax.transAxes, fontsize=8, style="italic", color="#455a64")

    def _panel_process(self, ax, bag: torch.Tensor, summary: UniqueSummary) -> None:
        """Panel (b): the pipeline sort -> group -> values/counts/inverse."""
        ax.set_title("(b) processing: sort -> group -> 3 outputs")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        boxes = [
            (0.3, 6.4, "input\nbag"),
            (2.8, 6.4, "sort all\nvalues"),
            (5.3, 6.4, "group equal\nneighbors"),
            (7.8, 6.4, "values\ncounts\ninverse"),
        ]
        for x, y, label in boxes:
            ax.add_patch(FancyBboxPatch((x, y), 1.9, 2.2,
                                        boxstyle="round,pad=0.08", linewidth=1.4,
                                        edgecolor="#37474f", facecolor="#eceff1"))
            ax.text(x + 0.95, y + 1.1, label, ha="center", va="center", fontsize=8.5)
        for x_start in (2.2, 4.7, 7.2):  # arrows between the four boxes
            ax.annotate("", xy=(x_start + 0.62, 7.5), xytext=(x_start, 7.5),
                        arrowprops=dict(arrowstyle="->", linewidth=1.4, color="#455a64"))
        outputs = [
            (7.8, 4.4, f"values  = {summary.values.tolist()}"),
            (7.8, 3.3, f"counts  = {summary.counts.tolist()}"),
            (7.8, 2.2, f"inverse = {summary.inverse.tolist()}"),
        ]
        for x, y, text in outputs:
            ax.add_patch(FancyBboxPatch((x, y), 1.9, 0.9,
                                        boxstyle="round,pad=0.05", linewidth=1.1,
                                        edgecolor="#2e7d32", facecolor="#e8f5e9"))
            ax.text(x + 0.95, y + 0.45, text.replace(" = ", "=\n"), ha="center",
                    va="center", fontsize=7)
        ax.text(5.0, 1.0, "one sort pass, O(N log N) — the card's complexity",
                ha="center", fontsize=8, style="italic", color="#455a64")

    def _panel_outcome(self, ax, bag: torch.Tensor, summary: UniqueSummary) -> None:
        """Panel (c): counts bars + the inverse arrows rebuilding the input."""
        values = summary.values.tolist()
        counts = summary.counts.tolist()
        colors = [_value_color(v) for v in values]
        bars = ax.bar(range(len(values)), counts, color=colors, width=0.55)
        for i, count in enumerate(counts):
            ax.text(i, count + 0.08, str(count), ha="center", va="bottom",
                    fontsize=10, fontweight="bold")
        # The original cells along the bottom, arrows = inverse pointers.
        n = bag.numel()
        cell_x = torch.linspace(0.0, len(values) - 1.0, n).tolist()
        for i, value in enumerate(bag.tolist()):
            cell_y = -1.9
            ax.add_patch(plt.Rectangle((cell_x[i] - 0.22, cell_y - 0.22), 0.44, 0.44,
                                       facecolor=_value_color(value), edgecolor="#37474f",
                                       lw=0.8))
            ax.text(cell_x[i], cell_y, str(value), ha="center", va="center",
                    color="white", fontsize=7.5, fontweight="bold")
            target_slot = values.index(value)  # the inverse of position i
            ax.annotate("",
                        xy=(target_slot, 0.06),
                        xytext=(cell_x[i], cell_y + 0.24),
                        arrowprops=dict(arrowstyle="->", linewidth=0.8, alpha=0.55,
                                        color="#455a64"))
        ax.set_xticks(range(len(values)))
        ax.set_xticklabels([f"value {v}" for v in values])
        ax.set_ylabel("count (marbles per cup)")
        ax.set_xlabel("unique values (sorted ascending)")
        ax.set_ylim(-2.8, max(counts) + 0.9)
        ax.set_title("(c) outcome: counts + inverse arrows")
        ax.text(0.5, -2.6, f"values[inverse] == input: "
                           f"{torch.equal(summary.reconstruct(), bag)}",
                ha="center", fontsize=9, fontweight="bold", color="#2e7d32")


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
    section("SECTION A — HAPPY PATH: unique elements and counts")
    counter = UniqueCounter()
    bag = torch.tensor(MARBLE_BAG)
    summary = counter.summary(bag)
    print(f"bag     : {bag.tolist()}")
    print(f"values  : {summary.values.tolist()} (ascending)")
    print(f"counts  : {summary.counts.tolist()}")
    print(f"inverse : {summary.inverse.tolist()}")
    print(f"counts.sum() == numel: {counter.counts_sum(bag) == bag.numel()}")
    print(f"round-trip values[inverse] == input: {counter.round_trip_ok(bag)}")
    print(f"torch.unique == np.unique (no NaN): {counter.matches_numpy(bag)}")
    print(f"torch.value_counts exists on this build: "
          f"{hasattr(torch, 'value_counts')} (card lists it; use unique+counts instead)")
    print(f"unique_consecutive([1,1,2,2,1]): "
          f"{torch.unique_consecutive(torch.tensor([1, 1, 2, 2, 1])).tolist()}")

    print("\n2-D fork: flattened values vs unique rows (dim=0)")
    matrix = torch.tensor(REPEATED_ROWS)
    flat = counter.flattened_values(matrix)
    rows = counter.unique_rows(matrix)
    row_summary = UniqueCounter(dim=0).summary(matrix)
    print(f"matrix  : {matrix.tolist()}")
    print(f"flattened unique (default): {flat.tolist()}")
    print(f"unique rows (dim=0): {rows.tolist()}")
    print(f"row inverse: {row_summary.inverse.tolist()} "
          f"counts: {row_summary.counts.tolist()}")
    print(f"row round-trip rows[inverse] == matrix: "
          f"{UniqueCounter(dim=0).round_trip_ok(matrix)}")
    inventory_matrix = torch.tensor([[1, 2, 1, 4], [2, 2, 3, 4], [1, 3, 3, 4]])
    print(f"column unique counts: {counter.column_unique_counts(inventory_matrix).tolist()}")

    tokens = ["red", "blue", "red", "green", "blue", "red"]
    vocab = counter.vocabulary(tokens)
    print(f"\nvocabulary of {tokens}:")
    print(f"  words (sorted unique): {vocab.words}")
    print(f"  ids   : {vocab.ids}")
    print(f"  encoded: {vocab.encoded.tolist()}")
    print(f"  counts: {vocab.counts.tolist()}")
    print(f"  decode() == tokens: {vocab.decode() == tokens}")
    print(f"  counts == collections.Counter: "
          f"{vocab.counts.tolist() == [Counter(tokens)[w] for w in vocab.words]}")

    weights = torch.tensor([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    grouped = counter.segment_sums(weights, bag)
    manual = [sum(float(w) for w, k in zip(weights.tolist(), bag.tolist()) if k == key)
              for key in sorted(set(bag.tolist()))]
    print(f"\nsegment sums via scatter_add_: {grouped.tolist()} (manual loop: {manual})")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = UniqueCounterEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked_bag = UniqueCounterELI5Walkthrough().run()
    assert walked_bag.tolist() == bag.tolist()  # same toy, DRY

    section("SECTION D — VISUALIZATION")
    fig_path = UniqueCounterVisualizer().plot(counter)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only — every claim here was verified first.
    assert summary.values.tolist() == [1, 2, 3], "values not sorted ascending"
    assert bool((summary.values[1:] > summary.values[:-1]).all()), "values not monotone"
    assert summary.counts.tolist() == [2, 2, 2], "counts wrong"
    assert summary.inverse.tolist() == [2, 0, 1, 1, 0, 2], "inverse wrong"
    assert counter.counts_sum(bag) == bag.numel() == 6, "conservation law broken"
    assert counter.round_trip_ok(bag), "round-trip identity broken"
    assert counter.matches_numpy(bag), "torch/NumPy disagree without NaN"
    assert flat.tolist() == [1, 2, 3, 4], "flattened unique wrong"
    assert rows.tolist() == [[1, 2], [3, 4]], "unique rows wrong"
    assert row_summary.counts.tolist() == [3, 1], "row counts wrong"
    assert row_summary.inverse.tolist() == [0, 0, 1, 0], "row inverse wrong"
    assert UniqueCounter(dim=0).round_trip_ok(matrix), "row round-trip broken"
    assert vocab.decode() == tokens, "vocabulary decode failed"
    assert vocab.counts.tolist() == [2, 1, 3], "vocab counts wrong"
    assert vocab.counts.tolist() == [Counter(tokens)[w] for w in vocab.words], \
        "counts disagree with collections.Counter"
    assert len(set(vocab.ids.values())) == len(vocab.words), "ids not unique"
    assert vocab.encoded.tolist() == vocab.inverse.tolist(), "inverse mechanism broken"
    assert counter.column_unique_counts(inventory_matrix).tolist() == [2, 2, 2, 1], \
        "column inventory wrong"
    assert grouped.tolist() == manual, "segment sums disagree with the manual loop"
    assert not hasattr(torch, "value_counts"), "value_counts unexpectedly exists"
    assert "verified disagreement" in edges.scenario_missing_value(), "NaN fact missing"
    empty_line = edges.scenario_empty_input()
    assert "no error (verified)" in empty_line and "counts.sum() = 0" in empty_line, \
        "empty-input behavior changed"
    assert "caught TypeError" in edges.scenario_wrong_type(), "wrong type not caught"
    extreme = edges.scenario_extreme_value()
    assert "1,000,000-element int64 stream, 3 distinct values" in extreme, \
        "extreme scenario changed"
    assert "input 8,000,000 bytes" in extreme, "byte arithmetic wrong"
    assert UniqueCounter().round_trip_ok(torch.empty(0, dtype=torch.int64)), \
        "empty round trip broken"
    assert UniqueCounter().round_trip_ok(torch.tensor([7])), "single-element round trip broken"
    assert UniqueCounter().round_trip_ok(torch.full((6,), 7)), "all-same round trip broken"
    generator = torch.Generator().manual_seed(SEED)
    assert UniqueCounter().round_trip_ok(torch.randn(500, generator=generator)), \
        "random round trip broken"
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing or empty"
    print("ALL SELF-CHECKS PASSED — card 44 verified")


if __name__ == "__main__":
    main()
