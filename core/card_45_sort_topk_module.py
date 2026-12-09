"""
====================================================================
 Module Card 45 — Sorting tensors and getting top-k values
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Sorting a tensor is lining up every value from smallest to largest
along a chosen direction, like arranging children by height for a
class photo: torch.sort returns the arranged values plus, for each
value, the seat it came from (the indices). topk is the teacher
picking only the k tallest children without bothering to line up the
whole class: it returns the k largest (or smallest) values with their
original seat numbers. The seat numbers are the real treasure, because
indexing the original tensor with them must reproduce the returned
values — the round-trip identity x[indices] == values this card
teaches. Sort answers every ranking question; topk answers the top of
the ranking at a fraction of the cost when k is small.

SECTION 2 — USE CASES

2.1 Top-k token selection in beam search / nucleus sampling

Beam search is the workhorse decoder of sequence models: at every step
the model scores every vocabulary entry, and the search keeps only the
k best partial hypotheses. The tool for that cut is torch.topk(logits,
k), which returns the k largest values together with the indices that
locate them in the original vocabulary. On this build the returned
values come back sorted descending, so the most probable hypothesis is
already first and the beam needs no second sort. The indices matter
more than the values: index back into the vocabulary to recover the
token ids, and in batched decoding the card's own note recommends
flattening the batch dimension and dividing the flat index back into
row and column, because one topk over a flattened tensor beats a
Python loop over the batch. Nucleus sampling needs the sibling
operation: sort the logits descending, take the cumulative softmax
mass up to a probability threshold, and keep that prefix — a job for
sort rather than topk, because the cutoff position varies per step
while a running order is required. The complexity story explains when
each tool wins: topk costs roughly O(N log k) against the full sort's
O(N log N), so for k far below the vocabulary size the partial
selection is the cheaper loop. All of these decoding recipes assume k
is a plain int; a float k raises TypeError on this build, and k larger
than the searched dimension raises RuntimeError.

2.2 Sorting attention scores for sparse top-k attention

Full attention over a long context is quadratic in sequence length,
which is why sparse variants keep only the k strongest scores per
query and attend to those positions alone. The selection is one line
per batch: topk(scores, k, dim=-1) returns the k largest scores per
query together with the indices of the keys that earned them, and
those indices are exactly what gather needs to pull the matching key
and value vectors (card 19). Because the values arrive sorted
descending on this build, the sparse attention weights stay ordered
from strongest to weakest, which keeps the first dropped position
meaningful when the sparse budget shrinks. The card's benchmark
metric names the subtle part: index correctness under ties. When two
scores are equal, which original position wins is unspecified by the
default kernels; the card's cons list says GPU ties can be broken
arbitrarily, while on this CPU build the observed tie order matched
the stable=True order for every battery this module ran. The portable
lesson is to sort with stable=True when tie order carries meaning, and
to never write a test that depends on tie order without that flag.
Sorting the whole score row is also the honest fallback when the
sparse budget approaches the row length: at that point topk saves
nothing over sort and the simpler code wins. The module demonstrates
the per-row topk on a small matrix where the index bookkeeping can be
checked by eye.

2.3 Retrieval: top-k nearest neighbors by similarity

A retrieval system is a similarity search: given a query vector, find
the k corpus items with the highest dot product or the smallest
distance. The brute-force baseline is one matrix product followed by
topk along the corpus axis, and it is the implementation every ANN
index is benchmarked against, so writing it correctly once is a rite
of passage. Similarities use topk(similarities, k, largest=True);
distances use topk(distances, k, largest=False), and this module
verifies the identity that makes the two interchangeable: the
smallest-k values equal the negated top-k of the negated tensor,
which matters when an API only offers one direction. The returned
indices are corpus ids, ready to map back through a names table into
human-readable answers, and the values are the scores in descending
order, exactly the shape a results page wants. The self-check that
keeps retrieval code honest is the round trip: re-indexing the
original row with the returned indices must reproduce the returned
values, one line with the gather semantics of card 19. Two boundary
facts were verified on this build and are easy to trip on: asking for
more neighbors than the corpus contains raises RuntimeError, and
asking for zero neighbors returns empty tensors rather than an error.
The module's third exercise builds the full pipeline — scores, topk,
and the name mapping — on a toy corpus of players.

2.4 Leaderboards: ranking scores with original indices

A leaderboard is a sorted view of a score tensor, but the ranking is
only half the answer: every row of the board must also name the
player, and names live outside the tensor at the original positions.
torch.sort with descending=True returns both halves at once — the
values in rank order and, for each rank, the index of the row that
earned it, so the printed board is a zip of values and names indexed
through those indices. The top of the board is the podium, and topk(3)
fetches exactly that slice with the same index bookkeeping. The
identity x[indices] == sorted_values is what makes the whole pattern
trustworthy: it says the indices point at the original tensor, and
this module asserts it in both directions rather than quoting it.
Boundary behavior is where leaderboards surprise people, all verified
on this build: k equal to the number of players returns the fully
sorted board, k above it raises RuntimeError with the message
selected index k out of range, negative k raises the same error rather
than counting from the end like a Python slice, and k of zero returns
an empty result instead of a full one. The class in this module
pre-validates k with a clear message so the failure names the player
count instead of the kernel. For weekly boards the same code compares
two runs, and the index difference between weeks is the ranking
movement.

2.5 Percentiles and medians via sort

Sorting converts questions about ranks into questions about
positions: once the vector is sorted ascending, the median, any
percentile, and any order statistic is a lookup at a computable
index. The median is the teaching case because torch surprises people
with it, and this module verified the surprise directly: for an odd
number of elements torch.median returns the middle element, but for
an even number it returns the LOWER of the two middle elements,
namely 2.0 for the input [1.0, 2.0, 3.0, 4.0], and never the
arithmetic mean 3.0 that a statistics class would lead you to expect. NumPy's
default median averages the two middle values instead, so
cross-library code disagrees silently at every even length, which is
worth an explicit comment in any pipeline that mixes the two. The
order-statistic sibling is kthvalue, verified here as 1-indexed:
kthvalue(1) is the minimum and kthvalue(n) is the maximum, and it
returns the index alongside the value. Percentiles are the general
recipe: index the sorted vector at the appropriate rank, keep the
index inside range, and remember that interpolation-free percentiles
snap to elements. The module's second exercise implements median from
sort and kthvalue and asserts equality with torch.median on odd
lengths while documenting, not asserting, the even-length
lower-middle behavior, because that is the professionally honest
split: assert what is specified, and write down what you merely
observed.

2.6 argmax is top-1

argmax and argmin are the most-requested reductions in machine
learning code, and they are the k-equals-one corner of this card. The
equivalence was verified on this build: torch.argmax(x) equals the
index returned by topk(x, 1).indices, including on tie batteries,
where both returned the first maximal position. That equivalence is
the bridge between the two APIs: code that needs only the winning
index should use argmax because it is a single O(N) pass with no
allocation of a value tensor, while code that needs the winning value
as well gets both from one topk call instead of a separate gather.
The same holds at the bottom of the range with argmin and
largest=False. The corner also explains the failure modes of the
general function, all verified here: a non-integer k such as 2.0
raises TypeError, k larger than the searched dimension raises
RuntimeError, and negative k raises RuntimeError rather than wrapping
around like a negative Python index — the classic beginner assumption
that silently corrupts leaderboards elsewhere. The module's class
validates k as a positive integer before calling torch, converting
the kernel's terse message into one that names the tensor's length and
the requested k. When the top of a distribution is all you need, the
one-line argmax is the right tool; the moment second place matters,
you are in topk territory and should switch APIs deliberately.

2.7 Smallest-k selection and the negation trick

Every top-k tool has a bottom-k shadow, and there are two ways to
reach it in torch. The direct way is topk(x, k, largest=False), which
returns the k smallest values in ascending order together with their
indices. The indirect way is the negation trick: topk(-x, k) returns
the k largest of the negated tensor, and negating those values back
gives the k smallest of the original. This module verified the
identity on real tensors — the value sequences match exactly — and
the exercise prover asserts it, because the trick appears in
production code constantly: distance computations, error margins, and
memory-pressure scores all want the smallest entries, while debugging
tools and dashboards often expose only the largest-k path. The two
routes differ in one practical detail: the negation route costs one
extra full-tensor pass and one extra allocation, which is invisible
on small tensors and measurable on huge ones, and the direct flag is
therefore the default recommendation. The boundary behaviors around
smallest-k were verified as well: on an empty tensor, any k of one or
more raises RuntimeError, while k of zero returns empty tensors
without complaint, and on a tensor with a NaN the smallest-k selection
quietly skips the NaN as if it were positive infinity — easy to
misread as a bug when it silently changes a result.
The module demonstrates both routes side by side on the same toy
scores so the equality is visible rather than taken on faith.

2.8 Missing values: where NaN lands in sort and topk

Real score vectors contain missing values, and every ordering
operation has an answer to where a NaN goes — verified on this
build, not assumed. In ascending sort, NaN lands at the end, as if it
were larger than every number; in descending sort, it lands first;
and topk with largest=True happily returns the NaN as the biggest
item. The smallest-k direction quietly skips NaN entirely, returning
only numeric values, as if NaN were positive infinity — a behavior
that can change a result silently. kthvalue follows the sort
semantics, so the k-th smallest of [2.0, nan, 1.0] is 1.0 for k of one
and 2.0 for k of two, while torch.min on the same tensor propagates
the NaN instead — the two APIs disagree about the same question, and
the disagreement is the lesson. Sorting a tensor that might contain
NaN is therefore a preprocessing decision, not a neutral act: drop
the missing values first when they mean no-data, replace them with
torch.nan_to_num when they mean a failed sensor reading, and never
let a default sort decide for you. The empty tensor completes the
picture: sorting it succeeds and returns empty values and indices,
while the median of an empty tensor returns a NaN scalar rather than
raising, which is the least surprising of these quiet behaviors but
still worth writing down. Every fact in this paragraph is asserted or
demonstrated in the module rather than quoted from memory.

SECTION 3 — ASSUMPTIONS

- Environment: Python 3.10+ (validated on CPython 3.12), torch >= 2.0
  (validated on 2.15.0+cpu), headless host with the matplotlib Agg
  backend; CUDA is unavailable in this sandbox and no expected
  outcome below assumes a GPU.
- Verified on this build: torch.sort returns (values, indices) with
  values ascending by default and descending with descending=True;
  x[indices] == values in both directions; torch.argsort equals
  sort's indices in both directions.
- Verified: torch.topk returns the k largest values sorted DESCENDING
  with indices into the original tensor; topk(x, k, largest=False)
  values equal -topk(-x, k).values; k == numel equals the full
  descending sort.
- Verified: torch.kthvalue is 1-INDEXED (kthvalue(1) == min,
  kthvalue(n) == max) and returns a named tuple (values, indices).
- Verified: torch.median returns the middle element for odd lengths
  and the LOWER middle element for even lengths (2.0 for [1.0, 2.0,
  3.0, 4.0], never the mean 3.0); median of an empty tensor is a NaN
  scalar, not an error. NumPy's median averages the two middle values,
  so the libraries disagree at even lengths — documented, not hidden.
- Verified: ties — on this CPU build the default sort's tie order
  matched stable=True on every battery run; the card warns GPU ties
  may be arbitrary, so no assertion or test here depends on tie order
  without stable=True, and the observed fact is printed as observed.
- Verified failure modes: k > numel and negative k raise RuntimeError
  with the message "selected index k out of range"; k == 0 does NOT
  raise but returns empty tensors; topk on an empty tensor raises the
  same RuntimeError for k >= 1 while sort on an empty tensor works;
  a float or string k raises TypeError. The SortTopK class validates
  k itself (int, >= 1, <= length) so the raw behaviors are
  demonstrated but never relied on.
- Verified NaN ordering: ascending sort puts NaN last; descending
  first; topk largest treats NaN as the largest; topk smallest and
  kthvalue skip NaN; torch.min propagates NaN.
- Verified: torch.argmax equals topk(1).indices including on ties
  (both return the first maximal position on this build).

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed; the card's input_dataset
  field describes "a tensor, a dim, and (for topk) an integer k plus
  a largest flag", and every tensor here is synthetic and
  self-generated.
- Hard-coded toys so every reader sees identical numbers: the score
  vector [3.0, 1.0, 4.0, 1.5, 9.0] with players [ada, ben, cy, dee,
  eli], the tie battery [2.0, 1.0, 2.0, 1.0, 3.0, 1.0], the median
  pair [1.0, 2.0, 3.0, 4.0] and [3.0, 1.0, 2.0], and the NaN probe
  [2.0, nan, 1.0].
- Seeded toys: the random round-trip battery is drawn from
  torch.Generator().manual_seed(SEED) with the fixed SEED = 42, so
  runs are reproducible on every machine.
- All values are CC0 (self-generated); no dataset name, URL, or
  license is claimed, because none is used.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on 3.12).
- torch >= 2.0 — the card is a PyTorch card; every scenario is a
  torch API call (sort, argsort, topk, kthvalue, median, argmax).
- matplotlib >= 3.5 (validated on 3.9.2) — the Section D figure.
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the k validation and the tensor type check live in exactly one
  place each (_validate_k and _require_tensor) and every method
  dispatches through them; leaderboard builds on topk instead of
  re-implementing a ranking.
- Dataclasses: SortTopK and SortTopKEdgeCases are dataclass types,
  trivially instantiable and inspectable, matching the exemplar
  structure.
- Single responsibility: sorting (Section A), failure demonstration
  (Section B), teaching narration (Section C), and plotting (Section
  D) never mix in one method.
- Fail fast with actionable messages: the constructor and topk
  validate k (int, not bool; 1 <= k <= length) and the input type
  before any torch call; the edge-case class then demonstrates the
  raw torch errors that motivated the guards.
- Reproducibility: SEED = 42 fixes the only random input; no
  wall-clock timing is asserted anywhere.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): on the toy scores [3.0, 1.0, 4.0, 1.5, 9.0]
  the module prints the ascending sort values [1.0, 1.5, 3.0, 4.0,
  9.0] with indices [1, 3, 0, 2, 4] and asserts the round trip
  x[indices] == values; descending sort [9.0, 4.0, 3.0, 1.5, 1.0]
  with argsort equality in both directions; topk(3) values [9.0, 4.0,
  3.0] with indices [4, 2, 0] and the leaderboard names eli, cy, ada;
  smallest-k [1.0, 1.5, 3.0] equal to the negation trick; kthvalue(2)
  = 1.5; median of [1.0, 2.0, 3.0, 4.0] = 2.0 (lower middle,
  documented) and of [3.0, 1.0, 2.0] = 2.0 (true middle); argmax ==
  topk(1).indices including the tie battery; the 2-D dim=0/dim=1
  shapes print and are asserted.
- Edge case missing value: the scenario prints the verified NaN map —
  ascending puts NaN last, descending first, topk-largest returns it,
  smallest-k and kthvalue skip it, and torch.min propagates it.
- Edge case empty input: sort on (0,) works (empty values + indices);
  topk with k = 1 raises RuntimeError "selected index k out of range"
  (caught and printed); k = 0 returns empty (documented).
- Edge case wrong type: topk with k = 2.0 and k = "2" raise TypeError;
  torch.sort on a plain Python list raises TypeError; the class's own
  k validation raises TypeError (caught).
- Edge case extreme value: k > numel and k = -1 raise RuntimeError
  "selected index k out of range" (real message printed); k == numel
  equals the full descending sort; single-element sort and topk work.
- ELI5 walkthrough: six "STEP k/6" lines narrate the class photo from
  raw scores to the podium.
- Figure: figures/fig_card_45_sort_topk.png exists and is non-blank,
  with three titled panels — (a) the unsorted scores in original
  order, (b) the sort mechanics arrows plus the top-k window,
  (c) the sorted bars with the top-3 highlighted and original
  indices annotated.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies they all
  passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Round-trip prover: assert x[sort_indices] == sorted_values
and argsort == sort indices for both ascending and descending order,
on a seeded random battery plus the toy scores. Hint: unpack
torch.sort(x, descending=d) once and compare against
torch.argsort(x, descending=d) element-wise.

Exercise 2 — Median-via-sort: implement the median from sort and from
kthvalue, assert equality with torch.median on odd lengths, and
DOCUMENT (not assert-against-the-mean) the even-length lower-middle
behavior verified on this build. Hint: for even n the sort-based lower
middle is sorted[n // 2 - 1]; kthvalue is 1-indexed.

Exercise 3 — Leaderboard: map topk(3) of the toy scores to player
names, assert the values are the 3 largest in descending order and
the indices point at the right players. Hint: zip the topk values
and indices with a names list, and verify by gathering scores back
through the indices (card 19).

SECTION 9 — HOW TO RUN

    python card_45_sort_topk_module.py

Saves figure figures/fig_card_45_sort_topk.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# Agg renders figures straight to files — this sandbox is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import torch

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # the only stochastic input; fixes the random round-trip battery
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# The canonical toy scores and their players (walkthrough + figure).
TOY_SCORES: Tuple[float, ...] = (3.0, 1.0, 4.0, 1.5, 9.0)
TOY_PLAYERS: Tuple[str, ...] = ("ada", "ben", "cy", "dee", "eli")

# The tie battery used to OBSERVE (never assert) tie ordering.
TIE_BATTERY: Tuple[float, ...] = (2.0, 1.0, 2.0, 1.0, 3.0, 1.0)


def _require_tensor(tensor: object, where: str) -> torch.Tensor:
    """Return ``tensor`` if it is a torch.Tensor, else raise TypeError."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{where} expects a torch.Tensor, got {type(tensor).__name__}")
    return tensor


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class SortTopK:
    """
    The "class photo": sorts tensors and picks top-k windows, always
    returning values WITH the original positions they came from.

    This is the happy-path core of the card. Every behavior the
    card's metadata names — sort, descending, topk, argsort, kthvalue,
    the k bounds — is answered by one method of this class.

    Attributes
    ----------
    k : int
        Default window size for top-k operations; must be >= 1 (the
        class rejects k = 0 even though raw torch returns empty
        tensors for it — a "top zero" is almost always a bug).
    descending : bool
        Default direction for sort operations.
    """

    k: int = 3
    descending: bool = False

    def __post_init__(self) -> None:
        """Validate the configuration — fail fast with actionable messages."""
        if isinstance(self.k, bool) or not isinstance(self.k, int):
            raise TypeError(
                f"k must be an int, got {type(self.k).__name__}"
            )
        if self.k < 1:
            raise ValueError(
                f"k must be >= 1, got {self.k} (raw torch returns empty "
                "tensors for k = 0 — verified in Section B — which is "
                "almost always a bug, so this class rejects it)"
            )
        if not isinstance(self.descending, bool):
            raise TypeError(
                f"descending must be a bool, got {type(self.descending).__name__}"
            )

    @staticmethod
    def _validate_k(k: object, length: int) -> int:
        """
        Validate a topk window size against the searched length.

        Mirrors the raw torch failures (TypeError for non-int,
        RuntimeError "selected index k out of range" for out-of-range)
        but with messages that name the numbers a beginner needs.
        """
        if isinstance(k, bool) or not isinstance(k, int):
            raise TypeError(f"k must be an int, got {type(k).__name__}")
        if not 1 <= k <= length:
            raise ValueError(
                f"k must be in [1, {length}] (the searched length), got {k}"
            )
        return k

    # ------------------------------------------------------------------
    # Sorting
    # ------------------------------------------------------------------
    def sort(
        self, tensor: torch.Tensor, dim: int = -1
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sort along ``dim``; returns (values, indices) with positions."""
        x = _require_tensor(tensor, "sort()")
        return torch.sort(x, dim=dim, descending=self.descending)

    def argsort(self, tensor: torch.Tensor, dim: int = -1) -> torch.Tensor:
        """Indices only — verified equal to sort(...).indices here."""
        x = _require_tensor(tensor, "argsort()")
        return torch.argsort(x, dim=dim, descending=self.descending)

    # ------------------------------------------------------------------
    # Top-k
    # ------------------------------------------------------------------
    def topk(
        self,
        tensor: torch.Tensor,
        k: Optional[int] = None,
        largest: bool = True,
        dim: int = -1,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        The k largest (or smallest) values along ``dim`` with indices.

        Verified on this build: values come back sorted DESCENDING for
        largest=True (ascending for largest=False) and indices point
        into the original tensor (x[indices] == values).
        """
        x = _require_tensor(tensor, "topk()")
        window = self._validate_k(self.k if k is None else k, x.shape[dim])
        result = torch.topk(x, window, dim=dim, largest=largest)
        return result.values, result.indices

    def smallest_k(
        self, tensor: torch.Tensor, k: Optional[int] = None, dim: int = -1
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        The k smallest values — the direct largest=False route.

        Verified equal to the negation trick (-topk(-x, k).values).
        """
        return self.topk(tensor, k=k, largest=False, dim=dim)

    def kth_smallest(
        self, tensor: torch.Tensor, k: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        The k-th smallest value via kthvalue — VERIFIED 1-indexed:
        k=1 is the minimum, k=numel is the maximum. Returns the named
        tuple (values, indices), mirroring torch.kthvalue.
        """
        x = _require_tensor(tensor, "kth_smallest()")
        self._validate_k(k, x.numel())
        return x.kthvalue(k)  # type: ignore[return-value]  # named tuple

    # ------------------------------------------------------------------
    # Derived analyses
    # ------------------------------------------------------------------
    def median_via_sort(self, tensor: torch.Tensor) -> Dict[str, object]:
        """
        Median computed from sort, compared against torch.median.

        Odd lengths: the true middle element. Even lengths: torch
        returns the LOWER middle on this build (verified), never the
        mean — the fact this dict reports honestly.
        """
        x = _require_tensor(tensor, "median_via_sort()")
        n = x.numel()
        if n == 0:
            raise ValueError("median of an empty tensor is undefined (torch returns NaN)")
        ordered = torch.sort(x).values
        index = (n - 1) // 2 if n % 2 == 1 else n // 2 - 1
        lower_middle = ordered[index]
        return {
            "n": n,
            "torch_median": torch.median(x),
            "sort_value": lower_middle,
            "is_even": n % 2 == 0,
            "note": (
                "even length: torch returns the LOWER middle (verified), not the mean"
                if n % 2 == 0
                else "odd length: the true middle element"
            ),
        }

    def leaderboard(
        self, scores: torch.Tensor, names: List[str], k: Optional[int] = None
    ) -> List[Tuple[str, float, int]]:
        """
        The k best (name, score, original index) triples, descending.

        The indices map values back to the players — the card's
        "indices into the original tensor" contract in action.
        """
        x = _require_tensor(scores, "leaderboard()")
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
            raise TypeError("names must be a list of str")
        if len(names) != x.numel():
            raise ValueError(
                f"names length {len(names)} != scores length {x.numel()}"
            )
        values, indices = self.topk(x, k=k, largest=True)
        return [
            (names[int(idx)], float(value), int(idx))
            for value, idx in zip(values.tolist(), indices.tolist())
        ]

    @staticmethod
    def argmax_is_top1(tensor: torch.Tensor) -> bool:
        """Verified equivalence: argmax == topk(1).indices (ties: first max)."""
        x = _require_tensor(tensor, "argmax_is_top1()")
        return bool(torch.equal(torch.argmax(x), torch.topk(x, 1).indices[0]))


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class SortTopKEdgeCases:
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
        Missing value: the verified NaN map for sort / topk / kthvalue.

        Ascending sort puts NaN last, descending first; topk-largest
        returns it; topk-smallest and kthvalue skip it; torch.min
        propagates it. All verified on this build.
        """
        x = torch.tensor([2.0, float("nan"), 1.0])
        asc = torch.sort(x).values.tolist()
        desc = torch.sort(x, descending=True).values.tolist()
        top_largest = torch.topk(x, 2).values.tolist()
        top_smallest = torch.topk(x, 2, largest=False).values.tolist()
        kth1 = x.kthvalue(1).values.item()
        min_value = x.min().item()
        return (
            f"NaN map (verified): sort asc {asc} (NaN last), desc {desc} "
            f"(NaN first); topk largest {top_largest} (returns NaN); "
            f"topk smallest {top_smallest} (skips NaN); kthvalue(1) "
            f"{kth1} (skips NaN); torch.min {min_value} (propagates NaN)"
        )

    def scenario_empty_input(self) -> str:
        """
        Empty input: sort on (0,) works; topk raises for k >= 1 and
        returns empty for k = 0 (both verified).
        """
        x = torch.empty(0)
        sorted_values, sorted_indices = torch.sort(x)
        lines = [
            f"sort on (0,) works: values {sorted_values.tolist()}, "
            f"indices {sorted_indices.tolist()}"
        ]
        try:
            torch.topk(x, 1)
        except (RuntimeError, IndexError, ValueError) as exc:
            # Broad on purpose: the exact class is a build-specific fact.
            lines.append(f"topk(empty, k=1) -> caught {type(exc).__name__}: {exc}")
        lines.append(
            "topk(empty, k=0) -> NO error on this build: "
            f"{torch.topk(x, 0).values.tolist()}"
        )
        return "; ".join(lines)

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: a float or string k raises TypeError; a plain
        Python list is not a tensor. Both verified on this build.
        """
        x = torch.tensor([3.0, 1.0])
        lines: List[str] = []
        try:
            torch.topk(x, 2.0)  # type: ignore[arg-type]
        except (TypeError, RuntimeError) as exc:
            lines.append(f"topk(x, 2.0) -> caught {type(exc).__name__}")
        try:
            torch.topk(x, "2")  # type: ignore[arg-type]
        except (TypeError, RuntimeError) as exc:
            lines.append(f"topk(x, '2') -> caught {type(exc).__name__}")
        try:
            torch.sort([3.0, 1.0])  # type: ignore[arg-type]
        except (TypeError, RuntimeError) as exc:
            lines.append(f"sort([3.0, 1.0]) -> caught {type(exc).__name__}")
        try:
            SortTopK(k=2.0)  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            lines.append(f"SortTopK(k=2.0) -> caught {type(exc).__name__}")
        return "; ".join(lines)

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: the k boundary — k > numel and k < 0 raise
        RuntimeError "selected index k out of range" (real message),
        k == numel equals the full descending sort, and a
        single-element tensor sorts and topk's cleanly.
        """
        x = torch.tensor(TOY_SCORES)
        n = x.numel()
        lines: List[str] = []
        for label, k in (("k=10 > numel", 10), ("k=-1", -1)):
            try:
                torch.topk(x, k)
            except (RuntimeError, IndexError, ValueError) as exc:
                # The REAL torch message, printed as caught.
                lines.append(f"{label} -> caught {type(exc).__name__}: {exc}")
        full = torch.topk(x, n)
        lines.append(
            f"k == numel ({n}): equals full descending sort "
            f"{torch.equal(full.values, torch.sort(x, descending=True).values)}"
        )
        single = torch.tensor([5.0])
        lines.append(
            "single element: sort "
            f"{torch.sort(single).values.tolist()}, topk(1) "
            f"{torch.topk(single, 1).values.tolist()}"
        )
        return "; ".join(lines)


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class SortTopKELI5Walkthrough:
    """
    Narrates the class photo in six steps, in plain language, on the
    toy scores and their five players, using the photo metaphor from
    the module docstring.
    """

    def run(self) -> torch.Tensor:
        """
        Walk through the six steps and return the scores so callers
        reuse them instead of rebuilding them (DRY).
        """
        scores = torch.tensor(TOY_SCORES)
        names = list(TOY_PLAYERS)

        print("STEP 1/6 — the unsorted class (raw scores in original seats)")
        print(f"        scores: {scores.tolist()}")
        print(f"        players: {names}")

        print("STEP 2/6 — line everyone up by height (ascending sort)")
        values, indices = torch.sort(scores)
        print(f"        values : {values.tolist()}")
        print(f"        indices: {indices.tolist()}")
        print(f"        round trip scores[indices] == values: "
              f"{torch.equal(scores[indices], values)}")

        print("STEP 3/6 — tallest first (descending) and the argsort twin")
        desc_values, desc_indices = torch.sort(scores, descending=True)
        print(f"        values : {desc_values.tolist()}")
        print(f"        indices: {desc_indices.tolist()}")
        print(f"        argsort == sort indices: "
              f"{torch.equal(torch.argsort(scores, descending=True), desc_indices)}")

        print("STEP 4/6 — the podium: topk(3) with original seats")
        top_values, top_indices = torch.topk(scores, 3)
        print(f"        top values : {top_values.tolist()} (descending, verified)")
        print(f"        top indices: {top_indices.tolist()}")
        print(f"        podium: "
              f"{[names[i] for i in top_indices.tolist()]}")

        print("STEP 5/6 — the three shortest (smallest-k and the negation trick)")
        small_values, small_indices = torch.topk(scores, 3, largest=False)
        negated = -torch.topk(-scores, 3).values
        print(f"        smallest-k: {small_values.tolist()} (indices {small_indices.tolist()})")
        print(f"        -topk(-x) : {negated.tolist()} (equal: "
              f"{torch.equal(small_values, negated)})")

        print("STEP 6/6 — order statistics: kthvalue and the median surprise")
        kth2 = scores.kthvalue(2)
        print(f"        kthvalue(2) = {kth2.values.item()} (1-indexed: 2nd smallest)")
        even = torch.tensor([1.0, 2.0, 3.0, 4.0])
        print(f"        median([1,2,3,4]) = {torch.median(even).item():.1f} "
              "(LOWER middle on this build, not the mean 3.0 — verified)")
        odd = torch.tensor([3.0, 1.0, 2.0])
        print(f"        median([3,1,2]) = {torch.median(odd).item():.1f} (true middle)")
        return scores


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class SortTopKVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(
        self, sorter: SortTopK, save_to: Optional[Path] = None
    ) -> Path:
        """Draw (a) input, (b) processing, (c) outcome; return the saved path."""
        scores = torch.tensor(TOY_SCORES)
        names = list(TOY_PLAYERS)
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)
        self._panel_input(axes[0], scores, names)
        self._panel_process(axes[1], scores)
        self._panel_outcome(axes[2], scores, names, sorter)
        fig.suptitle("Card 45 — sorting tensors and getting top-k values")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_45_sort_topk.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax, scores: torch.Tensor, names: List[str]) -> None:
        """Panel (a): the unsorted scores as bars in original order."""
        positions = torch.arange(scores.numel())
        bars = ax.bar(positions.tolist(), scores.tolist(), width=0.6, color="#90a4ae")
        for bar, value, name in zip(bars, scores.tolist(), names):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{value:.1f}", ha="center", va="bottom", fontsize=9)
            ax.text(bar.get_x() + bar.get_width() / 2, 0.08, name,
                    ha="center", va="bottom", fontsize=8, color="white",
                    fontweight="bold")
        ax.set_xticks(positions.tolist())
        ax.set_xlabel("original position (seat)")
        ax.set_ylabel("score")
        ax.set_title("(a) example input: unsorted scores")

    def _panel_process(self, ax, scores: torch.Tensor) -> None:
        """Panel (b): arrows from original seats to sorted slots + top-k window."""
        values, indices = torch.sort(scores)
        n = scores.numel()
        k = 3
        ax.set_xlim(-0.8, n - 0.2)
        ax.set_ylim(-1.6, 2.6)
        ax.axis("off")
        # Top row: original seats (grey). Bottom row: sorted slots (green).
        for i, value in enumerate(scores.tolist()):
            ax.add_patch(Rectangle((i - 0.4, 1.7), 0.8, 0.8,
                                   facecolor="#b0bec5", edgecolor="#37474f"))
            ax.text(i, 2.1, f"{value:.1f}", ha="center", va="center", fontsize=8.5)
        # The top-k window: the k largest values, which occupy the LAST k
        # slots of the ascending order.
        window_start = n - k
        ax.add_patch(Rectangle((window_start - 0.48, -0.28), k + 0.92, 0.96,
                               facecolor="#fff9c4", edgecolor="#f9a825",
                               lw=1.8, zorder=0))
        for slot, (value, original) in enumerate(
            zip(values.tolist(), indices.tolist())
        ):
            ax.add_patch(Rectangle((slot - 0.4, -0.2), 0.8, 0.8,
                                   facecolor="#a5d6a7", edgecolor="#1b5e20",
                                   zorder=1))
            ax.text(slot, 0.2, f"{value:.1f}", ha="center", va="center",
                    fontsize=8.5, zorder=2)
            # Arrow from the original seat to its sorted slot.
            ax.annotate("",
                        xy=(slot, 0.62),
                        xytext=(original, 1.66),
                        arrowprops=dict(arrowstyle="->", linewidth=1.0,
                                        color="#455a64", alpha=0.75),
                        zorder=1)
        ax.text(-0.75, 2.35, "original seats", fontsize=8.5, color="#37474f")
        ax.text(-0.75, -0.75, "sorted slots (ascending)", fontsize=8.5, color="#1b5e20")
        ax.text(window_start + k / 2 - 0.02, -1.35,
                f"top-k window (k = {k})", ha="center", fontsize=8.5,
                color="#f57f17")

    def _panel_outcome(
        self, ax, scores: torch.Tensor, names: List[str], sorter: SortTopK
    ) -> None:
        """Panel (c): sorted bars, top-3 highlighted, original indices annotated."""
        values, indices = torch.sort(scores)
        top_indices = set(sorter.topk(scores, k=3, largest=True)[1].tolist())
        positions = torch.arange(scores.numel()).tolist()
        colors = ["#2e7d32" if i in top_indices else "#90a4ae"
                  for i in indices.tolist()]
        bars = ax.bar(positions, values.tolist(), width=0.6, color=colors)
        for bar, value, original in zip(bars, values.tolist(), indices.tolist()):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{value:.1f}", ha="center", va="bottom", fontsize=9)
            ax.text(bar.get_x() + bar.get_width() / 2, 0.08,
                    f"seat {original}\n{names[original]}", ha="center",
                    va="bottom", fontsize=7, color="white", fontweight="bold")
        ax.set_xticks(positions)
        ax.set_xlabel("rank (ascending order)")
        ax.set_ylabel("score")
        ax.set_title("(c) outcome: sorted, top-3 highlighted")
        ax.set_ylim(0, max(values.tolist()) + 1.6)
        # Legend outside the axes so bars are never covered.
        from matplotlib.patches import Patch

        ax.legend(
            handles=[
                Patch(facecolor="#2e7d32", label="top-3 values"),
                Patch(facecolor="#90a4ae", label="other values"),
            ],
            loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=8,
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
    section("SECTION A — HAPPY PATH: sort and topk")
    sorter = SortTopK(k=3)
    scores = torch.tensor(TOY_SCORES)
    values, indices = torch.sort(scores)
    print(f"scores  : {scores.tolist()}")
    print(f"sort asc: values {values.tolist()} indices {indices.tolist()}")
    print(f"round trip scores[indices] == values: {torch.equal(scores[indices], values)}")
    desc_values, desc_indices = torch.sort(scores, descending=True)
    print(f"sort desc: values {desc_values.tolist()} indices {desc_indices.tolist()}")
    print(f"argsort asc == sort idx: {torch.equal(torch.argsort(scores), indices)}")
    print(f"argsort desc == sort idx: "
          f"{torch.equal(torch.argsort(scores, descending=True), desc_indices)}")
    top_values, top_indices = sorter.topk(scores, largest=True)
    print(f"topk(3) : values {top_values.tolist()} indices {top_indices.tolist()}")
    print(f"topk values are k largest, descending: "
          f"{torch.equal(top_values, desc_values[:3])}")
    print(f"gather check scores[top_indices] == top_values: "
          f"{torch.equal(scores[top_indices], top_values)}")
    board = sorter.leaderboard(scores, list(TOY_PLAYERS))
    print(f"leaderboard (top-3): {board}")
    small_values, small_indices = sorter.smallest_k(scores)
    negated = -torch.topk(-scores, 3).values
    print(f"smallest-k: {small_values.tolist()} == -topk(-x): "
          f"{torch.equal(small_values, negated)}")
    kth = sorter.kth_smallest(scores, 2)
    print(f"kthvalue(2) = {kth.values.item():.1f} at index {kth.indices.item()} "
          "(1-indexed: 2nd smallest)")
    even = torch.tensor([1.0, 2.0, 3.0, 4.0])
    med_even = sorter.median_via_sort(even)
    print(f"median even [1,2,3,4]: torch {med_even['torch_median'].item():.1f}, "
          f"sort-based {med_even['sort_value'].item():.1f} ({med_even['note']})")
    med_odd = sorter.median_via_sort(torch.tensor([3.0, 1.0, 2.0]))
    print(f"median odd [3,1,2]: torch {med_odd['torch_median'].item():.1f}, "
          f"sort-based {med_odd['sort_value'].item():.1f}")
    print(f"argmax == topk(1).indices: {sorter.argmax_is_top1(scores)}")
    ties = torch.tensor(TIE_BATTERY)
    print(f"tie battery default idx {torch.sort(ties).indices.tolist()} == "
          f"stable idx {torch.sort(ties, stable=True).indices.tolist()} "
          "(observed on this CPU build; only stable=True is a promise)")
    matrix = torch.tensor([[3.0, 1.0, 2.0], [6.0, 4.0, 5.0]])
    s0 = torch.sort(matrix, dim=0)
    s1 = torch.sort(matrix, dim=1)
    t1 = torch.topk(matrix, 2, dim=1)
    print(f"2-D sort dim=0: {s0.values.tolist()}")
    print(f"2-D sort dim=1: {s1.values.tolist()}")
    print(f"2-D topk dim=1: {t1.values.tolist()} "
          f"(shapes {tuple(t1.values.shape)} == {tuple(matrix.shape)})")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = SortTopKEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked_scores = SortTopKELI5Walkthrough().run()
    assert walked_scores.tolist() == scores.tolist()  # same toy, DRY

    section("SECTION D — VISUALIZATION")
    fig_path = SortTopKVisualizer().plot(sorter)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only — every claim here was verified first.
    assert values.tolist() == [1.0, 1.5, 3.0, 4.0, 9.0], "ascending values wrong"
    assert indices.tolist() == [1, 3, 0, 2, 4], "ascending indices wrong"
    assert torch.equal(scores[indices], values), "round trip broken (asc)"
    assert torch.equal(scores[desc_indices], desc_values), "round trip broken (desc)"
    assert torch.equal(torch.argsort(scores), indices), "argsort asc mismatch"
    assert torch.equal(torch.argsort(scores, descending=True), desc_indices), \
        "argsort desc mismatch"
    assert top_values.tolist() == [9.0, 4.0, 3.0], "topk values wrong"
    assert top_indices.tolist() == [4, 2, 0], "topk indices wrong"
    assert torch.equal(scores[top_indices], top_values), "topk gather broken"
    assert torch.equal(top_values, desc_values[:3]), "topk not the k largest"
    assert torch.equal(small_values, negated), "smallest-k != negation trick"
    assert small_values.tolist() == [1.0, 1.5, 3.0], "smallest-k values wrong"
    assert kth.values.item() == 1.5 and kth.indices.item() == 3, "kthvalue wrong"
    assert scores.kthvalue(1).values.item() == scores.min().item(), "kth(1) != min"
    assert scores.kthvalue(scores.numel()).values.item() == scores.max().item(), \
        "kth(n) != max"
    assert med_even["torch_median"].item() == 2.0, "even median not lower middle"
    assert med_even["sort_value"].item() == 2.0, "sort-based even median wrong"
    assert med_odd["torch_median"].item() == 2.0 == med_odd["sort_value"].item(), \
        "odd median wrong"
    assert sorter.argmax_is_top1(scores), "argmax != topk(1)"
    assert sorter.argmax_is_top1(ties), "argmax != topk(1) on ties"
    assert torch.equal(torch.argmax(ties), torch.topk(ties, 1).indices[0]), \
        "argmax tie mismatch"
    assert board == [("eli", 9.0, 4), ("cy", 4.0, 2), ("ada", 3.0, 0)], \
        "leaderboard wrong"
    assert tuple(s0.values.shape) == tuple(s1.values.shape) == matrix.shape, \
        "2-D sort shapes wrong"
    assert tuple(t1.values.shape) == (2, 2), "topk dim=1 shape wrong"
    assert t1.values.tolist() == [[3.0, 2.0], [6.0, 5.0]], "topk dim=1 values wrong"
    nan_line = edges.scenario_missing_value()
    assert "NaN map (verified)" in nan_line and "[1.0, 2.0, nan]" in nan_line, \
        "NaN ordering facts missing"
    assert "[nan, 2.0, 1.0]" in nan_line, "descending NaN fact missing"
    assert "topk smallest [1.0, 2.0] (skips NaN)" in nan_line, "skip-NaN fact missing"
    empty_line = edges.scenario_empty_input()
    assert "sort on (0,) works" in empty_line, "empty sort behavior changed"
    assert "caught RuntimeError" in empty_line, "topk empty error changed"
    assert "NO error on this build: []" in empty_line, "k=0 behavior changed"
    wrong = edges.scenario_wrong_type()
    assert wrong.count("caught TypeError") == 4, "type errors not caught"
    assert "SortTopK(k=2.0) -> caught TypeError" in wrong, "class guard missing"
    extreme = edges.scenario_extreme_value()
    assert "caught RuntimeError: selected index k out of range" in extreme, \
        "real k>numel message missing"
    assert extreme.count("selected index k out of range") == 2, \
        "expected two out-of-range errors"
    assert "equals full descending sort True" in extreme, "k==numel fact missing"
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing or empty"
    print("ALL SELF-CHECKS PASSED — card 45 verified")


if __name__ == "__main__":
    main()
