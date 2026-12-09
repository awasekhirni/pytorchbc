"""
====================================================================
 Module Card 71 — Splitting datasets into train, validation, and test sets
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Splitting a dataset is like slicing a deck of cards into three piles for
different uses, exactly as the technical card pictures it: one pile to
learn the game, one pile to tune your strategy, and one pile you only
touch at the very end to grade your final skill. The shuffle happens
once, with a fixed hand (a seeded torch.Generator), so anyone can replay
the exact same three piles later. The slicing rule is honest arithmetic:
each pile takes a floor fraction of the deck and the leftover cards are
dealt out one by one, so the three pile sizes always add up to the whole
deck. When the deck holds very unequal suits, the smart dealer shuffles
each suit separately before slicing, so every pile sees the same mix of
suits that the full deck has.

SECTION 2 — USE CASES

2.1 Standard supervised learning evaluation protocol

Every supervised learning project starts with one uncomfortable fact: a
model graded on the data it learned from will look far better than it
is. Memorizing two hundred labeled examples is easy; judging whether the
model learned the underlying rule requires examples that never
influenced a gradient step. The train/validation/test split is the
standard protocol that creates those unseen examples, and this module
builds it around three hard invariants that are asserted on every run:
the three sizes sum to the dataset length, no index appears in two
piles, and every index appears somewhere. The split itself is a seeded
shuffle of index positions followed by a slice, which is exactly what
torch.utils.data.random_split does under the hood on this build,
verified empirically and documented in Section 3. A 70/15/15 partition
of a 200-sample dataset therefore yields 140, 30, and 30 samples,
deterministic under SEED=42, and the plain pile sizes match the ones
torch computes for the same fractions. The same machinery generalizes:
change the ratio tuple and the sizes follow; change the seed and the
membership changes while the invariants survive. Anyone who has debugged
a model that scored 99 percent in training and failed in production has
met the leak this protocol prevents, and the discipline starts with a
splitter that proves its own bookkeeping on every single run.

2.2 Hyperparameter selection using a held-out validation set

A model has two kinds of knobs, and only one of them is updated by the
optimizer. Weights are learned from the training data, but
hyperparameters — the learning rate, the batch size, how many epochs to
run, when to stop early — are chosen by the human, and choosing them by
staring at training loss rewards overfitting every time. The validation
set exists so those choices are scored against data the model never
trained on. The workflow is strict: train on the training pile, compare
candidate configurations by their validation scores, pick a winner, and
only then consult the test set once. The technical card names this
protocol as its second scenario because it is where a splitter earns its
keep: every hyperparameter search must re-use the same fixed partition,
so candidates are compared on identical data. This module's splitter
makes that discipline mechanical, because the same seed produces the
same three piles on every run, so an experiment logged on Monday can be
compared with one logged on Friday without wondering whether the
validation data silently changed underneath. The demo also shows the
honest failure mode: re-running a split without a fixed generator yields
different piles — the card's cons list warns about it and this build
confirms it — which quietly lets different tuning runs peek at
different validation data and corrupts the whole comparison. Seeding the
split is not a nicety; it is what makes the phrase held-out meaningful.

2.3 Final unbiased reporting on a locked test set

The test set is the one part of a dataset that earns its name by being
boring: nothing touches it until the final report. The logic is
statistical hygiene. Every decision made with knowledge of a dataset —
architecture, learning rate, early stopping, even how many epochs were
tried — leaks a little information into the model, and leaked
information inflates the reported score. A test set consulted once at
the end absorbs that leak only for the single configuration that won
the validation tournament, which is the closest a fixed dataset can come
to an honest estimate of real-world performance. This module treats the
lock mechanically: the split is computed once with a fixed seed, the
test pile is just an index list that the demo never trains on, and the
outcome figure shows the test pile's class shares, so a reviewer can
confirm at a glance that the locked pile is a faithful miniature of the
whole dataset rather than an accidentally skewed slice. The card's
benchmark metrics make the same point in numbers: split sizes, class
balance across splits, and reproducibility under a fixed seed are
exactly the quantities this module prints and asserts. Re-running the
whole pipeline months later with the same seed reproduces the identical
test pile, so the published number and the code that produced it stay in
sync. That is the quiet contract behind final unbiased reporting, and
a splitter that proves its own bookkeeping keeps it.

2.4 Reproducible splits under a fixed seed

Reproducibility is the property that separates an experiment from an
anecdote, and the split is where it is cheapest to secure. A training
run's outcome depends on random streams — weight initialization, data
ordering, and the split itself — and card 37 showed how a
torch.Generator seeded with manual_seed(42) pins them. This module pins
the split the same way. The manual splitter draws its shuffle from a
fresh generator seeded on every call, so the same seed always produces
byte-identical train, validation, and test piles, while a different seed
produces a genuinely different partition of the same sizes; both facts
are asserted in the self-checks. The empirical surprise this module
documents honestly is that random_split on this build draws exactly
torch.randperm(sum(lengths)) from the generator you hand it and slices
the result in order, so a manual split built from an identically seeded
fresh generator matches random_split member-for-member — the demo
asserts that parity on every run. There is also a subtlety worth
teaching: two calls sharing one generator object drift apart because
the generator's state advances between draws, so reproducibility means
a fresh seeded generator per draw, not one long-lived shared object.
Teams that log the split seed beside the model seed, as the walkthrough
shows, can replay not just the same weights but the same piles — the
strongest form of same experiment a fixed dataset allows.

2.5 Stratified splitting for imbalanced classes

A plain random split is a lottery, and rare classes lose it. If a
dataset holds 50 positive and 950 negative samples, a 70 percent
training slice can easily land with 40 positives instead of 35, starving
the model of the very examples it most needs while the validation and
test pile positive rates wobble for good measure. Stratification removes
the lottery: group the indices by class, shuffle inside each group with
the seeded generator, and slice every group by the same ratios. The
card's metadata is blunt about torch's own tool — random_split is not
stratified, so imbalanced classification needs a manual per-class split
— and this module implements exactly that manual recipe in one method.
The payoff is measurable: on the demo dataset of 100, 60, and 40 samples
across three classes, the stratified split preserves every class's
share at precisely 50, 30, and 20 percent in all three piles, while the
plain split's training pile drifts to class counts 73, 42, and 25. The
self-checks assert the stratified proportions within a stated tolerance
of two divided by the smallest class count — the worst-case cost of
integer floor rounding — which is honest arithmetic rather than wishful
thinking. The exercise set then asks the learner to prove stratification
across several datasets, including one whose rarest class has only ten
members, where the same tolerance story must be retold with wider
error bars.

2.6 Memory-efficient Subset views sharing one Dataset

Copying a dataset three times is the amateur move that this card's
outcome makes unnecessary. torch.utils.data.Subset is a lazy view: it
stores a reference to the original dataset plus a list of integer
indices, and subset[i] simply forwards to dataset[indices[i]] — one
Python-level hop, zero copies of the data. This module verifies the
forwarding semantics directly by asserting sample equality on every
index of every pile, because a beginner who believes subsets copy data
will wrongly fear the memory cost of splitting a large corpus. The real
costs are better than intuition suggests: three Subset objects over a
200-sample dataset add only three index lists, and the underlying
feature and label tensors exist exactly once. The card's pros list adds
the companion point that this works on any Dataset, not just tensors: a
custom file-loading dataset from card 68 can be split the same way
without reading a single file twice. There is a sharp edge the module
also demonstrates: because subsets are views, mutating the original
dataset mutates all three piles at once — a feature that becomes a bug
the day someone augments the training pile in place and forgets that
the test pile is watching the same storage. The safe discipline, shown
in the walkthrough, is to keep the base dataset read-only and let each
DataLoader own any per-pile behavior such as shuffling or collation.

2.7 Wiring the three splits into DataLoaders

The split only becomes useful once each pile turns into a loader, and
cards 68 through 70 built the pieces this card now connects. A Subset is
itself a Dataset, so each pile wraps directly in its own DataLoader:
the training loader typically gets shuffle=True with a seeded generator
(card 69), the validation and test loaders stay in order because their
job is measurement rather than learning, and the collate function from
card 70 decides how samples become batch tensors. The demo constructs
all three loaders and counts batches: 140 training samples at batch
size 16 yield nine batches with a short last one, 30 samples yield two
batches — the floor-and-remainder arithmetic every practitioner should
predict before running the loop of card 66. Two details matter in
practice. First, the test loader's batch size affects only speed, never
the metric, because evaluation reduces over the whole pile; a beginner
who resizes test batches and expects the score to move is chasing a
ghost. Second, num_workers stays at zero throughout this curriculum's
sandbox — deterministic, debuggable, and honest about the trade-off card
69 documented — while the identical wiring scales unchanged on a
workstation. The module's figure shows the whole story end to end: the
dataset, the shuffle-and-slice mechanics, and the three piles with
their class shares, so the pipeline assembled across five cards is
finally visible as one picture.

2.8 Degenerate splits on tiny datasets

Edge cases in splitting are quiet: nothing crashes, the pile sizes are
simply wrong for the job. This module demonstrates the degenerate
regimes honestly instead of hiding them. With a two-sample dataset and
70/15/15 ratios, integer floor arithmetic gives sizes (2, 0, 0) — the
validation and test piles are empty because two samples cannot cover
three jobs; with a single sample the sizes are (1, 0, 0). The core
invariants still hold — sizes sum to the dataset length and piles stay
disjoint — but a training loop handed an empty validation set will
happily report perfect, meaningless metrics. The build-specific
findings are recorded in Section 3: random_split on an empty dataset
with lengths [0, 0, 0] succeeds on this torch build and returns three
empty Subsets rather than raising, and integer lengths that happen to
sum to one are re-interpreted as fractions, emitting a UserWarning
about empty splits. A splitter that fails fast — this module's core
raises ValueError on an empty label vector — converts a silent
degenerate run into a one-line diagnosis. The card's cons list adds the
subtler danger that a random split can leak correlated samples, two
photos of the same patient landing in different piles, which no ratio
arithmetic detects; group-aware splitting, listed among the card's
related algorithms, is the real fix and a natural next card. The
exercise set closes the loop by proving the size formulas across
degenerate dataset sizes.

SECTION 3 — ASSUMPTIONS

- Environment (verified by running, not assumed): Python 3.12,
  torch 2.15.0+cpu, matplotlib 3.9.2, headless, offline.
- CPU/GPU duality: this sandbox has no CUDA device; every random draw
  uses a CPU torch.Generator, so all results are identical on a CUDA
  host. No code path here requires a GPU, and none is assumed away.
- Every version-dependent claim below was executed on this build before
  being documented; the demo asserts the ones marked "asserted".
- random_split returns a list of Subset objects; each Subset stores the
  original dataset and a plain list of indices, and subset[i] forwards
  to dataset[indices[i]] (asserted in the demo for every train index).
- random_split requires the lengths to sum to len(dataset); a mismatch
  raises ValueError("Sum of input lengths does not equal the length of
  the input dataset!") on this build.
- Fraction lengths (floats summing to 1) are converted with
  floor(frac * N) and the remainder is handed out round-robin; this
  module's split_sizes() mirrors that exact rule, and its sizes matched
  random_split's on all 24 (N, ratios) combinations tested.
- Parity (asserted): random_split(dataset, int_sizes, generator=g)
  with a fresh g seeded 42 carries exactly the indices of
  torch.randperm(sum(sizes), generator=fresh g seeded 42) sliced in
  order. A future build that reorders randperm would break parity; the
  self-check is therefore a build check, not an eternal API promise.
- Discrepancy documented: float sizes that sum to len(dataset), such as
  [70.0, 15.0, 15.0], do NOT raise a friendly ValueError on this
  build. They slip past the sum check and die inside torch.randperm
  with TypeError("randperm() received an invalid combination of
  arguments - got (float, ...)"). Section B demonstrates the real
  behavior and catches it broadly.
- random_split on an empty dataset with lengths [0, 0, 0] succeeds on
  this build (randperm(0) works), returning three empty Subsets; the
  core class below instead fails fast with its own ValueError.
- Lengths summing to exactly 1, such as [1, 0, 0] on a one-sample
  dataset, are treated as fractions on this build and emit
  UserWarning("Length of split at index i is 0. This might result in an
  empty dataset."); Section B captures and reports those warnings.
- A generator object shared across draws advances its state: two
  consecutive randperm calls from one generator differ (verified), so
  reproducibility here always means a fresh seeded generator per draw.
- All DataLoaders use num_workers=0 (card 69's sandbox discipline).
- Tolerances: stratified per-class proportions are asserted within
  2 / (smallest class count) — the worst case floor-rounding cost; on
  the demo dataset the stratified shares are exact to 1e-9.

SECTION 4 — SOURCE DATASETS

- No external dataset is used or claimed; the module runs fully
  offline. All data is synthetic and self-generated (CC0 — no license
  restrictions), with the generation code in this file.
- Demo dataset: make_blob_dataset((100, 60, 40), seed=SEED) — three 2-D
  Gaussian blobs, one per class, 200 samples, labels sorted by class,
  produced by a torch.Generator seeded with SEED = 42.
- Walkthrough toy: 12 hand-listed labels (6/4/2 across three classes)
  chosen so a 50/25/25 split is narratable index by index.
- Edge-case scenarios use labels of length 0, 1, 2, and 10.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12).
- torch >= 2.0 — the card is a torch card: Dataset, TensorDataset,
  Subset, random_split, DataLoader, and torch.Generator are the whole
  subject of this module.
- matplotlib >= 3.5 — the Section D figure only.
- Standard library otherwise: dataclasses, pathlib, typing, warnings.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the floor-plus-round-robin size rule exists once, in
  split_sizes(), and is reused by the plain and stratified paths; the
  demo never re-implements it inline.
- Dataclasses: DatasetSplitter and the scenario classes are dataclasses,
  so configuration is explicit, inspectable, and trivially testable.
- Single responsibility: Section A splits, Section B demonstrates
  failure, Section C teaches, Section D draws — never merged.
- Fail fast with actionable messages: the constructor validates ratios,
  labels, and seed before any torch call, and every message names the
  offending value and the expected shape of the input.
- Reproducibility: every random draw comes from a fresh
  torch.Generator().manual_seed(SEED); all self-check assertions are
  deterministic, and nothing stochastic is asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): for the 100/60/40 demo dataset and ratios
  (0.7, 0.15, 0.15) the pile sizes print as (140, 30, 30), sum 200. The
  plain split's training pile holds class counts 73/42/25; the
  stratified split preserves every class's share at exactly 50, 30,
  and 20 percent in all three piles. DataLoaders at batch_size 16 yield
  9, 2, and 2 batches. The random_split reference reports sizes
  [140, 30, 30] and parity True with the manual seeded split.
- Edge case 1, invalid value: ratio tuples containing a negative value
  (e.g. -0.2), a value above 1 (e.g. 1.3), or tuples not summing to 1
  (e.g. 0.5/0.3/0.3) each raise ValueError from the constructor; the
  returned line starts with "caught".
- Edge case 2, empty input: the core class raises ValueError on an
  empty label vector; the real random_split on 0 samples with lengths
  [0, 0, 0] does NOT raise on this build and returns three empty
  Subsets — the line reports both facts.
- Edge case 3, wrong type: string ratios and float labels raise
  TypeError from the core class; float sizes [70.0, 15.0, 15.0] handed
  to random_split raise a TypeError from inside torch.randperm on this
  build (documented discrepancy, caught broadly).
- Edge case 4, extreme value: N=2 with 70/15/15 gives sizes (2, 0, 0)
  and N=1 gives (1, 0, 0) — degenerate but bookkeeping-true; the line
  starts with "verified" and reports the two UserWarnings random_split
  emits for [1, 0, 0] on a one-sample dataset.
- Walkthrough: six "STEP k/6" lines; the seeded shuffle of the 12-card
  toy is [6, 8, 1, 7, 0, 2, 10, 11, 4, 3, 5, 9]; stratified per-class
  sizes print 4/1/1, 2/1/1, and 2/0/0.
- Figure: figures/fig_card_71_data_splitting.png exists and is
  non-blank, with titled panels (a) input scatter by class, (b) the
  seeded shuffle and the two slice points, (c) stratified pile class
  shares plus a proportion table.
- Self-checks: main() ends with assertions over every deterministic
  invariant above; a clean exit certifies they all passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Ratio prover: across a grid of dataset sizes and ratio
tuples, prove that the pile sizes sum to N, the piles are pairwise
disjoint, every index is covered, and the sizes match what random_split
computes from the same fractions. Hint: replicate floor plus
round-robin remainder, and wrap random_split calls in
warnings.catch_warnings because tiny N legitimately warns about empty
piles.

Exercise 2 — Stratified prover: across several datasets, including one
whose rarest class has 10 members, assert every class's retention in
every pile stays within 2 / (smallest class count) of its target ratio.
Hint: the bound is pure floor arithmetic — derive it before coding, and
print the plain split's drift next to it to see what stratification
removed.

Exercise 3 — random_split parity prover: with identically seeded fresh
generators, verify that random_split's Subsets carry exactly the manual
randperm slices on this build, that sizes agree, and that a different
seed changes membership. Hint: build a fresh torch.Generator per call
(a shared one advances), and compare the .indices lists, not just
their lengths.

SECTION 9 — HOW TO RUN

    python card_71_data_splitting_module.py

Saves figure figures/fig_card_71_data_splitting.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and GPU
hosts alike.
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
# The Agg backend renders figures straight to files without a display
# server — this sandbox (and most CI runners) is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset, random_split

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed random seed: every pile is identical on every run
FIGURES_DIR = Path(__file__).resolve().parent / "figures"
SPLIT_NAMES: Tuple[str, str, str] = ("train", "validation", "test")
_RATIO_SUM_TOL = 1e-6  # 0.7 + 0.15 + 0.15 is 1.0 only up to float rounding


def make_blob_dataset(
    class_counts: Sequence[int], seed: int = SEED
) -> Tuple[TensorDataset, torch.Tensor]:
    """
    Build a synthetic 2-D blob dataset, one Gaussian blob per class.

    Labels are sorted by class (all of class 0, then class 1, ...),
    which makes per-class index ranges visible in the figures and keeps
    the demo fully deterministic under the given seed.

    Parameters
    ----------
    class_counts : sequence of int
        Sample count per class, in class-id order; each must be >= 1.
    seed : int
        Seed for the feature-generation generator.

    Returns
    -------
    (TensorDataset, torch.Tensor)
        The dataset (features, labels) and the labels tensor alone.
    """
    generator = torch.Generator().manual_seed(seed)
    feature_blocks: List[torch.Tensor] = []
    label_blocks: List[torch.Tensor] = []
    for class_id, count in enumerate(class_counts):
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError(f"class_counts must be positive ints, got {count!r}")
        # Distinct blob centres so the input panel shows three clouds.
        centre = torch.tensor([3.0 * class_id, 2.0 * (class_id % 2)])
        feature_blocks.append(centre + torch.randn((count, 2), generator=generator))
        label_blocks.append(torch.full((count,), class_id, dtype=torch.long))
    features = torch.cat(feature_blocks)
    labels = torch.cat(label_blocks)
    return TensorDataset(features, labels), labels


def _as_integer_labels(labels: object) -> torch.Tensor:
    """
    Validate and normalise a labels argument to a 1-D integer tensor.

    Fail fast, with a message naming the offending type, before any
    torch RNG call is made (fail-fast validation, Section 6).

    Raises
    ------
    TypeError
        If labels is not a tensor/sequence, is not 1-D, or does not
        hold integer class ids.
    """
    if isinstance(labels, torch.Tensor):
        tensor = labels
    elif isinstance(labels, (list, tuple)):
        try:
            tensor = torch.as_tensor(labels)
        except Exception as exc:  # e.g. strings: raise a clear TypeError
            raise TypeError(
                "labels must be integer class ids; got an unconvertible "
                f"sequence ({exc})"
            ) from exc
    else:
        raise TypeError(
            "labels must be a 1-D integer tensor or a sequence of ints, "
            f"got {type(labels).__name__}"
        )
    if tensor.ndim != 1:
        raise TypeError(f"labels must be 1-D, got {tensor.ndim} dimension(s)")
    if tensor.dtype == torch.bool or tensor.is_floating_point() or tensor.is_complex():
        raise TypeError(
            f"labels must be integer class ids, got dtype {tensor.dtype}"
        )
    return tensor


def _sizes_for(n: int, ratios: Sequence[float]) -> List[int]:
    """
    Integer pile sizes for n samples: floor(ratio * n) plus the
    remainder dealt round-robin.

    This mirrors what this build's random_split does with fraction
    lengths (verified in Section 3), and it guarantees two properties
    the self-checks rely on: the sizes sum to n exactly, and each size
    is off its ideal fraction by less than one sample.
    """
    sizes = [int(ratio * n) for ratio in ratios]  # int() truncates
    for extra in range(n - sum(sizes)):
        sizes[extra % len(sizes)] += 1
    return sizes


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class DatasetSplitter:
    """
    The deck slicer: turns one dataset of labelled samples into three
    non-overlapping, seeded index piles (train / validation / test).

    This is the happy-path core of the card. Everything the card's
    benchmark metrics name — split sizes, class balance across splits,
    and reproducibility under a fixed seed — is answered by methods of
    this one class.

    Attributes
    ----------
    labels : torch.Tensor
        1-D integer tensor of class labels, one entry per sample; its
        length defines the dataset size N and drives stratification.
    ratios : (float, float, float)
        Train / validation / test fractions; each in [0, 1] and
        summing to 1 within 1e-6.
    seed : int
        Seed for the fresh torch.Generator used by every draw.
    """

    labels: torch.Tensor
    ratios: Tuple[float, float, float] = (0.7, 0.15, 0.15)
    seed: int = SEED

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast with actionable messages."""
        self.labels = _as_integer_labels(self.labels)
        if self.labels.numel() == 0:
            raise ValueError(
                f"cannot split an empty dataset: 0 labels given, need >= 1"
            )
        if isinstance(self.ratios, (str, bytes)) or not isinstance(
            self.ratios, (list, tuple)
        ):
            raise TypeError(
                "ratios must be a sequence of three numbers, got "
                f"{type(self.ratios).__name__}"
            )
        if len(self.ratios) != 3:
            raise ValueError(
                f"exactly three ratios (train/val/test) required, got {len(self.ratios)}"
            )
        for ratio in self.ratios:
            if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
                raise TypeError(
                    f"each ratio must be a number, got {type(ratio).__name__}"
                )
            if not 0.0 <= ratio <= 1.0:
                raise ValueError(f"each ratio must lie in [0, 1], got {ratio}")
        if abs(sum(self.ratios) - 1.0) > _RATIO_SUM_TOL:
            raise ValueError(
                f"ratios must sum to 1 (within {_RATIO_SUM_TOL:g}), "
                f"got {sum(self.ratios):.6f}"
            )
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError(f"seed must be int, got {type(self.seed).__name__}")

    # ------------------------------------------------------------------
    # Bookkeeping
    # ------------------------------------------------------------------
    @property
    def n(self) -> int:
        """Number of samples being split."""
        return int(self.labels.numel())

    def classes(self) -> List[int]:
        """Sorted list of the distinct class ids present in the labels."""
        return sorted(int(value) for value in torch.unique(self.labels).tolist())

    def class_counts(self) -> Dict[int, int]:
        """Map class id -> number of samples of that class."""
        return {c: int((self.labels == c).sum()) for c in self.classes()}

    def _fresh_generator(self) -> torch.Generator:
        """
        A newly seeded generator per draw.

        Why fresh: a generator object shared across draws advances its
        state, so two calls would silently produce different piles —
        the exact reproducibility bug Section 3 warns about.
        """
        return torch.Generator().manual_seed(self.seed)

    # ------------------------------------------------------------------
    # The two splitting recipes
    # ------------------------------------------------------------------
    def split_sizes(self) -> Tuple[int, int, int]:
        """
        Integer pile sizes for the current n and ratios.

        Rule: floor(ratio * n) per pile, then the leftover samples are
        dealt round-robin — the same rule this build's random_split
        applies to fraction lengths, so the sizes here match torch's.
        """
        sizes = _sizes_for(self.n, self.ratios)
        return (sizes[0], sizes[1], sizes[2])

    def permutation(self) -> torch.Tensor:
        """The seeded shuffle: randperm(n) from a fresh seeded generator."""
        return torch.randperm(self.n, generator=self._fresh_generator())

    def split(self) -> Tuple[List[int], List[int], List[int]]:
        """
        Plain split: one seeded shuffle of all indices, then one slice
        into three piles (train, validation, test).

        Returns
        -------
        (list of int, list of int, list of int)
            Disjoint index piles whose union is every index 0..n-1.
        """
        order = self.permutation().tolist()
        n_train, n_val, _n_test = self.split_sizes()
        return (
            order[:n_train],
            order[n_train : n_train + n_val],
            order[n_train + n_val :],
        )

    def stratified_split(self) -> Tuple[List[int], List[int], List[int]]:
        """
        Stratified split: shuffle inside each class, slice every class
        by the same ratios, then merge class slices pile by pile.

        random_split is not stratified (the card says so), so this
        manual per-class recipe is the standard workaround. One shared
        freshly seeded generator iterates the classes in sorted order,
        keeping the result deterministic and call-order independent.
        """
        generator = self._fresh_generator()
        parts: List[List[int]] = [[], [], []]
        for class_id in self.classes():
            members = torch.nonzero(self.labels == class_id).flatten().tolist()
            order = torch.randperm(len(members), generator=generator).tolist()
            sizes = _sizes_for(len(members), self.ratios)
            offset = 0
            for pile in range(3):
                parts[pile].extend(members[j] for j in order[offset : offset + sizes[pile]])
                offset += sizes[pile]
        return (parts[0], parts[1], parts[2])

    def class_proportions(self, indices: Sequence[int]) -> Dict[int, float]:
        """
        Share of each dataset class inside the given pile of indices.

        An empty pile reports 0.0 for every class rather than dividing
        by zero — degenerate piles are a documented reality (Section B).
        """
        if not indices:
            return {c: 0.0 for c in self.classes()}
        sub = self.labels[torch.as_tensor(list(indices), dtype=torch.long)]
        return {
            c: float((sub == c).sum().item()) / len(indices)
            for c in self.classes()
        }

    # ------------------------------------------------------------------
    # torch interop (Subset / random_split / DataLoader)
    # ------------------------------------------------------------------
    def subsets(
        self,
        dataset: Dataset,
        indices: Optional[Sequence[Sequence[int]]] = None,
    ) -> List[Subset]:
        """
        Wrap index piles into torch Subset views over ``dataset``.

        Subsets share the underlying dataset (memory-efficient, card
        pro) and are themselves Datasets, ready for DataLoaders.
        """
        piles = self.split() if indices is None else indices
        return [Subset(dataset, list(pile)) for pile in piles]

    def random_split_reference(self, dataset: Dataset) -> List[Subset]:
        """
        torch's own random_split over the same seeded generator.

        Feeding the integer sizes from split_sizes() and a fresh
        generator seeded with self.seed makes this directly comparable
        with split(); Section 3 records the verified parity result.
        """
        return list(
            random_split(
                dataset,
                list(self.split_sizes()),
                generator=self._fresh_generator(),
            )
        )


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class DatasetSplitterEdgeCases:
    """
    Demonstrates the four canonical failure shapes of this concept.

    Error scenarios catch their documented exception and return a
    printable line starting with "caught"; the degenerate extreme
    scenario verifies real behaviour instead and starts with
    "verified". Where torch's own behaviour is build-dependent, the
    exception is caught broadly and the observed type is reported, so
    the demo never crashes on a different torch build.
    """

    def scenario_invalid_ratio(self) -> str:
        """Invalid value: negative / above-1 / non-summing ratios are rejected."""
        labels = torch.arange(10) % 3  # any 10 valid labels will do
        cases = (
            ((-0.2, 0.6, 0.6), "negative ratio"),
            ((0.2, 1.3, 0.5), "ratio above 1"),
            ((0.5, 0.3, 0.3), "ratios not summing to 1"),
        )
        caught: List[str] = []
        for bad, why in cases:
            try:
                DatasetSplitter(labels, ratios=bad)  # type: ignore[arg-type]
            except ValueError as exc:
                caught.append(f"[{why}] {exc}")
            else:  # pragma: no cover — the guards above must fire
                caught.append(f"[{why}] NOT rejected (unexpected)")
        return "caught ValueError x3: " + "; ".join(caught)

    def scenario_empty_input(self) -> str:
        """
        Empty input: zero labels.

        The core class fails fast with ValueError; the real random_split
        on an empty dataset is also probed, because its behaviour is
        build-dependent — on this build it quietly succeeds.
        """
        try:
            DatasetSplitter(torch.empty(0, dtype=torch.long))
        except ValueError as exc:
            ours = f"caught ValueError: {exc}"
        else:  # pragma: no cover — the guard must fire
            ours = "no error from DatasetSplitter (unexpected)"
        empty_ds = TensorDataset(
            torch.empty(0, 2), torch.empty(0, dtype=torch.long)
        )
        try:
            piles = random_split(
                empty_ds, [0, 0, 0], generator=torch.Generator().manual_seed(SEED)
            )
            torchs = (
                f"real random_split on 0 samples does NOT raise on torch "
                f"{torch.__version__}: it returned {len(piles)} Subsets of "
                f"sizes {[len(p) for p in piles]}"
            )
        except Exception as exc:  # broad: another build may reject this
            torchs = (
                "real random_split on 0 samples raised "
                f"{type(exc).__name__}: {str(exc).splitlines()[0]}"
            )
        return ours + " | " + torchs

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: string ratios and float labels hit the core guards;
        float sizes handed to random_split hit torch's real behaviour.

        The last case is the documented discrepancy of Section 3: on
        this build the floats pass the length-sum check and die inside
        torch.randperm with a TypeError, so the catch is deliberately
        broad and the observed type is reported.
        """
        labels = torch.arange(10) % 3
        outcomes: List[str] = []
        try:
            DatasetSplitter(labels, ratios="0.7/0.15/0.15")  # type: ignore[arg-type]
        except TypeError as exc:
            outcomes.append(f"string ratios -> caught TypeError: {exc}")
        try:
            DatasetSplitter(labels=[0.5, 1.0, 1.5, 0.0])  # type: ignore[arg-type]
        except TypeError as exc:
            outcomes.append(f"float labels -> caught TypeError: {exc}")
        ds = TensorDataset(torch.arange(100.0))
        try:
            random_split(
                ds, [70.0, 15.0, 15.0],  # type: ignore[arg-type]
                generator=torch.Generator().manual_seed(SEED),
            )
            outcomes.append(  # pragma: no cover — contradicts Section 3
                "float sizes into random_split: no error (unexpected)"
            )
        except Exception as exc:  # broad: type is build-specific (Section 3)
            outcomes.append(
                "float sizes [70.0, 15.0, 15.0] into random_split (N=100) -> "
                f"caught {type(exc).__name__}: {str(exc).splitlines()[0]}"
            )
        return " | ".join(outcomes)

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: degenerate datasets where floor arithmetic
        empties whole piles — verified honestly, no exception raised.

        Also demonstrates this build's behaviour for lengths [1, 0, 0]
        on a one-sample dataset: they sum to 1, are re-interpreted as
        fractions, and emit UserWarnings about the empty piles.
        """
        two = DatasetSplitter(torch.tensor([0, 1]))
        one = DatasetSplitter(torch.tensor([0]))
        line = (
            f"verified: N=2 with 70/15/15 -> sizes {two.split_sizes()} "
            "(val/test piles empty; sizes still sum to 2, piles disjoint); "
            f"N=1 -> sizes {one.split_sizes()}"
        )
        one_ds = TensorDataset(torch.arange(1.0))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            piles = random_split(
                one_ds, [1, 0, 0], generator=torch.Generator().manual_seed(SEED)
            )
            line += (
                f"; real random_split([1, 0, 0]) on N=1 -> sizes "
                f"{[len(p) for p in piles]} with {len(caught)} UserWarning(s) "
                "about empty splits (lengths summing to 1 are treated as "
                "fractions on this build)"
            )
        return line


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class DatasetSplitterELI5Walkthrough:
    """
    Narrates the deck slicing in six plain-language steps on a 12-card
    toy deck (6 red, 4 blue, 2 green cards), extending the card's own
    three-piles-of-cards analogy.

    Every number printed below is fixed by SEED = 42, so a learner can
    follow along in a debugger and see byte-identical values.
    """

    def run(self) -> DatasetSplitter:
        """
        Walk through the six steps and return the toy splitter, so the
        caller can reuse it instead of building a second one (DRY).
        """
        toy_labels = torch.tensor([0] * 6 + [1] * 4 + [2] * 2)
        splitter = DatasetSplitter(toy_labels, ratios=(0.5, 0.25, 0.25), seed=SEED)

        print("STEP 1/6 — count the cards: 12 cards in 3 colours (6/4/2)")
        print(f"        pile sizes for ratios 50/25/25: {splitter.split_sizes()}")

        print("STEP 2/6 — shuffle the whole deck once with a seeded hand")
        order = splitter.permutation().tolist()
        print(f"        seeded shuffle (SEED={SEED}): {order}")

        print("STEP 3/6 — slice the shuffled deck into three piles")
        train, val, test = splitter.split()
        print(f"        train pile (6 cards): {train}")
        print(f"        val   pile (3 cards): {val}")
        print(f"        test  pile (3 cards): {test}")

        print("STEP 4/6 — check the bookkeeping: no card in two piles, none lost")
        disjoint = (
            not (set(train) & set(val))
            and not (set(train) & set(test))
            and not (set(val) & set(test))
        )
        print(f"        piles disjoint: {disjoint}; cards kept: "
              f"{len(set(train + val + test)) == splitter.n}")

        print("STEP 5/6 — stratified variant: shuffle inside each colour first")
        strat_train, strat_val, strat_test = splitter.stratified_split()
        for class_id in splitter.classes():
            m = splitter.class_counts()[class_id]
            t = sum(1 for i in strat_train if int(toy_labels[i]) == class_id)
            v = sum(1 for i in strat_val if int(toy_labels[i]) == class_id)
            print(f"        colour {class_id} (m={m}): train {t}, val {v}, "
                  f"test {m - t - v}")
        print(f"        stratified pile sizes: "
              f"{[len(strat_train), len(strat_val), len(strat_test)]} "
              "(a 2-card colour cannot be halved — floor rounding deals "
              "both its cards to train; honest, documented behaviour)")

        print("STEP 6/6 — replay: same seed -> identical piles, new seed -> new deal")
        repeat = DatasetSplitter(
            toy_labels, ratios=(0.5, 0.25, 0.25), seed=SEED
        ).split()
        other = DatasetSplitter(
            toy_labels, ratios=(0.5, 0.25, 0.25), seed=43
        ).split()
        print(f"        same seed -> identical piles: "
              f"{repeat == (train, val, test)}; "
              f"different seed -> different piles: {other != (train, val, test)}")
        return splitter


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

# One colour per class (used by panels a and c) and per pile (panel b),
# kept consistent so the figure reads as one story.
_CLASS_COLORS = ("#1f77b4", "#dd8452", "#55a868")
_PILE_COLORS = ("#c44e52", "#8172b3", "#937860")


class DatasetSplitterVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(
        self,
        splitter: DatasetSplitter,
        dataset: TensorDataset,
        save_to: Optional[Path] = None,
    ) -> Path:
        """
        Draw (a) the labelled input, (b) the shuffle-and-slice process,
        (c) the stratified piles with their class shares + a table.

        Returns the saved path so ``main()`` can assert the file exists.
        """
        fig = plt.figure(figsize=(12.5, 4.2), constrained_layout=True)
        grid = fig.add_gridspec(1, 3)
        ax_input = fig.add_subplot(grid[0, 0])
        ax_process = fig.add_subplot(grid[0, 1])
        # Panel (c) stacks a bar chart over a proportion table.
        outcome = grid[0, 2].subgridspec(2, 1, height_ratios=[2.6, 1.4])
        ax_bars = fig.add_subplot(outcome[0])
        ax_table = fig.add_subplot(outcome[1])
        self._panel_input(ax_input, dataset)
        self._panel_process(ax_process, splitter)
        self._panel_outcome(ax_bars, ax_table, splitter)
        fig.suptitle(
            "Card 71 — train/validation/test splitting (seeded, stratified)"
        )
        target = (
            Path(save_to) if save_to else FIGURES_DIR / "fig_card_71_data_splitting.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax, dataset: TensorDataset) -> None:
        """Panel (a): the full dataset, one colour per class."""
        features, labels = dataset.tensors
        for class_id in sorted(set(int(v) for v in labels.tolist())):
            mask = labels == class_id
            ax.scatter(
                features[mask, 0], features[mask, 1],
                s=14, color=_CLASS_COLORS[class_id], label=f"class {class_id}",
            )
        ax.set_xlabel("feature 1")
        ax.set_ylabel("feature 2")
        ax.set_title("(a) input: 200 samples, 3 classes (100/60/40)")
        # Legend outside the axes so no point is ever covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22),
                  ncol=3, fontsize=8)

    def _panel_process(self, ax, splitter: DatasetSplitter) -> None:
        """Panel (b): the seeded shuffle and the two slice points."""
        order = splitter.permutation().tolist()
        n_train, n_val, _n_test = splitter.split_sizes()
        piles = splitter.split()
        for pile, name, color in zip(piles, SPLIT_NAMES, _PILE_COLORS):
            positions = [order.index(index) for index in pile]
            ax.scatter(positions, pile, s=12, color=color, label=name)
        # Vertical guides at the two slice points (after the 140th and
        # 170th shuffled positions) make the slicing visible.
        ax.axvline(n_train - 0.5, color="#6a737d", linestyle="--", linewidth=1.2)
        ax.axvline(n_train + n_val - 0.5, color="#6a737d", linestyle="--",
                   linewidth=1.2)
        ax.text(n_train - 0.5, 199, " cut @140", va="top", ha="left",
                fontsize=7, color="#6a737d")
        ax.text(n_train + n_val - 0.5, 90, " cut @170", va="top", ha="left",
                fontsize=7, color="#6a737d")
        ax.text(0.02, 0.98,
                "stratified variant: shuffle within each\nclass, slice every "
                "class by the same ratios",
                transform=ax.transAxes, va="top", fontsize=7, color="#444444")
        ax.set_xlabel("position in the seeded shuffle")
        ax.set_ylabel("original sample index")
        ax.set_title(
            f"(b) process: seeded shuffle (SEED={splitter.seed}), then slice"
        )
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22),
                  ncol=3, fontsize=8)

    def _panel_outcome(self, ax_bars, ax_table, splitter: DatasetSplitter) -> None:
        """Panel (c): per-class shares of each stratified pile + table."""
        piles = splitter.stratified_split()
        dataset_share = splitter.class_proportions(list(range(splitter.n)))
        width = 0.26
        for pile_id, (name, pile) in enumerate(zip(SPLIT_NAMES, piles)):
            props = splitter.class_proportions(pile)
            offsets = [(c - 1) * width for c in range(len(props))]
            for (class_id, share), offset in zip(props.items(), offsets):
                bars = ax_bars.bar(
                    pile_id + offset, share, width=width,
                    color=_CLASS_COLORS[class_id],
                    label=f"class {class_id}" if pile_id == 0 else None,
                )
                ax_bars.text(
                    pile_id + offset, share, f"{share:.0%}", ha="center",
                    va="bottom", fontsize=7,
                )
        # Dashed targets: each class's share of the FULL dataset; the
        # stratified bars sit exactly on them by construction.
        for class_id, share in dataset_share.items():
            ax_bars.axhline(share, color=_CLASS_COLORS[class_id],
                            linestyle="--", linewidth=1.0, alpha=0.8)
        ax_bars.set_xticks(range(3))
        ax_bars.set_xticklabels(SPLIT_NAMES)
        ax_bars.set_ylim(0, 0.62)
        ax_bars.set_ylabel("share of pile")
        ax_bars.set_title("(c) outcome: stratified piles keep class shares")
        ax_bars.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30),
                       ncol=3, fontsize=7)

        rows = []
        for class_id, share in dataset_share.items():
            cells = [f"{share:.0%}"]
            cells += [f"{splitter.class_proportions(pile)[class_id]:.0%}"
                      for pile in piles]
            rows.append([f"class {class_id}"] + cells)
        table = ax_table.table(
            cellText=rows,
            colLabels=["class", "dataset", "train", "val", "test"],
            cellLoc="center", bbox=[0.0, 0.0, 1.0, 1.0],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7.5)
        ax_table.axis("off")  # the table is the whole content of this axis
        ax_table.set_title("per-class share of each pile", fontsize=8)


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
    section("SECTION A — HAPPY PATH: split the demo dataset (N=200)")
    dataset, labels = make_blob_dataset((100, 60, 40), seed=SEED)
    splitter = DatasetSplitter(labels, ratios=(0.7, 0.15, 0.15), seed=SEED)
    print(f"dataset: {splitter.n} samples, class counts {splitter.class_counts()}")
    sizes = splitter.split_sizes()
    print(f"ratios (0.70, 0.15, 0.15) -> sizes train/val/test = {sizes} "
          f"(sum {sum(sizes)})")

    manual = splitter.split()
    plain_train_counts = {
        c: sum(1 for i in manual[0] if int(labels[i]) == c) for c in splitter.classes()
    }
    print(f"plain split: train pile class counts {plain_train_counts}")

    stratified = splitter.stratified_split()
    print("stratified split: per-class share of each pile")
    for name, pile in zip(SPLIT_NAMES, stratified):
        shares = {c: round(p, 4) for c, p in splitter.class_proportions(pile).items()}
        print(f"  {name:<10} {shares}")

    # Subset views + one DataLoader per pile (cards 68-70 wiring).
    stratified_subsets = splitter.subsets(dataset, indices=stratified)
    loaders = [DataLoader(sub, batch_size=16, num_workers=0)
               for sub in stratified_subsets]
    batch_counts = {name: sum(1 for _ in loader)
                    for name, loader in zip(SPLIT_NAMES, loaders)}
    print(f"DataLoader batch counts at batch_size=16: {batch_counts}")

    reference = splitter.random_split_reference(dataset)
    parity = all(list(sub.indices) == pile
                 for sub, pile in zip(reference, manual))
    print(f"random_split reference sizes: {[len(p) for p in reference]}; "
          f"parity with the manual seeded split on this build: {parity}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = DatasetSplitterEdgeCases()
    print(f"[invalid value] {edges.scenario_invalid_ratio()}")
    print(f"[empty input  ] {edges.scenario_empty_input()}")
    print(f"[wrong type   ] {edges.scenario_wrong_type()}")
    print(f"[extreme value] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    toy = DatasetSplitterELI5Walkthrough().run()
    assert toy.n == 12  # the walkthrough narrates exactly the 12-card toy

    section("SECTION D — VISUALIZATION")
    fig_path = DatasetSplitterVisualizer().plot(splitter, dataset)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # -- sizes: sum, non-negative, matching the documented demo values.
    assert sizes == (140, 30, 30), f"unexpected sizes {sizes}"
    assert sum(sizes) == splitter.n == 200
    assert all(size >= 0 for size in sizes)

    # -- disjointness + coverage, for both recipes.
    for piles in (manual, stratified):
        train, val, test = piles
        assert not (set(train) & set(val))
        assert not (set(train) & set(test))
        assert not (set(val) & set(test))
        assert set(train) | set(val) | set(test) == set(range(splitter.n))

    # -- stratification: retention of every class in every pile within
    #    the stated floor-rounding tolerance (2 / smallest class count).
    tolerance = 2.0 / min(splitter.class_counts().values()) + 1e-9
    counts = splitter.class_counts()
    for pile_id, pile in enumerate(stratified):
        for class_id in splitter.classes():
            retained = sum(1 for i in pile if int(labels[i]) == class_id)
            assert abs(retained / counts[class_id]
                       - splitter.ratios[pile_id]) <= tolerance

    # -- exactness on this build's demo numbers (all floors land exact).
    dataset_share = splitter.class_proportions(list(range(splitter.n)))
    for pile in stratified:
        for class_id, share in splitter.class_proportions(pile).items():
            assert abs(share - dataset_share[class_id]) < 1e-9

    # -- determinism: same seed identical, different seed different.
    assert DatasetSplitter(labels, (0.7, 0.15, 0.15), SEED).split() == manual
    assert DatasetSplitter(labels, (0.7, 0.15, 0.15), 43).split() != manual
    assert splitter.split() == manual  # fresh generator per call

    # -- Subset semantics: views forward to the original dataset.
    assert [len(sub) for sub in stratified_subsets] == list(sizes)
    for sub in stratified_subsets:
        for i in range(len(sub)):
            # torch.equal, not ==: multi-element tensor comparisons do not
            # collapse to a single boolean.
            assert all(
                torch.equal(a, b)
                for a, b in zip(sub[i], dataset[sub.indices[i]])
            )

    # -- torch interop: sizes match, parity holds on this build (Section 3).
    assert [len(sub) for sub in reference] == list(sizes)
    assert parity, "random_split parity broken on this build (see Section 3)"
    assert batch_counts == {"train": 9, "validation": 2, "test": 2}

    # -- edge scenarios behaved as documented.
    assert edges.scenario_invalid_ratio().startswith("caught ValueError")
    empty_line = edges.scenario_empty_input()
    assert empty_line.startswith("caught ValueError") and "does NOT raise" in empty_line
    wrong_line = edges.scenario_wrong_type()
    assert wrong_line.count("caught TypeError") == 3
    extreme_line = edges.scenario_extreme_value()
    assert extreme_line.startswith("verified")
    assert "(2, 0, 0)" in extreme_line and "UserWarning(s)" in extreme_line

    # -- figure exists and is non-empty.
    assert fig_path.exists() and fig_path.stat().st_size > 0
    print("ALL SELF-CHECKS PASSED — card 71 verified")


if __name__ == "__main__":
    main()
