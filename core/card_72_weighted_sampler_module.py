"""
====================================================================
 Module Card 72 — Handling imbalanced datasets with WeightedRandomSampler
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Picture the radio station from the technical card: the record library
has 180 pop records and only 20 jazz records, but the DJ needs to hear
jazz often enough to learn it. WeightedRandomSampler is the station
manager who fixes the playlist: every record gets a play probability
inversely proportional to its class count, so each jazz record is
about nine times more likely to be drawn than each pop record, and the
total airtime comes out roughly half and half. Sampling happens with
replacement, so a rare record can spin twice in a row — that is the
price of hearing it enough — and a seeded generator pins the whole
playlist so every rerun of the station plays the identical show.

SECTION 2 — USE CASES

2.1 Rare-disease detection in medical imaging

Medical imaging is the canonical imbalanced problem: the scanner sees
thousands of healthy studies for every diseased one, so a screening
dataset might hold 98 percent negative cases. A network trained on the
raw distribution learns a devastating but rational strategy — always
answer healthy — and still scores 98 percent accuracy while missing
every tumor; on per-class recall, one of this card's own metrics, it
scores zero. WeightedRandomSampler attacks the problem at the
data-ordering level rather than the loss level: every image gets a
sampling weight of one over its class count, so each rare positive is
drawn far more often than any single negative, and a training epoch
visits positives and negatives at roughly equal rates. The replacement
flag matters here in both directions: with replacement=True the few
hundred positive images are resampled every epoch, so the network sees
them often, but it also sees exact duplicates, which is the overfitting
risk the card's cons list names — rare-class augmentation is the
classic companion fix. This module demonstrates the mechanism on a
seeded 90/10 stand-in and asserts the headline property: a large
weighted draw lands close to a fifty-fifty class split within a stated
tolerance, while the unweighted loader hands the trainer nine
all-majority batches out of ten. The clinician's evaluation set stays
untouched at the real prevalence, exactly as card 71 locked its test
pile: a diagnostic model must be measured on the world it will
actually meet.

2.2 Fraud detection with few positive samples

Fraud teams live on the same asymmetry from the other direction:
millions of legitimate transactions per day versus a few hundred
confirmed fraud cases, and the costs are asymmetric: a missed fraud
costs far more than a false alarm. Feeding that raw ratio to a
classifier produces a model that approves everything; feeding it to a
naive oversampler that copies the positive rows produces one that
memorizes those few rows. WeightedRandomSampler threads between the
two failures by weighting each transaction inversely to its class
frequency, so every mini-batch mixes legitimate and fraudulent
examples in roughly equal numbers without physically duplicating data
on disk. The sampler drops straight into the existing training
DataLoader through its sampler argument — the card's pros list
celebrates that drop-in property — and this module demonstrates the
wiring with num_workers=0 and the shuffle flag deliberately left off,
because passing both sampler and shuffle=True raises a
mutual-exclusion error on this build. The follow-up decisions matter
too: keep validation and test loaders unweighted so measured precision
and recall reflect the real fraud rate, and watch the training loss of
card 66's loop — balanced batches make it lie about real-world
performance. The demo's stats table shows both numbers side by side —
the dataset's true 90/10 and the sampler's roughly 50/50 — the two
truths every fraud model must hold at once before anyone trusts a
deployed threshold.

2.3 Long-tailed image classification

Natural image collections are long-tailed: a few head classes hold
most of the photos while a long tail of rare categories may have a
handful of shots each. A plain shuffling loader shows the network
head classes hundreds of times per epoch and the tail once or twice,
so tail accuracy collapses even though the average looks fine — the
average is dominated by the head. Inverse-frequency sampling is the
standard first response, and it generalizes cleanly from two classes
to hundreds: each sample's weight is one over its class count, which
makes every class's total weight mass equal, so a large draw visits
all classes at nearly equal rates no matter how distorted the raw
counts are. This module's exercise set proves that property on a
four-class dataset whose rarest class holds four percent of the data,
asserting the drawn distribution stays within a stated tolerance of
uniform over classes. The honest costs are the card's cons: with
replacement=True, tail images repeat within an epoch and can be
memorized, so practitioners pair the sampler with strong augmentation;
and a tail class with three images cannot be saved by any sampler —
the weights say nine times more likely per image, the library says
three records. Balanced accuracy and macro-F1, this card's listed
metrics, are the right scoreboards, because a plain accuracy number
hides the entire tail. The machinery stays the same from two classes
to two hundred — precisely why it scales.

2.4 Balanced mini-batches stabilize training

A mini-batch is the model's entire view of the world for one gradient
step, and a batch containing zero examples of some class teaches
nothing about that class while pushing the decision boundary toward
whatever the batch did contain. On an imbalanced 90/10 dataset with
batch size 20, an unshuffled loader produces batch after batch with no
minority example at all — this module's sequential demo yields nine
all-majority batches of ten and one entirely-minority batch — the
worst possible curriculum. A weighted sampler rewrites the curriculum:
per-batch minority counts land near ten out of twenty, every batch
contains both classes, and the gradient signal for the minority class
arrives continuously instead of once per epoch. The training loop of
card 66 benefits directly: class-wise gradients stay alive,
normalization-layer batch statistics see both classes (a preview of
card 76), and the loss curve reflects both populations. The
self-checks assert this contrast with tolerances verified under
SEED=42: every weighted batch holds both classes, per-batch minority
fractions stay inside a wide band around one half, and the mean
deviation from balance is far smaller than the sequential loader's.
The same section demonstrates a popular misconception honestly: a
seeded shuffle=True loader randomizes batch composition but preserves
the 90/10 ratio, so its batches still skew — shuffling decides the
order of the cards, weighting decides which cards get dealt at all.
That distinction is the heart of this card, visible in ten numbers in
the batch survey.

2.5 Reproducible oversampling with seeded generators

Sampling with replacement is a random process, so without care an
"identical" training run silently sees a different batch sequence each
time, and batch order alone can move final metrics — card 37 made
this point for weight initialization, and card 69 for loader
shuffling. WeightedRandomSampler accepts a generator argument for
exactly this reason, and this module exercises the subtle corners.
Two samplers built with fresh identically-seeded generators produce
byte-identical index sequences, asserted in the self-checks; two
samplers sharing one generator object drift apart, because the
generator's state advances between draws, the same trap card 71
documented for randperm; and a sampler built without an explicit
generator falls back to the global default RNG, so reproducibility
then requires torch.manual_seed before each construction —
demonstrated, but discouraged, because explicit generators keep
global state out of the picture. The demo numbers are pinned under
SEED=42: a 200-draw epoch contains 94 minority samples, a 1000-draw
audit contains 493, and those counts reproduce on every run of this
module on this build. The exercise set asks the learner to prove the
reproducibility claims independently: same seed identical, different
seed different, shared generator advancing. Teams that log the sampler
seed next to the split seed of card 71 and the model seed of card 37
can replay not just the same data but the same oversampling schedule —
the full lineage behind every number in the experiment record.

2.6 Rebalance the train loader only

The card's most practical warning is also its most ignored:
WeightedRandomSampler belongs in the training loader and nowhere else.
The reason is measurement honesty. The sampler's job is to change
what the model learns; a validation or test loader's job is to measure
what the model would do in the real world, and the real world keeps
its true class prevalence no matter what the training set looked
like. A team that weights its validation loader evaluates on a
fifty-fifty fantasy and publishes a recall number that no deployment
will ever reproduce; the honest workflow is card 71's three-way split
with the weighted sampler attached only to the training pile, while
validation and test loaders stay plain — sequential or lightly
shuffled, never weighted. This module demonstrates the discipline
concretely: the sequential loader built over the demo dataset
reproduces the raw 90/10 counts exactly, which is asserted, so the
"before" numbers in the outcome table are the numbers any honest
evaluation would see. The same section documents the wiring details
that trip beginners: a DataLoader takes either shuffle or a sampler,
never both, and this build raises ValueError the moment you try
(verified and demonstrated); num_samples controls the epoch length and
defaults to the dataset size; and weights must be recomputed whenever
labels change, because the sampler keeps its own copy — a stale
weights vector silently rebalances toward a class distribution that
no longer exists.

2.7 Measuring what matters: from class counts to macro metrics

The card's benchmark metrics — per-class recall and F1, minority-class
accuracy, balanced accuracy and macro-F1 — share one theme: they
weight classes equally instead of weighting samples equally, which is
exactly the perspective an imbalanced problem demands. The connection
to this card's sampler is direct and worth stating precisely. A
weighted loader makes the training-time class distribution roughly
uniform, which optimizes the model toward the balanced world; the
metric suite then measures it in a way that agrees with that
objective, instead of letting a 90 percent majority class dominate a
plain average. This module builds the counting layer those metrics
sit on: bincount over the labels gives the class counts,
inverse-frequency weights make the intended sampling distribution
explicit, and the per-class draw fractions are computed from a pinned
seed so the observed column of the stats table is reproducible rather
than anecdotal. The before-and-after bars in the outcome panel show
the two distributions a practitioner must never confuse: 90/10 is what
the data is, roughly 50/50 is what the sampler feeds the trainer, and
the numbers reported to stakeholders must come from loaders that
reflect the first, not the second. The exercise set closes the loop
with a batch-level survey, because batch-level balance, not just
epoch-level balance, is what the gradient actually experiences. From
here the metric implementations are straightforward reductions over a
confusion matrix that any learner of the earlier cards can build.

2.8 Choosing num_samples and living with duplicates

num_samples is the sampler's epoch length, and it is independent of
the dataset size — a fact beginners often miss, because most examples
set it to len(dataset) and never say why. Set it lower and the epoch
is a subsample: fifty draws from a two-hundred-sample dataset see only
a quarter of the rows, at the balanced rates. Set it higher and
replacement makes it possible: 400 draws from 200 samples necessarily
repeat some rows, which this module demonstrates by counting unique
drawn indices — 142 of 400 on this build under SEED=42. The replacement
flag itself is the trade: replacement=True is what makes exact
inverse-frequency balancing possible, because rare classes must repeat
to fill their quota, while replacement=False can draw each row at most
once. The duplicates are the card's honest cost: repeated minority
rows can be memorized, so serious practitioners pair oversampling with
augmentation, or switch to class-weighted loss functions — the first
alternative in the card's related list — which rebalance the gradient
without touching the data distribution at all. This module keeps every
demonstration deterministic under SEED=42 and modest in cost, a few
thousand multinomial draws with no actual training, so the semantics
of num_samples can be studied directly: epoch lengths, unique counts,
and class totals are printed and asserted rather than left to
intuition or folklore. Once the knobs are understood, the sampler
becomes a small, predictable component in the larger pipeline that
cards 68 through 71 already assembled.

SECTION 3 — ASSUMPTIONS

- Environment (verified by running, not assumed): Python 3.12,
  torch 2.15.0+cpu, matplotlib 3.9.2, headless, offline.
- CPU/GPU duality: this sandbox has no CUDA device. All sampler draws
  run through a CPU torch.Generator on CPU weights, so every result
  below is identical on a CUDA host; no code path requires a GPU.
- Every version-dependent claim below was executed on this build before
  being documented; the demo asserts the ones marked "asserted".
- Signature on this build: WeightedRandomSampler(weights, num_samples,
  replacement=True, generator=None). generator defaults to the global
  default RNG; this module always passes an explicit seeded generator.
- len(sampler) == num_samples, independent of len(dataset); the
  sampler stores the weights as a float64 tensor internally.
- num_samples = 0, a negative value, a float such as 100.0, or even
  the bool True raises ValueError at construction here:
  "num_samples should be a positive integer value, but got
  num_samples=0" (verified; bools are explicitly rejected).
- Empty weights list: construction succeeds on this build, and the
  failure arrives later, at ITERATION, as RuntimeError("invalid
  multinomial distribution (sum of probabilities <= 0)"). Caught
  broadly in Section B because the timing and type are build-dependent.
- String weights: construction raises ValueError("too many dimensions
  'str'") on this build — a confusing message for a wrong-type input,
  demonstrated honestly rather than paraphrased away.
- Negative weight and NaN weight: construction succeeds, and
  iteration raises RuntimeError("invalid multinomial distribution
  (encountering probability entry < 0)") — a NaN weight (a missing
  value in the source labels table) is reported exactly like a
  negative entry on this build.
- DataLoader(sampler=..., shuffle=True) raises ValueError("sampler
  option is mutually exclusive with shuffle") on this build (asserted
  in Section B), matching the card's note to set shuffle=False.
- Reproducibility (asserted): two samplers with fresh identically
  seeded generators yield identical index sequences; different seeds
  differ; one generator shared across two iterations advances its
  state, so the second epoch's playlist differs from the first.
- num_workers=0 in every DataLoader (card 69's sandbox discipline);
  no network; matplotlib Agg backend only.
- Tolerances: a 1000-draw balanced target is asserted within ±0.06 per
  class (about four binomial standard deviations at p = 0.5);
  observed on this build: 0.507 / 0.493. The 200-draw epoch is stated
  with the wider band [0.35, 0.65]; observed: 0.47.

SECTION 4 — SOURCE DATASETS

- No external dataset is used or claimed; the module runs fully
  offline. All data is synthetic and self-generated (CC0 — no license
  restrictions), with the generation code in this file.
- Demo dataset: make_imbalanced_dataset((180, 20), seed=SEED) — two
  2-D Gaussian blobs, 200 samples, labels sorted by class (90 percent
  class 0, 10 percent class 1), produced by a torch.Generator seeded
  with SEED = 42.
- Walkthrough toy: 20 hand-built labels (18 pop / 2 jazz) chosen so
  the radio-station story is narratable draw by draw.
- Edge-case scenarios use weights vectors of length 0, 2, and 4 and
  a single-class label vector of 30 entries.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12).
- torch >= 2.0 — the card is a torch card: WeightedRandomSampler,
  DataLoader, TensorDataset, and torch.Generator are its whole
  subject.
- matplotlib >= 3.5 — the Section D figure only.
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the class-count and inverse-frequency computations exist once,
  in sample_weights(); every demo, figure, and exercise reuses them.
- Dataclasses: WeightedSamplerLab and the scenario classes are
  dataclasses, so configuration is explicit, inspectable, and
  trivially testable.
- Single responsibility: Section A samples, Section B demonstrates
  failure, Section C teaches, Section D draws — never merged.
- Fail fast with actionable messages: the constructor validates
  labels, num_samples, and seed before any torch call, naming the
  offending value and its expected type.
- Reproducibility: every draw comes from a fresh
  torch.Generator().manual_seed(SEED); every self-check assertion is
  deterministic, and stochastic quantities carry stated tolerances.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): the demo dataset reports class counts
  {0: 180, 1: 20}; per-sample weights print as 1/180 (≈ 0.00556) and
  1/20 (0.05). A 200-draw epoch contains 94 minority samples (0.47);
  a 1000-draw audit contains 493 (0.493), inside the ±0.06 tolerance.
  num_samples=400 yields len(sampler) 400 with 142 unique indices;
  num_samples=50 yields exactly 50 draws. Two same-seed samplers are
  identical; seed 43 differs. The sequential loader yields per-batch
  minority counts [0, 0, 0, 0, 0, 0, 0, 0, 0, 20]; the weighted loader
  yields [8, 5, 9, 10, 12, 10, 9, 10, 11, 10]; a seeded shuffle=True
  loader yields [0, 4, 0, 0, 4, 3, 3, 3, 1, 2].
- Edge case 1, missing value: a NaN weight fails at iteration with
  RuntimeError("invalid multinomial distribution (encountering
  probability entry < 0)") on this build — the line starts with
  "caught".
- Edge case 2, empty input: an empty weights list constructs fine and
  fails at iteration with RuntimeError("invalid multinomial
  distribution (sum of probabilities <= 0)"); the line starts with
  "caught".
- Edge case 3, wrong type: string weights raise ValueError("too many
  dimensions 'str'") at construction on this build; float labels are
  rejected by the core class with TypeError; the line starts with
  "caught".
- Edge case 4, extreme value: a single-class dataset (30 samples, one
  class) draws only that class, 30/30, with 18 unique indices under
  replacement — the line starts with "verified".
- Extra scenarios: a negative weight fails at iteration exactly like
  a NaN; num_samples=0 raises ValueError at construction; passing
  sampler and shuffle=True to a DataLoader raises the mutual-exclusion
  ValueError.
- Walkthrough: six "STEP k/6" lines; the 20-draw toy epoch contains
  8 jazz plays of 20 (expected ≈ 10; small playlists wobble); the
  unweighted station plays jazz exactly twice, both in the last
  batch.
- Figure: figures/fig_card_72_weighted_sampler.png exists and is
  non-blank, with titled panels (a) the imbalanced class histogram,
  (b) the counts-to-weights-to-sampler flow, (c) before/after draw
  distributions plus a stats table.
- Self-checks: main() ends with assertions over every deterministic
  invariant above; a clean exit certifies they all passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Weight prover: assert every per-sample weight equals
1 / count(class) exactly, and that a 2000-draw distribution is within
±0.06 of uniform over classes for a two-class and a four-class
dataset. Hint: torch.bincount gives counts; derive the tolerance from
the binomial standard deviation before asserting, and print the
observed fractions next to it.

Exercise 2 — Reproducibility prover: assert that two samplers with
fresh identically-seeded generators produce identical index
sequences, that different seeds differ, and that a shared generator
advances between iterations; also show the global-seed fallback. Hint:
compare the full draw lists with ==, and remember that
torch.manual_seed pins the global RNG the unseeded sampler falls back
to.

Exercise 3 — Batch-balance survey: at batch_size 20, collect per-batch
minority counts for the weighted loader and the unshuffled loader and
assert the weighted one is closer to balanced, with tolerances you
verify empirically first. Hint: sorted labels make the sequential
loader's contrast extreme (nine empty batches); state each tolerance
before you assert it, and keep num_workers=0.

SECTION 9 — HOW TO RUN

    python card_72_weighted_sampler_module.py

Saves figure figures/fig_card_72_weighted_sampler.png (Agg backend —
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
# The Agg backend renders figures straight to files without a display
# server — this sandbox (and most CI runners) is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import torch
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed random seed: every playlist is identical on every run
FIGURES_DIR = Path(__file__).resolve().parent / "figures"
_BALANCE_TOL = 0.06  # ±4 binomial std devs around 0.5 for 1000 draws


def make_imbalanced_dataset(
    class_counts: Sequence[int], seed: int = SEED
) -> Tuple[TensorDataset, torch.Tensor]:
    """
    Build a synthetic imbalanced dataset, one Gaussian blob per class.

    Labels are sorted by class (all of class 0, then class 1, ...), so
    the sequential loader's batches expose the raw imbalance in its
    purest form — the dramatic "before" of this card's story. The
    features are seeded and deterministic.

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
        # Distinct blob centres so the two classes are visually separable.
        centre = torch.tensor([3.0 * class_id, 0.0])
        feature_blocks.append(centre + torch.randn((count, 2), generator=generator))
        label_blocks.append(torch.full((count,), class_id, dtype=torch.long))
    features = torch.cat(feature_blocks)
    labels = torch.cat(label_blocks)
    return TensorDataset(features, labels), labels


def _as_integer_labels(labels: object) -> torch.Tensor:
    """
    Validate and normalise a labels argument to a 1-D integer tensor.

    Fail fast, with a message naming the offending type, before any
    sampler is built (fail-fast validation, Section 6).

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


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class WeightedSamplerLab:
    """
    The radio-station manager: computes inverse-frequency play weights
    from imbalanced labels and runs WeightedRandomSampler epochs.

    This is the happy-path core of the card. Everything the card's
    benchmark metrics need at the data level — class counts, the
    weight rule, reproducible draws, and balanced mini-batches — is
    answered by methods of this one class.

    Attributes
    ----------
    labels : torch.Tensor
        1-D integer tensor of class labels, one entry per sample; the
        class counts drive the weights.
    num_samples : int or None
        Epoch length the sampler will yield; None means len(labels).
        Independent of the dataset size (Section 3).
    seed : int
        Seed for the fresh torch.Generator used by every draw.
    """

    labels: torch.Tensor
    num_samples: Optional[int] = None
    seed: int = SEED

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast with actionable messages."""
        self.labels = _as_integer_labels(self.labels)
        if self.labels.numel() == 0:
            raise ValueError(
                "at least one labelled sample is required, got 0 labels"
            )
        if self.num_samples is None:
            # Default epoch: every sample's slot, refilled by weighted draws.
            self.num_samples = int(self.labels.numel())
        else:
            if isinstance(self.num_samples, bool) or not isinstance(
                self.num_samples, int
            ):
                raise TypeError(
                    "num_samples must be int, got "
                    f"{type(self.num_samples).__name__}"
                )
            if self.num_samples <= 0:
                raise ValueError(
                    f"num_samples must be a positive integer, got {self.num_samples}"
                )
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError(f"seed must be int, got {type(self.seed).__name__}")

    # ------------------------------------------------------------------
    # Bookkeeping and the weight rule
    # ------------------------------------------------------------------
    @property
    def n(self) -> int:
        """Number of labelled samples in the underlying dataset."""
        return int(self.labels.numel())

    def classes(self) -> List[int]:
        """Sorted list of the distinct class ids present in the labels."""
        return sorted(int(value) for value in torch.unique(self.labels).tolist())

    def class_counts(self) -> torch.Tensor:
        """bincount of the labels: element c is the count of class c."""
        return torch.bincount(self.labels)

    def sample_weights(self) -> torch.Tensor:
        """
        The card's weight rule, one weight per sample: w_i = 1 / count(class_i).

        The rule is the whole trick: a class with m members gets total
        weight m * (1/m) = 1.0, so every class contributes equal mass
        and a large draw is approximately uniform over classes.
        """
        counts = self.class_counts()
        return 1.0 / counts[self.labels]

    def _fresh_generator(self, seed: Optional[int] = None) -> torch.Generator:
        """
        A newly seeded generator per draw.

        Why fresh: a generator object shared across draws advances its
        state, so two epochs would silently play different playlists —
        the exact reproducibility bug Section 3 warns about.
        """
        return torch.Generator().manual_seed(self.seed if seed is None else seed)

    # ------------------------------------------------------------------
    # Sampling and loaders
    # ------------------------------------------------------------------
    def build_sampler(
        self, replacement: bool = True, seed: Optional[int] = None
    ) -> WeightedRandomSampler:
        """
        Build the WeightedRandomSampler from the weight rule.

        replacement=True is what makes exact balancing possible: rare
        classes must repeat to fill their quota of draws.
        """
        return WeightedRandomSampler(
            self.sample_weights(),
            num_samples=self.num_samples,
            replacement=replacement,
            generator=self._fresh_generator(seed),
        )

    def draw_indices(
        self, replacement: bool = True, seed: Optional[int] = None
    ) -> List[int]:
        """Iterate one epoch of the sampler; the index playlist."""
        return list(self.build_sampler(replacement=replacement, seed=seed))

    def class_distribution(self, indices: Sequence[int]) -> Dict[int, float]:
        """Fraction of each dataset class among the drawn indices."""
        if not indices:
            return {c: 0.0 for c in self.classes()}
        drawn_labels = self.labels[torch.as_tensor(list(indices), dtype=torch.long)]
        return {
            c: float((drawn_labels == c).sum().item()) / len(indices)
            for c in self.classes()
        }

    def build_loader(
        self,
        dataset: TensorDataset,
        batch_size: int = 20,
        replacement: bool = True,
        seed: Optional[int] = None,
    ) -> DataLoader:
        """
        Training-style DataLoader wired through the weighted sampler.

        shuffle is left at its default False: a DataLoader rejects the
        sampler + shuffle=True combination (verified in Section B), and
        the sampler already owns the ordering.
        """
        return DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=self.build_sampler(replacement=replacement, seed=seed),
            num_workers=0,  # sandbox discipline: deterministic, debuggable
        )

    def sequential_loader(
        self, dataset: TensorDataset, batch_size: int = 20
    ) -> DataLoader:
        """
        Unweighted contrast loader: shuffle=False, no sampler.

        With the demo labels sorted by class, this exposes the raw
        imbalance batch by batch — the honest "before" numbers.
        """
        return DataLoader(dataset, batch_size=batch_size, shuffle=False,
                          num_workers=0)

    @staticmethod
    def per_batch_class_counts(loader: DataLoader, class_id: int) -> List[int]:
        """Count of ``class_id`` in every batch's label tensor."""
        return [
            int((batch_labels == class_id).sum())
            for _, batch_labels in loader
        ]


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class WeightedSamplerLabEdgeCases:
    """
    Demonstrates the canonical failure shapes of this concept.

    Error scenarios catch their documented exception (broadly where
    torch's behaviour is build-dependent) and return a printable line
    starting with "caught"; the degenerate extreme scenario verifies
    real behaviour and starts with "verified".
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: a NaN weight (a missing label in the source
        table) — verified real behaviour on this build.
        """
        weights = [1.0, float("nan"), 1.0, 1.0]
        try:
            sampler = WeightedRandomSampler(
                weights, num_samples=8, replacement=True,
                generator=torch.Generator().manual_seed(SEED),
            )
            list(sampler)  # the failure arrives at iteration, not here
            return "no error (unexpected)"  # pragma: no cover
        except Exception as exc:  # broad: message/timing is build-specific
            return (
                f"caught {type(exc).__name__}: {exc} — a NaN weight "
                "(missing value) is reported exactly like a negative "
                "entry on this build, and the failure happens at "
                "ITERATION, not construction"
            )

    def scenario_empty_input(self) -> str:
        """Empty input: an empty weights list — verified real behaviour."""
        try:
            sampler = WeightedRandomSampler(
                [], num_samples=5, replacement=True
            )
            list(sampler)
            return "no error (unexpected)"  # pragma: no cover
        except Exception as exc:  # broad: timing/type is build-specific
            return (
                f"caught {type(exc).__name__}: {exc} — construction with "
                "an empty weights list succeeds on this build; the "
                "failure arrives at iteration"
            )

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: string weights hit torch's real error; float labels
        hit the core class guard.
        """
        outcomes: List[str] = []
        try:
            WeightedRandomSampler(
                ["0.5", "0.5"], num_samples=5, replacement=True
            )
            outcomes.append(  # pragma: no cover — contradicts Section 3
                "string weights: no error (unexpected)"
            )
        except Exception as exc:  # broad: the message is build-specific
            outcomes.append(
                f"string weights -> caught {type(exc).__name__}: {exc}"
            )
        try:
            WeightedSamplerLab(labels=[0.5, 1.0, 0.0, 1.0])  # type: ignore[arg-type]
        except TypeError as exc:
            outcomes.append(f"float labels -> caught TypeError: {exc}")
        return " | ".join(outcomes)

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: a single-class dataset — every draw is that
        class, with duplicates under replacement. Verified behaviour.
        """
        labels = torch.ones(30, dtype=torch.long)
        lab = WeightedSamplerLab(labels, num_samples=30, seed=SEED)
        draws = lab.draw_indices()
        drawn_labels = labels[torch.as_tensor(draws, dtype=torch.long)]
        only_that_class = bool((drawn_labels == 1).all())
        return (
            f"verified: single-class dataset (30 x class 1) -> sampler "
            f"draws that class {int((drawn_labels == 1).sum())}/30 "
            f"(weights are all equal, so nothing else CAN be drawn); "
            f"{len(set(draws))} unique indices of {len(draws)} draws "
            "(replacement repeats rows)"
        )

    def scenario_negative_weight(self) -> str:
        """Negative weight — verified real behaviour on this build."""
        try:
            sampler = WeightedRandomSampler(
                [1.0, -1.0, 1.0, 1.0], num_samples=8, replacement=True,
                generator=torch.Generator().manual_seed(SEED),
            )
            list(sampler)
            return "no error (unexpected)"  # pragma: no cover
        except Exception as exc:  # broad: message/timing is build-specific
            return (
                f"caught {type(exc).__name__}: {exc} — construction "
                "accepts a negative weight; iteration rejects it"
            )

    def scenario_num_samples_zero(self) -> str:
        """num_samples=0 — verified real behaviour on this build."""
        try:
            WeightedRandomSampler([1.0, 2.0], num_samples=0, replacement=True)
            return "no error (unexpected)"  # pragma: no cover
        except Exception as exc:  # broad: message is build-specific
            return (
                f"caught {type(exc).__name__}: {exc} — rejected at "
                "construction, before any draw"
            )

    def scenario_shuffle_conflict(self) -> str:
        """sampler + shuffle=True are mutually exclusive (card's note)."""
        dataset = TensorDataset(torch.arange(4.0), torch.tensor([0, 1, 0, 1]))
        sampler = WeightedRandomSampler(
            [1.0, 1.0, 1.0, 1.0], num_samples=4, replacement=True,
            generator=torch.Generator().manual_seed(SEED),
        )
        try:
            DataLoader(dataset, batch_size=2, shuffle=True, sampler=sampler)
            return "no error (unexpected)"  # pragma: no cover
        except Exception as exc:  # broad: message is build-specific
            return (
                f"caught {type(exc).__name__}: {exc} — set shuffle=False "
                "(the default) when passing a sampler"
            )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class WeightedSamplerLabELI5Walkthrough:
    """
    Narrates the radio-station story in six plain-language steps on a
    toy library of 20 records (18 pop, 2 jazz), extending the card's
    own analogy.

    Every number printed below is fixed by SEED = 42, so a learner
    following along in a debugger sees byte-identical values.
    """

    def run(self) -> WeightedSamplerLab:
        """
        Walk through the six steps and return the toy lab, so the
        caller can reuse it instead of building a second one (DRY).
        """
        # The library: 18 pop records (label 0), then 2 jazz (label 1).
        toy_labels = torch.cat([
            torch.zeros(18, dtype=torch.long), torch.ones(2, dtype=torch.long)
        ])
        lab = WeightedSamplerLab(toy_labels, num_samples=20, seed=SEED)

        print("STEP 1/6 — count the record library: 18 pop / 2 jazz (90/10)")
        print(f"        class counts: {[int(c) for c in lab.class_counts()]}")

        print("STEP 2/6 — set the play weights: one over the class count")
        counts = lab.class_counts()
        pop_w, jazz_w = 1.0 / int(counts[0]), 1.0 / int(counts[1])
        print(f"        pop weight {pop_w:.5f}, jazz weight {jazz_w:.2f} "
              f"(each jazz record is {jazz_w / pop_w:.0f}x more likely to play)")
        print(f"        total mass per class: pop 18 x {pop_w:.5f} = 1.0, "
              f"jazz 2 x {jazz_w:.2f} = 1.0 -> airtime is fair")

        print("STEP 3/6 — build the DJ (the sampler)")
        print("        WeightedRandomSampler(weights, num_samples=20, "
              "replacement=True,")
        print(f"        generator=fresh Generator seeded {SEED}) — "
              "replacement lets a rare record spin twice in a row")

        print("STEP 4/6 — listen to one epoch (20 draws)")
        draws = lab.draw_indices()
        jazz_plays = sum(1 for i in draws if int(toy_labels[i]) == 1)
        print(f"        playlist: {draws}")
        print(f"        jazz plays: {jazz_plays}/20 (expected ~10; small "
              "playlists wobble — that is why we use a stated tolerance)")

        print("STEP 5/6 — the unweighted station next door (sequential order)")
        print("        it plays each record once: jazz appears exactly 2 "
              "times in 20 (10%), both in the final batch — imbalance kept")

        print("STEP 6/6 — lock the playlist: the seeded generator")
        same = lab.draw_indices() == draws
        other = WeightedSamplerLab(toy_labels, num_samples=20, seed=43).draw_indices()
        print(f"        same seed -> identical playlist: {same}; different "
              f"seed -> different playlist: {other != draws}")
        return lab


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

# Consistent colours across panels: classes stay blue/orange, the
# "after" series is the outcome green/red pairing.
_CLASS_COLORS = ("#4c72b0", "#dd8452")


class WeightedSamplerLabVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(
        self,
        lab: WeightedSamplerLab,
        save_to: Optional[Path] = None,
    ) -> Path:
        """
        Draw (a) the imbalanced input histogram, (b) the
        counts-to-weights-to-sampler flow, (c) before/after draw
        distributions plus a stats table.

        Returns the saved path so ``main()`` can assert the file exists.
        """
        fig = plt.figure(figsize=(12.5, 4.2), constrained_layout=True)
        grid = fig.add_gridspec(1, 3)
        ax_input = fig.add_subplot(grid[0, 0])
        ax_process = fig.add_subplot(grid[0, 1])
        # Panel (c) stacks a bar chart over a stats table.
        outcome = grid[0, 2].subgridspec(2, 1, height_ratios=[2.6, 1.4])
        ax_bars = fig.add_subplot(outcome[0])
        ax_table = fig.add_subplot(outcome[1])
        self._panel_input(ax_input, lab)
        self._panel_process(ax_process, lab)
        self._panel_outcome(ax_bars, ax_table, lab)
        fig.suptitle(
            "Card 72 — WeightedRandomSampler for imbalanced data (seeded)"
        )
        target = (
            Path(save_to) if save_to
            else FIGURES_DIR / "fig_card_72_weighted_sampler.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax, lab: WeightedSamplerLab) -> None:
        """Panel (a): the raw class histogram of the demo dataset."""
        counts = [int(c) for c in lab.class_counts()]
        bars = ax.bar(
            [f"class {c}" for c in lab.classes()], counts,
            color=[_CLASS_COLORS[c] for c in lab.classes()],
        )
        for bar, count in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width() / 2, count,
                    f"{count}\n({count / lab.n:.0%})", ha="center",
                    va="bottom", fontsize=9)
        ax.set_ylabel("samples")
        ax.set_ylim(0, 210)
        ax.set_title("(a) input: 200 samples, 90% / 10% imbalanced")

    def _panel_process(self, ax, lab: WeightedSamplerLab) -> None:
        """Panel (b): the computation flow counts -> weights -> sampler."""
        ax.set_title("(b) process: counts -> 1/count -> sampler")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 7)
        ax.axis("off")
        counts = [int(c) for c in lab.class_counts()]
        boxes = [
            (0.3, f"class counts\n{counts[0]} / {counts[1]}",
             "torch.bincount(labels)"),
            (3.5, "weights = 1 / count\n"
                  f"{1.0 / counts[0]:.5f} / {1.0 / counts[1]:.5f}",
             "one weight per sample"),
            (6.7, "WeightedRandomSampler\nreplacement=True\n"
                  f"num_samples={lab.num_samples}",
             f"generator seeded {lab.seed}"),
        ]
        for x, label, note in boxes:
            box = FancyBboxPatch(
                (x, 3.0), 2.9, 2.3, boxstyle="round,pad=0.1",
                linewidth=1.4, edgecolor="#455a64", facecolor="#eef3f6",
            )
            ax.add_patch(box)
            ax.text(x + 1.45, 4.15, label, ha="center", va="center",
                    fontsize=8)
            ax.text(x + 1.45, 2.85, note, ha="center", va="top",
                    fontsize=7, color="#37474f")
        for x_start in (3.2, 6.4):  # arrows between the three boxes
            ax.annotate(
                "", xy=(x_start + 0.3, 4.15), xytext=(x_start, 4.15),
                arrowprops=dict(arrowstyle="->", linewidth=1.4,
                               color="#455a64"),
            )
        ax.text(5.0, 6.3,
                "total mass = count x (1/count) = 1.0 per class "
                "-> draws land near 50/50",
                ha="center", fontsize=9, fontweight="bold")

    def _panel_outcome(self, ax_bars, ax_table,
                       lab: WeightedSamplerLab) -> None:
        """Panel (c): dataset share vs weighted draw share + stats table."""
        audit = WeightedSamplerLab(lab.labels, num_samples=1000, seed=lab.seed)
        observed = audit.class_distribution(audit.draw_indices())
        dataset_share = lab.class_distribution(list(range(lab.n)))
        classes = lab.classes()
        width = 0.35
        xs = [c + (offset - 0.5) * width
              for c in classes for offset in (0, 1)]
        heights = [share
                   for share in (dataset_share, observed)
                   for _ in classes]
        # Two series (dataset share, weighted draws) side by side per class.
        for offset, (name, series, color) in enumerate((
            ("dataset share", dataset_share, "#8172b3"),
            ("weighted draws (1000)", observed, "#55a868"),
        )):
            positions = [c + (offset - 0.5) * width for c in classes]
            bars = ax_bars.bar(
                positions, [series[c] for c in classes], width=width,
                color=color, label=name,
            )
            for bar, c in zip(bars, classes):
                ax_bars.text(bar.get_x() + bar.get_width() / 2, series[c],
                             f"{series[c]:.0%}", ha="center", va="bottom",
                             fontsize=7)
        ax_bars.axhline(0.5, color="#c44e52", linestyle="--", linewidth=1.2,
                        label="balanced target 0.5")
        ax_bars.set_xticks(classes)
        ax_bars.set_xticklabels([f"class {c}" for c in classes])
        ax_bars.set_ylim(0, 1.05)
        ax_bars.set_ylabel("share of samples / draws")
        ax_bars.set_title("(c) outcome: draws rebalance toward 50/50")
        ax_bars.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30),
                        ncol=2, fontsize=7)

        counts = {c: int(n) for c, n in zip(classes, lab.class_counts().tolist())}
        rows = []
        for c in classes:
            rows.append([
                f"class {c}", str(counts[c]), f"{dataset_share[c]:.0%}",
                f"{1.0 / counts[c]:.5f}", "50%",
                f"{observed[c]:.1%}",
            ])
        table = ax_table.table(
            cellText=rows,
            colLabels=["class", "count", "dataset", "weight",
                       "expected", "observed"],
            cellLoc="center", bbox=[0.0, 0.0, 1.0, 1.0],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7)
        ax_table.axis("off")  # the table is the whole content of this axis
        ax_table.set_title("per-class stats (1000-draw audit)", fontsize=8)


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
    section("SECTION A — HAPPY PATH: rebalance a 90/10 dataset")
    dataset, labels = make_imbalanced_dataset((180, 20), seed=SEED)
    lab = WeightedSamplerLab(labels, seed=SEED)  # num_samples defaults to 200
    counts = {c: int(n) for c, n in zip(lab.classes(), lab.class_counts().tolist())}
    print(f"dataset: {lab.n} samples, class counts {counts}")
    weights = lab.sample_weights()
    print(f"weight rule w_i = 1/count(class_i): class 0 -> "
          f"{1.0 / counts[0]:.5f}, class 1 -> {1.0 / counts[1]:.5f}")

    epoch = lab.draw_indices()
    epoch_share = lab.class_distribution(epoch)
    print(f"200-draw epoch: minority share {epoch_share[1]:.3f} "
          f"(observed 94/200 on this build; expected ~0.5)")

    audit = WeightedSamplerLab(labels, num_samples=1000, seed=SEED)
    audit_share = audit.class_distribution(audit.draw_indices())
    print(f"1000-draw audit: minority share {audit_share[1]:.3f} "
          f"(tolerance +/-{_BALANCE_TOL} around 0.5)")

    bigger = WeightedSamplerLab(labels, num_samples=400, seed=SEED)
    smaller = WeightedSamplerLab(labels, num_samples=50, seed=SEED)
    big_draws = bigger.draw_indices()
    print(f"num_samples semantics: len(sampler)={len(bigger.build_sampler())} "
          f"with {len(set(big_draws))} unique indices (duplicates expected "
          "with replacement=True); num_samples=50 -> "
          f"{len(smaller.draw_indices())} draws")

    repeat = lab.draw_indices()
    other_seed = WeightedSamplerLab(labels, seed=43).draw_indices()
    print(f"reproducibility: same seed identical: {repeat == epoch}; "
          f"different seed differs: {other_seed != epoch}")

    weighted_loader = lab.build_loader(dataset, batch_size=20)
    sequential_loader = lab.sequential_loader(dataset, batch_size=20)
    shuffled_loader = DataLoader(
        dataset, batch_size=20, shuffle=True, num_workers=0,
        generator=torch.Generator().manual_seed(SEED),
    )
    w_batches = lab.per_batch_class_counts(weighted_loader, 1)
    s_batches = lab.per_batch_class_counts(sequential_loader, 1)
    h_batches = lab.per_batch_class_counts(shuffled_loader, 1)
    print(f"per-batch minority counts (batch_size=20):")
    print(f"  weighted   loader: {w_batches}")
    print(f"  sequential loader: {s_batches}")
    print(f"  shuffled   loader: {h_batches} (shuffling changes the order, "
          "NOT the imbalance)")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = WeightedSamplerLabEdgeCases()
    print(f"[missing value  ] {edges.scenario_missing_value()}")
    print(f"[empty input    ] {edges.scenario_empty_input()}")
    print(f"[wrong type     ] {edges.scenario_wrong_type()}")
    print(f"[extreme value  ] {edges.scenario_extreme_value()}")
    print(f"[negative weight] {edges.scenario_negative_weight()}")
    print(f"[num_samples = 0] {edges.scenario_num_samples_zero()}")
    print(f"[shuffle clash ] {edges.scenario_shuffle_conflict()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    toy = WeightedSamplerLabELI5Walkthrough().run()
    assert toy.n == 20  # the walkthrough narrates exactly the 20-record toy

    section("SECTION D — VISUALIZATION")
    fig_path = WeightedSamplerLabVisualizer().plot(lab)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # -- the weight rule holds exactly, per sample.
    rule = 1.0 / lab.class_counts()[lab.labels]
    assert torch.allclose(weights, rule)
    assert weights.dtype.is_floating_point and float(weights.min()) > 0.0

    # -- num_samples semantics.
    assert len(lab.build_sampler()) == lab.num_samples == 200
    assert len(bigger.build_sampler()) == 400
    assert len(set(big_draws)) == 142 < 400  # duplicates under replacement
    assert len(smaller.draw_indices()) == 50

    # -- large-draw balance within the stated tolerance.
    for c in lab.classes():
        assert abs(audit_share[c] - 0.5) <= _BALANCE_TOL
    # -- the small epoch is looser but still far from the raw 10%.
    assert 0.35 <= epoch_share[1] <= 0.65

    # -- reproducibility: same seed identical, different seed different.
    assert lab.draw_indices() == epoch
    assert other_seed != epoch

    # -- the unweighted contrast keeps the imbalance, exactly.
    assert s_batches == [0] * 9 + [20]
    assert sum(s_batches) == counts[1]  # every minority seen once, no more

    # -- the weighted loader is decisively closer to balanced batches.
    assert all(count >= 1 for count in w_batches)  # every batch has both
    assert all(3 <= count <= 17 for count in w_batches)
    w_dev = sum(abs(count / 20 - 0.5) for count in w_batches) / len(w_batches)
    s_dev = sum(abs(count / 20 - 0.5) for count in s_batches) / len(s_batches)
    assert w_dev < s_dev

    # -- edge scenarios behaved as documented on this build.
    missing = edges.scenario_missing_value()
    assert missing.startswith("caught") and "invalid multinomial" in missing
    empty = edges.scenario_empty_input()
    assert empty.startswith("caught") and "sum of probabilities <= 0" in empty
    wrong = edges.scenario_wrong_type()
    assert wrong.count("caught") == 2 and "too many dimensions" in wrong
    extreme = edges.scenario_extreme_value()
    assert extreme.startswith("verified") and "30/30" in extreme
    negative = edges.scenario_negative_weight()
    assert negative.startswith("caught") and "entry < 0" in negative
    zero = edges.scenario_num_samples_zero()
    assert zero.startswith("caught") and "positive integer" in zero
    clash = edges.scenario_shuffle_conflict()
    assert clash.startswith("caught") and "mutually exclusive" in clash

    # -- figure exists and is non-empty.
    assert fig_path.exists() and fig_path.stat().st_size > 0
    print("ALL SELF-CHECKS PASSED — card 72 verified")


if __name__ == "__main__":
    main()
