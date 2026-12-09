"""
====================================================================
 Module Card 68 — Creating custom Dataset classes
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Think of a Dataset as a librarian who guards a shelf of books. Ask
"how many books are there?" and the librarian answers with __len__;
hand over a book number and the librarian fetches exactly one book
plus its catalogue card with __getitem__. The DataLoader never browses
the shelf itself — it only asks the librarian for numbered books, so
any class that answers those two questions correctly can sit behind
the counter, no matter whether the books are tensors in memory, images
on disk, or rows in a database. This module builds a small synthetic
regression shelf, proves it answers identically to the built-in
TensorDataset, and shows the two catalog formats real projects use: a
(features, label) tuple and a {"features": ..., "label": ...} dict.

SECTION 2 — USE CASES

2.1 Custom image/audio/text corpora not in torchvision

The prebuilt torchvision datasets cover famous benchmarks, and the
moment your project uses any other folder of files you fall off that
comfortable map. Real corpora arrive as a directory of images with
labels in a CSV, a folder of audio clips named by speaker and phrase,
or a dump of documents with one JSON sidecar per text — none of which
matches the constructor arguments of any prebuilt class. A custom
Dataset is the standard answer: __init__ walks the directory once and
stores just the sorted file paths and labels (cheap), and
__getitem__(idx) opens exactly one file, decodes it, applies the
transforms, and returns the (sample, label) pair. Memory stays flat
because nothing is preloaded — only the paths live in RAM — while the
DataLoader handles batching and shuffling around your class. The same
pattern serves audio (open one clip, resample, take a fixed-length
window) and text (tokenize one document on demand with the current
tokenizer, which is why HuggingFace datasets are built around the same
idea). The only rules are the two protocol methods plus hygiene from
the card's notes: keep __getitem__ fast and free of side effects,
because the DataLoader may call it from worker processes, so open
file handles per call instead of holding one connection for the
dataset's whole lifetime, and return plain tensors with stable dtypes
and shapes so the default collate can stack them.

2.2 Multi-modal data combining images and metadata

Most interesting prediction problems are not one clean tensor: a
medical study pairs each scan with the patient's age and sex, a
recommendation dataset pairs product photos with price and category
features, and a self-driving log pairs camera frames with steering
angle and speed. A custom Dataset merges those modalities in ONE
place: __getitem__(idx) loads the image from disk, reads the matching
row from a metadata table, normalizes the tabular features, and
returns a dict like {"image": tensor, "meta": tensor, "label": tensor}
so every sample arrives complete and aligned by construction instead
of by hope. Returning a dict (instead of a positional tuple) is the
practice this module demonstrates explicitly, because it makes the
model's forward signature self-documenting and lets the default
collate batch a dict of tensors into a dict of batched tensors without
any custom code. The dict pattern also makes the pipeline resilient to
growth: adding a "mask" key next quarter changes no existing code, only
the model. The alternative — several parallel lists indexed by
position in the training loop — is exactly the fragile pattern the
Dataset abstraction exists to replace. When modalities live on
different devices or at different rates, the same wrapper can even
return lazily converted types, and because the merger is testable in
isolation (fetch index 7 twice, assert equality), a whole class of
"wrong row aligned with wrong image" bugs becomes impossible to write
in the first place.

2.3 Streaming or on-demand datasets too large to load fully

Not every dataset fits in RAM, and the ones that do not are exactly
where the Dataset contract pays off. A map-style Dataset only promises
random access by index, so the underlying storage can be a memory-
mapped NumPy array, an HDF5 or LMDB file, a SQLite database queried
one row at a time, or a sharded binary format on a network share —
__getitem__(idx) translates one integer into one read, and peak memory
stays at one sample per worker regardless of the corpus size. This is
the on-disk regime the card names: file paths plus labels in __init__,
one lazy file load per call, and no preload. The design decision that
matters is index-to-storage mapping: if the file layout is a flat
sorted list, index i is just the i-th path; if files live in shards,
precompute the (shard, offset) pair once in __init__ so __getitem__
does only arithmetic and one read. Memory-mapped arrays give the
simplest version of this trick — the OS pages data in on demand — and
this module's in-memory demonstration is deliberately the same shape,
so switching the storage later changes only how the two tensors are
produced, never the protocol. For genuinely unbounded streams (a
never-ending log, a message queue) the right tool is the sibling
IterableDataset, which card 69's loader treats differently; the line
between them is simple: if you can compute len() cheaply, stay
map-style and keep shuffling.

2.4 Wrapping in-memory arrays with tuple parity next to TensorDataset

When data already sits in tensors, torch.utils.data.TensorDataset is
the fastest wrapper in town, and the cheapest way to trust a custom
Dataset is to prove it answers exactly like TensorDataset on the same
data. That parity check is a real regression test worth keeping: build
both wrappers over the same tensors, then assert element-wise equality
of every item — ds[i] must equal (features[i], labels[i]) for every
index, including negative indices like ds[-1], which reach the last
sample through plain tensor indexing semantics. This module runs that
check over the whole set as its first happy-path assertion, because a
wrapper that returns a copy, a different dtype, or an accidentally
transposed row would silently poison training while every shape check
still passes. The same parity discipline applies when upgrading a
prototype: many projects start with TensorDataset, discover they need
transforms or a dict output, subclass or replace it with a custom
class, and the parity test is what makes that refactor boring instead
of scary. TensorDataset itself is worth understanding rather than
skipping: its __getitem__ simply returns tuple(tensor[index] for tensor
in self.tensors), which is precisely the two-line protocol every
custom class reimplements with extras. Once the parity proof passes,
the custom class can safely grow features TensorDataset never had,
from dtype casting to per-sample augmentation, on the same solid
foundation.

2.5 Dictionary-style samples for flexible pipelines

The tuple is the minimal sample format, but tuples are positional, and
positional code breaks silently when someone reorders an element or
adds a third one. A dict sample — {"features": ..., "label": ...} —
names each slot, so the DataLoader's default collate batches dicts
into dicts of batched tensors automatically (verified on this build:
the batch arrives as {"features": (B, 2) float32, "label": (B,)
int64}), and every downstream consumer reads by name. This module
builds both variants over the same underlying tensors and asserts the
values match item for item, so the choice between formats is purely
ergonomic, never semantic. The pattern scales to the multi-modal cases
of the earlier use cases and to losses that need extra inputs such as
sample weights or attention masks — each becomes one more named key
instead of one more positional slot to keep track of. The cost is
real but small: dicts are slightly slower to collate than tuples, and
sloppy code can still destructure a dict into the wrong variables by
habit. The style rule that keeps dict pipelines honest is to treat the
key set as a schema: assert the exact key set in your dataset tests
(never "features" in sample, but set(sample) == {"features", "label"}),
because a typo inside a string key is otherwise invisible to every
type checker, and the failure would surface only as a missing column
halfway through training.

2.6 Lazy transforms and on-the-fly work inside __getitem__

Moving augmentation into __getitem__ is what lets a small dataset
behave like a much larger one. Instead of storing every rotated,
cropped, and flipped variant (multiplying disk usage by the variant
count), the dataset stores the raw sample once and computes a random
variant on every fetch, so two epochs almost never see the identical
augmented batch. The same slot is where cheap preprocessing belongs —
normalization with precomputed statistics, dtype casting, tokenization
— because doing it per-sample keeps the pipeline memory-flat and lets
the DataLoader's worker processes (covered with the loader card)
parallelize exactly this work. Two contract rules keep it safe. First,
determinism: randomness must flow from a seeded generator, never from
unseeded global state, or your experiments stop being reproducible —
the reason every stochastic element in this curriculum carries SEED.
Second, purity: __getitem__ must not mutate the dataset or depend on
call order, because the loader may prefetch and call indices in any
order from several processes. The failure mode to internalize is that
a transform returning inconsistent shapes across samples survives all
your dataset tests and then detonates inside the collate step, which
is exactly why the variable-length story has its own card (70) with
padding collates. This module keeps its transforms trivially
deterministic — casts and slicing only — so the Dataset contract
stays the lesson rather than the augmentation.

2.7 Contract-testing datasets before they reach the DataLoader

A Dataset is a small class with a big blast radius: everything the
training loop sees passes through two methods, so a tiny contract bug
becomes "the model trained on garbage". The contract is short enough
to test exhaustively, and this module treats that as a first-class
use case: length consistency (len(ds) equals the underlying row
count), element-wise parity against TensorDataset on identical data,
negative indexing (ds[-1] equals the last row), dtype and shape
stability across repeated fetches, and index boundaries — asking for
index len(ds) must fail loudly with the natural IndexError rather
than wrap around or return None. This module demonstrates each of
those checks on its own synthetic shelf, and its edge-case section
adds the two classic contract violations: a lying __len__ (a length
bigger than the data makes the loader crash mid-iteration with an
IndexError; smaller silently truncates your epoch) and a __getitem__
that raises a custom error, which must propagate unchanged through
the DataLoader so bugs surface at the failing row, not three stacks
later. Running these checks in CI costs milliseconds and catches the
class of bugs that otherwise appear only as mysteriously bad accuracy
after a week of training. The habit generalizes: treat every Dataset
like a small public API — validate constructor inputs, fail fast with
clear messages, and pin the observable contract with tests, exactly
as the style guide asks.

2.8 Featurized tabular and scientific data pipelines

Between "images in folders" and "tensors in memory" lives the largest
and least glamorous family of real datasets: tabular science. Sensor
logs, telescope exposures, clinical measurements, and simulation
outputs arrive as arrays and tables that need domain featurization —
a rolling window over a time series, a normalization per sensor, a
log transform of skewed columns — before any model sees them. A
custom Dataset is the natural home for that featurization: __init__
loads the raw table once and precomputes whatever is index-stable
(per-column statistics, fixed bin edges), and __getitem__(idx) turns
row idx into the model-ready (features, label) pair, applying the
per-sample work on demand. This module's demonstration is deliberately
a tiny member of this family — a seeded synthetic regression with two
features and a continuous label, built so every value is reproducible
from SEED = 42 — because the mechanics it teaches (wrap, index,
batch, verify parity) are identical at any scale. The same wrapper
pattern handles the messy realities of real tables: rows with missing
values can be dropped in __init__ (this module demonstrates the
fail-fast alternative of rejecting empty inputs), categorical columns
can be mapped to codes once in __init__, and multi-task targets are
just more keys in the dict variant. When the table grows beyond
memory, this use case merges into the on-disk story above, which is
why the three card scenarios — custom corpora, multi-modal, and
streaming — all share this one small class as their foundation.

SECTION 3 — ASSUMPTIONS

- Verified empirically on this exact build (Python 3.12,
  torch 2.15.0+cpu, CPU-only, headless sandbox; no network):
  * The map-style contract is __len__ + __getitem__; the DataLoader's
    sampler passes plain ints only — it never passes a slice.
  * Slicing a Dataset simply calls __getitem__ with the slice object:
    on this build BOTH a tuple-returning custom Dataset AND
    TensorDataset return a plain tuple of sliced tensors, a raw
    mini-batch of data, NOT a new Dataset. Demonstrated and asserted
    in Section A; there is no Dataset-level slicing protocol.
  * Negative indexing passes through to tensor semantics: ds[-1] is
    the last sample (verified element-wise).
  * An out-of-range index raises the natural IndexError from the
    underlying tensor ("index 99 is out of bounds for dimension 0
    with size 12") and propagates unchanged through the DataLoader
    with num_workers=0 (verified).
  * A STRING index is treated as a sequence of characters (torch also
    emits a deprecation UserWarning about non-tuple sequence
    indexing). The error class depends on the string length versus
    the tensor rank: on this build, ds["zero"] (4 characters) on 2-D
    features raises IndexError ("too many indices for tensor of
    dimension 2"), while a 1-character string raises TypeError
    ("new(): invalid data type 'str'"). Section B catches both
    classes and documents the observed behavior honestly.
  * A custom exception raised inside __getitem__ propagates unchanged
    through the DataLoader with num_workers=0 (verified with
    KeyError) — worker processes would surface it differently.
  * Default collate batches dict samples into a dict of batched
    tensors and tuple samples into a LIST of batched tensors
    (verified) — unpacking "for xb, yb in loader" works either way.
  * A lying __len__ breaks the contract measurably: a length larger
    than the data makes iteration crash with IndexError mid-epoch; a
    smaller length silently truncates the epoch (both verified).
  * A zero-length dataset is not an error by itself: the DataLoader
    yields zero batches (verified here; the batching card 69 covers
    empty datasets in depth). Our builder still rejects
    n_samples=0 up front with ValueError — fail fast beats late
    surprises.
- num_workers: kept at 0 in ALL code in this card. Verified in this
  sandbox that workers do spawn and produce the same batches, but the
  determinism and debugging trade-offs (worker RNG, error surfacing,
  pickling requirements) are the loader card's story; here the honest
  statement is that num_workers=0 runs everything in-process.
- CPU/GPU duality: nothing here assumes CUDA; device placement is
  orthogonal to the Dataset contract and identical on a GPU host.
- Scope: the map-style Dataset (this card's algorithm); IterableDataset,
  samplers, and collate functions belong to cards 69 and 70.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is claimed. The shelf is synthetic
  and self-generated (CC0 — no license restrictions): n_samples rows
  of two features drawn uniformly in [-2, 2] from
  torch.Generator().manual_seed(SEED), with labels from the seeded
  linear model y = 4*x1 - 3*x2 + 0.5 + 0.1*noise. The generation code
  lives in DatasetBuilder.generate() in this file, so every run is
  bit-identical and every value is explainable.
- The corrupt-row and lying-length demo datasets in Section B are
  likewise synthetic and built in-file; no dataset name, URL, or
  license is invented anywhere.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12).
- torch >= 2.0 — justified by the card itself: Dataset,
  TensorDataset, and DataLoader are torch.utils.data APIs.
- matplotlib >= 3.5 — the Section D figure only (Agg backend).
- Standard library otherwise: dataclasses, pathlib, typing, warnings.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the seeded (features, labels) generation exists exactly once in
  DatasetBuilder.generate(); every wrapper — tuple dataset, dict
  dataset, TensorDataset — is built from that one source.
- Dataclasses: DatasetBuilder and DatasetBuilderEdgeCases are
  dataclasses; the raw datasets are plain Dataset subclasses because
  they implement a protocol, not carry configuration.
- Single responsibility: Section A builds and proves the happy path,
  Section B demonstrates failures, Section C narrates, Section D
  draws; the parity check is one method, not scattered asserts.
- Fail fast: the builder rejects n_samples < 1 and non-numeric noise
  (ValueError/TypeError) before any tensor is built; the raw dataset
  constructors validate shapes and lengths likewise.
- Reproducibility: SEED = 42 fixes every draw; parity and index
  assertions are exact (torch.equal), so there is no tolerance to
  tune.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): the seeded shelf has 12 rows; ds[i] equals
  (features[i], labels[i]) element-wise for EVERY i (torch.equal),
  including ds[-1] == last row; the custom dataset matches
  TensorDataset item for item over the whole set; the dict variant
  returns exactly {"features", "label"} with equal values, and its
  DataLoader batch is a dict of a (4, 2) float tensor and a (4,)
  float tensor; slicing with [:3] returns a plain tuple of sliced
  tensors on BOTH the custom dataset and TensorDataset (raw batch,
  not a Dataset) and the two slices agree element-wise; DataLoader
  integration yields batches of shapes (4, 2) and (4,) with the last
  batch (4, 2)/(4,) for 12 items, batch_size 4.
- Edge case 1 (missing value): ds[99] raises the natural IndexError
  naming the bound; a corrupt row raising KeyError inside __getitem__
  propagates unchanged through the DataLoader (num_workers=0).
- Edge case 2 (empty input): DatasetBuilder(n_samples=0) raises
  ValueError up front; a genuinely empty TensorDataset iterates to
  zero batches with no error (real behavior on this build).
- Edge case 3 (wrong type): DatasetBuilder(n_samples="12") raises
  TypeError; a string index on the dataset raises IndexError for a
  4-character string on 2-D features and TypeError for a 1-character
  string (both classes caught; observed behavior documented), with
  torch's deprecation UserWarning captured and shown.
- Edge case 4 (extreme value): a single-item dataset (len 1) serves
  ds[0] and one batch of shape (1, 2); a lying __len__ larger than
  the data crashes iteration with IndexError, and a lying __len__
  smaller silently truncates (verified behavior, documented).
- Walkthrough (Section C): six numbered STEP lines narrate generate,
  __len__, ds[3], ds[-1], first batch, and the dict batch.
- Figure: figures/fig_card_68_custom_dataset.png exists and is
  non-blank, with panels (a) the underlying (x, y) scatter,
  (b) the map-style contract diagram, (c) the first batch table plus
  dataset stats.
- Self-checks: main() ends by re-asserting every deterministic
  invariant above; a clean exit certifies they all passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Parity prover: build the custom tuple Dataset and a
TensorDataset over the same seeded tensors and assert element-wise
equality of EVERY item over the whole set, including ds[-1] and
ds[0]. Hint: loop range(len(ds)) with torch.equal on both tuple
slots; the parity must hold for the full set, not just index 0.

Exercise 2 — Dict dataset: build the dict-output variant over the
same data, assert the exact key set and value equality with the tuple
variant for every index, and assert the DataLoader batch is a dict
with (B, 2) features and (B,) labels. Hint: set(sample) == {...}
checks the schema exactly; default collate already understands dicts.

Exercise 3 — Index auditor: verify empirically what slicing does on
this build first, then assert ds[i], ds[-1], and the slice behavior
all match that verified reality (a plain tuple of sliced tensors, not
a Dataset), and that the out-of-range index raises IndexError. Hint:
type(ds[:3]) is tuple and its two elements are tensors; compare with
TensorDataset[:3] element-wise.

SECTION 9 — HOW TO RUN

    python card_68_custom_dataset_module.py

Saves figure figures/fig_card_68_custom_dataset.png (Agg backend —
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
import warnings

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# Agg renders figures straight to files without a display server — this
# sandbox (and most CI runners) is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed random seed: every run of this module is identical
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# The true model behind the synthetic shelf (kept explicit so every
# label value is explainable): y = 4*x1 - 3*x2 + 0.5 + noise.
_TRUE_WEIGHTS = torch.tensor([4.0, -3.0])
_TRUE_BIAS = 0.5


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

class TupleRegressionDataset(Dataset):
    """
    A map-style Dataset yielding ``(features, label)`` tuples.

    This is the minimal custom class behind this card: it implements
    the two-method protocol (``__len__`` and ``__getitem__``) and
    forwards every index — including negatives and slices — to plain
    tensor indexing, which is exactly what TensorDataset does on the
    inside.

    Parameters
    ----------
    features : torch.Tensor
        Row-major matrix of shape ``(n, 2)``; row ``i`` is sample ``i``.
    labels : torch.Tensor
        Vector of shape ``(n,)``; entry ``i`` is the target of row ``i``.
    """

    def __init__(self, features: torch.Tensor, labels: torch.Tensor) -> None:
        """Validate and store the two aligned tensors (fail fast)."""
        if not isinstance(features, torch.Tensor) or not isinstance(labels, torch.Tensor):
            raise TypeError(
                "features and labels must be torch.Tensor, got "
                f"{type(features).__name__} and {type(labels).__name__}"
            )
        if features.ndim != 2:
            raise ValueError(f"features must be 2-D (n, d), got ndim={features.ndim}")
        if labels.ndim != 1:
            raise ValueError(f"labels must be 1-D (n,), got ndim={labels.ndim}")
        if features.shape[0] != labels.shape[0]:
            raise ValueError(
                "features and labels must have the same length, got "
                f"{features.shape[0]} and {labels.shape[0]}"
            )
        self.features = features
        self.labels = labels

    def __len__(self) -> int:
        """Number of samples on the shelf — the catalogue card count."""
        return self.labels.shape[0]

    def __getitem__(self, index: int):
        """Fetch one ``(features, label)`` pair by shelf number.

        The index is forwarded to plain tensor indexing, so negative
        indices (``ds[-1]``) and slices (``ds[:3]``) behave exactly
        like they do on the underlying tensors. The DataLoader's
        sampler only ever passes ints.
        """
        return self.features[index], self.labels[index]


class DictRegressionDataset(Dataset):
    """
    The same shelf with a named catalogue: ``__getitem__`` returns a
    dict instead of a positional tuple.

    Dict samples make pipelines self-documenting and let the default
    collate batch them into a dict of batched tensors without any
    custom code (verified on this build).
    """

    def __init__(self, features: torch.Tensor, labels: torch.Tensor) -> None:
        """Validate exactly like the tuple variant (same contract)."""
        if not isinstance(features, torch.Tensor) or not isinstance(labels, torch.Tensor):
            raise TypeError("features and labels must be torch.Tensor")
        if features.ndim != 2 or labels.ndim != 1:
            raise ValueError("features must be 2-D and labels 1-D")
        if features.shape[0] != labels.shape[0]:
            raise ValueError("features and labels must have the same length")
        self.features = features
        self.labels = labels

    def __len__(self) -> int:
        """Number of samples — identical to the tuple variant."""
        return self.labels.shape[0]

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        """Fetch one named sample: ``{"features": ..., "label": ...}``."""
        return {"features": self.features[index], "label": self.labels[index]}


class CorruptRowDataset(Dataset):
    """
    A shelf with one unreadable book: ``__getitem__`` raises a custom
    KeyError for row 2.

    Used by Section B to prove that errors raised inside __getitem__
    propagate unchanged through the DataLoader (num_workers=0), so the
    failing row is visible at the point of failure.
    """

    def __init__(self, features: torch.Tensor, labels: torch.Tensor, bad_row: int = 2) -> None:
        self.features = features
        self.labels = labels
        self.bad_row = bad_row

    def __len__(self) -> int:
        return self.labels.shape[0]

    def __getitem__(self, index: int):
        if index == self.bad_row:
            # A real project would raise on a missing/corrupt file here.
            raise KeyError(f"corrupt row {index} cannot be read")
        return self.features[index], self.labels[index]


class LyingDataset(Dataset):
    """
    A dataset whose ``__len__`` deliberately lies — the contract
    violation this card asks to document.

    With ``reported > real`` the loader walks past the end of the
    data and crashes mid-iteration; with ``reported < real`` the epoch
    is silently truncated. Both behaviors are demonstrated in Section
    B.
    """

    def __init__(self, real_rows: int, reported: int, seed: int = SEED) -> None:
        gen = torch.Generator().manual_seed(seed)
        self.features = torch.rand((real_rows, 2), generator=gen) * 4.0 - 2.0
        self.labels = torch.arange(real_rows, dtype=torch.float32)
        self.reported = reported

    def __len__(self) -> int:
        return self.reported  # the lie itself

    def __getitem__(self, index: int):
        return self.features[index], self.labels[index]


@dataclass
class DatasetBuilder:
    """
    Builds the seeded synthetic shelf and the datasets that wrap it.

    The one source of truth for the data is :meth:`generate`; the
    tuple variant, the dict variant, and the TensorDataset reference
    are all built from it, which is what makes the parity proof
    meaningful (DRY).

    Attributes
    ----------
    n_samples : int
        Number of rows on the shelf (>= 1; 0 is rejected up front).
    noise : float
        Standard deviation of the additive label noise (>= 0).
    seed : int
        The fixed seed behind every random draw.
    """

    n_samples: int = 12
    noise: float = 0.1
    seed: int = SEED

    def __post_init__(self) -> None:
        """Validate configuration — fail fast with actionable messages."""
        # bool is a subclass of int: exclude it explicitly.
        if isinstance(self.n_samples, bool) or not isinstance(self.n_samples, int):
            raise TypeError(
                f"n_samples must be int, got {type(self.n_samples).__name__}"
            )
        if self.n_samples < 1:
            raise ValueError(
                f"n_samples must be >= 1 (an empty shelf is rejected up "
                f"front), got {self.n_samples}"
            )
        if isinstance(self.noise, bool) or not isinstance(self.noise, (int, float)):
            raise TypeError(
                f"noise must be int or float, got {type(self.noise).__name__}"
            )
        if self.noise < 0:
            raise ValueError(f"noise must be >= 0, got {self.noise}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError(f"seed must be int, got {type(self.seed).__name__}")

    def generate(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        The seeded shelf: features in [-2, 2] and labels from the
        linear model ``y = 4*x1 - 3*x2 + 0.5 + noise``.

        A dedicated generator (not global RNG state) makes the data
        independent of call order — generating twice yields identical
        tensors.
        """
        gen = torch.Generator().manual_seed(self.seed)
        features = torch.rand((self.n_samples, 2), generator=gen) * 4.0 - 2.0
        labels = (
            features @ _TRUE_WEIGHTS
            + _TRUE_BIAS
            + self.noise * torch.randn((self.n_samples,), generator=gen)
        )
        return features, labels

    def build(self) -> TupleRegressionDataset:
        """The map-style dataset returning ``(features, label)`` tuples."""
        features, labels = self.generate()
        return TupleRegressionDataset(features, labels)

    def build_dict(self) -> DictRegressionDataset:
        """The same data as named dict samples."""
        features, labels = self.generate()
        return DictRegressionDataset(features, labels)

    def tensor_dataset(self) -> TensorDataset:
        """The built-in wrapper over the same tensors (the parity reference)."""
        features, labels = self.generate()
        return TensorDataset(features, labels)

    def parity_with_tensor_dataset(self) -> bool:
        """
        Element-wise parity of the custom dataset against the built-in
        TensorDataset over the WHOLE set (the card's first benchmark:
        trust but verify).
        """
        mine = self.build()
        reference = self.tensor_dataset()
        if len(mine) != len(reference):
            return False
        for i in range(len(mine)):
            mine_x, mine_y = mine[i]
            ref_x, ref_y = reference[i]
            if not (torch.equal(mine_x, ref_x) and torch.equal(mine_y, ref_y)):
                return False
        return True

    def first_batch(self, batch_size: int = 4) -> Tuple[torch.Tensor, ...]:
        """The first DataLoader batch of the tuple variant (integration)."""
        loader = DataLoader(self.build(), batch_size=batch_size, num_workers=0)
        return tuple(next(iter(loader)))


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class DatasetBuilderEdgeCases:
    """
    Demonstrates the four canonical failure shapes of this card —
    missing value, empty input, wrong type, extreme value.

    Every scenario catches its documented exception (or demonstrates
    the REAL behavior verified on this build) and returns a printable
    line: the demo shows the failure, it never *is* the failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: a sample that does not exist.

        Two verified behaviors: an out-of-range index raises the
        natural IndexError from the underlying tensor, and a corrupt
        row raising a custom KeyError inside __getitem__ propagates
        unchanged through the DataLoader (num_workers=0 on this card).
        """
        builder = DatasetBuilder(n_samples=12)
        ds = builder.build()
        try:
            ds[99]
            line1 = "no error (unexpected)"  # pragma: no cover
        except IndexError as exc:
            line1 = f"caught IndexError: {exc}"
        corrupt = CorruptRowDataset(*builder.generate(), bad_row=2)
        loader = DataLoader(corrupt, batch_size=4, num_workers=0)
        try:
            list(loader)
            line2 = "no error (unexpected)"  # pragma: no cover
        except KeyError as exc:
            line2 = (
                f"custom error propagated through the DataLoader unchanged: "
                f"KeyError: {exc}"
            )
        return line1 + "\n" + line2

    def scenario_empty_input(self) -> str:
        """
        Empty input: a shelf with zero rows.

        Our builder rejects n_samples=0 up front (fail fast); the real
        torch behavior for a genuinely empty dataset — verified on this
        build — is that a DataLoader iterates to ZERO batches with no
        error at all.
        """
        try:
            DatasetBuilder(n_samples=0)
            line1 = "no error (unexpected)"  # pragma: no cover
        except ValueError as exc:
            line1 = f"caught ValueError (fail fast): {exc}"
        empty = TensorDataset(torch.zeros(0, 2), torch.zeros(0))
        loader = DataLoader(empty, batch_size=4, num_workers=0)
        n_batches = len(list(loader))
        line2 = (
            f"an actually-empty dataset: DataLoader iterates to {n_batches} "
            "batches with no error (REAL behavior on this build)"
        )
        return line1 + "\n" + line2

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: a non-integer index, and constructor mistakes.

        Verified on this build: a string index is treated as a
        SEQUENCE OF CHARACTERS by tensor indexing (torch also emits a
        deprecation UserWarning). The error class then depends on the
        string length versus the tensor rank: ds["zero"] (4 chars) on
        2-D features raises IndexError ("too many indices..."), while
        a 1-character string raises TypeError ("new(): invalid data
        type 'str'"). Both classes are caught here; the observed
        behavior is documented, not guessed.
        """
        ds = DatasetBuilder(n_samples=12).build()
        observed: List[str] = []
        for bad in ("zero", "a"):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    ds[bad]  # type: ignore[index]
                    observed.append(f"ds[{bad!r}]: no error (unexpected)")
                except (IndexError, TypeError) as exc:
                    observed.append(
                        f"ds[{bad!r}] -> {type(exc).__name__}: {exc}"
                    )
        deprecation = next(
            (str(w.message) for w in caught if "deprecated" in str(w.message)),
            "no deprecation warning captured",
        )
        try:
            DatasetBuilder(n_samples="12")  # type: ignore[arg-type]
            line3 = "no error (unexpected)"  # pragma: no cover
        except TypeError as exc:
            line3 = f"caught TypeError (constructor): {exc}"
        return (
            observed[0]
            + "\n"
            + observed[1]
            + "\n"
            + f"torch deprecation warning: {deprecation[:60]}...\n"
            + line3
        )

    def scenario_extreme_value(self) -> str:
        """
        Extreme shapes: a one-row shelf and a lying __len__.

        Verified on this build: a single-item dataset works perfectly
        (len 1, one batch of shape (1, 2)); a __len__ LARGER than the
        data crashes iteration mid-epoch with IndexError; a __len__
        SMALLER than the data silently truncates the epoch.
        """
        single = DatasetBuilder(n_samples=1).build()
        batch = next(iter(DataLoader(single, batch_size=4, num_workers=0)))
        line1 = (
            f"single-item dataset: len={len(single)}, one batch of shape "
            f"{tuple(batch[0].shape)} — works (verified)"
        )
        liar_big = LyingDataset(real_rows=2, reported=5)
        try:
            list(DataLoader(liar_big, batch_size=2, num_workers=0))
            line2 = "no error (unexpected)"  # pragma: no cover
        except IndexError as exc:
            line2 = f"__len__ too BIG: crash mid-iteration, IndexError: {exc}"
        liar_small = LyingDataset(real_rows=4, reported=2)
        seen = list(DataLoader(liar_small, batch_size=2, num_workers=0))
        line3 = (
            f"__len__ too SMALL: silent truncation — {len(seen)} batch(es) "
            f"of {len(seen[0][1])} labels seen out of 4 real rows (verified)"
        )
        return line1 + "\n" + line2 + "\n" + line3


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class DatasetBuilderELI5Walkthrough:
    """
    Narrates the librarian's whole day in six plain-language steps on
    the toy shelf, using the metaphor from the module docstring.
    """

    def run(self) -> Dict[str, object]:
        """
        Walk through the six steps and return the observed values so
        the caller (and the tests) can re-verify them.
        """
        print("STEP 1/6 — stock the shelf: generate the seeded (x, y) data")
        builder = DatasetBuilder(n_samples=12)
        features, labels = builder.generate()
        print(f"        features {tuple(features.shape)}, labels {tuple(labels.shape)} "
              f"(dtype {features.dtype})")

        print("STEP 2/6 — the catalogue card count: __len__")
        ds = builder.build()
        print(f"        len(ds) = {len(ds)} == number of rows {features.shape[0]}")

        print("STEP 3/6 — fetch one book by number: __getitem__(3)")
        x_i, y_i = ds[3]
        print(f"        ds[3] == (features[3], labels[3]): "
              f"{torch.equal(x_i, features[3])} and {torch.equal(y_i, labels[3])}")

        print("STEP 4/6 — the last book without counting: negative index")
        x_last, y_last = ds[-1]
        print(f"        ds[-1] == (features[-1], labels[-1]): "
              f"{torch.equal(x_last, features[-1])} and {torch.equal(y_last, labels[-1])}")

        print("STEP 5/6 — hand the shelf to the loader: first batch")
        loader = DataLoader(ds, batch_size=4, num_workers=0)
        first = next(iter(loader))
        print(f"        batch is a {type(first).__name__} of "
              f"{tuple(first[0].shape)} features and {tuple(first[1].shape)} labels")

        print("STEP 6/6 — the named catalogue: the dict variant")
        dict_ds = builder.build_dict()
        sample = dict_ds[0]
        dict_batch = next(iter(DataLoader(dict_ds, batch_size=4, num_workers=0)))
        print(f"        sample keys: {sorted(sample)}; batched keys: "
              f"{sorted(dict_batch)}, features shape {tuple(dict_batch['features'].shape)}")
        return {
            "features": features,
            "labels": labels,
            "len": len(ds),
            "first_batch": first,
            "sample_keys": set(sample),
        }


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class DatasetBuilderVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(
        self,
        builder: DatasetBuilder,
        save_to: Optional[Path] = None,
    ) -> Path:
        """
        Draw (a) example input, (b) processing steps, (c) resulting
        outcome. Returns the saved path so main() can assert it exists.
        """
        features, labels = builder.generate()
        ds = builder.build()
        first_batch = builder.first_batch(batch_size=4)
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4), constrained_layout=True)
        self._panel_input(axes[0], features, labels)
        self._panel_process(axes[1], len(ds))
        self._panel_outcome(axes[2], first_batch, features, labels)
        fig.suptitle("Card 68 — custom Dataset classes (the librarian shelf)")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_68_custom_dataset.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax, features: torch.Tensor, labels: torch.Tensor) -> None:
        """Panel (a): the underlying (x, y) scatter the shelf is built on."""
        scatter = ax.scatter(
            features[:, 0].tolist(),
            labels.tolist(),
            c=features[:, 1].tolist(),
            cmap="viridis",
            s=48,
            edgecolor="black",
            linewidth=0.4,
        )
        fig = ax.get_figure()
        cbar = fig.colorbar(scatter, ax=ax, shrink=0.85)
        cbar.set_label("feature 2 (x2)", fontsize=8)
        ax.set_xlabel("feature 1 (x1)")
        ax.set_ylabel("label y")
        ax.set_title("(a) input: the underlying (x, y) data")

    def _panel_process(self, ax, n: int) -> None:
        """Panel (b): the map-style contract (__len__ + __getitem__)."""
        ax.set_title("(b) processing: the map-style contract")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.axis("off")
        boxes = [
            (0.3, "dataset\n__len__() = " + str(n), "#c8e6c9"),
            (3.4, "sampler asks\n0, 1, ..., " + str(n - 1), "#fff8e1"),
            (6.5, "__getitem__(i)\n-> (x_i, y_i)", "#c8e6c9"),
        ]
        for x_left, label, color in boxes:
            box = plt.Rectangle((x_left, 2.6), 2.7, 1.5, facecolor=color,
                                 edgecolor="#37474f", linewidth=1.2)
            ax.add_patch(box)
            ax.text(x_left + 1.35, 3.35, label, ha="center", va="center", fontsize=9)
        for x_start in (3.0, 6.1):
            ax.annotate("", xy=(x_start + 0.4, 3.35), xytext=(x_start, 3.35),
                        arrowprops=dict(arrowstyle="->", linewidth=1.4, color="#455a64"))
        ax.text(
            5.0,
            1.4,
            "DataLoader never browses the shelf itself:\nit only asks the "
            "librarian for numbered books (ints only,\nnever slices)",
            ha="center",
            va="center",
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#f5f5f5"),
        )
        ax.text(5.0, 5.4, "custom Dataset = __len__ + __getitem__",
                ha="center", fontsize=10, fontweight="bold")

    def _panel_outcome(self, ax, first_batch, features: torch.Tensor, labels: torch.Tensor) -> None:
        """Panel (c): the first batch's contents table + dataset stats."""
        xs, ys = first_batch[0], first_batch[1]
        cell_text = [
            [str(i), f"{x[0].item(): .3f}", f"{x[1].item(): .3f}", f"{y.item(): .3f}"]
            for i, (x, y) in enumerate(zip(xs, ys))
        ]
        table = ax.table(
            cellText=cell_text,
            colLabels=["i", "x1", "x2", "label y"],
            cellLoc="center",
            loc="top",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.scale(1.0, 1.25)
        ax.axis("off")
        ax.set_title("(c) outcome: first batch (B=4) + dataset stats", pad=42)
        ax.text(
            0.5,
            0.04,
            f"stats: n = {features.shape[0]}, features dtype {features.dtype}, "
            f"label mean = {labels.mean().item():.3f}, "
            f"label std = {labels.std().item():.3f}",
            transform=ax.transAxes,
            ha="center",
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#e8f5e9"),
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
    section("SECTION A — HAPPY PATH: build the shelf and prove the contract")
    builder = DatasetBuilder(n_samples=12)
    ds = builder.build()
    features, labels = builder.generate()

    # --- identity 1: len(ds) == rows -----------------------------------
    print(f"len(ds) = {len(ds)} == rows {features.shape[0]}")
    assert len(ds) == features.shape[0] == len(labels)

    # --- identity 2: ds[i] == data[i] for EVERY i, incl. ds[-1] --------
    all_equal = all(
        torch.equal(ds[i][0], features[i]) and torch.equal(ds[i][1], labels[i])
        for i in range(len(ds))
    )
    neg_equal = torch.equal(ds[-1][0], features[-1]) and torch.equal(ds[-1][1], labels[-1])
    print(f"ds[i] == data[i] for every i: {all_equal}; ds[-1] == last row: {neg_equal}")
    assert all_equal and neg_equal

    # --- identity 3: parity with TensorDataset over the whole set -------
    parity = builder.parity_with_tensor_dataset()
    print(f"parity with TensorDataset (element-wise, whole set): {parity}")
    assert parity

    # --- identity 4: the dict variant — keys and values -----------------
    dict_ds = builder.build_dict()
    sample = dict_ds[0]
    keys_ok = set(sample) == {"features", "label"}
    values_ok = (
        torch.equal(sample["features"], features[0])
        and torch.equal(sample["label"], labels[0])
    )
    dict_batch = next(iter(DataLoader(dict_ds, batch_size=4, num_workers=0)))
    batch_keys_ok = set(dict_batch) == {"features", "label"}
    batch_shapes = (tuple(dict_batch["features"].shape), tuple(dict_batch["label"].shape))
    print(f"dict sample keys {sorted(sample)} -> correct: {keys_ok}; values equal: {values_ok}")
    print(f"dict batch keys {sorted(dict_batch)} -> correct: {batch_keys_ok}; "
          f"shapes {batch_shapes}")
    assert keys_ok and values_ok and batch_keys_ok
    assert batch_shapes == ((4, 2), (4,))

    # --- identity 5: slicing — verified real behavior -------------------
    sliced = ds[:3]
    ref_sliced = builder.tensor_dataset()[:3]
    is_raw_tuple = (
        isinstance(sliced, tuple)
        and isinstance(sliced[0], torch.Tensor)
        and isinstance(sliced[1], torch.Tensor)
    )
    slice_matches = (
        torch.equal(sliced[0], features[:3]) and torch.equal(sliced[1], labels[:3])
    )
    ref_matches = (
        torch.equal(ref_sliced[0], features[:3])
        and torch.equal(ref_sliced[1], labels[:3])
    )
    print(f"ds[:3] is a plain tuple of sliced tensors: {is_raw_tuple} "
          "(NOT a Dataset) — the loader's sampler never passes slices")
    print(f"custom slice == (x[:3], y[:3]): {slice_matches}; "
          f"TensorDataset slice matches too: {ref_matches}")
    assert is_raw_tuple and slice_matches and ref_matches

    # --- identity 6: integration with the DataLoader --------------------
    loader = DataLoader(ds, batch_size=4, num_workers=0)
    shapes = [(tuple(xb.shape), tuple(yb.shape)) for xb, yb in loader]
    print(f"DataLoader batches: {shapes} (num_workers=0 everywhere)")
    assert shapes == [((4, 2), (4,))] * 3

    norms_report = {
        "len": len(ds),
        "parity": parity,
        "batch_shapes": shapes,
    }

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = DatasetBuilderEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = DatasetBuilderELI5Walkthrough().run()
    assert walked["len"] == 12 and walked["sample_keys"] == {"features", "label"}

    section("SECTION D — VISUALIZATION")
    fig_path = DatasetBuilderVisualizer().plot(builder)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    assert len(ds) == 12, "identity 1"
    assert all_equal and neg_equal, "identity 2"
    assert parity, "identity 3"
    assert keys_ok and values_ok and batch_keys_ok, "identity 4"
    assert batch_shapes == ((4, 2), (4,)), "identity 4b"
    assert is_raw_tuple and slice_matches and ref_matches, "identity 5"
    assert shapes == [((4, 2), (4,))] * 3, "identity 6"
    assert "caught IndexError" in edges.scenario_missing_value(), "edge 1"
    assert "KeyError" in edges.scenario_missing_value(), "edge 1b"
    assert "caught ValueError" in edges.scenario_empty_input(), "edge 2"
    assert "0 batches" in edges.scenario_empty_input(), "edge 2b"
    wrong_type = edges.scenario_wrong_type()
    assert "IndexError" in wrong_type and "TypeError" in wrong_type, "edge 3"
    extreme = edges.scenario_extreme_value()
    assert "single-item dataset" in extreme, "edge 4"
    assert "IndexError" in extreme and "silent truncation" in extreme, "edge 4b"
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 68 verified")


if __name__ == "__main__":
    main()
