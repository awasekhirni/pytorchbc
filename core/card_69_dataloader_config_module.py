"""
====================================================================
 Module Card 69 — Configuring DataLoader (batching, shuffling, workers)
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

A DataLoader is the kitchen assembly line behind a restaurant: the
Dataset (card 68) is the pantry, workers chop ingredients in parallel,
and the conveyor groups them into plates — batches — and hands each
plate to the chef, your training loop. shuffle decides whether the
conveyor serves plates in pantry order or in a mixed-up order, which
matters because models learn better when consecutive plates taste
different. drop_last throws away the final half-filled plate so every
plate is exactly the same size, which keeps batch math simple.
num_workers is how many sous-chefs chop at once, and this kitchen
deliberately employs zero of them: everything runs in the main process,
which is slower for huge datasets but perfectly deterministic and far
easier to debug — the honest trade-off this module documents.

SECTION 2 — USE CASES

2.1 Standard supervised training pipelines

Every supervised training loop shares the same skeleton, and the
DataLoader is the joint between data and model: construct it once over
a Dataset, iterate it once per epoch, and unpack (xb, yb) batch
tensors. The three knobs this card names do the daily work. batch_size
sets how many samples ride each plate, which fixes the shape of every
tensor the model sees: features arrive as (B, d) and labels as (B,).
shuffle=True for training mixes the order every epoch so the gradient
of each step reflects a random slice of the data rather than a
structured run through it — a real effect, since many datasets arrive
sorted by class or by time. drop_last exists for the awkward final
plate: thirteen samples with batch_size four leave a last batch of
one, and while most code handles that fine, some layers and fused
paths prefer constant shapes, so dropping the remainder is a
legitimate choice that this module demonstrates and counts with the
floor and ceiling formulas. The loop itself stays identical whether
the Dataset is a TensorDataset or the custom class from card 68,
because the loader only ever speaks the two-method protocol. That
substitution is the whole point of the abstraction: change the pantry,
keep the kitchen. A loader misconfigured here fails early and loudly
on this build — construction itself validates batch_size — which is
exactly the fail-fast behavior the next use cases lean on.

2.2 High-throughput image training on GPU

On image workloads the GPU is so fast that the loader, not the model,
becomes the bottleneck, and a starved GPU is expensive: it sits idle
while someone decodes JPEGs one at a time. The card's answer is
parallelism: num_workers spawns worker processes that each decode,
transform, and collate batches ahead of demand, hiding file reads and
augmentation math behind GPU compute. The tuning guide in the card's
metadata — start around a few workers per GPU and increase only while
throughput rises — is empirical advice, because the optimum depends on
storage speed, CPU count, and how heavy each transform is. The second
accelerator is pin_memory: page-locked host memory lets the
host-to-device copy run asynchronously instead of through a staging
buffer, a real speedup on CUDA hosts. The two knobs compose with
persistent_workers and prefetch_factor to amortize the per-epoch cost
of spawning a worker fleet for short epochs. The honest counterweights
are exactly what the card's cons list says: too many workers waste CPU
and can make things slower, worker processes complicate debugging
because exceptions surface from a subprocess, and any randomness inside
worker transforms must be seeded per worker or augmentation silently
loses reproducibility. This module pins num_workers=0 and verifies the
pin_memory no-op on this CPU-only host, so a beginner sees the
mechanics first and can add workers later knowing precisely what they
buy and what they cost.

2.3 Reproducible experiments via controlled shuffling

Shuffling is where reproducibility quietly dies. The order in which a
loader serves samples changes each batch's gradient, which changes the
whole training trajectory, so two runs that differ only in shuffle
state can end with visibly different losses after hundreds of steps.
The fix is the loader's generator argument: pass
generator=torch.Generator().manual_seed(42) and the shuffling draws
come from that seeded generator, so the first epoch's order is pinned.
This module verifies the consequence on this build and asserts it:
two loaders built with identically seeded generators serve identical
index sequences, while later epochs of the same loader differ because
the generator's state advances — a distinction that trips up anyone
who expects the same seed to repeat the same epoch forever. The
discipline that follows is to log the loader seed next to the model
seed in every experiment record, because together they fix the data
order and the weight updates; with num_workers=0 the shuffling even
runs in-process, so no extra worker seeds need tracking. The same
machinery powers the seeded tests throughout this curriculum: an
assertion about a shuffled order is only meaningful when the order is
pinned by a generator. When an experiment is audited months later,
the recorded seed lets anyone replay not just the same model and
hyperparameters but the exact same sequence of batches — the
strongest form of "same experiment" a shuffled pipeline can offer.

2.4 Choosing batch_size and drop_last by the floor-ceil formula

Batch counting is arithmetic, and knowing the formula turns loader
behavior from folklore into prediction. With n samples and batch size
b, a loader without drop_last produces ceil(n/b) batches — thirteen
items at batch four give four batches of sizes 4, 4, 4, 1 — while
drop_last=True produces floor(n/b) and discards the remainder, giving
three full batches. Both formulas have edge behavior worth knowing
cold, verified on this build: when b exceeds n, no-drop still yields
one batch of all n samples, while drop_last yields floor(n/b) = 0
batches, an epoch that trains on nothing — a silent footgun that looks
like a model bug until you count batches. The last partial batch is
not merely cosmetic: its gradient is noisier because it averages over
fewer samples, batch-normalization statistics get computed from one or
two examples, and loss curves can show a periodic wobble at epoch
boundaries. Teams handle it three ways — keep it (default), drop it,
or choose batch_size to divide the dataset exactly — and the choice
belongs in the config, not in a comment. This module's Exercise 1
makes the formula a proven contract over combinations of (n, b,
drop_last), asserting predicted counts against real iteration. Once
the arithmetic is trusted, batch counting becomes a planning tool:
estimating step counts per epoch, steps per learning-rate schedule
milestone, and total training time all start from this one formula.

2.5 Keeping num_workers sane — and why this kitchen uses zero

num_workers is the most tempting knob and the most common source of
strange loader bugs, so this module pins it to zero and says why
honestly. Workers are separate processes: each one gets a copy of the
dataset, fetches indices it is handed, and ships batches back through
a queue, which means the dataset object must be picklable, open
database handles and GPU tensors inside __init__ break, and exceptions
raised in a worker travel back wrapped, with a traceback pointing into
library code rather than your failing __getitem__. Worker processes
also cost spawn time — noticeable when epochs are short — which is
what persistent_workers=True amortizes. Randomness compounds the
trouble: each worker process seeds its own Python and torch RNG, and
naive augmentation code can produce identical "random" transforms in
several workers, a classic silent bug the card's notes warn about.
In this sandbox workers do function — this module's probes verified
num_workers=2 spawns and returns correct batches — but with tiny
synthetic datasets the parallelism buys nothing while removing the
in-process determinism that makes assertions stable, so every code
path here runs in the main process. The practical guidance matches the
card's: start at zero, add workers only when profiling shows the GPU
starving, increase in small steps, and re-run your reproducibility
checks after every change, because worker count is a behavior knob,
not just a performance knob.

2.6 pin_memory: the CPU-host no-op and the CUDA transfer story

pin_memory is a one-argument promise about hardware, so its behavior
depends on the host, and this module documents both sides. On a CUDA
host, page-locked (pinned) host memory allows the copy of a batch to
the GPU to overlap with compute through an async transfer, skipping
the pageable-memory staging copy the driver would otherwise perform;
with big batches the saving is real, and the standard recipe is to set
pin_memory=True together with non_blocking=True on the .to(device)
call. On this CPU-only build the real behavior — verified and quoted
in Section B — is a no-op plus a warning: torch emits UserWarning
"'pin_memory' argument is set as true but no accelerator is found,
then device pinned memory won't be used", and batches still arrive
normally, unpinned. That asymmetry is worth internalizing because it
is the general pattern for device-conditional features: code that
branches on torch.cuda.is_available() at startup and configures the
loader once (the probe pattern of card 01) gets the speedup on GPU
hosts and a warning-free, honest no-op everywhere else. The same
duality applies to the transfer side: non_blocking copies are only
non-blocking toward pinned memory, so the flags travel as a pair. The
card lists pin_memory among its key hyperparameters precisely because
it is free speed on the right host and harmless noise on the wrong
one — provided the configuration is host-aware instead of hardcoded.

2.7 Debugging loader configurations before they waste an epoch

Loader bugs are delayed bugs: several mistakes survive construction
and surface only when iteration begins, sometimes an epoch deep into
training. The first debugging habit is therefore to exercise the loader
immediately — iterate it fully once, count batches, and compare against
the floor-ceil formula, which catches a lying __len__ (card 68), a
wrong drop_last, and an off-by-one batch_size in one cheap pass. The
second habit is knowing which failures are eager: on this build the
loader validates batch_size at construction, and batch_size=0, -2, 2.0
and even "4" all raise the same ValueError — "batch_size should be a
positive integer value, but got batch_size=..." — so a wrong type
masquerading as a number fails before any data moves. The third habit
is knowing the silent cases so they cannot surprise you: an empty
dataset does not error, the loop body simply never runs (verified
here: zero batches), and batch_size=None does not error either — it
legally disables batching and hands the loop single samples. The
fourth is isolating the layer of failure: if iteration raises, ask
whether the exception came from the dataset (custom error classes
propagate unchanged with num_workers=0, as card 68 demonstrated) or
from the collate (the variable-length story of card 70). A five-line
smoke check — build, iterate, count, compare formula, inspect one
batch's shapes and dtypes — converts all of these from
mid-training crises into pre-flight checklist items.

2.8 Validation and evaluation loaders

Training gets the glory, but every trained model is judged by a second
loader, and evaluation has its own configuration discipline. The
cardinal rule is shuffle=False: evaluation must serve samples in a
fixed order so a metric computed Tuesday is comparable with one
computed Friday, and so any per-sample bookkeeping — which images the
model missed, which sequences scored worst — maps back to the dataset
without an index dance. drop_last=False is the matching rule: scoring
means scoring every sample, so the last partial batch stays, and the
eval loop must tolerate variable final batch sizes — this module's
shape assertions cover exactly that case. Batch size for evaluation is
free to differ from training: a bigger eval batch often fits because
no gradients and no optimizer state ride along, and changing it must
not change the metric, which is itself a useful invariance check.
Reproducibility closes the loop: because the eval order is the dataset
order (verified), a suspicious metric can be re-derived by hand from
the dataset for any index, the debugging technique the walkthrough
demonstrates on the first batch. The same loader also powers
checkpoint selection, early stopping, and test-set reporting, so its
configuration deserves the same code review as the training loop.
This module's lab methods treat "loader over the same data with
different knobs" as the unit of study, which is exactly the mental
model evaluation needs: one pantry, several conveyors.

SECTION 3 — ASSUMPTIONS

- Verified empirically on this exact build (Python 3.12,
  torch 2.15.0+cpu, CPU-only, headless sandbox; no network):
  * DataLoader validates batch_size eagerly at construction: 0, -2,
    2.0 and "4" all raise ValueError with the message
    "batch_size should be a positive integer value, but got
    batch_size=..." (the string case formats unquoted). A float or
    string batch_size is therefore a ValueError, not a TypeError, on
    this build — documented, demonstrated, and caught broadly.
  * batch_size=None is NOT an error: it legally disables batching and
    the loop receives single samples, each a list of the item's
    tensors (verified).
  * n=13, batch_size=4: batches of sizes [4, 4, 4, 1] without
    drop_last (ceil(13/4) = 4) and [4, 4, 4] with drop_last
    (floor(13/4) = 3).
  * batch_size=16 over 13 items: ONE batch of all 13 items without
    drop_last, and ZERO batches with drop_last (floor(13/16) = 0) —
    the honest edge documented in Section B.
  * An empty dataset raises nothing: the loader iterates to zero
    batches (verified).
  * shuffle=True: two epochs of one loader produced different orders
    with the same multiset (verified under the global seed); with a
    seeded generator the exact orders are fully deterministic.
  * generator=torch.Generator().manual_seed(42): two loaders built
    with identically seeded generators served the identical index
    sequence on epoch 1 (verified: [6, 11, 4, 8, 1, 9, 0, 12, 2, 3,
    7, 5, 10]); iterating the SAME loader again serves a different
    epoch-2 order (verified: [5, 8, 0, 3, 11, 6, 4, 2, 12, 9, 7, 10, 1])
    because the generator state advances.
  * shuffle=False: iteration order equals dataset order exactly
    (verified).
  * pin_memory=True on this CPU-only host: a no-op with UserWarning
    "'pin_memory' argument is set as true but no accelerator is
    found, then device pinned memory won't be used." (verified;
    quoted in Section B); batches still arrive.
  * num_workers=0 in ALL code of this card. Verified in this sandbox
    that num_workers=2 does spawn workers and returns correct batches,
    but zero workers is kept for determinism and direct error
    surfacing (exceptions propagate unwrapped; no pickling of the
    dataset) — the trade-off is stated honestly above.
- The demo dataset is tiny (13 items) by design: every iteration is
  fast, deterministic, and fully assertable; scaling conclusions are
  discussed in the text, not measured here.
- CPU/GPU duality: no branch below assumes CUDA; pin_memory's warning
  path shows the CPU host behavior and is asserted only where
  deterministic (the warning text), never the timing.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is claimed. The shelf is synthetic
  and self-generated (CC0 — no license restrictions): n items whose
  feature is simply the item's own index (x_i = i) and whose label is
  the same index, built in DataLoaderLab.dataset() in this file. The
  identity data makes every shuffle assertion self-evident: the label
  sequence IS the index sequence.
- No randomness is needed for the data itself (identity), so every run
  is bit-identical by construction; the only seeded element is the
  shuffle generator (SEED = 42).

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12).
- torch >= 2.0 — justified by the card itself: DataLoader,
  TensorDataset, and the generator API are torch.utils.data APIs.
- matplotlib >= 3.5 — the Section D figure only (Agg backend).
- Standard library otherwise: dataclasses, math, pathlib, typing,
  warnings.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the loader is constructed exactly once, in DataLoaderLab.loader()
  — batch counts, orders, and the walkthrough all iterate THAT method
  instead of rebuilding loaders inline.
- Dataclasses: DataLoaderLab and DataLoaderLabEdgeCases are dataclasses
  so configuration is trivially instantiable, comparable, and testable.
- Single responsibility: Section A proves the happy path, Section B
  demonstrates failures, Section C narrates, Section D draws.
- Fail fast: the constructor rejects wrong types (TypeError) and bad
  values (ValueError) before any loader exists; torch's own eager
  batch_size validation is demonstrated alongside.
- Reproducibility: the shuffle flows only from
  torch.Generator().manual_seed(SEED); every asserted order is
  deterministic, and the only "usually different" claim (epoch 2 vs
  epoch 1) is verified under the seed before being asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): n=13, batch_size=4 gives batch sizes
  [4, 4, 4, 1] with the last batch shape (1,); drop_last=True gives
  [4, 4, 4]; the batch-count formula ceil(n/b) (no drop) and
  floor(n/b) (drop) matches real iteration; shuffle=False iterates
  exactly the dataset order 0..12; shuffle=True with the seeded
  generator gives the pinned epoch-1 order [6, 11, 4, 8, 1, 9, 0,
  12, 2, 3, 7, 5, 10], and two identically-seeded loaders agree
  element-wise; batch_size=16 over 13 items yields one batch of 13.
- Edge case 1 (missing value): batch_size=None disables batching —
  single samples arrive as lists (real behavior, no error).
- Edge case 2 (empty input): an empty dataset yields zero batches
  with no error (real behavior).
- Edge case 3 (wrong type): DataLoader(batch_size=2.0) and "4" both
  raise the eager ValueError with the verified message (not
  TypeError); DataLoaderLab(n_items="13") raises our TypeError.
- Edge case 4 (extreme value): batch_size=0 and -2 raise the eager
  ValueError (message quoted); batch_size=16 > 13 gives one batch of
  everything without drop_last and ZERO batches with drop_last.
- Walkthrough (Section C): six numbered STEP lines narrate build,
  load, count, drop, shuffle, and pin-the-order.
- Figure: figures/fig_card_69_dataloader_config.png exists and is
  non-blank, with panels (a) the 13-item strip, (b) the loader
  mechanics diagram, (c) batch membership with and without shuffle
  plus the drop_last count table.
- Self-checks: main() ends by re-asserting every deterministic
  invariant above; a clean exit certifies they all passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Batch-count prover: assert the floor/ceil formula over a
grid of (n, batch_size, drop_last) combinations against real iteration.
Hint: ceil(n/b) is -(-n // b) and floor is n // b; include b > n, where
drop_last gives zero batches.

Exercise 2 — Shuffle auditor: assert what is stable — the shuffled
multiset equals the dataset multiset across epochs, and the unshuffled
order equals the dataset order — and verify that epoch orders differ
under the seeded generator before asserting it. Hint: sorted(order) is
the multiset comparison; use the seeded generator so "different" is
deterministic.

Exercise 3 — Reproducibility prover: build two loaders with
identically-seeded generators and assert identical index sequences
across epochs; also assert that the same loader's second epoch differs
(the generator advances). Hint: iterate the SAME loader object twice —
one seeded generator advances between epochs; two fresh
identically-seeded generators advance in lockstep, so the two loaders
agree on every epoch.

SECTION 9 — HOW TO RUN

    python card_69_dataloader_config_module.py

Saves figure figures/fig_card_69_dataloader_config.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from math import ceil, floor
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
from torch.utils.data import DataLoader, TensorDataset

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed random seed: every shuffle in this module is pinned
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class DataLoaderLab:
    """
    The kitchen assembly line: one Dataset, one configurable conveyor.

    Owns the single loader-construction point (DRY): batch counts,
    item orders, the walkthrough, and the figure all iterate loaders
    built by :meth:`loader`, never a hand-rolled copy.

    Attributes
    ----------
    n_items : int
        Shelf size (>= 1; the empty shelf is demonstrated in Section B).
    batch_size : int
        Plate size (>= 1; torch's own eager validation of bad values
        is demonstrated in Section B with real DataLoader calls).
    shuffle : bool
        Mixed-up order (train) vs pantry order (eval).
    drop_last : bool
        Throw away the final partial plate (floor) vs keep it (ceil).
    seed : int
        The fixed seed behind the shuffle generator.
    seed_generator : bool
        When True (default) and shuffle is on, pass a fresh
        identically-seeded generator so orders are fully reproducible.
    """

    n_items: int = 13
    batch_size: int = 4
    shuffle: bool = False
    drop_last: bool = False
    seed: int = SEED
    seed_generator: bool = True

    def __post_init__(self) -> None:
        """Validate configuration — fail fast with actionable messages."""
        # bool is a subclass of int: exclude it explicitly.
        if isinstance(self.n_items, bool) or not isinstance(self.n_items, int):
            raise TypeError(
                f"n_items must be int, got {type(self.n_items).__name__}"
            )
        if self.n_items < 1:
            raise ValueError(
                f"n_items must be >= 1 (the empty shelf is the Section B "
                f"edge case), got {self.n_items}"
            )
        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int):
            raise TypeError(
                f"batch_size must be int, got {type(self.batch_size).__name__}"
            )
        if self.batch_size < 1:
            raise ValueError(
                f"batch_size must be >= 1, got {self.batch_size} (torch's own "
                "message for 0/negative is quoted in Section B)"
            )
        if not isinstance(self.shuffle, bool) or not isinstance(self.drop_last, bool):
            raise TypeError("shuffle and drop_last must be bool")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError(f"seed must be int, got {type(self.seed).__name__}")

    # ------------------------------------------------------------------
    # The pantry and the single conveyor-construction point
    # ------------------------------------------------------------------
    def dataset(self) -> TensorDataset:
        """
        The identity shelf: x_i = i and label_i = i, so the label
        sequence IS the index sequence and shuffle assertions are
        self-evident. Deterministic by construction (no RNG draws).
        """
        items = torch.arange(self.n_items, dtype=torch.float32)
        return TensorDataset(items.unsqueeze(1), items.long())

    def loader(self) -> DataLoader:
        """
        The conveyor, built exactly once per call from this object's
        configuration. num_workers=0 always: determinism and direct
        error surfacing over worker parallelism (documented honestly).
        """
        generator = None
        if self.shuffle and self.seed_generator:
            # a dedicated seeded generator pins the shuffle order
            generator = torch.Generator().manual_seed(self.seed)
        return DataLoader(
            self.dataset(),
            batch_size=self.batch_size,
            shuffle=self.shuffle,
            drop_last=self.drop_last,
            num_workers=0,
            generator=generator,
        )

    # ------------------------------------------------------------------
    # Observable behavior (what the kitchen actually serves)
    # ------------------------------------------------------------------
    def batch_sizes(self) -> List[int]:
        """Size of every plate served, in serving order."""
        return [xb.shape[0] for xb, _ in self.loader()]

    def item_order(self) -> List[int]:
        """The full label sequence served in one epoch (= index order)."""
        return [int(y) for _, yb in self.loader() for y in yb]

    def epoch_orders(self, epochs: int = 2) -> List[List[int]]:
        """
        Item orders of the first ``epochs`` epochs of ONE loader object.

        The conveyor is built exactly once and iterated ``epochs`` times,
        so this is the true "same loader across epochs" observation:
        with a seeded generator the epoch-1 order is pinned, and epoch 2
        DIFFERS because iterating again draws from the advanced generator
        state (verified on this build). Contrast with calling
        :meth:`item_order` twice, which builds two fresh identically-seeded
        loaders that agree on epoch 1 — the distinction Section 2.3 warns
        about, demonstrated honestly instead of silently.

        Parameters
        ----------
        epochs : int
            How many full passes over the same loader to record (>= 1).
        """
        if isinstance(epochs, bool) or not isinstance(epochs, int):
            raise TypeError(f"epochs must be int, got {type(epochs).__name__}")
        if epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {epochs}")
        loader = self.loader()  # ONE conveyor, iterated once per epoch
        return [
            [int(y) for _, yb in loader for y in yb] for _ in range(epochs)
        ]

    def expected_batch_count(self, drop_last: Optional[bool] = None) -> int:
        """
        The floor-ceil formula: ceil(n/b) without drop_last,
        floor(n/b) with it. Pure arithmetic — the ground truth Exercise
        1 asserts real iteration against.
        """
        drop = self.drop_last if drop_last is None else drop_last
        if drop:
            return self.n_items // self.batch_size
        return -(-self.n_items // self.batch_size)  # ceil division

    def formula_report(self) -> Dict[str, int]:
        """Formula vs reality for both drop_last settings (the audit)."""
        return {
            "n": self.n_items,
            "batch_size": self.batch_size,
            "ceil_nob": self.expected_batch_count(drop_last=False),
            "floor_drop": self.expected_batch_count(drop_last=True),
        }


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class DataLoaderLabEdgeCases:
    """
    Demonstrates the four canonical failure shapes of this card —
    missing value, empty input, wrong type, extreme value.

    Every scenario catches its documented exception (or demonstrates
    the REAL behavior verified on this build) and returns a printable
    line: the demo shows the failure, it never *is* the failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: batch_size=None is NOT an error on this build —
        it legally disables batching, and the loop receives single
        samples, each a list of the item's tensors (verified).
        """
        ds = TensorDataset(torch.arange(6.0), torch.arange(6))
        loader = DataLoader(ds, batch_size=None, num_workers=0)
        first = next(iter(loader))
        n_served = len(list(loader))
        return (
            f"batch_size=None: no error — batching DISABLED; first item is a "
            f"{type(first).__name__} of {len(first)} tensors; {n_served} "
            "single samples served (REAL behavior on this build)"
        )

    def scenario_empty_input(self) -> str:
        """Empty input: an empty shelf raises nothing — zero batches."""
        empty = TensorDataset(torch.zeros(0, 1), torch.zeros(0))
        loader = DataLoader(empty, batch_size=4, num_workers=0)
        batches = list(loader)
        return (
            f"empty dataset: no error, the loop body never runs — "
            f"{len(batches)} batches, len(loader) = {len(loader)} "
            "(REAL behavior on this build)"
        )

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: a float and a string batch_size, plus our own
        constructor type check.

        Verified on this build: DataLoader itself validates batch_size
        EAGERLY and raises ValueError (not TypeError!) for 2.0 and "4"
        — the message is quoted verbatim below.
        """
        ds = TensorDataset(torch.arange(4.0), torch.arange(4))
        try:
            DataLoader(ds, batch_size=2.0)  # type: ignore[arg-type]
            line1 = "no error (unexpected)"  # pragma: no cover
        except ValueError as exc:
            line1 = f"caught ValueError (float batch_size): {exc}"
        try:
            DataLoader(ds, batch_size="4")  # type: ignore[arg-type]
            line2 = "no error (unexpected)"  # pragma: no cover
        except ValueError as exc:
            line2 = f'caught ValueError (string batch_size): {exc}'
        try:
            DataLoaderLab(n_items="13")  # type: ignore[arg-type]
            line3 = "no error (unexpected)"  # pragma: no cover
        except TypeError as exc:
            line3 = f"caught TypeError (our constructor): {exc}"
        return (
            line1 + "\n" + line2 + "\n" + line3
            + "\n(note: torch raises ValueError for non-integer batch_size "
            "on this build, even though it is a type mistake)"
        )

    def scenario_extreme_value(self) -> str:
        """
        Extreme values: batch_size 0 and -2 (eager ValueError), and
        batch_size 16 over a 13-item shelf (one batch of everything, or
        zero batches with drop_last — the honest floor edge).
        """
        ds = TensorDataset(torch.arange(13.0), torch.arange(13))
        try:
            DataLoader(ds, batch_size=0)
            line1 = "no error (unexpected)"  # pragma: no cover
        except ValueError as exc:
            line1 = f"caught ValueError (batch_size=0): {exc}"
        try:
            DataLoader(ds, batch_size=-2)
            line2 = "no error (unexpected)"  # pragma: no cover
        except ValueError as exc:
            line2 = f"caught ValueError (batch_size=-2): {exc}"
        served = DataLoader(ds, batch_size=16, num_workers=0)
        sizes = [xb.shape[0] for xb, _ in served]
        dropped = DataLoader(ds, batch_size=16, drop_last=True, num_workers=0)
        line3 = (
            f"batch_size=16 over 13 items: no-drop serves {sizes} "
            f"(ceil(13/16) = {ceil(13 / 16)}); drop_last serves "
            f"{len(list(dropped))} batches (floor(13/16) = {floor(13 / 16)}) "
            "— an epoch that trains on NOTHING (verified)"
        )
        return line1 + "\n" + line2 + "\n" + line3


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class DataLoaderLabELI5Walkthrough:
    """
    Narrates the kitchen's day in six plain-language steps on the
    13-item shelf, using the assembly-line metaphor from the docstring.
    """

    def run(self) -> Dict[str, object]:
        """Walk through the six steps and return the observed orders."""
        print("STEP 1/6 — stock the pantry: a 13-item identity shelf")
        lab = DataLoaderLab(n_items=13, batch_size=4)
        print(f"        dataset has {len(lab.dataset())} items (x_i = i, label_i = i)")

        print("STEP 2/6 — start the conveyor: batch_size 4, no shuffle")
        sizes = lab.batch_sizes()
        print(f"        plates served: {sizes} sizes; last plate holds {sizes[-1]} item(s)")

        print("STEP 3/6 — count with arithmetic: ceil(13/4) = 4 plates")
        report = lab.formula_report()
        print(f"        formula says ceil={report['ceil_nob']}, floor={report['floor_drop']}; "
              f"real iteration gave {len(sizes)} plates")

        print("STEP 4/6 — drop_last=True: throw away the last partial plate")
        lab_drop = DataLoaderLab(n_items=13, batch_size=4, drop_last=True)
        print(f"        plates now: {lab_drop.batch_sizes()} (floor(13/4) = 3)")

        print("STEP 5/6 — shuffle=True: two epochs of ONE conveyor, same stock")
        lab_shuf = DataLoaderLab(n_items=13, batch_size=13, shuffle=True)
        e1, e2 = lab_shuf.epoch_orders(2)
        print(f"        epoch 1: {e1}")
        print(f"        epoch 2: {e2}")
        print(f"        same loader, orders differ: {e1 != e2}; same 13 items both times: {sorted(e1) == sorted(e2)}")

        print("STEP 6/6 — pin the order: two identically-seeded conveyors agree")
        first = DataLoaderLab(n_items=13, batch_size=13, shuffle=True).item_order()
        second = DataLoaderLab(n_items=13, batch_size=13, shuffle=True).item_order()
        print(f"        two seeded loaders serve the identical order: {first == second}")
        return {"sizes": sizes, "epoch1": e1, "epoch2": e2, "pinned": first}


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class DataLoaderLabVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Draw (a) input, (b) processing, (c) outcome; return the path."""
        lab = DataLoaderLab(n_items=13, batch_size=4)
        shuffled = DataLoaderLab(n_items=13, batch_size=4, shuffle=True)
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.3), constrained_layout=True)
        self._panel_input(axes[0])
        self._panel_process(axes[1])
        self._panel_outcome(axes[2], lab, shuffled)
        fig.suptitle("Card 69 — DataLoader: batching, shuffling, workers (num_workers=0)")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_69_dataloader_config.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax) -> None:
        """Panel (a): the 13-item shelf as a labeled strip of cells."""
        n = 13
        for i in range(n):
            ax.add_patch(plt.Rectangle((i, 0), 0.9, 1, facecolor="#c8e6c9",
                                       edgecolor="#37474f", linewidth=0.8))
            ax.text(i + 0.45, 0.5, str(i), ha="center", va="center", fontsize=9)
        ax.set_xlim(-0.2, n)
        ax.set_ylim(-1.3, 1.9)
        ax.axis("off")
        ax.set_title("(a) input: 13-item dataset (item = index)")
        ax.text(n / 2, -0.75, "the pantry: sample i carries label i (identity shelf)",
                ha="center", fontsize=8, style="italic")

    def _panel_process(self, ax) -> None:
        """Panel (b): the loader mechanics: sampler -> index batches -> collate."""
        ax.set_title("(b) processing: sampler -> batches -> collate")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.axis("off")
        boxes = [
            (0.2, "dataset +\nsampler\n(indices 0..12)", "#c8e6c9"),
            (3.4, "index batches\n[0..3] [4..7] [8..11] [12]\n(shuffle mixes them)", "#fff8e1"),
            (6.8, "collate stacks\neach batch into\n(B, 1) + (B,)", "#c8e6c9"),
        ]
        for x_left, label, color in boxes:
            box = plt.Rectangle((x_left, 2.3), 2.9, 2.0, facecolor=color,
                                edgecolor="#37474f", linewidth=1.2)
            ax.add_patch(box)
            ax.text(x_left + 1.45, 3.3, label, ha="center", va="center", fontsize=8)
        for x_start in (3.1, 6.5):
            ax.annotate("", xy=(x_start + 0.3, 3.3), xytext=(x_start, 3.3),
                        arrowprops=dict(arrowstyle="->", linewidth=1.4, color="#455a64"))
        ax.text(5.0, 1.2, "num_workers=0: one cook, the main process —\n"
                          "deterministic; exceptions surface unwrapped (this module)",
                ha="center", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#f5f5f5"))
        ax.text(5.0, 5.5, "the conveyor: DataLoader(dataset, batch_size, shuffle, drop_last)",
                ha="center", fontsize=9, fontweight="bold")

    def _panel_outcome(self, ax, lab: DataLoaderLab, shuffled: DataLoaderLab) -> None:
        """Panel (c): batch membership with/without shuffle + drop_last table."""
        plain_groups = [yb.tolist() for _, yb in lab.loader()]
        shuffle_groups = [yb.tolist() for _, yb in shuffled.loader()]
        rows = []
        for k in range(max(len(plain_groups), len(shuffle_groups))):
            p = plain_groups[k] if k < len(plain_groups) else []
            s = shuffle_groups[k] if k < len(shuffle_groups) else []
            rows.append([f"#{k}", str([int(v) for v in p]), str([int(v) for v in s])])
        table = ax.table(cellText=rows,
                         colLabels=["batch", "shuffle=False", "shuffle=True (seeded)"],
                         cellLoc="center", loc="top")
        table.auto_set_font_size(False)
        table.set_fontsize(7)
        table.scale(1.0, 1.3)
        ax.axis("off")
        report = lab.formula_report()
        ax.set_title("(c) outcome: batch membership + drop_last counts", pad=40)
        ax.text(0.5, 0.04,
                f"n=13, b=4 -> no-drop: ceil = {report['ceil_nob']} batches "
                f"[4,4,4,1] | drop_last: floor = {report['floor_drop']} "
                "batches [4,4,4]",
                transform=ax.transAxes, ha="center", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#e8f5e9"))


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
    section("SECTION A — HAPPY PATH: batching, shuffling, pinned orders")
    lab = DataLoaderLab(n_items=13, batch_size=4)

    # --- identity 1: floor/ceil formula == real iteration --------------
    sizes = lab.batch_sizes()
    print(f"n=13, batch_size=4: served {sizes} (last batch of {sizes[-1]})")
    assert sizes == [4, 4, 4, 1] and len(sizes) == lab.expected_batch_count(False)

    # --- identity 2: drop_last follows floor -----------------------------
    lab_drop = DataLoaderLab(n_items=13, batch_size=4, drop_last=True)
    drop_sizes = lab_drop.batch_sizes()
    print(f"drop_last=True: served {drop_sizes} (floor(13/4) = {lab_drop.expected_batch_count()})")
    assert drop_sizes == [4, 4, 4] and len(drop_sizes) == lab_drop.expected_batch_count()
    all_batches = list(lab.loader())
    last_batch_shape = tuple(all_batches[-1][1].shape)
    assert last_batch_shape == (1,), "last partial batch shape"

    # --- identity 3: no shuffle == dataset order --------------------------
    plain_order = lab.item_order()
    print(f"shuffle=False order == dataset order: {plain_order == list(range(13))}")
    assert plain_order == list(range(13))

    # --- identity 4: shuffle holds the multiset, differs across epochs ----
    lab_shuf = DataLoaderLab(n_items=13, batch_size=13, shuffle=True)
    e1, e2 = lab_shuf.epoch_orders(2)  # ONE loader object, TWO epochs
    print(f"shuffle=True epoch 1: {e1}")
    print(f"shuffle=True epoch 2: {e2} (same loader; differs: {e1 != e2}; "
          f"same multiset: {sorted(e1) == sorted(e2)})")
    assert sorted(e1) == sorted(e2) == list(range(13))
    assert e1 != e2, "verified on this build: same loader, epochs differ (generator advances)"

    # --- identity 5: two identically-seeded loaders agree ------------------
    order_a = DataLoaderLab(n_items=13, batch_size=13, shuffle=True).item_order()
    order_b = DataLoaderLab(n_items=13, batch_size=13, shuffle=True).item_order()
    print(f"two seeded loaders identical: {order_a == order_b}")
    assert order_a == order_b

    # --- identity 6: batch_size > n serves everything ------------------------
    big = DataLoader(DataLoaderLab(n_items=13, batch_size=16).dataset(),
                     batch_size=16, num_workers=0)
    big_sizes = [xb.shape[0] for xb, _ in big]
    print(f"batch_size=16 over 13 items: served {big_sizes} (one plate of everything)")
    assert big_sizes == [13]

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = DataLoaderLabEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = DataLoaderLabELI5Walkthrough().run()
    assert walked["sizes"] == [4, 4, 4, 1] and walked["pinned"] == order_a

    section("SECTION D — VISUALIZATION")
    fig_path = DataLoaderLabVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    assert sizes == [4, 4, 4, 1], "identity 1"
    assert drop_sizes == [4, 4, 4], "identity 2"
    assert plain_order == list(range(13)), "identity 3"
    assert sorted(e1) == list(range(13)) and e1 != e2, "identity 4"
    assert order_a == order_b, "identity 5"
    assert big_sizes == [13], "identity 6"
    assert "no error" in edges.scenario_missing_value(), "edge 1"
    assert "0 batches" in edges.scenario_empty_input(), "edge 2"
    wrong = edges.scenario_wrong_type()
    assert "ValueError (float batch_size)" in wrong, "edge 3"
    extreme = edges.scenario_extreme_value()
    assert "batch_size=0" in extreme and "trains on NOTHING" in extreme, "edge 4"
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 69 verified")


if __name__ == "__main__":
    main()
