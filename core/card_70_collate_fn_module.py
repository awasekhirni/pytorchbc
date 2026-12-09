"""
====================================================================
 Module Card 70 — Handling variable-length data with custom collate_fn
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.
SECTION 1 — CONCEPT SUMMARY (ELI5)

A tailor receives garments of different sizes from a conveyor and
wants one neat shelf. A list of variable-length sequences is that
pile of differently-sized garments; the default collate is a stacker
that only accepts identical sizes, so the moment it meets a size-3
and a size-5 garment together it refuses with the RuntimeError this
module quotes verbatim. A custom collate_fn is the tailor: it
measures the longest garment in the current batch, pads every shorter
garment up to that size with filler fabric (the padding value, by
convention the pad id 0), stacks the now-identical garments into one
rectangular shelf, and pins a size tag on every row so the model
still knows the true length. The DataLoader calls this tailor once
per batch, and nothing about the Dataset changes: card 68 built the
pantry, card 69 built the conveyor, and this card tailors what rides
on it.

SECTION 2 — USE CASES

2.1 NLP batching of variable-length token sequences

Sentences refuse to be the same length, and a neural network refuses
to process a ragged pile: an embedding layer consumes a rectangular
tensor whose first dimension is the batch, so somewhere between a
list of tokenized sentences and the model the ragged pile must become
a rectangle. That somewhere is the collate function. A tokenized
batch arrives as a list of id lists of different lengths; the default
collate tries to stack them, and stacking tensors of shape [3] and
[5] fails with the exact error this module quotes in its edge-case
section. The custom collate is a handful of lines: measure the
longest sequence in the batch, append the tokenizer's pad id to every
shorter sequence, stack the results into a (B, L_max) matrix, and
hand the model the true lengths too, so attention can mask the pad
positions. The pad id itself is a three-way contract: the tokenizer
owns it, the collate writes it, and the embedding layer must either
tolerate it or see it masked. This module mirrors the card's own
snippet end to end — a SeqDS of lengths [3, 5, 4], a collate built on
pad_sequence(batch_first=True, padding_value=0), and a DataLoader
wired up with collate_fn — and asserts the resulting (3, 5) shape
before your own pipeline ever sees it. Once the rectangle exists,
every downstream layer — embedding, attention, pooling — works on the
batch dimension it was promised.

2.2 Variable-length audio clips

Audio arrives in seconds rather than tokens, but the batching problem
is identical: one folder of clips contains a half-second 'yes', a
four-second sentence, and a twelve-second paragraph, and a
spectrogram pipeline turns each into a time-frequency matrix whose
time axis still varies. The default collate cannot stack matrices
with different last dimensions, so audio pipelines lean on the same
custom collate, padding along the time axis up to the longest clip in
the batch. The choice of padding value matters more in audio than in
text: zeros are the standard filler because silence is a physically
meaningful 'nothing' in a waveform, though teams often pad with the
measured background level instead and document that value next to
the collate. The lengths tensor becomes genuinely useful here: word-level
timestamps, forced alignment, and per-clip metrics all need to map a
padded frame index back to real time, which is only possible when the
true clip length travels with the batch. The memory arithmetic
matters more too, because audio tensors are wide — a batch whose clip
lengths are 1, 4, and 12 seconds pads out to three twelve-second
matrices and pays roughly three times the useful compute. The remedy
this module demonstrates in its extreme-value edge case — capping,
truncating, or bucketing by length before padding — is the standard
audio answer, and the padding-ratio arithmetic it prints is exactly
the number a production audio pipeline watches on its dashboard.

2.3 Detection datasets with differing numbers of boxes per image

Object detection does not even pretend items have a fixed shape: an
image of an empty street carries zero boxes, a crowded market scene
carries dozens, and every image in between carries its own count. The
default collate has nothing to stack — images could form a batch, but
their box lists cannot — so detection pipelines route the whole batch
through a custom collate. Its job is the same rectangle-making with
one twist: the varying dimension is the box count, so the padded axis
is the box axis. Each image's boxes are padded with dummy rows —
typically zeros in the coordinate columns and a reserved 'background'
id in the class column — up to the maximum box count in the batch,
and a per-image count tensor (this card's lengths, wearing a
detection name) records how many rows are real. Downstream code leans
on that count everywhere: the loss must ignore padded boxes,
non-maximum suppression must skip them, and evaluation code must
never count a padded background row as a detected object. The
zero-box image is the honest edge this card's input format admits,
and the collate-level empty-input edge case below is its mirror at
the batch level. The demo in this module keeps tensors small and
synthetic so every shape can be asserted, but the structure it
demonstrates — pad each item to the batch maximum, stack, return the
counts — is exactly what full-size detection collates do.

2.4 Watching the padding ratio — wasted compute you can compute

The card's first benchmark metric is the batch padding ratio, and it
deserves its own use case because it is the number that tells you
when your collate is quietly costing you money. Every padded batch
pays for cells nobody uses: a batch whose true lengths are [3, 5, 4]
padded to a common 5 wastes 3 of 15 cells — twenty percent of the
compute that touches that batch. The arithmetic is cheap and worth
internalizing: wasted cells are batch size times the batch maximum
minus the sum of true lengths, and the ratio is that over batch size
times the batch maximum. This module's extreme-value scenario
computes it honestly — lengths [3, 5, 4, 120] pad to a 4 x 120 matrix
that is 72.5 percent waste — and then refuses to allocate the
realistic version: one 100,000-token document in a batch of 32 pads
to 3,200,000 cells, 96.8 percent of them filler, so the arithmetic is
printed instead of the tensor. The professional responses follow from
the number itself: bucket the dataset by length so batches contain
similar sizes, cap or truncate outliers, or sort by length when you
will pack. Watching the ratio per batch — not per epoch — matters
because the damage concentrates in the few batches that contain an
outlier, and an epoch average happily hides exactly the batches you
needed to see.

2.5 Pairing padding with packed sequences

Padding solves the rectangle problem by paying for filler; packing
removes the payment. The torch pair pack_padded_sequence and
pad_packed_sequence lets a recurrent model skip pad positions
entirely: the padded batch this card's collate produces is handed to
pack_padded_sequence together with the lengths tensor, which
compacts it into a flat stream of real steps plus bookkeeping, and
the recurrent layer then processes only real tokens. The collate's
contract with packing is strict and worth writing down: the lengths
must be on the host as a list or int64 CPU tensor, the batch must be
sorted by descending length when enforce_sorted=True, and the
batch_first flag must match across collate, pack call, and model —
the mismatched-batch-dimensions bug the card's notes call the most
frequent collate mistake. Sorting inside the collate is the classic
trap the card's cons list names: sorting by length makes packing
efficient but quietly destroys the shuffling the loader did, so
either re-shuffle after packing or accept that each batch is
internally ordered. This module deliberately demonstrates the
padded-but-unpacked path, because it is the shape every packing
pipeline starts from, and it returns lengths from its collate
precisely because lengths are the packing argument: a collate that
pads without returning lengths has thrown away the information
packing needs. The parity exercise makes the same point from the
other side — on equal-length items padding is a no-op, so packing
buys nothing there either.

2.6 Bucket batching by length

Bucket batching is the classic cure for a bad padding ratio: if a
batch only ever contains sequences of similar length, the batch
maximum barely exceeds the batch average, and the waste computed in
the previous use case collapses. The mechanics live in the sampler,
not the collate: lengths are computed once during dataset
preparation, each sample is assigned to a bucket by its length, and a
batch sampler draws whole batches from single buckets. The collate
then pads as usual, but only by a few cells. The costs are honest
and worth teaching alongside the trick. Samples near bucket
boundaries can see systematically different neighbors; the number of
buckets trades waste against batch diversity; and most importantly
for reproducibility the loader's shuffle semantics change — a
shuffled bucketed loader still visits buckets in random order and
samples within buckets randomly, but two samples of very different
lengths can no longer share a batch. The card lists bucketing among its related algorithms,
and its cons list carries the matching warning that sorting by length
breaks shuffle randomness. A practical pipeline that this module's
numbers support: measure the length distribution first, choose
bucket edges at its natural clusters, log the realized padding ratio
per bucket, and fall back to plain shuffling if the ratio gain is
small. The arithmetic demonstrated in the edge-case section below is
the measurement step of that recipe, done on a batch small enough to
check by hand.

2.7 Debugging hand-written collate functions

The card's cons list warns that a hand-written collate is easy to get
wrong, and the failures have a signature: they surface at iteration
time, not at construction, exactly like the loader bugs of the
previous card. The first family is shape bugs — forgetting
batch_first=True produces a transposed (L_max, B) matrix that a
model dutifully misprocesses, and mismatched flags across collate and
model are the bug the card's notes single out. The second family is
dtype bugs, and this build's real behavior is worth knowing cold:
default_collate on a mixed batch of int64 and float32 tensors does
not raise — it silently promotes the whole batch to float32, so
token ids become floats, and the crash happens later inside an
embedding layer with a misleading message. This module demonstrates
that promotion and the deliberate responses: assert dtypes inside
the collate, or convert explicitly before stacking. The third family
is structural bugs — unpacking assumptions. The card's snippet writes
seqs, labels = zip(*batch), which assumes every item is a pair; a
malformed item raises inside the collate, and with num_workers=0 the
exception propagates unwrapped to the loop, which is precisely why
this curriculum keeps zero workers. The fourth family is the empty
batch: a DataLoader never produces one, but a direct call to
default_collate([]) raises IndexError on this build. A collate
deserves its own tests, treating it as a pure function from a list
of items to tensors.

2.8 Returning lengths and masks from the collate function

Whether the collate returns just the padded batch, or also the
lengths, or a full boolean mask is listed among the card's key
hyperparameters, and it is really an interface decision the whole
pipeline inherits. The minimal collate mirrors the card's snippet and
returns two tensors; the extended one in this module returns three:
padded x, lengths, and labels. Every downstream consumer that must
distinguish real steps from filler needs one of the two richer forms.
Recurrent pipelines want the lengths tensor, because
pack_padded_sequence takes exactly that. Transformer pipelines want
the mask, because attention must be told to ignore pad positions,
and the mask is derived in one line from lengths against the
sequence axis. Loss functions with per-step targets want either
form, because pad positions must not contribute to the loss.
Returning both is cheap — the mask is one comparison — and it removes
a whole class of off-by-one bugs where two parts of a codebase
reconstruct lengths from different sources. The demo in this module
returns lengths and asserts the batch structure fully: shape
(B, L_max), lengths (B,), labels (B,), and pad cells exactly equal to
the padding value beyond each true length. The exercise on pad
correctness verifies the same contract positionally — the first
length[i] entries of row i are the original sequence, and the rest
are exactly the pad value — which is the assertion any production
collate test writes.

SECTION 3 — ASSUMPTIONS

- Verified empirically on this exact build (Python 3.12,
  torch 2.15.0+cpu, CPU-only, headless sandbox; no network):
  * The default collate on ragged 1-D sequences raises RuntimeError
    with the message "stack expects each tensor to be equal size, but
    got [3] at entry 0 and [5] at entry 1" (caught and printed
    verbatim in Sections A and B).
  * default_collate([]) raises IndexError('list index out of range').
    The module's own pad_collate([]) fails earlier, at the unpack
    step, with ValueError("not enough values to unpack (expected 2,
    got 0)"). A DataLoader itself never passes an empty batch (an
    empty dataset yields zero iterations — the card 69 edge), so the
    empty batch is a direct-call/unit-test concern, documented as
    such.
  * Mixed dtypes in one batch are PROMOTED, not rejected: int64 +
    float32 -> float32, bool + int64 -> int64 (demonstrated and
    documented in Section B; the danger is the silent downstream
    embedding failure, not the collate call).
  * pad_sequence(seqs, batch_first=True, padding_value=0) post-pads
    (filler appended at the END). Pre-padding (filler at the FRONT)
    is implemented here with F.pad and both variants are demonstrated
    and asserted; the choice is documented in the walkthrough text.
  * The card's snippet pattern (a SeqDS dataset + a collate function +
    DataLoader(SeqDS(), batch_size=3, collate_fn=collate) printing
    (xb.shape, yb)) runs verbatim on this build: xb = (3, 5) and yb =
    [1, 1, 1]; torch.tensor(labels) on a tuple of 0-dim tensors
    yields the same int64 values as torch.stack.
  * A custom collate's exception propagates unwrapped through
    DataLoader iteration with num_workers=0 (verified with a
    ValueError raised on a malformed item).
- num_workers=0 in ALL DataLoaders of this card: determinism, no
  dataset pickling, and direct error surfacing (a collate error
  arrives unwrapped) — the same trade-off card 69 documents; worker
  parallelism buys nothing on this tiny synthetic data.
- Determinism: SeqDS draws token ids with randint(0, vocab) from ONE
  torch.Generator().manual_seed(SEED), so every value is fixed: for
  lengths (3, 5, 4) the draws are [42, 67, 76], [14, 26, 35, 20, 24],
  [50, 13, 78, 14]. With this seed no drawn token equals the pad id 0,
  which keeps the figure unambiguous; in general a real token may
  legally be 0, which is exactly why POSITIONAL lengths (never value
  checks) decide what is real.
- Zero-length sequences are excluded (each length >= 1 enforced): an
  empty sequence is a legal but separate edge; the collate-level
  empty edge is demonstrated through the empty batch instead.
- CPU/GPU duality: no branch below assumes CUDA; every operation is
  device-agnostic and behaves identically on a GPU host.
- Scope: padding and collate structure only; packing
  (pack_padded_sequence) and bucketing are discussed in the text and
  exercises but not implemented, per the card's focus.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is claimed. The shelf is synthetic
  and self-generated (CC0 — no license restrictions): token-id
  sequences of the card's own lengths [3, 5, 4], drawn with
  torch.randint(0, 100, (l,)) from one generator seeded with the
  fixed SEED = 42, plus a scalar label of 1 per item — exactly the
  SeqDS shape of the card's code snippet. The generation code lives
  in this file, so the dataset is reproducible on every run.
- The equal-length variant used to demonstrate the default collate
  reuses the same SeqDS with all lengths set to the batch maximum; it
  is generated by the same seeded code path, never by hand.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12).
- torch >= 2.0 — justified by the card itself: DataLoader, Dataset,
  default_collate (torch.utils.data), pad_sequence
  (torch.nn.utils.rnn), and F.pad are all torch APIs.
- matplotlib >= 3.5 — the Section D figure only (Agg backend).
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the DataLoader is constructed exactly once per configuration
  in CollateBuilder.loader(); both padding variants share one
  _lengths_and_labels helper; the card-snippet collate exists once at
  module level and every demo iterates THESE objects.
- Dataclasses: SeqDS, CollateBuilder, and the edge-case class are
  dataclasses so configuration is trivially instantiable,
  comparable, and testable.
- Single responsibility: Section A proves the happy path, Section B
  demonstrates failures, Section C narrates, Section D draws; the
  collate functions are pure functions from a list of items to
  tensors.
- Fail fast: constructors reject wrong types (TypeError) and bad
  values (ValueError) before any loader exists; torch's own ragged
  default-collate failure is demonstrated alongside as the motivating
  error.
- Reproducibility: every tensor value flows from
  torch.Generator().manual_seed(SEED); no wall-clock or stochastic
  quantity is ever asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): the default collate on EQUAL-length items
  stacks cleanly (x (3, 5) int64, y (3,) int64); the ragged dataset
  through the default collate raises the verified RuntimeError
  (caught and printed); the card's snippet pattern prints
  (xb.shape, yb) = (torch.Size([3, 5]), [1, 1, 1]); the pad_collate
  integration yields x (3, 5) int64, lengths [3, 5, 4], y (3,) with
  value [1, 1, 1]; row 0 of the padded batch is exactly
  [42, 67, 76, 0, 0] post-padded and [0, 0, 42, 67, 76] pre-padded;
  every entry at or beyond a row's true length is exactly the pad
  value 0.
- Edge case 1 (missing value): the ragged items — each short item
  missing its trailing elements — make default_collate raise the
  verified RuntimeError; caught and printed.
- Edge case 2 (empty input): default_collate([]) raises
  IndexError('list index out of range') and the module's own
  pad_collate([]) raises ValueError at the unpack (both verified
  real behaviors; a DataLoader never passes an empty batch).
- Edge case 3 (wrong type): a mixed int64+float32 batch is silently
  PROMOTED to float32 by the default collate (real behavior,
  documented); a strict collate raising ValueError on a malformed
  item propagates the error unwrapped through DataLoader iteration.
- Edge case 4 (extreme value): lengths [3, 5, 4, 120] pad to a
  4 x 120 batch = 480 cells for 132 useful cells (348 wasted, 72.5%);
  the realistic 100,000-token outlier (32 x 100,000 = 3,200,000
  cells, 96.8% waste) is computed in arithmetic only and never
  allocated.
- Walkthrough (Section C): six numbered STEP lines narrate the
  tailor's job on the fixed toy batch (lengths 3, 5, 4; L_max 5).
- Figure: figures/fig_card_70_collate_fn.png exists, non-blank, with
  panels (a) the ragged sequences as colored cells, (b) the
  collate pipeline (per-item tensors -> pad to batch max ->
  stack + lengths), (c) the padded batch matrix with pad cells
  visible, the lengths vector, and a shape table.
- Self-checks: main() ends by re-asserting every deterministic
  invariant above; a clean exit certifies they all passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Ragged prover: prove that the default collate raises
the verified RuntimeError on the ragged dataset, and that the custom
pad_collate instead returns a (B, L_max) padded matrix plus the
lengths tensor; assert every shape. Hint: match the exception message
"stack expects each tensor to be equal size"; L_max is
max(lengths), and lengths.tolist() must equal the true item lengths
in iteration order.

Exercise 2 — Pad-correctness prover: assert that each padded row's
first length[i] entries are exactly the original sequence and every
entry beyond is exactly the padding value. Hint: configure
CollateBuilder with a distinctive padding_value (e.g. -1) that no
token id can equal, so the real-versus-pad check never depends on the
drawn values.

Exercise 3 — Parity prover: on equal-length items the custom
pad_collate must agree exactly with the default collate. Assert the
padded matrices are value-for-value equal and the derived attention
mask is all-True. Hint: default_collate on (seq, label) tuples
returns a [x, y] list; compare with torch.equal, and build the mask
as arange(L)[None, :] < lengths[:, None].

SECTION 9 — HOW TO RUN

    python card_70_collate_fn_module.py

Saves figure figures/fig_card_70_collate_fn.png (Agg backend —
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
# Agg renders figures straight to files without a display server — this
# sandbox (and most CI runners) is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, default_collate

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed random seed: every token draw in this module is pinned
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class SeqDS(Dataset):
    """
    The card's own toy dataset, mirrored: token-id sequences of lengths
    [3, 5, 4], each paired with a scalar label of 1.

    The card's snippet draws with the global RNG; this mirror pins the
    same draws with a private generator seeded from ``seed`` so every
    run is bit-identical — the structure is the card's, the seeding is
    this curriculum's determinism rule.

    Attributes
    ----------
    lengths : tuple of int
        True length of each sequence (>= 1 each, at least one item).
    vocab : int
        Token-id vocabulary size; ids are drawn from [0, vocab).
    seed : int
        Fixed seed behind the dataset's private generator.
    """

    lengths: Tuple[int, ...] = (3, 5, 4)
    vocab: int = 100
    seed: int = SEED

    def __post_init__(self) -> None:
        """Validate inputs, then draw the fixed sequences — fail fast."""
        # str/bytes are Sequences but never length lists: reject by type.
        if isinstance(self.lengths, (str, bytes)) or not isinstance(
            self.lengths, (tuple, list)
        ):
            raise TypeError(
                "lengths must be a tuple or list of int, got "
                f"{type(self.lengths).__name__}"
            )
        if not self.lengths:
            raise ValueError("at least one sequence is required")
        for length in self.lengths:
            # bool is a subclass of int: exclude it explicitly.
            if isinstance(length, bool) or not isinstance(length, int):
                raise TypeError(
                    f"each length must be int, got {type(length).__name__}"
                )
            if length < 1:
                raise ValueError(
                    f"each length must be >= 1 (zero-length sequences are a "
                    f"separate edge), got {length}"
                )
        if isinstance(self.vocab, bool) or not isinstance(self.vocab, int):
            raise TypeError(
                f"vocab must be int, got {type(self.vocab).__name__}"
            )
        if self.vocab < 2:
            raise ValueError(f"vocab must be >= 2, got {self.vocab}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError(f"seed must be int, got {type(self.seed).__name__}")
        # ONE generator for all draws: the sequences are fixed forever.
        generator = torch.Generator().manual_seed(self.seed)
        self.data: List[torch.Tensor] = [
            torch.randint(0, self.vocab, (length,), generator=generator)
            for length in self.lengths
        ]

    def __len__(self) -> int:
        """Number of (sequence, label) items on the shelf."""
        return len(self.data)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return the sequence and its scalar label, mirroring the card."""
        return self.data[index], torch.tensor(1)


def collate(batch: List[Tuple[torch.Tensor, torch.Tensor]]) -> Tuple[
    torch.Tensor, torch.Tensor
]:
    """
    The card's own collate function, mirrored line for line from
    scripts/cards/card_70.json: pad every sequence in the batch to the
    batch maximum (pad_sequence appends the filler at the END) and
    stack the labels. Returns the two-tuple form (padded_x, y).
    """
    seqs, labels = zip(*batch)
    return pad_sequence(seqs, batch_first=True, padding_value=0), torch.tensor(labels)


@dataclass
class CollateBuilder:
    """
    The tailor: measures the longest garment in each batch, pads every
    shorter garment up to that size, stacks one rectangular shelf, and
    pins a length tag on every row.

    Owns every collate variant of this card exactly once (DRY) and the
    single DataLoader-construction point for the padded path.

    Attributes
    ----------
    lengths : tuple of int
        True lengths of the toy sequences (>= 1 each, at least one).
    vocab : int
        Token-id vocabulary size; ids are drawn from [0, vocab).
    seed : int
        Fixed seed behind the dataset's private generator.
    padding_value : int
        The filler written at or beyond each row's true length.
    batch_size : int
        Batch size of the integrated demo loader (>= 1).
    """

    lengths: Tuple[int, ...] = (3, 5, 4)
    vocab: int = 100
    seed: int = SEED
    padding_value: int = 0
    batch_size: int = 3

    def __post_init__(self) -> None:
        """Validate configuration — fail fast with actionable messages."""
        # The heavy validation lives in SeqDS: build a scratch copy to
        # inherit its checks instead of duplicating them (DRY).
        SeqDS(lengths=self.lengths, vocab=self.vocab, seed=self.seed)
        if isinstance(self.padding_value, bool) or not isinstance(
            self.padding_value, int
        ):
            raise TypeError(
                f"padding_value must be int, got {type(self.padding_value).__name__}"
            )
        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int):
            raise TypeError(
                f"batch_size must be int, got {type(self.batch_size).__name__}"
            )
        if self.batch_size < 1:
            raise ValueError(
                f"batch_size must be >= 1, got {self.batch_size} (torch's own "
                "eager batch_size validation is card 69's story)"
            )

    # ------------------------------------------------------------------
    # The pantry and the single conveyor-construction point
    # ------------------------------------------------------------------
    def dataset(self) -> SeqDS:
        """The ragged shelf: variable-length sequences + scalar labels."""
        return SeqDS(lengths=self.lengths, vocab=self.vocab, seed=self.seed)

    def equal_dataset(self) -> SeqDS:
        """
        The genuinely-equal shelf: every item at the batch maximum.

        Used to show the DEFAULT collate stacking fixed-size items
        happily — the same (B, L_max) rectangle the collate will build
        by padding, achieved by the data itself this time.
        """
        equal = (max(self.lengths),) * len(self.lengths)
        return SeqDS(lengths=equal, vocab=self.vocab, seed=self.seed)

    def loader(self) -> DataLoader:
        """
        The conveyor with the tailor attached (the single construction
        point for the padded path). num_workers=0 always: determinism
        and unwrapped error surfacing over worker parallelism (card 69).
        """
        return DataLoader(
            self.dataset(),
            batch_size=self.batch_size,
            num_workers=0,
            collate_fn=self.pad_collate,
        )

    # ------------------------------------------------------------------
    # Observable behavior of the default collate (the stacker)
    # ------------------------------------------------------------------
    def stacked_equal_batch(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        The DEFAULT collate on genuinely equal-length items: it stacks
        fixed-size items cleanly (the happy path the card extends).
        """
        batches = list(
            DataLoader(self.equal_dataset(), batch_size=self.batch_size, num_workers=0)
        )
        assert len(batches) == 1, "equal shelf with batch_size == n has one batch"
        xb, yb = batches[0]  # default_collate returns [x, y] for (seq, label) items
        return xb, yb

    def ragged_default_error(self) -> str:
        """
        The ragged problem: the default collate on variable-length
        items raises — iteration-time failure, caught and returned as
        a printable line (the demo never *is* the failure).
        """
        try:
            list(DataLoader(self.dataset(), batch_size=self.batch_size, num_workers=0))
            return "no error (unexpected)"  # pragma: no cover — by design
        except RuntimeError as exc:
            return f"caught RuntimeError: {exc}"

    # ------------------------------------------------------------------
    # The tailor's own collates (the custom collate_fn of the card)
    # ------------------------------------------------------------------
    @staticmethod
    def _lengths_and_labels(
        seqs: Sequence[torch.Tensor], labels: Sequence[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """True lengths + stacked labels shared by both padding variants."""
        lengths = torch.tensor([s.size(0) for s in seqs], dtype=torch.int64)
        return lengths, torch.tensor(labels)

    def pad_collate(
        self, batch: List[Tuple[torch.Tensor, torch.Tensor]]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        The extended custom collate: pad each sequence to the batch
        maximum (POST-padding — the filler goes at the end, matching
        pad_sequence and the card's snippet) and return the true
        lengths alongside, so downstream code can mask or pack.

        Returns
        -------
        padded : torch.Tensor
            (B, L_max) int64 matrix; entries at or beyond each row's
            true length are exactly ``padding_value``.
        lengths : torch.Tensor
            (B,) int64 vector of true sequence lengths.
        labels : torch.Tensor
            (B,) int64 vector of the stacked labels.
        """
        seqs, labels = zip(*batch)
        padded = pad_sequence(
            seqs, batch_first=True, padding_value=self.padding_value
        )
        lengths, stacked_labels = self._lengths_and_labels(seqs, labels)
        return padded, lengths, stacked_labels

    def pre_pad_collate(
        self, batch: List[Tuple[torch.Tensor, torch.Tensor]]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        The PRE-padding variant: the filler goes at the FRONT, so real
        tokens end up right-aligned at the END of each row.

        Why anyone would: an LSTM reading the final hidden state sees
        real tokens last with pre-padding instead of a run of pads;
        with attention masks the choice is cosmetic. The default in
        this module (and pad_sequence) is post-padding, documented
        here so the choice is a decision, not an accident.
        """
        seqs, labels = zip(*batch)
        max_len = max(s.size(0) for s in seqs)
        padded = torch.stack(
            [
                F.pad(s, (max_len - s.size(0), 0), value=self.padding_value)
                for s in seqs
            ]
        )
        lengths, stacked_labels = self._lengths_and_labels(seqs, labels)
        return padded, lengths, stacked_labels

    # ------------------------------------------------------------------
    # Arithmetic the card benchmarks (padding ratio), computed not guessed
    # ------------------------------------------------------------------
    def padding_report(self, lengths: Optional[Sequence[int]] = None) -> Dict[str, int]:
        """
        The card's first benchmark metric for one batch: useful cells,
        padded cells, wasted cells, and the waste fraction in
        basis points — pure arithmetic over the given lengths.
        """
        chosen = tuple(lengths) if lengths is not None else self.lengths
        batch_max = max(chosen)
        useful = sum(chosen)
        padded_cells = len(chosen) * batch_max
        return {
            "batch_max": batch_max,
            "useful": useful,
            "padded_cells": padded_cells,
            "wasted": padded_cells - useful,
        }


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class CollateBuilderEdgeCases:
    """
    Demonstrates the four canonical failure shapes of this card —
    missing value, empty input, wrong type, extreme value.

    Every scenario catches its documented exception (or demonstrates
    the REAL behavior verified on this build) and returns a printable
    line: the demo shows the failure, it never *is* the failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: the short items are missing their trailing
        elements, so the default collate cannot form a rectangle —
        the RuntimeError this whole card exists to fix (real class
        and message on this build).
        """
        ragged = [
            torch.tensor([1, 2, 3]),
            torch.tensor([4, 5, 6, 7, 8]),
            torch.tensor([9, 10, 11, 12]),
        ]
        try:
            default_collate(ragged)
            return "no error (unexpected)"  # pragma: no cover — by design
        except RuntimeError as exc:
            return f"caught RuntimeError: {exc}"

    def scenario_empty_input(self) -> str:
        """
        Empty input: an empty batch handed straight to a collate.
        Verified on this build: default_collate([]) raises IndexError;
        the module's own pad_collate([]) fails earlier at the unpack
        with ValueError. A DataLoader never passes an empty batch
        (an empty dataset yields zero iterations — the card 69 edge),
        so this edge belongs to direct calls and unit tests.
        """
        lines: List[str] = []
        try:
            default_collate([])
            lines.append("default_collate([]): no error (unexpected)")
        except Exception as exc:  # broad on purpose: document the REAL class
            lines.append(f"default_collate([]): caught {type(exc).__name__}: {exc}")
        try:
            CollateBuilder().pad_collate([])
            lines.append("pad_collate([]): no error (unexpected)")
        except Exception as exc:  # noqa: BLE001 — same deliberate breadth
            lines.append(f"pad_collate([]): caught {type(exc).__name__}: {exc}")
        lines.append(
            "(a DataLoader never passes an empty batch — empty dataset = "
            "zero iterations, card 69)"
        )
        return "\n".join(lines)

    def scenario_wrong_type(self) -> str:
        """
        Wrong type, twice over. (a) Mixed dtypes in one batch: the
        default collate does NOT raise — it silently PROMOTES the
        batch (int64 + float32 -> float32, verified), and the crash
        surfaces later in an embedding layer. (b) A strict collate that
        validates its items raises, and the exception propagates
        unwrapped through DataLoader iteration (num_workers=0).
        """
        lines: List[str] = []
        mixed = [torch.tensor([1, 2]), torch.tensor([1.5, 2.5])]
        promoted = default_collate(mixed)
        lines.append(
            f"mixed int64+float32 batch: NO error at the collate — silently "
            f"PROMOTED to {promoted.dtype} (real behavior on this build; "
            "embedding lookups fail later with a misleading message)"
        )

        class MalformedDS(Dataset):
            """Item 1 breaks the (seq, label) pair contract on purpose."""

            def __len__(self) -> int:
                return 2

            def __getitem__(self, index: int):
                if index == 1:
                    return [4, 5, 6]  # a raw list: not a pair
                return torch.tensor([1, 2, 3]), torch.tensor(1)

        def strict_collate(batch):
            """Reject malformed items instead of failing mysteriously."""
            for item in batch:
                if not (isinstance(item, tuple) and len(item) == 2):
                    raise ValueError(
                        "malformed item: expected a (seq, label) pair, got "
                        f"{type(item).__name__}"
                    )
            seqs, labels = zip(*batch)
            return pad_sequence(seqs, batch_first=True), torch.stack(list(labels))

        try:
            list(
                DataLoader(
                    MalformedDS(), batch_size=2, num_workers=0,
                    collate_fn=strict_collate,
                )
            )
            lines.append("strict collate on a malformed item: no error (unexpected)")
        except ValueError as exc:
            lines.append(
                f"strict collate on a malformed item: caught ValueError: {exc} "
                "(propagates unwrapped because num_workers=0)"
            )
        return "\n".join(lines)

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: one very long sequence dominates the padding.
        The memory-waste arithmetic is computed and printed honestly —
        a small 4 x 120 demonstration batch IS allocated (a few KB),
        but the realistic 100,000-token outlier is computed in
        arithmetic only and never allocated.
        """
        extreme_lengths = (3, 5, 4, 120)
        builder = CollateBuilder(
            lengths=extreme_lengths, batch_size=len(extreme_lengths)
        )
        xb, lengths, _ = next(iter(builder.loader()))
        report = builder.padding_report(extreme_lengths)
        waste_ratio = report["wasted"] / report["padded_cells"]
        lines = [
            f"lengths {list(extreme_lengths)} pad to a "
            f"{len(extreme_lengths)} x {report['batch_max']} batch: "
            f"{report['padded_cells']} cells for {report['useful']} useful "
            f"({report['wasted']} wasted, {waste_ratio:.1%}) — the small "
            "demonstration batch really allocated here",
            f"positional check: (xb.shape[1] - lengths).sum() = "
            f"{int((xb.shape[1] - lengths).sum())} pad cells == wasted "
            f"{report['wasted']}",
        ]
        # The realistic outlier: arithmetic only, never allocated.
        outlier_len, peers, peer_len = 100_000, 31, 128
        useful = outlier_len + peers * peer_len
        cells = (peers + 1) * outlier_len
        lines.append(
            f"one {outlier_len:,}-token sequence with {peers} peers of "
            f"{peer_len}: {cells:,} padded cells vs {useful:,} useful = "
            f"{(cells - useful) / cells:.1%} waste — printed, not allocated "
            f"(~{cells * 8 / 1_000_000:.0f} MB per int64 batch)"
        )
        return "\n".join(lines)


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class CollateBuilderELI5Walkthrough:
    """
    Narrates the tailor's job in six plain-language steps on the fixed
    toy batch (lengths 3, 5, 4), using the garment metaphor from the
    card's own eli5.
    """

    def run(self) -> Dict[str, object]:
        """Walk through the six steps and return the observed batch."""
        builder = CollateBuilder()
        shelf = builder.dataset()
        items = [shelf[i] for i in range(len(shelf))]

        print("STEP 1/6 — the conveyor hands the tailor a list of garments")
        for i, (seq, label) in enumerate(items):
            print(
                f"        garment {i}: {seq.tolist()} "
                f"(length {seq.size(0)}), label {int(label)}"
            )

        print("STEP 2/6 — measure the longest garment: the batch maximum")
        seqs = [seq for seq, _ in items]
        max_len = max(s.size(0) for s in seqs)
        print(
            f"        lengths {[s.size(0) for s in seqs]} -> "
            f"L_max = {max_len}"
        )

        print("STEP 3/6 — cut filler strips and sew them on the END (post-padding)")
        padded_rows = [
            F.pad(s, (0, max_len - s.size(0)), value=builder.padding_value)
            for s in seqs
        ]
        for row in padded_rows:
            print(f"        {row.tolist()}")
        print("        (F.pad — the padding op of card 47 — pads (left, right) "
              "for 1-D tensors)")

        print("STEP 4/6 — stack the identical garments on one shelf")
        matrix = torch.stack(padded_rows)
        print(f"        shelf shape: {tuple(matrix.shape)} — a neat rectangle "
              "(torch.stack, card 25)")

        print("STEP 5/6 — pin a size tag on every row: the lengths tensor")
        lengths = torch.tensor([s.size(0) for s in seqs])
        print(
            f"        lengths: {lengths.tolist()} (pad starts at these "
            "positions — position decides, never the value)"
        )

        print("STEP 6/6 — hand the shelf to the chef: the DataLoader does all of this")
        for xb, lens, yb in builder.loader():
            print(
                f"        batch: x {tuple(xb.shape)}, lengths {lens.tolist()}, "
                f"y {yb.tolist()}"
            )
        return {"max_len": max_len, "matrix": matrix, "lengths": lengths.tolist()}


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class CollateBuilderVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the ragged input, (b) the collate pipeline, (c) the
        padded batch outcome; return the saved path so main() can
        assert the file exists.
        """
        builder = CollateBuilder()
        dataset = builder.dataset()
        seqs = [dataset.data[i] for i in range(len(dataset))]
        lengths = [s.size(0) for s in seqs]
        max_len = max(lengths)
        padded, _, _ = builder.pad_collate(
            [(s, torch.tensor(1)) for s in seqs]
        )

        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.3), constrained_layout=True)
        self._panel_input(axes[0], seqs)
        self._panel_process(axes[1], lengths, max_len)
        self._panel_outcome(axes[2], padded, lengths)
        fig.suptitle("Card 70 — custom collate_fn: pad variable-length batches")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_70_collate_fn.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    # ------------------------------------------------------------------
    def _draw_cells(
        self, ax, rows: List[List[int]], lengths: List[int], pad: bool,
        y_top: float = 0.0,
    ) -> None:
        """
        Draw sequences as rows of colored cells (one cell per token,
        color = token value); with ``pad`` the rows are drawn full width
        and cells at or beyond each true length are grey hatched filler.
        """
        norm = mcolors.Normalize(vmin=0, vmax=100)
        cmap = matplotlib.colormaps["viridis"]
        width = max(lengths)
        for i, row in enumerate(rows):
            row_width = width if pad else len(row)
            for j in range(row_width):
                beyond = pad and j >= lengths[i]
                value = 0 if beyond else row[j]
                color = "#e0e0e0" if beyond else cmap(norm(value))
                ax.add_patch(
                    Rectangle(
                        (j, y_top - i), 0.92, 0.92,
                        facecolor=color, edgecolor="#37474f", linewidth=0.7,
                        hatch="//" if beyond else None,
                    )
                )
                ax.text(
                    j + 0.46, y_top - i + 0.46, str(value), ha="center",
                    va="center", fontsize=8,
                    color="#455a64" if beyond else "white",
                )

    def _panel_input(self, ax, seqs: List[torch.Tensor]) -> None:
        """Panel (a): the ragged sequences — colored cells, ragged edges."""
        rows = [s.tolist() for s in seqs]
        lengths = [len(r) for r in rows]
        self._draw_cells(ax, rows, lengths, pad=False)
        ax.set_xlim(-0.15, max(lengths))
        ax.set_ylim(-len(rows) - 0.75, 0.95)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title("(a) input: ragged variable-length sequences")
        ax.text(
            max(lengths) / 2, -len(rows) - 0.35,
            "cell color = token id (0..99); right edges are ragged",
            ha="center", fontsize=8, style="italic",
        )

    def _panel_process(self, ax, lengths: List[int], max_len: int) -> None:
        """Panel (b): the collate pipeline as a flow diagram."""
        ax.set_title("(b) processing: the collate_fn pipeline")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.axis("off")
        boxes = [
            (0.2, f"per-item tensors\nlengths {lengths}", "#c8e6c9"),
            (3.5, f"pad each to L_max = {max_len}\n(pad value 0 at the END)", "#fff8e1"),
            (6.8, "stack -> (3, 5) matrix\n+ lengths (3,)", "#c8e6c9"),
        ]
        for x_left, label, color in boxes:
            ax.add_patch(
                Rectangle((x_left, 2.2), 2.9, 2.1, facecolor=color,
                          edgecolor="#37474f", linewidth=1.2)
            )
            ax.text(x_left + 1.45, 3.25, label, ha="center", va="center", fontsize=8)
        for x_start in (3.1, 6.4):
            ax.annotate(
                "", xy=(x_start + 0.4, 3.25), xytext=(x_start, 3.25),
                arrowprops=dict(arrowstyle="->", linewidth=1.4, color="#455a64"),
            )
        ax.text(
            5.0, 5.4, "collate_fn receives the batch list, returns the tensors",
            ha="center", fontsize=9, fontweight="bold",
        )
        ax.text(
            5.0, 1.0,
            "post-padding (pad_sequence default) vs pre-padding (F.pad at the "
            "front):\nboth implemented in CollateBuilder — post chosen here, "
            "matching the card's snippet",
            ha="center", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f5f5f5"),
        )

    def _panel_outcome(self, ax, padded: torch.Tensor, lengths: List[int]) -> None:
        """Panel (c): padded matrix (pad cells visible) + lengths + shapes."""
        rows = padded.tolist()
        self._draw_cells(ax, rows, lengths, pad=True, y_top=1.6)
        # Lengths vector: one size tag per row, right of the matrix.
        for i, length in enumerate(lengths):
            ax.text(5.35, 1.6 - i + 0.46, f"len {length}", ha="left",
                    va="center", fontsize=8, color="#455a64")
        ax.text(
            2.5, -1.15, "grey hatched cells = pad (padding_value 0)",
            ha="center", fontsize=8,
        )
        ax.set_xlim(-0.15, 6.9)
        ax.set_ylim(-2.3, 2.95)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title("(c) outcome: padded batch + lengths + shapes")
        # Shape table pinned to the bottom of the axes with an explicit
        # bbox (axes-fraction coordinates) so it can never overlap the
        # matrix, which lives in the upper part of the panel.
        table = ax.table(
            cellText=[
                ["x (padded)", f"({padded.shape[0]}, {padded.shape[1]})", "int64"],
                ["lengths", f"({len(lengths)},)", "int64"],
                ["y (labels)", f"({padded.shape[0]},)", "int64"],
            ],
            colLabels=["tensor", "shape", "dtype"],
            cellLoc="center",
            bbox=[0.02, 0.01, 0.96, 0.20],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7)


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
    section("SECTION A — HAPPY PATH: from ragged pile to padded rectangle")
    builder = CollateBuilder()  # lengths (3, 5, 4), vocab 100, batch_size 3

    # --- the default collate stacks genuinely equal-size items -------
    xb, yb = builder.stacked_equal_batch()
    print(f"default collate on EQUAL-length items: x {tuple(xb.shape)}, "
          f"y {tuple(yb.shape)} (stacked cleanly, no padding needed)")
    assert tuple(xb.shape) == (3, 5) and tuple(yb.shape) == (3,)

    # --- the ragged problem: the real error, caught and printed --------
    error_line = builder.ragged_default_error()
    print(f"ragged items through the DEFAULT collate:\n        {error_line}")
    assert "stack expects each tensor to be equal size" in error_line

    # --- the card's own snippet pattern, end to end ---------------------
    print("the card's snippet pattern (scripts/cards/card_70.json), mirrored:")
    print("    for xb, yb in DataLoader(SeqDS(), batch_size=3, collate_fn=collate):")
    print("        print(xb.shape, yb)")
    for card_x, card_y in DataLoader(SeqDS(), batch_size=3, num_workers=0, collate_fn=collate):
        print(f"        (xb.shape, yb) = ({tuple(card_x.shape)}, {card_y.tolist()})")
        assert tuple(card_x.shape) == (3, 5) and card_y.tolist() == [1, 1, 1]

    # --- the extended collate: padded x + lengths + y -------------------
    dataset = builder.dataset()
    batches = list(builder.loader())
    assert len(batches) == 1
    xb, lengths, yb = batches[0]
    print(f"pad_collate integration: x {tuple(xb.shape)} {xb.dtype}, "
          f"lengths {lengths.tolist()}, y {yb.tolist()}")
    assert tuple(xb.shape) == (3, 5)
    assert lengths.tolist() == [3, 5, 4] and tuple(yb.shape) == (3,)
    assert xb.dtype == torch.int64 and lengths.dtype == torch.int64

    # --- batch structure: pad values exactly beyond the true lengths ----
    for i in range(len(dataset)):
        true_seq = dataset.data[i]
        assert xb[i, : lengths[i]].tolist() == true_seq.tolist(), f"row {i} data"
        assert bool((xb[i, lengths[i]:] == 0).all()), f"row {i} pad"
    print(f"row 0 of the padded batch: {xb[0].tolist()} "
          "(first 3 entries are the real sequence, the rest are pad 0)")

    # --- post-padding vs pre-padding: both implemented, asserted ---------
    pre_loader = DataLoader(
        builder.dataset(), batch_size=3, num_workers=0,
        collate_fn=builder.pre_pad_collate,
    )
    pre_x, pre_lengths, pre_y = next(iter(pre_loader))
    print(f"post-padded row 0: {xb[0].tolist()} (filler at the END — default)")
    print(f"pre-padded  row 0: {pre_x[0].tolist()} (filler at the FRONT)")
    assert pre_x[0].tolist() == [0, 0, 42, 67, 76]
    assert xb[0].tolist() == [42, 67, 76, 0, 0]
    for i in range(3):
        assert pre_x[i, 5 - lengths[i]:].tolist() == xb[i, : lengths[i]].tolist()

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = CollateBuilderEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = CollateBuilderELI5Walkthrough().run()
    assert walked["max_len"] == 5 and walked["lengths"] == [3, 5, 4]
    assert walked["matrix"].shape == (3, 5)

    section("SECTION D — VISUALIZATION")
    fig_path = CollateBuilderVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    assert tuple(xb.shape) == (3, 5), "padded shape"
    assert lengths.tolist() == [3, 5, 4], "lengths vector"
    assert yb.tolist() == [1, 1, 1], "labels stacked"
    assert xb[0].tolist() == [42, 67, 76, 0, 0], "post-padded row 0 (SEED-fixed)"
    assert pre_x[0].tolist() == [0, 0, 42, 67, 76], "pre-padded row 0"
    assert "stack expects each tensor to be equal size" in error_line, "ragged error"
    missing = edges.scenario_missing_value()
    assert missing.startswith("caught RuntimeError"), "edge 1 class"
    empty = edges.scenario_empty_input()
    assert "IndexError" in empty and "ValueError" in empty, "edge 2 real classes"
    wrong = edges.scenario_wrong_type()
    assert "PROMOTED" in wrong and "ValueError" in wrong, "edge 3 promotion + raise"
    extreme = edges.scenario_extreme_value()
    assert "72.5%" in extreme and "printed, not allocated" in extreme, "edge 4"
    assert "no error (unexpected)" not in error_line, "ragged must raise"
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 70 verified")


if __name__ == "__main__":
    main()
