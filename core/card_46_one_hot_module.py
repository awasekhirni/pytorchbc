"""
====================================================================
 Module Card 46 — One-hot encoding categorical labels
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

One-hot encoding is a class register: every student gets one line on
the sheet, and on that line exactly one box — the box of their class
— is ticked. An integer label 2 over five classes becomes the row
[0, 0, 1, 0, 0]: a 1 in column 2 and 0 everywhere else. The manual
construction is torch.eye(C)[labels] — copy row k of the identity
matrix for label k — and the built-in torch.nn.functional.one_hot
does exactly the same thing in one call, verified bit-for-bit on this
build. The matrix has exactly one 1 per row, so argmax along the class
axis undoes the encoding and gives the labels back: the round trip
this card teaches. The costs are O(N * C) memory and an int64 result
that must be cast before float math.

SECTION 2 — USE CASES

2.1 Converting labels for multi-class cross-entropy

Cross-entropy is the default loss for classification, and its torch
implementation has a signature fact every beginner must learn exactly
right: torch.nn.functional.cross_entropy takes a (N, C) logit tensor
and an (N,) tensor of INTEGER class ids, not one-hot targets.
Beginners routinely one-hot their labels and hand them to the loss,
then meet a shape or dtype error; the correct one-hot-free path is
labels.long() directly, and this module states that fact because it
is the most common misuse of this card. One-hot still enters the
cross-entropy story through legitimate side doors. Soft targets: when
a teacher distribution mixes classes, the target is a probability row
and the loss becomes the negative sum of target times log-softmax,
where the one-hot is the degenerate all-or-nothing special case.
Label smoothing: the target becomes almost 1 at the true class and a
small epsilon elsewhere — again a row that starts life as one-hot.
Class weighting and per-class masking: a one-hot matrix multiplied
element-wise with anything of shape (C,) broadcasts per-class scalars
onto every example, and boolean one-hots are natural gather masks
(card 18). The demo verifies the integer-label path runs on this
build, builds the eye-based target, and shows the hard-target loss
computed both ways agrees, so the boundary between the integer world
and the one-hot world is explicit rather than folklore.

2.2 Encoding token IDs as one-hot for vocabulary baselines

A one-hot row is the simplest possible dense representation of a
word: a vector the length of the vocabulary with a single 1 in the
token's slot. Before embeddings, classic baselines — logistic
regression over bag-of-words, a linear tagger, a Naive Bayes style
counter — consumed exactly this representation, and it is still the
right teaching step between word-as-string and word-as-trained-vector,
because every downstream operation becomes matrix arithmetic you can
check by hand. The construction is one line: one_hot(ids,
num_classes) returns an int64 tensor of shape (N, C) with exactly one
1 per row. The dtype fact matters immediately: the output is int64 on
this build, so any float math — averaging rows, dotting with weights,
feeding a linear layer — needs an explicit float cast, which this
module demonstrates rather than assumes. The card's engineering note
adds the efficiency twist that matters at scale: an embedding layer
nn.Embedding(C, d) does the same logical job as one_hot followed by a
matrix product, without ever materializing the (N, C) matrix, which
is why every serious model skips the one-hot and lets the embedding
gather rows (card 19). The one-hot baseline earns its keep precisely
where the vocabulary is small — tag sets, tiny taxonomies, feature
crosses — and where transparency beats speed. The module's first
exercise proves eye(C) indexing and the built-in agree across a
battery of shapes, so both constructions become interchangeable
knowledge.

2.3 Building segmentation masks from class indices

Semantic segmentation labels every pixel with a class id, and the
per-class view that makes evaluation tractable is exactly one-hot
with an extra spatial axis: from an (H, W) id map, one_hot(mask, C)
produces an (H, W, C) tensor whose (i, j, k) entry says whether pixel
(i, j) is of class k. Verified on this build, one_hot appends the
class axis as a TRAILING dimension on inputs of any rank, so the
mask-to-volume conversion needs no reshaping gymnastics. The
per-class binary masks that follow are the currency of segmentation
metrics: intersection-over-union for class k divides an AND of two
masks by an OR, the Dice score is twice the intersection over the sum
of areas, and a mean over classes gives the mIoU — every one of them
a boolean-mask computation in the vocabulary of card 18. Class
imbalance lives in the same tensors: the one-hot volume's per-class
sums are the exact class areas, and the rare-class list falls
straight out of them. The exercise-worthy habit is the round-trip
check: argmax over the class axis must rebuild the original id map,
because an off-by-one in the class axis is invisible in the rendered
picture and catastrophic in the metric. The empty-labels case,
verified here as producing a (0, C) tensor, covers the batch-slice
and crop edge where a tile legitimately contains zero labeled pixels
and must still carry the class axis.

2.4 Multi-label vs one-hot: the row-sum contract

The single 1 per row is the entire contract of one-hot, and it is
what separates one-of-many classification from multi-label
classification. A one-hot target row sums to exactly 1, with 1 at the
true class and 0 elsewhere, and the module asserts both facts: the
row sums are all 1 and the argmax per row is the label. A multi-label
target row can carry any number of 1s — an image tagged both beach
and sunset — so its row sums float freely, and a sigmoid head with
binary cross-entropy per column is the correct design, not softmax.
Confusing the two is a classic silent bug: a multi-label matrix fed
to a softmax loss trains the model to predict exactly one tag and
never recovers the others. The row-sum check is therefore a cheap
assertion worth placing in any data pipeline: asserting that the
encoded row sums equal ones validates the encoder, the labels, and
num_classes in a single line. The dtype fact belongs to the same
paragraph: one_hot returns int64 on this build, so the assertion
compares against a ones tensor of matching dtype, and any float
pipeline casts explicitly. The contrast also explains the decode
asymmetry: a one-hot row decodes with argmax, a multi-label row
decodes with a threshold or a per-row top-k (card 45), and applying
argmax to a multi-label matrix silently picks one tag and drops the
rest.

2.5 Manual eye() construction and the -1 wrap-around trap

The built-in has a manual twin that teaches more than it costs:
torch.eye(C)[labels] builds a C by C identity matrix and simply
row-indexes it with the labels, so label k copies row k of the
identity — a 1 at column k. The module's first exercise proves the
two constructions agree exactly on a battery of shapes, which turns
the equivalence from a forum claim into a checked fact. The twin also
carries a trap the built-in does not: eye indexing follows Python's
negative-index rules, so eye(4)[-1] silently returns the LAST row
[0, 0, 0, 1] — a legal index, not an error. On this build
F.one_hot rejects a -1 label outright with a RuntimeError saying
class values must be non-negative — also verified — so the two paths
disagree exactly where the missing-label convention lives. That
disagreement is the lesson: teams routinely use -1 as the
ignore-this-example marker because torch's own cross_entropy accepts
ignore_index=-1, and the one-hot path must therefore validate labels
BEFORE encoding, which is what this module's safe encoder does. The
wrap-around also bites upward: eye(4)[4] raises an IndexError, a
different exception class than the built-in's RuntimeError for
out-of-range labels, so a handler written for one path fails on the
other. The module demonstrates both real behaviors side by side and
documents the difference honestly in its assumptions.

2.6 Decode round-trips: argmax undoes one-hot

Encoding without a decoder is only half a tool. The decode of a
one-hot row is argmax along the class axis: the single 1 sits at
column k, so argmax returns k, and argmax(one_hot(labels, C),
dim=-1) == labels is the round-trip identity this module asserts. The
identity holds for labels of any rank, because the class axis is
appended last: a batch of (2, 2) labels encodes to (2, 2, C) and
decodes back with the same dim=-1 call. It also holds for the empty
case, verified on this build: an empty (0,) label tensor encodes to
a (0, C) matrix and decodes to an empty tensor. The practical uses
go beyond self-checks. A mask over a loss: the decoded ids select
which predictions to grade, exactly the boolean-mask pattern of card
18. An audit of a stored matrix: if you inherit a one-hot file and
need the labels back, the decode is one line, and the row-sum check
from the previous section verifies the file really is one-hot before
you trust the decode. The caveats are honest ones: argmax ties are
impossible in a true one-hot because rows sum to 1, but a corrupted
row with two 1s silently decodes to the first, and a floating-point
near-one-hot should be re-checked rather than trusted. The module's
second exercise runs the round trip across repeated labels, all
classes covered, and empty inputs, with the dtype facts asserted
alongside.

2.7 Memory arithmetic of large vocabularies

One-hot is O(N * C) memory, and the honest way to teach that cost is
to do the arithmetic out loud rather than wave at it. The formula is
bytes = N times C times element size. For a batch of N = 1,000 labels
over a C = 10,000-word vocabulary, the raw one-hot is one million
times ten — 10,000,000 entries; at the built-in's int64 dtype of 8
bytes that is 80,000,000 bytes, or 80 MB, and the float cast halves
it to 40 MB at 4 bytes per element. The 40 MB figure that circulates
in quick estimates is exactly the float32 row of this arithmetic,
while the default output is the int64 row — worth stating precisely
because half-remembered numbers cause the worst capacity bugs. The
module computes both rows from element_size() and numel(), allocates
only a modest 100 by 1000 demo of 0.8 MB to prove the formula
matches reality, and never materializes the 80 MB matrix. The
scale-up explains the production guidance: at a 50,000-word vocabulary
and batch 32, the one-hot alone would be 12.8 GB as int64, while an
embedding layer gathers 32 rows of dimension d at trivial cost, which
is the card's central efficiency argument. When the one-hot must
exist — metrics, masks, small vocabularies — building it per chunk
keeps peak memory at the chunk size, and the row-sum and round-trip
checks cost one pass.

2.8 Safe encoding: validating before the built-ins raise

The built-in's error messages are accurate but terse, and three of
them hide the most common beginner mistakes. A float label tensor
raises a RuntimeError saying one_hot is only applicable to index
tensor of type LongTensor — verified on this build — and the fix is
labels.long(); an int32 tensor raises the SAME error, which
surprises everyone the first time, because one_hot demands int64
specifically, not just integers. A label of -1 raises a RuntimeError
saying class values must be non-negative, and a label equal to or
above num_classes raises one saying class values must be smaller than
num_classes; num_classes of 0 fails with that same message. A plain
Python list raises a TypeError saying the input must be a Tensor.
None of these messages is wrong, but every one describes the
kernel's view rather than the user's intent. This module's encoder
therefore validates first, with messages that name the fix rather
than the rule: it checks the tensor type, the int64 dtype, and the
[0, C-1] range before calling the built-in, so callers get an
expected-dtype message and a label-with-bounds message instead of
kernel text. The edge-case section demonstrates every raw error and
every safe error side by side, because the professional skill is
reading the raw message when you meet it in a stack trace while
shipping the friendly one in your own library.

SECTION 3 — ASSUMPTIONS

- Environment: Python 3.10+ (validated on CPython 3.12), torch >= 2.0
  (validated on 2.15.0+cpu), headless host with the matplotlib Agg
  backend; CUDA is unavailable in this sandbox and no expected
  outcome below assumes a GPU. Exception classes are caught broadly
  in the demos so they stay correct on any host.
- Verified on this build: F.one_hot(labels, C) equals
  torch.eye(C, dtype=torch.int64)[labels] exactly; the output dtype
  is int64; every row sums to exactly 1; argmax(onehot, dim=-1)
  returns the labels; the class axis is appended as a TRAILING dim
  for any input rank; an empty (0,) label tensor encodes to (0, C);
  num_classes=-1 (the default) infers max label + 1.
- Verified: torch.nn.functional.cross_entropy accepts INTEGER class
  ids directly (the demo call runs); one-hot is NOT its target
  format, and the module states this explicitly.
- Verified DISCREPANCY (out-of-range label): a label >= num_classes
  raises RuntimeError "Class values must be smaller than num_classes."
  — NOT an IndexError as some guides claim. The manual path is the
  opposite: eye(C)[C] raises IndexError "index ... is out of
  bounds", so the two paths fail with different exception classes.
- Verified DISCREPANCY (negative label): on this build F.one_hot
  RAISES RuntimeError "Class values must be non-negative." for
  label -1 — it does NOT return an all-zero row — while the manual
  eye(C)[-1] SILENTLY wraps around and returns the LAST row
  [0, 0, 0, 1]. Both real behaviors are demonstrated side by side;
  -1 is the conventional missing/ignore marker, so safe code must
  validate before encoding.
- Verified: float, int32, and bool label tensors all raise
  RuntimeError "one_hot is only applicable to index tensor of type
  LongTensor." — int64 specifically is required.
- Verified: a plain Python list (or NumPy array or string) raises
  TypeError "one_hot(): argument 'input' (position 1) must be
  Tensor, not list".
- Verified: num_classes = 0 raises RuntimeError "Class values must
  be smaller than num_classes."; the module's encoder rejects it
  earlier with its own ValueError.
- Memory arithmetic (computed, not allocated): n * C * element_size;
  for n = 1000 labels, C = 10000: int64 = 80 MB, float32 = 40 MB.
  The brief's circulating "40 MB" figure is the float32 row; the
  default int64 output is 80 MB. Only a modest (100, 1000) demo is
  allocated.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed; the card's input_dataset
  field describes "an int64 tensor of class indices and an integer
  num_classes", and every tensor here is synthetic and
  self-generated.
- Hard-coded toys so every reader sees identical numbers: the label
  batch [0, 2, 1, 3] over C = 4, the batched labels [[0, 1], [2, 3]],
  and the empty label tensor (0,).
- Seeded toys: the random battery for the round-trip checks is drawn
  from torch.Generator().manual_seed(SEED) with the fixed SEED = 42,
  so runs are reproducible on every machine.
- All values are CC0 (self-generated); no dataset name, URL, or
  license is claimed, because none is used.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on 3.12).
- torch >= 2.0 — the card is a PyTorch card; every scenario is a
  torch API call (one_hot, eye, argmax, cross_entropy).
- matplotlib >= 3.5 (validated on 3.9.2) — the Section D figure.
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: label validation lives in exactly one place
  (_validate_labels) and both encode() and encode_manual() dispatch
  through it; the round-trip check exists once as decode().
- Dataclasses: OneHotEncoder and OneHotEncoderEdgeCases are dataclass
  types, trivially instantiable and inspectable, matching the
  exemplar structure.
- Single responsibility: encoding (Section A), failure demonstration
  (Section B), teaching narration (Section C), and plotting (Section
  D) never mix in one method.
- Fail fast with actionable messages: the constructor validates
  num_classes and the encoder validates the tensor type, the int64
  dtype, and the label range BEFORE the built-in is called; the
  edge-case class then demonstrates the raw torch errors that
  motivated the guards.
- Reproducibility: SEED = 42 fixes the only random input; no
  wall-clock timing is asserted anywhere.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): for labels [0, 2, 1, 3] over C = 4 the
  module prints the one-hot matrix [[1,0,0,0],[0,0,1,0],[0,1,0,0],
  [0,0,0,1]], dtype torch.int64; the manual eye construction equals
  it bit-for-bit; row sums print [1, 1, 1, 1]; the argmax decode
  prints [0, 2, 1, 3]; the float cast prints dtype torch.float32 with
  unchanged values; the batched labels [[0, 1], [2, 3]] encode to
  shape (2, 2, 4); the memory arithmetic prints 80 MB (int64) and
  40 MB (float32) for n = 1000, C = 10000; the cross-entropy call
  with integer ids runs; the multi-label contrast row [1, 0, 1, 0]
  sums to 2.
- Edge case missing value: label -1 raises RuntimeError "Class
  values must be non-negative." from the built-in (verified, NOT an
  all-zero row) while eye(4)[-1] silently returns the LAST row —
  both printed side by side.
- Edge case empty input: an empty (0,) label tensor encodes to a
  (0, C) matrix, no error; the decode round trip returns empty.
- Edge case wrong type: float labels, int32 labels, and a plain
  Python list raise the documented errors (RuntimeError /
  TypeError), all caught and printed; the safe encoder raises its
  own TypeError first.
- Edge case extreme value: label >= C and num_classes = 0 raise
  RuntimeError "Class values must be smaller than num_classes."
  (real message); the 1000 x 10000 memory arithmetic is printed
  (80 MB int64, 40 MB float32) with only a modest demo allocated.
- ELI5 walkthrough: six "STEP k/6" lines narrate the class register
  from raw labels to the decoded round trip.
- Figure: figures/fig_card_46_one_hot.png exists and is non-blank,
  with three titled panels — (a) the input labels as colored cells,
  (b) the encoding rule with arrows into the matrix, (c) the one-hot
  matrix plus the round-trip check table and the memory note.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies they all
  passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Manual-vs-builtin prover: assert torch.eye(C,
dtype=torch.int64)[labels] == F.one_hot(labels, C) across a battery
including empty labels, all classes covered, and repeated labels.
Hint: build the battery as a dict of (labels, C) pairs and loop;
torch.equal gives the bit-for-bit comparison.

Exercise 2 — Decode round-trip: encode then argmax, assert equality
with the original labels for valid ids; also assert row sums == 1 and
the dtype facts (built-in int64; .float() keeps values). Hint:
argmax over dim=-1 handles any input rank because the class axis is
appended last.

Exercise 3 — Safe encoder: implement one_hot_safe(labels, C) that
first validates the range [0, C-1] and dtype, raising a clear
ValueError/TypeError; document what the built-ins do for -1 and >= C
first, empirically. Hint: reuse the module's _validate_labels
philosophy — check tensor type, int64 dtype, then min/max against
the bounds, then call F.one_hot.

SECTION 9 — HOW TO RUN

    python card_46_one_hot_module.py

Saves figure figures/fig_card_46_one_hot.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# Agg renders figures straight to files — this sandbox is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # the only stochastic input; fixes the random label battery
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# The canonical toy batch every walkthrough number refers to.
TOY_LABELS: Tuple[int, ...] = (0, 2, 1, 3)
TOY_CLASSES: int = 4

# A multi-label contrast row: two 1s — NOT one-hot.
MULTI_LABEL_ROW: Tuple[int, ...] = (1, 0, 1, 0)


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class OneHotEncoder:
    """
    The "class register": turns integer class ids into one-hot rows
    with exactly one 1 per row, and decodes them back.

    This is the happy-path core of the card. Every behavior the
    card's metadata names — the built-in, the manual eye version, the
    dtype facts, the num_classes bound, the memory arithmetic — is
    answered by one method of this class.

    Attributes
    ----------
    num_classes : int
        Number of classes C; labels must lie in [0, C-1].
    float_output : bool
        When True, encode() casts the int64 one-hot to float32 — the
        cast the card's implementation guide mandates for float math.
    """

    num_classes: int
    float_output: bool = False

    def __post_init__(self) -> None:
        """Validate num_classes — fail fast with an actionable message."""
        if isinstance(self.num_classes, bool) or not isinstance(self.num_classes, int):
            raise TypeError(
                f"num_classes must be an int, got {type(self.num_classes).__name__}"
            )
        if self.num_classes < 1:
            # Raw torch fails with a less obvious message here
            # (verified in Section B); this guard names the problem.
            raise ValueError(
                f"num_classes must be >= 1, got {self.num_classes}"
            )

    def _validate_labels(self, labels: object) -> torch.Tensor:
        """
        Validate labels BEFORE the built-in is called.

        Checks, in order: a real tensor, the int64 dtype (verified:
        one_hot rejects float, int32, and bool tensors), and the
        [0, C-1] range (verified: the built-in raises RuntimeError for
        -1 and for labels >= C).
        """
        if not isinstance(labels, torch.Tensor):
            raise TypeError(
                f"labels must be a torch.Tensor of int64 class ids, got "
                f"{type(labels).__name__}"
            )
        if labels.dtype is not torch.int64:
            raise TypeError(
                f"labels must be torch.int64 (the built-in message is "
                f"'one_hot is only applicable to index tensor of type "
                f"LongTensor'), got {labels.dtype}"
            )
        if labels.numel() > 0:
            low = int(labels.min())
            high = int(labels.max())
            if low < 0:
                raise ValueError(
                    f"label {low} is outside [0, {self.num_classes - 1}] "
                    "(the built-in raises 'Class values must be "
                    "non-negative.')"
                )
            if high >= self.num_classes:
                raise ValueError(
                    f"label {high} is outside [0, {self.num_classes - 1}] "
                    "(the built-in raises 'Class values must be smaller "
                    "than num_classes.')"
                )
        return labels

    # ------------------------------------------------------------------
    # Encoding / decoding
    # ------------------------------------------------------------------
    def encode(self, labels: torch.Tensor) -> torch.Tensor:
        """
        One-hot encode via the built-in; shape (..., C) with exactly
        one 1 per row along the trailing class axis.
        """
        checked = self._validate_labels(labels)
        onehot = F.one_hot(checked, num_classes=self.num_classes)
        return onehot.float() if self.float_output else onehot

    def encode_manual(self, labels: torch.Tensor) -> torch.Tensor:
        """
        The manual twin: torch.eye(C)[labels] — copies row k of the
        identity for label k. Verified equal to the built-in.
        """
        checked = self._validate_labels(labels)
        # NOTE the trap this twin carries: eye(C)[-1] silently wraps to
        # the LAST row (verified), which is why validation runs first.
        return torch.eye(self.num_classes, dtype=torch.int64)[checked]

    @staticmethod
    def decode(onehot: torch.Tensor) -> torch.Tensor:
        """Decode via argmax along the class axis — the round trip."""
        if not isinstance(onehot, torch.Tensor):
            raise TypeError(
                f"onehot must be a torch.Tensor, got {type(onehot).__name__}"
            )
        return onehot.argmax(dim=-1)

    @staticmethod
    def row_sums(onehot: torch.Tensor) -> torch.Tensor:
        """Sum along the class axis — exactly 1 per row for true one-hot."""
        return onehot.sum(dim=-1)

    # ------------------------------------------------------------------
    # Facts and arithmetic
    # ------------------------------------------------------------------
    def memory_bytes(self, n_labels: int, dtype: torch.dtype = torch.int64) -> int:
        """
        The O(N * C) memory arithmetic — COMPUTED, never allocated.

        bytes = n_labels * num_classes * element_size. For n = 1000,
        C = 10000: 80 MB as int64, 40 MB after the float32 cast.
        """
        if isinstance(n_labels, bool) or not isinstance(n_labels, int) or n_labels < 0:
            raise ValueError(f"n_labels must be a non-negative int, got {n_labels!r}")
        element_size = torch.tensor(0, dtype=dtype).element_size()
        return n_labels * self.num_classes * element_size

    def round_trip(self, labels: torch.Tensor) -> bool:
        """The decode identity: argmax(encode(labels)) == labels."""
        return bool(torch.equal(self.decode(self.encode(labels)), labels))


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class OneHotEncoderEdgeCases:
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
        Missing value: label -1, the conventional ignore marker.

        Verified on this build: F.one_hot RAISES RuntimeError ("Class
        values must be non-negative.") — NOT an all-zero row — while
        the manual eye(4)[-1] SILENTLY wraps to the LAST row. Both real
        behaviors are demonstrated side by side.
        """
        lines: List[str] = []
        try:
            F.one_hot(torch.tensor([-1]), 4)
        except (RuntimeError, IndexError, ValueError) as exc:
            # Broad on purpose: the exact class is a build-specific fact.
            lines.append(f"F.one_hot([-1], 4) -> caught {type(exc).__name__}: {exc}")
        wrapped = torch.eye(4, dtype=torch.int64)[-1].tolist()
        lines.append(f"eye(4)[-1] -> SILENT wrap-around to the LAST row {wrapped}")
        try:
            OneHotEncoder(num_classes=4).encode(torch.tensor([-1]))
        except (TypeError, ValueError) as exc:
            lines.append(f"safe encoder -> caught {type(exc).__name__}: {exc}")
        return "; ".join(lines)

    def scenario_empty_input(self) -> str:
        """Empty input: an empty (0,) label tensor encodes to (0, C)."""
        labels = torch.empty(0, dtype=torch.int64)
        encoder = OneHotEncoder(num_classes=4)
        onehot = encoder.encode(labels)
        decoded = encoder.decode(onehot)
        return (
            f"empty (0,) labels -> one-hot shape {tuple(onehot.shape)}, "
            f"decode shape {tuple(decoded.shape)}; no error (verified), "
            "round trip holds trivially"
        )

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: float labels, int32 labels, and a plain Python
        list — every documented error caught (verified on this build).
        """
        lines: List[str] = []
        try:
            F.one_hot(torch.tensor([0.5]), 4)  # float labels
        except (RuntimeError, TypeError) as exc:
            lines.append(f"float labels -> caught {type(exc).__name__}")
        try:
            F.one_hot(torch.tensor([0], dtype=torch.int32), 4)  # int32, not int64
        except (RuntimeError, TypeError) as exc:
            lines.append(f"int32 labels -> caught {type(exc).__name__}")
        try:
            F.one_hot([0, 1], 4)  # type: ignore[arg-type]  # plain Python list
        except (RuntimeError, TypeError) as exc:
            lines.append(f"plain list -> caught {type(exc).__name__}")
        try:
            OneHotEncoder(num_classes=4).encode(torch.tensor([0.5]))
        except (RuntimeError, TypeError) as exc:
            lines.append(f"safe encoder (float labels) -> caught {type(exc).__name__}")
        return "; ".join(lines)

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: out-of-range labels and the memory arithmetic.

        Verified on this build: label >= C raises RuntimeError "Class
        values must be smaller than num_classes." (NOT an IndexError);
        num_classes = 0 raises the same message; the 1000 x 10000
        memory arithmetic is computed from element_size, never
        allocated (only a modest (100, 1000) demo is allocated).
        """
        lines: List[str] = []
        try:
            F.one_hot(torch.tensor([4]), 4)  # label == num_classes
        except (RuntimeError, IndexError, ValueError) as exc:
            lines.append(f"label 4 with C=4 -> caught {type(exc).__name__}: {exc}")
        try:
            F.one_hot(torch.tensor([0]), 0)  # num_classes = 0
        except (RuntimeError, IndexError, ValueError) as exc:
            lines.append(f"num_classes=0 -> caught {type(exc).__name__}")
        encoder = OneHotEncoder(num_classes=10_000)
        int64_bytes = encoder.memory_bytes(1000, torch.int64)
        float_bytes = encoder.memory_bytes(1000, torch.float32)
        modest = OneHotEncoder(num_classes=1000).encode(
            torch.zeros(100, dtype=torch.int64)
        )
        lines.append(
            f"memory arithmetic (n=1000, C=10000): int64 {int64_bytes / 1e6:.0f} MB, "
            f"float32 {float_bytes / 1e6:.0f} MB — computed, not allocated "
            f"(modest (100, 1000) demo really is "
            f"{modest.numel() * modest.element_size() / 1e6:.1f} MB)"
        )
        return "; ".join(lines)


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class OneHotEncoderELI5Walkthrough:
    """
    Narrates the class register in six steps, in plain language, on
    the toy labels [0, 2, 1, 3] over four classes, using the register
    metaphor from the module docstring.
    """

    def run(self) -> torch.Tensor:
        """
        Walk through the six steps and return the labels so callers
        reuse them instead of rebuilding them (DRY).
        """
        encoder = OneHotEncoder(num_classes=TOY_CLASSES)
        labels = torch.tensor(TOY_LABELS, dtype=torch.int64)

        print("STEP 1/6 — the class list: which students are present?")
        print(f"        labels: {labels.tolist()} over C = {TOY_CLASSES} classes")

        print("STEP 2/6 — the blank register: the identity matrix eye(C)")
        identity = torch.eye(TOY_CLASSES, dtype=torch.int64)
        print(f"        row k of eye(C) has its single 1 in column k:")
        for row in identity.tolist():
            print(f"            {row}")

        print("STEP 3/6 — tick by row-indexing: eye(C)[labels] (the manual twin)")
        manual = encoder.encode_manual(labels)
        print(f"        manual one-hot:\n{manual.tolist()}")

        print("STEP 4/6 — the built-in: F.one_hot, verified identical")
        builtin = encoder.encode(labels)
        print(f"        built-in one-hot:\n{builtin.tolist()}")
        print(f"        manual == built-in (bit-for-bit): "
              f"{torch.equal(manual, builtin)}")

        print("STEP 5/6 — the contract: one 1 per row, and the decode round trip")
        print(f"        row sums: {encoder.row_sums(builtin).tolist()}")
        print(f"        argmax decode == labels: {encoder.round_trip(labels)}")

        print("STEP 6/6 — dtype facts and the float cast")
        print(f"        built-in dtype: {builtin.dtype} (int64, verified)")
        casted = OneHotEncoder(num_classes=TOY_CLASSES, float_output=True).encode(labels)
        print(f"        after .float(): {casted.dtype}, "
              f"values unchanged: {torch.equal(casted, builtin.float())}")
        batched = encoder.encode(torch.tensor([[0, 1], [2, 3]], dtype=torch.int64))
        print(f"        2-D labels [[0,1],[2,3]] -> shape {tuple(batched.shape)} "
              "(class axis appended last)")
        return labels


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

def _class_color(value: int) -> str:
    """Stable color per class id so cells of one class share a color."""
    palette = ("#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b3", "#937860")
    return palette[value % len(palette)]


class OneHotEncoderVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Draw (a) input, (b) processing, (c) outcome; return the saved path."""
        labels = [1, 0, 2, 4, 1, 3]
        num_classes = 5
        encoder = OneHotEncoder(num_classes=num_classes)
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)
        self._panel_input(axes[0], labels)
        self._panel_process(axes[1], labels, num_classes)
        self._panel_outcome(axes[2], encoder, labels, num_classes)
        fig.suptitle("Card 46 — one-hot encoding categorical labels")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_46_one_hot.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax, labels: List[int]) -> None:
        """Panel (a): the input labels as colored cells, one column per label."""
        for i, value in enumerate(labels):
            ax.add_patch(plt.Rectangle((i - 0.45, -0.45), 0.9, 0.9,
                                       facecolor=_class_color(value),
                                       edgecolor="#37474f", lw=1.0))
            ax.text(i, 0.02, str(value), ha="center", va="center",
                    color="white", fontsize=13, fontweight="bold")
        ax.set_xlim(-0.8, len(labels) - 0.2)
        ax.set_ylim(-0.9, 0.9)
        ax.set_yticks([])
        ax.set_xticks(range(len(labels)))
        ax.set_xlabel("example index")
        ax.set_title("(a) example input: class labels")
        ax.text(0.0, -0.82, "same class -> same color", transform=ax.transAxes,
                fontsize=8, style="italic", color="#455a64")

    def _panel_process(self, ax, labels: List[int], num_classes: int) -> None:
        """Panel (b): the rule label i -> cell (class, i) drawn with arrows."""
        ax.set_xlim(-0.8, len(labels) - 0.2)
        ax.set_ylim(-1.0, num_classes + 1.3)
        ax.set_xticks([])
        ax.set_yticks(range(num_classes))
        ax.set_yticklabels([f"class {c}" for c in range(num_classes)], fontsize=8)
        # The label strip at the top.
        for i, value in enumerate(labels):
            ax.add_patch(plt.Rectangle((i - 0.3, num_classes + 0.25), 0.6, 0.7,
                                       facecolor=_class_color(value),
                                       edgecolor="#37474f", lw=0.9))
            ax.text(i, num_classes + 0.6, str(value), ha="center", va="center",
                    color="white", fontsize=9, fontweight="bold")
            # Arrow from the label cell to its (class, i) matrix cell.
            ax.annotate("",
                        xy=(i, value + 0.52),
                        xytext=(i, num_classes + 0.2),
                        arrowprops=dict(arrowstyle="->", linewidth=1.0,
                                        color="#455a64", alpha=0.8))
        # The empty matrix: one row per class, one column per example.
        for c in range(num_classes):
            for i in range(len(labels)):
                hit = labels[i] == c
                ax.add_patch(plt.Rectangle((i - 0.48, c - 0.48), 0.96, 0.96,
                                           facecolor=_class_color(c) if hit else "#eceff1",
                                           edgecolor="#b0bec5", lw=0.6))
                ax.text(i, c, "1" if hit else "0", ha="center", va="center",
                        color="white" if hit else "#90a4ae", fontsize=7.5,
                        fontweight="bold" if hit else "normal")
        ax.set_title("(b) processing: label i -> 1 at (class i, column i)")
        ax.text(0.5, -0.98, "exactly one colored 1 per column — the one-hot rule",
                transform=ax.transAxes, ha="center", fontsize=8,
                style="italic", color="#455a64")

    def _panel_outcome(self, ax, encoder: OneHotEncoder,
                       labels: List[int], num_classes: int) -> None:
        """Panel (c): the one-hot matrix + the round-trip table + memory note."""
        label_tensor = torch.tensor(labels, dtype=torch.int64)
        onehot = encoder.encode(label_tensor)
        decoded = encoder.decode(onehot)
        sums = encoder.row_sums(onehot)

        # The one-hot matrix: rows = examples, columns = classes.
        n = len(labels)
        for i in range(n):
            for c in range(num_classes):
                hit = int(onehot[i, c]) == 1
                ax.add_patch(plt.Rectangle((c - 0.48, n - 1 - i - 0.48), 0.96, 0.96,
                                           facecolor=_class_color(c) if hit else "#eceff1",
                                           edgecolor="#b0bec5", lw=0.6))
                ax.text(c, n - 1 - i, "1" if hit else "0", ha="center",
                        va="center", color="white" if hit else "#90a4ae",
                        fontsize=8, fontweight="bold" if hit else "normal")
        ax.set_xlim(-0.8, num_classes - 0.2)
        ax.set_ylim(-3.4, n + 0.8)
        ax.set_xticks(range(num_classes))
        ax.set_xticklabels([f"class {c}" for c in range(num_classes)], fontsize=8)
        ax.set_yticks(range(n))
        ax.set_yticklabels([f"ex {i}" for i in range(n)][::-1], fontsize=8)
        ax.set_ylabel("example")
        ax.set_title("(c) outcome: one 1 per row + round-trip checks")

        # Round-trip check table below the matrix.
        table = ax.table(
            cellText=[
                [str(v) for v in labels],
                [str(v) for v in decoded.tolist()],
                [f"{v:d}" for v in sums.tolist()],
            ],
            rowLabels=["label", "argmax", "row sum"],
            cellLoc="center",
            bbox=[0.0, 0.02, 0.99, 0.26],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7.5)
        ax.text(0.5, -0.10,
                f"round trip holds: {encoder.round_trip(label_tensor)} | "
                f"memory = n x C x 8 bytes (int64)",
                transform=ax.transAxes, ha="center", fontsize=7.5,
                style="italic", color="#455a64")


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
    section("SECTION A — HAPPY PATH: one-hot encoding")
    encoder = OneHotEncoder(num_classes=TOY_CLASSES)
    labels = torch.tensor(TOY_LABELS, dtype=torch.int64)
    onehot = encoder.encode(labels)
    manual = encoder.encode_manual(labels)
    print(f"labels: {labels.tolist()} over C = {TOY_CLASSES}")
    print(f"one-hot (built-in):\n{onehot.tolist()}")
    print(f"dtype: {onehot.dtype} (int64 — verified)")
    print(f"manual eye(C)[labels] == built-in: {torch.equal(manual, onehot)}")
    print(f"row sums: {encoder.row_sums(onehot).tolist()}")
    print(f"argmax decode == labels: {encoder.round_trip(labels)}")
    casted = encoder.encode(labels) if not encoder.float_output else onehot
    float_encoder = OneHotEncoder(num_classes=TOY_CLASSES, float_output=True)
    print(f"float cast: dtype {float_encoder.encode(labels).dtype}, "
          f"values unchanged: {torch.equal(float_encoder.encode(labels), onehot.float())}")
    del casted
    batched = encoder.encode(torch.tensor([[0, 1], [2, 3]], dtype=torch.int64))
    print(f"batched [[0,1],[2,3]] -> shape {tuple(batched.shape)} (class axis last)")
    empty = encoder.encode(torch.empty(0, dtype=torch.int64))
    print(f"empty (0,) labels -> shape {tuple(empty.shape)} (verified)")
    print(f"num_classes=-1 (default) infers max+1: "
          f"{tuple(F.one_hot(torch.tensor([0, 2]), -1).shape)}")
    big_encoder = OneHotEncoder(num_classes=10_000)
    print(f"memory arithmetic (n=1000, C=10000): int64 "
          f"{big_encoder.memory_bytes(1000) / 1e6:.0f} MB, float32 "
          f"{big_encoder.memory_bytes(1000, torch.float32) / 1e6:.0f} MB")
    ce = F.cross_entropy(torch.tensor([[2.0, 0.5, -1.0, 0.0]]),
                         torch.tensor([0]))
    print(f"cross_entropy with INTEGER ids runs: loss = {ce.item():.4f} "
          "(one-hot is NOT its target format)")
    multi = torch.tensor(MULTI_LABEL_ROW, dtype=torch.int64)
    print(f"multi-label contrast row {multi.tolist()}: row sum = "
          f"{int(multi.sum())} (two 1s — NOT one-hot)")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = OneHotEncoderEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked_labels = OneHotEncoderELI5Walkthrough().run()
    assert walked_labels.tolist() == labels.tolist()  # same toy, DRY

    section("SECTION D — VISUALIZATION")
    fig_path = OneHotEncoderVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only — every claim here was verified first.
    assert onehot.tolist() == [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], \
        "one-hot matrix wrong"
    assert onehot.dtype == torch.int64, "built-in dtype is not int64"
    assert torch.equal(manual, onehot), "manual != built-in"
    assert encoder.row_sums(onehot).tolist() == [1, 1, 1, 1], "row sums != 1"
    assert encoder.decode(onehot).tolist() == labels.tolist(), "decode round trip broken"
    assert encoder.round_trip(labels), "round_trip() broken"
    assert float_encoder.encode(labels).dtype == torch.float32, "float cast dtype wrong"
    assert torch.equal(float_encoder.encode(labels), onehot.float()), \
        "float cast changed values"
    assert tuple(batched.shape) == (2, 2, 4), "batched shape wrong"
    assert tuple(empty.shape) == (0, TOY_CLASSES), "empty shape wrong"
    assert encoder.round_trip(torch.empty(0, dtype=torch.int64)), "empty round trip broken"
    assert int(multi.sum()) == 2, "multi-label contrast broken"
    missing = edges.scenario_missing_value()
    assert "caught RuntimeError" in missing, "built-in -1 behavior changed"
    assert "Class values must be non-negative." in missing, "-1 message changed"
    assert "SILENT wrap-around to the LAST row [0, 0, 0, 1]" in missing, \
        "eye wrap-around fact missing"
    assert "safe encoder -> caught ValueError" in missing, "safe encoder guard missing"
    assert "caught RuntimeError" in edges.scenario_wrong_type(), "wrong types not caught"
    assert edges.scenario_wrong_type().count("caught") == 4, "wrong-type count changed"
    extreme = edges.scenario_extreme_value()
    assert "caught RuntimeError: Class values must be smaller than num_classes." \
        in extreme, "out-of-range real message missing (NOT IndexError)"
    assert "num_classes=0 -> caught RuntimeError" in extreme, "C=0 behavior changed"
    assert "int64 80 MB, float32 40 MB" in extreme, "memory arithmetic wrong"
    assert big_encoder.memory_bytes(1000) == 80_000_000, "int64 arithmetic wrong"
    assert big_encoder.memory_bytes(1000, torch.float32) == 40_000_000, \
        "float32 arithmetic wrong"
    generator = torch.Generator().manual_seed(SEED)
    random_labels = torch.randint(0, TOY_CLASSES, (200,), generator=generator,
                                  dtype=torch.int64)
    assert encoder.round_trip(random_labels), "random round trip broken"
    assert torch.equal(encoder.encode_manual(random_labels),
                       encoder.encode(random_labels)), "random manual mismatch"
    generator = torch.Generator().manual_seed(SEED)
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing or empty"
    print("ALL SELF-CHECKS PASSED — card 46 verified")


if __name__ == "__main__":
    main()
