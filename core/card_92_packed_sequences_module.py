"""
====================================================================
 Module Card 92 — Packing padded sequences for efficient RNN processing
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Authir : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Imagine photocopying a notebook page where everyone wrote notes of
different lengths: the short writers leave blank paper at the end, and
a strict clerk would waste the morning reading the blanks out loud.
Packing is handing the clerk a list of how many lines each person
really wrote, so the reader skips straight from real line to real
line. The notebook page is the padded batch; the list of true lengths
is the lengths tensor; the tight reading order is the PackedSequence.
When the reading is done, pad_packed_sequence hands everyone back
their page with the blanks rewritten as zeros. This module pads by
hand, packs, inspects every field, runs an LSTM, unpacks, and checks
every step against running each note alone.

SECTION 2 — USE CASES

2.1 NLP with variable-length tokenized batches

Tokenized sentences in one batch almost never share a length: four
words, seventeen words, nine words. A tensor must be rectangular, so
the standard collate step pads every sentence to the batch's maximum
length with a filler value — card 47's manual padding, rehearsed
here by pad_sequences(). The padded batch is legal
input for an RNN, but the filler is poison twice over. First, the cell
still processes the pad positions, so the batch burns compute on
numbers nobody wrote. Second, and worse, the pads are real inputs to
the recurrence: the hidden state keeps moving after a sentence ends,
so the final hidden state — the vector a classifier would read —
summarizes filler as much as text. Packing fixes both:
pack_padded_sequence records each row's true length, stores only the
real tokens as a time-major stream, and the RNN consumes exactly
those. The module demonstrates the whole loop on a seeded toy batch
with lengths 3, 5, and 1: pad, pack, run nn.LSTM, unpack with
pad_packed_sequence, and assert three promises — per-sequence
outputs match running each sentence alone, positions beyond each
true length come back as exact zeros, and the final hidden state
matches each sentence's real ending instead of the padded one. The
measured damage of skipping the pack is printed too: the plain
padded forward contaminates the short rows' hidden states by
visibly non-zero amounts. And the trap is documented where
it bites: lengths must be a 1-D CPU int64 tensor.

2.2 Time-series with unequal sample lengths

Sensor sessions rarely share a duration: one patient monitored for
forty minutes, the next for three hundred; one shop's day of
transactions versus another's hour. Batching such series means
padding to the longest, and when the skew is wild — a few very long
sessions among many short ones — most of the padded batch is filler.
This module measures that cost exactly: with one 200-step series and
four 4-step series, the padded batch spends 1,000 cell updates where
only 216 are real work, so packing skips about 78 percent of the
compute — a deterministic count of skipped steps, asserted in the
demo, not a hand-wavy benchmark claim. The card's second scenario is
exactly this shape: the lab's extreme-skew demo packs that batch,
runs the LSTM, unpacks, and asserts that order is preserved — each
short sequence's outputs equal its own solo run and the long
sequence's outputs equal its own, both at 1e-6 — while the printed
accounting table shows the true sum-of-lengths against batch-times-
max-length. Wall-clock is reported honestly as well: on this
CPU-only build, with small hidden sizes, the packing overhead can
outweigh the skipped math, so measured times are labelled
stochastic — indicative and never asserted; the deterministic
saving is the op count, plus the hidden-state correctness that
padding cannot buy back. The same recipe scales to production
monitoring pipelines where lengths arrive per session from the data
loader of card 69.

2.3 Any RNN/LSTM/GRU pipeline using padded batches

The card's third scenario is the generic recipe, and the module
teaches it as a five-step rhythm: build the padded batch plus a
lengths tensor; pack with pack_padded_sequence(batch_first=True,
enforce_sorted=False); hand the PackedSequence straight to the cell
— every one of nn.RNN, nn.LSTM, and nn.GRU accepts it; receive packed
outputs; unpack with pad_packed_sequence(batch_first=True) when a
rectangular tensor is needed again. The one consistency rule the card
stresses — keep batch_first identical in the pack call, the cell,
and the unpack call — is demonstrated end to end in the batch-first
layout the card recommends, with the time-first default layout shown
as the same data packed with batch_first=False and unpacked as
(max_len, batch, hidden). A second subtlety is shown rather than
warned about: a PackedSequence carries no batch_first flag of its
own, so the layout lives in how the data was packed and in how you
ask for it back — pad_packed_sequence(batch_first=True) on a
time-first pack still returns (batch, max_len, hidden) cleanly, a
verified behavior. The module also asserts the safety net
practitioners rely on: the unpacked per-sequence outputs are
numerically identical (1e-6) to running each sequence separately
through the same weights, and the lengths returned by
pad_packed_sequence equal the input lengths in the original batch
order. Once the rhythm is automatic it drops into any pipeline —
tagging, classification, regression — without touching the model.

2.4 The lengths-tensor contract: the classic CPU int64 trap

The most-shared packing bug is a one-line contract: lengths must be a
1-D CPU int64 tensor. The module verifies what this build actually
enforces, and the honest answer has two halves. The rank and device
halves are strict: a 2-D int64 tensor raises RuntimeError
"'lengths' argument should be a 1D CPU int64 tensor, but got 2D cpu
Long tensor", and the same check rejects lengths living anywhere but
the CPU — demonstrated on this CPU-only build by handing the packer
a meta-device tensor and catching "... but got 1D meta Long tensor",
the identical error a CUDA-dwelling lengths tensor produces on a GPU
host. The dtype half surprises people: on this build a 1-D float or
int32 lengths tensor is ACCEPTED and silently converted — [5.7, 3.2,
1.1] packs as [5, 3, 1], values truncated toward zero — so relying on
torch to reject wrong dtypes is a real footgun, and this module's
pack guard converts deliberately and validates every value against
the padded width instead. Raw strings fail loudly (TypeError
"new(): invalid data type 'str'"), None fails with a TypeError too,
and a lengths count that does not match the batch raises
"Expected `len(lengths)` to be equal to batch_size". The module wraps
each verified failure in a caught, printable scenario, so the trap is
learned in seconds instead of in production.

2.5 enforce_sorted True vs False

enforce_sorted=True (the default) demands the batch arrive sorted by
length, longest first; enforce_sorted=False makes
pack_padded_sequence sort internally via torch.sort and
index_select and remember the permutation in two index tensors. The
module demonstrates the failure you get for forgetting: unsorted
lengths [3, 5, 1] under the default raise RuntimeError "`lengths`
array must be sorted in decreasing order when `enforce_sorted` is
True. You can pass `enforce_sorted=False` ..." — a message so helpful
it is quoted verbatim in the demo. The equivalence is then asserted
rather than trusted: packing the unsorted batch with
enforce_sorted=False produces byte-identical packed data and
batch_sizes as pre-sorting the batch by length and packing with
enforce_sorted=True, so the internal sort costs nothing in fidelity.
The index tensors are inspected as fields: with enforce_sorted=False,
sorted_indices is the descending argsort ([1, 0, 2] for lengths
[3, 5, 1]) and unsorted_indices its inverse; with enforce_sorted=True
both are None — torch skips the bookkeeping entirely when the input
is pre-sorted, which is why the strict mode exists at all: it is the
ONNX-export-friendly path. A same-length batch is the degenerate case
the module also checks: [5, 5, 5] is trivially sorted, packs to
batch_sizes [3, 3, 3, 3, 3], and needs no permutation at all. The
practical rule the card's notes give — default to False and let the
API sort — is exercised on every demo batch in this file.

2.6 PackedSequence anatomy

A PackedSequence is not a black box; the module opens it and asserts
its fields. .data holds the real tokens as a 2-D tensor of shape
(sum(lengths), features) — one row per (time step, sequence) pair
still alive — laid out TIME-MAJOR: for lengths [3, 5, 1] the rows are
t=0 for all three sequences, then t=1 for all three, then t=2 for all
three, then t=3 and t=4 for the two survivors. The module proves
that layout by rebuilding the expected row order with plain indexing
and asserting torch.equal against .data. .batch_sizes counts how many
sequences are still active at each time step — [3, 2, 2, 1, 1] for
the demo batch — and its sum must equal .data's row count; the module
asserts that consistency, which is exactly the invariant a corrupted
pack breaks (see the lengths-exceed-padding trap in Section B).
.sorted_indices and .unsorted_indices record the internal sort when
enforce_sorted=False and are None otherwise. The payoff of the
anatomy is that the RNN never needs the rectangular batch at all:
given batch_sizes it processes exactly sum(lengths) tokens in
descending order of active rows, which is why padded cells are never
even materialized. The module's structure_report() prints every
field of the demo pack so a beginner can compare against a real
debugger session, and every printed fact is backed by an assert.

2.7 Honest efficiency accounting

The card's benchmark metrics promise a forward speedup and memory
savings, and the module reports both without faking either. The
deterministic measure is the op count: a padded batch of B rows and
max_L steps costs B * max_L cell updates, while a packed batch costs
exactly sum(lengths); the demo batch with lengths [3, 5, 1] spends 9
of 15, and the skew batch (200, 4, 4, 4, 4) spends 216 of 1,000 —
both computed by simple sums the reader can redo by hand, and both
asserted. Memory savings follow the same arithmetic: packed storage
holds sum(lengths) rows against B * max_L, so the wilder the length
skew, the bigger both savings. Wall-clock is where honesty matters:
on this CPU-only build, with a hidden size of 32 and a skewed batch
of 96 rows, the packed forward can actually run slower than the
padded one, because packing, sorting, and the per-step gather cost
more than the skipped math saves at this scale — so the measured
timings are labelled stochastic — indicative and never asserted,
while the op count and the hidden-state correctness are not. That is
the lesson the module wants to leave: reach for packing when the
compute savings are real, when memory is tight, or when pad
contamination would poison the model — and know which of the three
you are buying. Fake benchmarks would teach the opposite reflex.

2.8 Keeping padding out of the model

The subtlest packing benefit is not speed but correctness: a padded
RNN's final hidden state is the state AFTER the filler, not after the
sentence. The module demonstrates the damage on its seeded batch with
lengths [3, 5, 1]: the plain padded forward's hidden state differs
from each short sentence's true final state (measured deviations of
about 0.20 and 0.31 on this build), while the packed run's hidden
state matches every sentence's real ending exactly — asserted with
allclose per row. Unpacked outputs tell the same story from the other
side: positions beyond a true length come back as exact zeros because
the cell never computed them, and positions inside a true length
match the solo runs. The round-trip options are exercised as a
battery: total_length=7 pads every row out to 7 steps (zeros again
beyond the true lengths), padding_value=-9 fills the filler with -9
for pipelines that want a visible sentinel, and batch_first on the
unpack call chooses between (batch, max_L, hidden) and its time-major
twin. The edge shapes complete the picture: a batch where every
sequence has the same length packs without complaint, a zero-length
row is rejected with "Length of all samples has to be greater than
0", an empty batch with "Cannot pack empty tensors.", and lengths
longer than the padded width produce a corrupt pack the lab's guard
refuses up front.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0, validated on
  2.15.0+cpu. The sandbox is CPU-only and headless; nothing below
  assumes CUDA. Wall-clock timings are stochastic, labelled
  indicative, and never asserted.
- VERIFIED: unsorted lengths with enforce_sorted=True raise
  RuntimeError "`lengths` array must be sorted in decreasing order
  when `enforce_sorted` is True. You can pass `enforce_sorted=False`
  to pack_padded_sequence and/or pack_sequence to sidestep this
  requirement if you do not need ONNX exportability."
- VERIFIED: a zero-length element raises RuntimeError "Length of all
  samples has to be greater than 0, but found an element in
  'lengths' that is <= 0"; an empty batch raises RuntimeError
  "Cannot pack empty tensors."; lengths=None raises TypeError
  "'NoneType' object cannot be interpreted as an integer"; a string
  raises TypeError "new(): invalid data type 'str'".
- VERIFIED DISCREPANCY against the classic claim "lengths must be
  int64 or it errors": on this build a 1-D lengths tensor of dtype
  float64, int32, int16, int8, or bool is ACCEPTED — torch silently
  converts via lengths.to(dtype=int64) — and FLOAT VALUES ARE
  TRUNCATED ([5.7, 3.2, 1.1] packs as [5, 3, 1]). The rule is
  enforced for rank (a 2-D int64 tensor raises RuntimeError
  "'lengths' argument should be a 1D CPU int64 tensor, but got 2D
  cpu Long tensor") and device (see below).
- VERIFIED on this CPU-only build via the meta device: a non-CPU
  lengths tensor raises RuntimeError "'lengths' argument should be a
  1D CPU int64 tensor, but got 1D meta Long tensor" — the classic
  CUDA trap is the same check with "cuda" in the message on GPU
  hosts. The device claim is demonstrated with meta, not cuda,
  because no GPU exists here; no unverified claim is copied.
- VERIFIED: lengths longer than the padded width are NOT validated by
  torch: packing a (3, 5, 4) batch with lengths [9, 5, 3] "succeeds"
  but returns an INCONSISTENT PackedSequence (data has 13 rows while
  batch_sizes sums to 17); feeding it to nn.LSTM later crashes with
  "start (13) + length (1) exceeds dimension size (13)". The lab's
  pack() guard rejects lengths > padded width up front.
- VERIFIED: a lengths count mismatch raises RuntimeError "Expected
  `len(lengths)` to be equal to batch_size, but got 2 (batch_size=3)".
- VERIFIED: with enforce_sorted=False the pack sorts internally and
  sets sorted_indices/unsorted_indices (the descending argsort and
  its inverse); with enforce_sorted=True (default) both are None.
- VERIFIED: after pad_packed_sequence, positions beyond each true
  length are exactly 0.0; per-sequence outputs match solo runs at
  1e-6; the packed final hidden matches each row's real final
  hidden; the plain padded forward's hidden state differs for padded
  rows (about 0.20 / 0.31 on the demo) and its outputs at pad
  positions are non-zero (about 0.35).
- VERIFIED: pad_packed_sequence honors total_length (pads rows out to
  it with zeros), padding_value (fills pads with it), and batch_first
  (chooses the output layout, even for a time-first pack).
- Scope: single-layer nn.LSTM with batch_first=True carries the main
  demos; batch_first=False is shown once end to end. Data is
  synthetic only; lengths are small so every demo runs in well under
  a second.

SECTION 4 — SOURCE DATASETS

- All data is synthetic, self-generated (CC0 — no license
  restrictions), and produced by seeded torch arithmetic inside this
  file: the ragged demo sequences (lengths 3, 5, 1), the skew batch
  (200, 4, 4, 4, 4), and the accounting batch (96 rows drawn from a
  private torch.Generator seeded with SEED = 42, plus one 160-step
  row).
- Every random value comes from a private torch.Generator so call
  order never changes a number; the module is bit-identical on every
  run and host.
- No external dataset name, URL, or license is claimed, because none
  is used; inventing one would violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself:
  torch.nn.utils.rnn.pack_padded_sequence, pad_packed_sequence, and
  nn.LSTM are the card's named machinery; the only addition to the
  usual NumPy/Matplotlib baseline.
- matplotlib >= 3.5 (Section D figure; Agg backend — headless-safe).
- Standard library otherwise: dataclasses, pathlib, typing, time.

SECTION 6 — DESIGN PRINCIPLES

- DRY: one pad_sequences() builds every padded batch in the file;
  one pack() routes every packing call; one build_lstm() guarantees
  identical weights for the pipeline and its solo comparisons.
- Dataclasses: PackedSequencesLab is a dataclass, trivially
  instantiable and inspectable, validating every field in
  __post_init__ before any tensor exists.
- Single responsibility: the happy-path lab (A), failure demos (B),
  the narrated walkthrough (C), and plotting (D) never share a
  method.
- Fail fast with actionable messages: lengths are validated (type,
  rank, dtype conversion, range, count, sortedness) before torch's
  own checks can fire with less friendly ones.
- Reproducibility: SEED = 42 fixes every random sequence and every
  weight init; the only non-deterministic numbers (wall-clock
  timings) are labelled indicative and never asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): for seeded sequences with lengths [3, 5,
  1] and feature width 4 — pad_sequences returns padded (3, 5, 4)
  and lengths [3, 5, 1]; pack (enforce_sorted=False) returns data
  (9, 4), batch_sizes [3, 2, 2, 1, 1], sorted_indices [1, 0, 2],
  unsorted_indices [1, 0, 2]; the rebuilt time-major rows equal
  .data exactly (torch.equal).
- Packed run: nn.LSTM consumes the PackedSequence directly;
  pad_packed_sequence returns (3, 5, 6) with out_lengths [3, 5, 1];
  positions beyond each length are exact zeros.
- Solo equivalence: every row's unpacked outputs equal its solo run
  at 1e-6, and the packed h_n equals each row's true final hidden;
  the plain padded forward's h_n differs for the two padded rows
  (about 0.20 and 0.31) and matches for the full-length row.
- Sortedness: enforce_sorted=False on the raw batch equals
  enforce_sorted=True on the pre-sorted batch (torch.equal data and
  batch_sizes); with True both index fields are None.
- Options: total_length=7 -> (3, 7, 6); padding_value=-9 fills
  pads; a time-first pack (batch_first=False) unpacks to (5, 3, 6)
  by default and (3, 5, 6) with batch_first=True.
- Same-length batch [5, 5, 5]: batch_sizes [3, 3, 3, 3, 3], no
  error, no permutation.
- Accounting: demo batch 9 real cells of 15 padded; skew batch 216
  of 1,000; indicative timings printed with the stochastic label
  and never asserted.
- Edge case 1, missing value: lengths=None is rejected by the lab's
  TypeError guard (caught and printed).
- Edge case 2, empty input: sequences=[] raises the lab's ValueError;
  the raw torch equivalent raises RuntimeError "Cannot pack empty
  tensors." (both caught and printed).
- Edge case 3, wrong type: lengths as a string raise TypeError
  "new(): invalid data type 'str'" (caught and printed).
- Edge case 4, extreme value: one 200-step sequence plus four 4-step
  sequences pack, run, and unpack with order preserved — every row's
  outputs equal its solo run (asserted).
- Extra scenarios (all verified): zero-length row -> "Length of all
  samples has to be greater than 0 ..."; unsorted + enforce_sorted=
  True -> "must be sorted in decreasing order ..."; float lengths
  silently TRUNCATED (documented discrepancy) and meta-device
  lengths -> "'lengths' argument should be a 1D CPU int64 tensor,
  but got 1D meta Long tensor"; lengths exceeding the padded width
  produce a corrupt pack (13 data rows vs batch_sizes sum 17) that
  the lab guard refuses up front.
- ELI5 walkthrough: six "STEP k/6" lines narrate pad -> pack ->
  inspect -> run -> unpack -> compare.
- Figure: figures/fig_card_92_packed_sequences.png exists,
  non-blank, with three titled panels — (a) variable-length
  sequences as ragged rows with padding visible, (b) the pack ->
  LSTM -> unpack pipeline, (c) the unpacked output with zeros
  highlighted plus the per-sequence length table.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies they passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Round-trip prover: build a seeded ragged batch, pad it,
pack it, run it through nn.LSTM, unpack it, and assert every row's
outputs equal running that sequence alone through the same weights
(allclose, 1e-6). Hint: the same seed must build the LSTM for both
runs, or the comparison is meaningless; use the lab's build_lstm().

Exercise 2 — Zero-pad prover: assert that unpacked positions beyond
each true length are exactly 0.0, that total_length=7 extends rows
with zeros too, and that padding_value=-9 puts -9 where the sentinel
is wanted. Hint: torch.all on the sliced regions; compare
out_lengths against the input lengths.

Exercise 3 — Sortedness prover: assert enforce_sorted=False on the
raw batch equals enforce_sorted=True on the pre-sorted batch
(torch.equal on .data and .batch_sizes), that the index fields are
None under True, and that unsorted lengths under True raise the
documented RuntimeError. Hint: torch.argsort(lengths, descending=
True) gives the pre-sort permutation; pytest.raises or try/except
around the raw call.

SECTION 9 — HOW TO RUN

    python card_92_packed_sequences_module.py

Saves figure figures/fig_card_92_packed_sequences.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import time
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
import torch.nn as nn
from torch.nn.utils.rnn import PackedSequence
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixes every random sequence and every weight init in this file
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class PackedSequencesLab:
    """
    The "notebook clerk" lab: pads ragged sequences by hand, packs
    them with their true lengths, runs the packed batch through an
    LSTM, unpacks, and proves the round trip — all under one seed.

    Attributes
    ----------
    input_size : int
        Feature width F of each sequence row (must match every
        sequence handed to pad_sequences()).
    hidden_size : int
        Hidden width of the demo LSTM.
    batch_first : bool
        Layout for pack/pad calls and the LSTM. The card recommends
        True — keep ONE layout everywhere (use case 2.3).
    seed : int
        Fixes the LSTM weight init (build_lstm) and demo sequences.
    """

    input_size: int = 4
    hidden_size: int = 6
    batch_first: bool = True
    seed: int = SEED

    def __post_init__(self) -> None:
        """Validate every field — fail fast, before any tensor exists."""
        for name, value in (
            ("input_size", self.input_size),
            ("hidden_size", self.hidden_size),
            ("seed", self.seed),
        ):
            # bool is a subclass of int — exclude it explicitly.
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be int, got {type(value).__name__}")
            if value < 1:
                raise ValueError(f"{name} must be >= 1, got {value}")
        if not isinstance(self.batch_first, bool):
            raise TypeError(
                f"batch_first must be bool, got {type(self.batch_first).__name__}"
            )

    # ------------------------------------------------------------------
    # Data: ragged sequences and manual padding (card 47 cross-ref)
    # ------------------------------------------------------------------
    @staticmethod
    def make_ragged_sequences(
        lengths: Sequence[int] = (3, 5, 1),
        input_size: int = 4,
        seed: int = SEED,
    ) -> List[torch.Tensor]:
        """
        Seeded ragged sequences: one 2-D tensor (L_i, input_size)
        per row, from a private generator — bit-identical every run.

        Raises
        ------
        ValueError
            If any length is not a positive int.
        """
        if not lengths:
            raise ValueError("lengths must be a non-empty sequence, got empty")
        for value in lengths:
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"lengths must be positive ints, got {value!r}")
        generator = torch.Generator().manual_seed(seed)
        return [
            torch.randn(int(length), input_size, generator=generator)
            for length in lengths
        ]

    def pad_sequences(
        self, sequences: Sequence[torch.Tensor], padding_value: float = 0.0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Pad a list of (L_i, F) sequences to a rectangular batch.

        Manual padding, as taught in card 47: allocate a zeros batch
        of (B, max_L, F) and copy each row's real tokens in. Returns
        the padded tensor and the CPU int64 lengths — the exact
        contract torch's packer wants (use case 2.4).

        Raises
        ------
        TypeError
            If sequences is not a list/tuple of tensors, or an
            element is not a floating tensor.
        ValueError
            If sequences is empty, an element is not 2-D, has zero
            rows, or does not match the lab's input_size.
        """
        if not isinstance(sequences, (list, tuple)):
            raise TypeError(
                "sequences must be a list or tuple of tensors, got "
                f"{type(sequences).__name__}"
            )
        if len(sequences) == 0:
            raise ValueError("at least one sequence is required, got an empty batch")
        for index, seq in enumerate(sequences):
            if not isinstance(seq, torch.Tensor):
                raise TypeError(
                    f"sequences[{index}] must be a torch tensor, got "
                    f"{type(seq).__name__}"
                )
            if seq.dim() != 2:
                raise ValueError(
                    f"sequences[{index}] must be 2-D (L, F), got {seq.dim()}-D"
                )
            if seq.shape[0] < 1:
                raise ValueError(
                    f"sequences[{index}] must have at least one row, got {seq.shape[0]}"
                )
            if seq.shape[1] != self.input_size:
                raise ValueError(
                    f"sequences[{index}] has feature width {seq.shape[1]}, "
                    f"expected {self.input_size}"
                )
            if not seq.is_floating_point():
                raise TypeError(
                    f"sequences[{index}] must be a floating tensor, got {seq.dtype}"
                )
        max_len = max(int(seq.shape[0]) for seq in sequences)
        batch = len(sequences)
        padded = torch.full((batch, max_len, self.input_size), float(padding_value))
        lengths = torch.zeros(batch, dtype=torch.int64)  # CPU int64 — the contract
        for i, seq in enumerate(sequences):
            padded[i, : seq.shape[0]] = seq
            lengths[i] = seq.shape[0]
        return padded, lengths

    # ------------------------------------------------------------------
    # Packing (with the guards torch does not give you)
    # ------------------------------------------------------------------
    def pack(
        self,
        padded: torch.Tensor,
        lengths: object,
        enforce_sorted: bool = False,
    ) -> PackedSequence:
        """
        Validate lengths, then torch.nn.utils.rnn.pack_padded_sequence.

        The guards cover the traps torch leaves open on this build:
        dtype is converted deliberately (torch silently truncates
        floats — verified), rank/device must be 1-D CPU, every value
        must be within 1..padded_length (a corrupt pack otherwise),
        the count must equal the batch, and sorted input is required
        when enforce_sorted=True.

        Raises
        ------
        TypeError
            If lengths is not a 1-D tensor or a list of ints.
        ValueError
            If a value is out of range, the count mismatches, or
            enforce_sorted=True meets unsorted lengths.
        """
        max_len = padded.shape[1] if self.batch_first else padded.shape[0]
        batch = padded.shape[0] if self.batch_first else padded.shape[1]
        # --- normalize to a CPU int64 1-D tensor ----------------------
        if isinstance(lengths, torch.Tensor):
            if lengths.dim() != 1:
                # torch's own message for a 2-D tensor is quoted in B;
                # the lab guard fires earlier with the same fact.
                raise ValueError(
                    "lengths must be a 1D CPU int64 tensor, got "
                    f"{lengths.dim()}D {lengths.dtype} {lengths.device.type} tensor"
                )
            if lengths.device.type != "cpu":
                # The classic CUDA trap, guarded up front (use case 2.4).
                raise ValueError(
                    "lengths must be a 1D CPU int64 tensor, got a "
                    f"{lengths.device.type} device tensor — move it with .cpu()"
                )
            lengths64 = lengths.detach().to(dtype=torch.int64, device="cpu")
        elif isinstance(lengths, (list, tuple)):
            lengths64 = torch.as_tensor(lengths, dtype=torch.int64, device="cpu")
        else:
            raise TypeError(
                "lengths must be a 1D int64 tensor or a list of ints, got "
                f"{type(lengths).__name__}"
            )
        # --- range, count, sortedness ---------------------------------
        values = lengths64.tolist()
        if len(values) != batch:
            raise ValueError(
                f"expected {batch} lengths for a batch of {batch} rows, got "
                f"{len(values)}"
            )
        for value in values:
            if value < 1:
                raise ValueError(
                    "every length must be >= 1 (zero-length rows are rejected "
                    f"by torch too), got {value}"
                )
            if value > max_len:
                # torch does NOT check this (verified): it returns a corrupt
                # PackedSequence whose batch_sizes sum exceeds its data rows.
                raise ValueError(
                    f"length {value} exceeds the padded width {max_len} — torch "
                    "would silently produce a corrupt PackedSequence here"
                )
        if enforce_sorted and any(
            values[i] < values[i + 1] for i in range(len(values) - 1)
        ):
            raise ValueError(
                "lengths must be sorted in decreasing order when "
                "enforce_sorted=True (pass enforce_sorted=False to sort internally)"
            )
        return pack_padded_sequence(
            padded, lengths64, batch_first=self.batch_first,
            enforce_sorted=enforce_sorted,
        )

    # ------------------------------------------------------------------
    # PackedSequence anatomy (use case 2.6)
    # ------------------------------------------------------------------
    @staticmethod
    def structure_report(packed: PackedSequence) -> Dict[str, object]:
        """
        Every field of a PackedSequence, as plain Python values.

        Returns
        -------
        dict
            data_shape, data_rows, batch_sizes (list), batch_sizes_sum,
            consistent (rows == sum — the invariant a corrupt pack
            breaks), sorted_indices / unsorted_indices (None when
            enforce_sorted=True, verified on this build).
        """
        batch_sizes = packed.batch_sizes.tolist()
        return {
            "data_shape": tuple(packed.data.shape),
            "data_rows": int(packed.data.shape[0]),
            "batch_sizes": batch_sizes,
            "batch_sizes_sum": int(sum(batch_sizes)),
            "consistent": int(packed.data.shape[0]) == int(sum(batch_sizes)),
            "sorted_indices": None if packed.sorted_indices is None
            else packed.sorted_indices.tolist(),
            "unsorted_indices": None if packed.unsorted_indices is None
            else packed.unsorted_indices.tolist(),
        }

    @staticmethod
    def expected_packed_rows(
        padded: torch.Tensor, lengths: torch.Tensor, batch_first: bool = True
    ) -> torch.Tensor:
        """
        Rebuild the packed rows with plain indexing (the anatomy proof).

        The packed .data is TIME-MAJOR: at time t, one row for every
        sequence whose length exceeds t, in batch order. This method
        reproduces exactly that order so the demo can assert
        torch.equal against .data.
        """
        rows: List[torch.Tensor] = []
        max_len = int(lengths.max())
        for t in range(max_len):
            for i in range(padded.shape[0] if batch_first else padded.shape[1]):
                if int(lengths[i]) > t:
                    row = padded[i, t] if batch_first else padded[t, i]
                    rows.append(row)
        return torch.stack(rows)

    # ------------------------------------------------------------------
    # The full pipeline (use case 2.3)
    # ------------------------------------------------------------------
    def build_lstm(self) -> nn.LSTM:
        """
        The demo LSTM, seeded so every call returns identical weights.

        The pipeline, the solo runs, and the padded comparison all
        call this — with the same seed they share one weight set,
        which is what makes the equivalence asserts meaningful.
        """
        torch.manual_seed(self.seed)
        return nn.LSTM(self.input_size, self.hidden_size,
                       batch_first=self.batch_first)

    def run_pipeline(
        self,
        sequences: Sequence[torch.Tensor],
        total_length: Optional[int] = None,
        padding_value: float = 0.0,
        enforce_sorted: bool = False,
    ) -> Dict[str, object]:
        """
        The five-step rhythm: pad -> pack -> LSTM -> unpack (+ report).

        Returns
        -------
        dict
            padded, lengths, packed, packed_out, unpacked, out_lengths,
            h_n, c_n, structure (the structure_report of the pack).
        """
        padded, lengths = self.pad_sequences(sequences)
        packed = self.pack(padded, lengths, enforce_sorted=enforce_sorted)
        model = self.build_lstm()
        packed_out, (h_n, c_n) = model(packed)
        unpacked, out_lengths = pad_packed_sequence(
            packed_out, batch_first=self.batch_first,
            total_length=total_length, padding_value=padding_value,
        )
        return {
            "padded": padded,
            "lengths": lengths,
            "packed": packed,
            "structure": self.structure_report(packed),
            "packed_out": packed_out,
            "unpacked": unpacked,
            "out_lengths": out_lengths,
            "h_n": h_n,
            "c_n": c_n,
        }

    def solo_equivalence(
        self, sequences: Sequence[torch.Tensor], result: Optional[Dict[str, object]] = None
    ) -> Dict[str, object]:
        """
        Faithfulness: packed outputs == per-sequence solo runs; padded
        runs contaminate the final hidden state (use case 2.8).

        Every comparison uses build_lstm() weights — the same seed
        means the same network, which is the only fair comparison.

        Returns
        -------
        dict
            per_row_output_ok (list of bool), per_row_hidden_ok,
            pad_positions_zero (bool), plain_hidden_differs (list of
            bool, True where the plain padded run's h_n diverges),
            plain_hidden_diffs (measured magnitudes, indicative).
        """
        if result is None:
            result = self.run_pipeline(sequences)
        unpacked = result["unpacked"]  # type: ignore[index]
        lengths = result["lengths"]  # type: ignore[index]
        h_n = result["h_n"]  # type: ignore[index]
        model = self.build_lstm()
        per_row_output_ok: List[bool] = []
        per_row_hidden_ok: List[bool] = []
        pad_positions_zero = True
        for i, seq in enumerate(sequences):
            solo_out, (solo_h, _c) = model(seq.unsqueeze(0))  # (1, L_i, F)
            length = int(lengths[i])
            ok = bool(torch.allclose(unpacked[i, :length], solo_out[0], atol=1e-6))
            per_row_output_ok.append(ok)
            per_row_hidden_ok.append(
                bool(torch.allclose(h_n[0, i], solo_h[0, -1], atol=1e-6))
            )
            if length < unpacked.shape[1]:
                pad_positions_zero = pad_positions_zero and bool(
                    (unpacked[i, length:] == 0).all()
                )
        # The plain padded forward: same weights, rectangular input.
        padded = result["padded"]  # type: ignore[index]
        with torch.no_grad():
            plain_out, (plain_h, _c) = model(padded)
            plain_hidden_differs: List[bool] = []
            plain_hidden_diffs: List[float] = []
            for i, seq in enumerate(sequences):
                solo_h_last = model(seq.unsqueeze(0))[1][0][0, -1]
                differs = not bool(
                    torch.allclose(plain_h[0, i], solo_h_last, atol=1e-6)
                )
                diff = float((plain_h[0, i] - solo_h_last).abs().max())
                plain_hidden_differs.append(differs)
                plain_hidden_diffs.append(diff)
        return {
            "per_row_output_ok": per_row_output_ok,
            "per_row_hidden_ok": per_row_hidden_ok,
            "pad_positions_zero": pad_positions_zero,
            "plain_hidden_differs": plain_hidden_differs,
            "plain_hidden_diffs": plain_hidden_diffs,
        }

    # ------------------------------------------------------------------
    # Efficiency accounting (use case 2.7)
    # ------------------------------------------------------------------
    @staticmethod
    def compute_accounting(lengths: Sequence[int]) -> Dict[str, object]:
        """
        Deterministic op-count accounting: sum(lengths) vs B * max_L.

        Returns
        -------
        dict
            batch, max_len, real_cells (sum of lengths), padded_cells
            (B * max_L), fraction (real / padded), skipped_percent.
        """
        if not lengths:
            raise ValueError("lengths must be non-empty")
        for value in lengths:
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"lengths must be positive ints, got {value!r}")
        real_cells = int(sum(lengths))
        padded_cells = len(lengths) * int(max(lengths))
        return {
            "batch": len(lengths),
            "max_len": int(max(lengths)),
            "real_cells": real_cells,
            "padded_cells": padded_cells,
            "fraction": real_cells / padded_cells,
            "skipped_percent": 100.0 * (1.0 - real_cells / padded_cells),
        }

    @staticmethod
    def indicative_timing(lengths: Sequence[int], input_size: int = 8,
                          hidden_size: int = 32, seed: int = SEED,
                          repeats: int = 3) -> Dict[str, float]:
        """
        Wall-clock padded-vs-packed forward, in ms — STOCHASTIC.

        Indicative only, never asserted: on this CPU-only build the
        packed pass can be SLOWER than the padded one (packing and
        sorting overhead exceed the skipped math at small sizes) —
        reported honestly. Deterministic savings are the op counts.
        """
        generator = torch.Generator().manual_seed(seed)
        max_len = max(int(v) for v in lengths)
        x = torch.randn(len(lengths), max_len, input_size, generator=generator)
        lens64 = torch.tensor(list(lengths), dtype=torch.int64)
        torch.manual_seed(seed)
        model = nn.LSTM(input_size, hidden_size, batch_first=True)

        def time_padded() -> float:
            start = time.perf_counter()
            model(x)
            return (time.perf_counter() - start) * 1000.0

        def time_packed() -> float:
            start = time.perf_counter()
            packed = pack_padded_sequence(x, lens64, batch_first=True,
                                         enforce_sorted=False)
            model(packed)
            return (time.perf_counter() - start) * 1000.0

        # Warm-up both paths once so lazy init does not distort the first run.
        time_padded()
        time_packed()
        padded_ms = sorted(time_padded() for _ in range(repeats))[repeats // 2]
        packed_ms = sorted(time_packed() for _ in range(repeats))[repeats // 2]
        return {"padded_ms": padded_ms, "packed_ms": packed_ms}


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class PackedSequencesLabEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — plus the five packing
    traps this card is really about.

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure. All messages below were VERIFIED on torch 2.15.0+cpu.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: lengths=None means the caller forgot the one
        input packing cannot live without.

        The lab guard raises TypeError before torch is touched; raw
        torch raises its own TypeError from the list conversion
        (verified: "'NoneType' object cannot be interpreted as an
        integer").
        """
        lab = PackedSequencesLab()
        sequences = lab.make_ragged_sequences()
        padded, _lengths = lab.pad_sequences(sequences)
        try:
            lab.pack(padded, None)  # type: ignore[arg-type]
        except TypeError as exc:
            guard = f"caught TypeError (lab guard): {exc}"
        else:  # pragma: no cover — unreachable by design
            return "no error (unexpected)"
        try:
            pack_padded_sequence(padded, None, batch_first=True)  # type: ignore[arg-type]
        except TypeError as exc:
            return f"{guard} | raw torch: caught TypeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_empty_input(self) -> str:
        """
        Empty input, two flavors: an empty sequence list vs an empty
        batch tensor.

        VERIFIED: the lab guard rejects [] with ValueError, and raw
        torch rejects a (0, 5, 4) batch with RuntimeError "Cannot pack
        empty tensors." — both caught and printed.
        """
        lab = PackedSequencesLab()
        try:
            lab.pad_sequences([])
        except ValueError as exc:
            guard = f"caught ValueError (lab guard): {exc}"
        else:  # pragma: no cover — unreachable by design
            return "no error (unexpected)"
        try:
            pack_padded_sequence(
                torch.zeros(0, 5, 4), torch.zeros(0, dtype=torch.int64),
                batch_first=True,
            )
        except RuntimeError as exc:
            return f"{guard} | raw torch: caught RuntimeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: lengths as a string.

        VERIFIED: raw torch raises TypeError "new(): invalid data
        type 'str'" from the as_tensor conversion; the lab guard
        rejects the same input with its own TypeError naming the
        expected type.
        """
        lab = PackedSequencesLab()
        sequences = lab.make_ragged_sequences()
        padded, _lengths = lab.pad_sequences(sequences)
        try:
            lab.pack(padded, "351")  # type: ignore[arg-type]
        except TypeError as exc:
            guard = f"caught TypeError (lab guard): {exc}"
        else:  # pragma: no cover — unreachable by design
            return "no error (unexpected)"
        try:
            pack_padded_sequence(padded, "351", batch_first=True)  # type: ignore[arg-type]
        except TypeError as exc:
            return f"{guard} | raw torch: caught TypeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: one 200-step sequence among four 4-step ones.

        VERIFIED: the skew packs cleanly, the LSTM consumes it, the
        unpack preserves row order, and every row's outputs equal its
        own solo run (asserted) — while the accounting shows only 216
        of 1,000 padded cells are real work.
        """
        lab = PackedSequencesLab(input_size=3, hidden_size=8)
        sequences = lab.make_ragged_sequences((200, 4, 4, 4, 4), input_size=3)
        result = lab.run_pipeline(sequences)
        equivalence = lab.solo_equivalence(sequences, result)
        assert all(equivalence["per_row_output_ok"])  # type: ignore[index]
        assert all(equivalence["per_row_hidden_ok"])  # type: ignore[index]
        assert equivalence["pad_positions_zero"]  # type: ignore[index]
        accounting = lab.compute_accounting([200, 4, 4, 4, 4])
        skipped = accounting["skipped_percent"]  # type: ignore[index]
        return (f"skew (200, 4, 4, 4, 4): order preserved, every row == its "
                f"solo run; {accounting['real_cells']} real of "
                f"{accounting['padded_cells']} padded cells "
                f"({skipped:.0f}% skipped)")

    # -- packing-specific traps (all VERIFIED on this build) ----------

    def scenario_zero_length(self) -> str:
        """
        A zero-length sequence in the batch.

        VERIFIED: raw torch raises RuntimeError "Length of all samples
        has to be greater than 0, but found an element in 'lengths'
        that is <= 0" — pass a sorted lengths tensor to reach the
        check, or the sortedness error fires first (see 2.5).
        """
        try:
            pack_padded_sequence(
                torch.randn(3, 5, 4), torch.tensor([5, 3, 0]),
                batch_first=True, enforce_sorted=True,
            )
        except RuntimeError as exc:
            return f"caught RuntimeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_unsorted_enforce_sorted(self) -> str:
        """
        Unsorted lengths with the default enforce_sorted=True.

        VERIFIED: RuntimeError "`lengths` array must be sorted in
        decreasing order when `enforce_sorted` is True. You can pass
        `enforce_sorted=False` to pack_padded_sequence and/or
        pack_sequence to sidestep this requirement if you do not need
        ONNX exportability." The lab guard raises the same fact early.
        """
        try:
            pack_padded_sequence(
                torch.randn(3, 5, 4), torch.tensor([3, 5, 1]), batch_first=True
            )
        except RuntimeError as exc:
            raw = f"raw torch: caught RuntimeError: {exc}"
        else:  # pragma: no cover — unreachable on this build
            return "no error (unexpected)"
        lab = PackedSequencesLab()
        sequences = lab.make_ragged_sequences()
        padded, lengths = lab.pad_sequences(sequences)
        try:
            lab.pack(padded, lengths, enforce_sorted=True)
        except ValueError as exc:
            return f"{raw} | lab guard: caught ValueError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_lengths_dtype_trap(self) -> str:
        """
        The classic "lengths must be 1-D CPU int64" trap, honestly.

        VERIFIED DISCREPANCY: a 1-D float/int32 lengths tensor is
        ACCEPTED on this build and silently converted — [5.7, 3.2,
        1.1] packs as [5, 3, 1] (truncated!). The rule IS enforced for
        rank (2-D -> "... should be a 1D CPU int64 tensor, but got 2D
        cpu Long tensor") and for device — demonstrated with a meta
        device tensor since this sandbox has no CUDA: the message is
        identical to the famous CUDA trap with 'meta' in place of
        'cuda'.
        """
        x = torch.randn(3, 5, 4)
        parts: List[str] = []
        packed = pack_padded_sequence(
            x, torch.tensor([5.7, 3.2, 1.1]), batch_first=True
        )
        parts.append(f"float lengths [5.7, 3.2, 1.1] ACCEPTED and truncated to "
                     f"{packed.batch_sizes.tolist()} (sum {int(packed.batch_sizes.sum())} rows)")
        try:
            pack_padded_sequence(x, torch.tensor([[5, 3, 1]]), batch_first=True)
        except RuntimeError as exc:
            parts.append(f"2D: caught RuntimeError: {exc}")
        try:
            pack_padded_sequence(
                x, torch.tensor([5, 3, 1], device="meta"), batch_first=True
            )
        except RuntimeError as exc:
            parts.append(f"non-CPU device: caught RuntimeError: {exc}")
        return " | ".join(parts)

    def scenario_lengths_exceed_padding(self) -> str:
        """
        Lengths longer than the padded width — torch does NOT check.

        VERIFIED: packing a (3, 5, 4) batch with lengths [9, 5, 3]
        "succeeds" but returns a CORRUPT PackedSequence — data has 13
        rows while batch_sizes sums to 17; the LSTM on it later dies
        with "start (13) + length (1) exceeds dimension size (13)".
        The lab guard rejects lengths > padded width up front.
        """
        x = torch.arange(3 * 5 * 4, dtype=torch.float32).reshape(3, 5, 4)
        packed = pack_padded_sequence(x, torch.tensor([9, 5, 3]), batch_first=True)
        corrupt = (int(packed.data.shape[0]) != int(packed.batch_sizes.sum()))
        parts = [
            f"lengths [9, 5, 3] on a (3, 5, 4) batch: pack 'succeeds' with "
            f"{int(packed.data.shape[0])} data rows but batch_sizes sum "
            f"{int(packed.batch_sizes.sum())} -> corrupt={corrupt}"
        ]
        try:
            nn.LSTM(4, 6, batch_first=True)(packed)
        except RuntimeError as exc:
            parts.append(f"LSTM later: caught RuntimeError: {exc}")
        lab = PackedSequencesLab()
        try:
            lab.pack(x, torch.tensor([9, 5, 3]))
        except ValueError as exc:
            parts.append(f"lab guard: caught ValueError: {exc}")
        return " | ".join(parts)


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class PackedSequencesLabELI5Walkthrough:
    """
    Narrates the whole pack-and-unpack round trip in six steps, in
    plain language, on the module's seeded toy notes.
    """

    def run(self) -> Dict[str, object]:
        """
        Walk through the six steps and return the pipeline result.

        Returning the result lets the caller assert the walkthrough's
        promises instead of re-running the pipeline (DRY).
        """
        lab = PackedSequencesLab()

        print("STEP 1/6 — write three notes of different lengths and pad by hand")
        sequences = lab.make_ragged_sequences((3, 5, 1))
        padded, lengths = lab.pad_sequences(sequences)
        print(f"        lengths {lengths.tolist()} -> padded batch {tuple(padded.shape)}")
        print("        rows 0 and 2 carry filler at the end (card 47's zero padding)")

        print("STEP 2/6 — pack: tell the clerk the true lengths")
        packed = lab.pack(padded, lengths, enforce_sorted=False)
        structure = lab.structure_report(packed)
        print(f"        data {structure['data_shape']}, batch_sizes "
              f"{structure['batch_sizes']} (sum {structure['batch_sizes_sum']})")
        print(f"        sorted_indices {structure['sorted_indices']} — the "
              "internal sort of enforce_sorted=False")

        print("STEP 3/6 — open the PackedSequence: rows are TIME-major")
        # enforce_sorted=False sorts internally, so rebuild from the SORTED
        # batch — exactly the permutation sorted_indices records.
        order = torch.argsort(lengths, descending=True)
        rebuilt = lab.expected_packed_rows(padded[order], lengths[order])
        same = bool(torch.equal(rebuilt, packed.data))
        print(f"        rebuild the sorted, time-major row order by hand: "
              f"torch.equal vs .data -> {same}")

        print("STEP 4/6 — the LSTM reads the packed notes directly")
        model = lab.build_lstm()
        packed_out, (h_n, c_n) = model(packed)
        print(f"        packed output rows {tuple(packed_out.data.shape)}, "
              f"h_n {tuple(h_n.shape)} (one final hidden per note)")

        print("STEP 5/6 — unpack: hand every note its page back")
        unpacked, out_lengths = pad_packed_sequence(packed_out, batch_first=True)
        print(f"        unpacked {tuple(unpacked.shape)}, out_lengths "
              f"{out_lengths.tolist()} — original note order")
        for i in range(3):
            beyond = unpacked[i, int(lengths[i]):]
            zero = bool((beyond == 0).all()) if beyond.numel() else "n/a"
            print(f"        note {i}: length {int(lengths[i])}, positions beyond "
                  f"are exactly zero -> {zero}")

        print("STEP 6/6 — proof: packed notes == reading each note alone")
        equivalence = lab.solo_equivalence(sequences)
        print(f"        per-row outputs match solo runs: "
              f"{equivalence['per_row_output_ok']}")
        print(f"        plain padded run contaminates h_n of short rows: "
              f"{equivalence['plain_hidden_differs']}")
        return {"structure": structure, "equivalence": equivalence}


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class PackedSequencesLabVisualizer:
    """Renders the packing story in three labelled panels."""

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) ragged input rows, (b) the pack -> LSTM -> unpack
        pipeline, (c) the unpacked output with zeros highlighted plus
        the per-sequence length table; return the saved path.
        """
        lab = PackedSequencesLab()
        sequences = lab.make_ragged_sequences((3, 5, 1))
        result = lab.run_pipeline(sequences)
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)
        self._panel_input(axes[0], result)
        self._panel_process(axes[1], result)
        self._panel_outcome(axes[2], result)
        fig.suptitle("Card 92 — Packing padded sequences for efficient RNN processing")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_92_packed_sequences.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax, result: Dict[str, object]) -> None:
        """Panel (a): the ragged rows; padding drawn in light gray."""
        padded = result["padded"]  # type: ignore[index]
        lengths = result["lengths"]  # type: ignore[index]
        batch, max_len = padded.shape[0], padded.shape[1]
        grid = padded[:, :, 0].numpy()
        masked = padded[:, :, 0].clone()
        for i in range(batch):  # blank out the filler so it reads as blank
            masked[i, int(lengths[i]):] = float("nan")
        im = ax.imshow(masked.numpy(), cmap="viridis", aspect="auto")
        # Red boxes around the pad region of each row — the filler torch
        # would compute on without packing.
        for i in range(batch):
            length = int(lengths[i])
            if length < max_len:
                ax.add_patch(plt.Rectangle(
                    (length - 0.5, i - 0.5), max_len - length, 1.0,
                    fill=False, edgecolor="#c62828", linewidth=2.0,
                ))
        ax.set_xlabel("time step")
        ax.set_ylabel("sequence (batch) row")
        ax.set_yticks(range(batch))
        ax.set_yticklabels([f"len {int(lengths[i])}" for i in range(batch)])
        ax.set_title("(a) input: ragged rows, filler outlined in red")
        fig = ax.figure
        fig.colorbar(im, ax=ax, shrink=0.85, label="feature 0 value")

    def _panel_process(self, ax, result: Dict[str, object]) -> None:
        """Panel (b): the pack -> LSTM -> unpack pipeline drawn."""
        ax.set_title("(b) processing: pad -> pack -> LSTM -> unpack")
        ax.set_xlim(0, 12.4)
        ax.set_ylim(0, 8.6)
        ax.axis("off")
        structure = result["structure"]  # type: ignore[index]
        boxes = [
            (0.2, "ragged notes\n(3, 5, 1)\nlengths"),
            (2.6, "pad by hand\n(3, 5, 4)\n+ lengths"),
            (5.0, "pack\n.data (9, 4)\nbatch_sizes\n[3, 2, 2, 1, 1]"),
            (7.4, "nn.LSTM\npacked in,\npacked out\nh_n (1, 3, 6)"),
            (9.8, "unpack\n(3, 5, 6)\npads = 0"),
        ]
        for x, label in boxes:
            box = FancyBboxPatch(
                (x, 4.6), 2.0, 3.0, boxstyle="round,pad=0.08",
                linewidth=1.2, edgecolor="#455a64", facecolor="#e3f2fd",
            )
            ax.add_patch(box)
            ax.text(x + 1.0, 6.1, label, ha="center", va="center", fontsize=7)
        for x in (2.25, 4.65, 7.05, 9.45):
            ax.annotate("", xy=(x + 0.35, 6.1), xytext=(x, 6.1),
                        arrowprops=dict(arrowstyle="->", linewidth=1.4,
                                        color="#455a64"))
        ax.text(6.1, 3.6, "pack stores only real tokens, TIME-major: at t=0 all "
                "3 rows, t=1 all 3, t=2 all 3, t=3-4 the 2 survivors",
                ha="center", fontsize=7.5, style="italic")
        ax.text(6.1, 2.5, "9 real cells of 15 padded (skew batches save far "
                "more)", ha="center", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#fffde7",
                          edgecolor="#9e9d24"))
        ax.text(6.1, 1.2, "sorted_indices "
                f"{structure['sorted_indices']} — enforce_sorted=False sorts "
                "internally", ha="center", fontsize=7.5, family="monospace")

    def _panel_outcome(self, ax, result: Dict[str, object]) -> None:
        """Panel (c): unpacked output, zeros highlighted + length table."""
        unpacked = result["unpacked"]  # type: ignore[index]
        lengths = result["lengths"]  # type: ignore[index]
        magnitude = unpacked[:, :, 0].abs().detach().numpy()
        im = ax.imshow(magnitude, cmap="magma", aspect="auto",
                       vmin=0.0, vmax=float(magnitude.max()))
        batch, max_len = magnitude.shape
        for i in range(batch):
            length = int(lengths[i])
            if length < max_len:
                # Green outline = positions the cell never computed.
                ax.add_patch(plt.Rectangle(
                    (length - 0.5, i - 0.5), max_len - length, 1.0,
                    fill=False, edgecolor="#00e676", linewidth=2.0,
                ))
            for t in range(max_len):
                if t >= length:
                    ax.text(t, i, "0", ha="center", va="center",
                            fontsize=7, color="#00e676")
        ax.set_xlabel("time step (green = exactly 0 after unpack)")
        ax.set_ylabel("sequence row")
        ax.set_yticks(range(batch))
        ax.set_yticklabels([f"len {int(lengths[i])}" for i in range(batch)])
        ax.set_title("(c) outcome: unpacked (3, 5, 6), pads exactly zero")
        fig = ax.figure
        fig.colorbar(im, ax=ax, shrink=0.85, label="|output hidden 0|")
        table = "out_lengths = [3, 5, 1] (original order)\n" \
                "per-row outputs == solo runs at 1e-6\n" \
                "packed h_n == each row's REAL final hidden"
        ax.text(0.02, 0.98, table, transform=ax.transAxes, va="top",
                fontsize=7.5, family="monospace",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#fffde7",
                          edgecolor="#9e9d24", alpha=0.95))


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
    section("SECTION A — HAPPY PATH: pad, pack, run, unpack, prove it")
    lab = PackedSequencesLab()
    sequences = lab.make_ragged_sequences((3, 5, 1))
    padded, lengths = lab.pad_sequences(sequences)
    print(f"ragged lengths {lengths.tolist()} -> padded {tuple(padded.shape)}")

    packed = lab.pack(padded, lengths, enforce_sorted=False)
    structure = lab.structure_report(packed)
    print(f"packed: {structure}")
    # enforce_sorted=False sorts internally — rebuild from the SORTED batch.
    order = torch.argsort(lengths, descending=True)
    rebuilt = lab.expected_packed_rows(padded[order], lengths[order])
    print(f"anatomy proof (torch.equal of rebuilt, sorted rows): "
          f"{bool(torch.equal(rebuilt, packed.data))}")

    result = lab.run_pipeline(sequences)
    print(f"pipeline: unpacked {tuple(result['unpacked'].shape)}, "
          f"out_lengths {result['out_lengths'].tolist()}, "
          f"h_n {tuple(result['h_n'].shape)}")

    equivalence = lab.solo_equivalence(sequences, result)
    print(f"solo equivalence: outputs {equivalence['per_row_output_ok']}, "
          f"h_n {equivalence['per_row_hidden_ok']}, "
          f"pad zeros {equivalence['pad_positions_zero']}")
    print(f"plain padded run contaminates h_n: "
          f"{equivalence['plain_hidden_differs']} "
          f"(diffs {[round(d, 4) for d in equivalence['plain_hidden_diffs']]})")

    # enforce_sorted=False vs True on the pre-sorted batch: byte-equal.
    order = torch.argsort(lengths, descending=True)
    packed_false = lab.pack(padded, lengths, enforce_sorted=False)
    packed_true = lab.pack(padded[order], lengths[order], enforce_sorted=True)
    print(f"sortedness: enforce_sorted False vs True equal data "
          f"{bool(torch.equal(packed_false.data, packed_true.data))}, equal "
          f"batch_sizes "
          f"{bool(torch.equal(packed_false.batch_sizes, packed_true.batch_sizes))}")

    # Round-trip options (use case 2.8).
    extended = lab.run_pipeline(sequences, total_length=7)
    sentinel = lab.run_pipeline(sequences, padding_value=-9.0)
    print(f"options: total_length=7 -> {tuple(extended['unpacked'].shape)}, "
          f"padding_value=-9 fills pads with "
          f"{sentinel['unpacked'][0, 3, 0].item():.1f}")

    # The time-first layout, end to end (batch_first=False everywhere).
    lab_tf = PackedSequencesLab(batch_first=False)
    padded_tf = padded.transpose(0, 1).contiguous()  # (max_L, B, F)
    packed_tf = lab_tf.pack(padded_tf, lengths, enforce_sorted=False)
    out_tf, _ = lab_tf.build_lstm()(packed_tf)
    unpacked_tf, _ = pad_packed_sequence(out_tf)  # default batch_first=False
    unpacked_tf_bf, _ = pad_packed_sequence(out_tf, batch_first=True)
    print(f"time-first layout: unpack default {tuple(unpacked_tf.shape)}, "
          f"batch_first=True {tuple(unpacked_tf_bf.shape)}")

    # Same-length batch: the degenerate pack.
    same_sequences = lab.make_ragged_sequences((5, 5, 5))
    same_padded, same_lengths = lab.pad_sequences(same_sequences)
    same_packed = lab.pack(same_padded, same_lengths, enforce_sorted=True)
    same_structure = lab.structure_report(same_packed)
    print(f"same-length [5, 5, 5]: batch_sizes "
          f"{same_structure['batch_sizes']}, indices "
          f"{same_structure['sorted_indices']} (None = no permutation)")

    # Honest efficiency accounting.
    demo_accounting = lab.compute_accounting([3, 5, 1])
    skew_accounting = lab.compute_accounting([200, 4, 4, 4, 4])
    print(f"accounting: demo {demo_accounting['real_cells']}/"
          f"{demo_accounting['padded_cells']} cells, skew "
          f"{skew_accounting['real_cells']}/{skew_accounting['padded_cells']} "
          f"({skew_accounting['skipped_percent']:.0f}% skipped)")
    indicative = lab.indicative_timing([160] + [1 + (i * 7) % 59 for i in range(95)])
    print(f"indicative wall-clock (stochastic, never asserted): padded "
          f"{indicative['padded_ms']:.2f} ms vs packed {indicative['packed_ms']:.2f} ms "
          f"— on small CPU nets the packing overhead can even lose")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = PackedSequencesLabEdgeCases()
    print(f"[missing value         ] {edges.scenario_missing_value()}")
    print(f"[empty input           ] {edges.scenario_empty_input()}")
    print(f"[wrong type            ] {edges.scenario_wrong_type()}")
    print(f"[extreme value         ] {edges.scenario_extreme_value()}")
    print(f"[zero-length row       ] {edges.scenario_zero_length()}")
    print(f"[unsorted + sorted=True] {edges.scenario_unsorted_enforce_sorted()}")
    print(f"[lengths dtype/device  ] {edges.scenario_lengths_dtype_trap()}")
    print(f"[lengths > padded width] {edges.scenario_lengths_exceed_padding()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = PackedSequencesLabELI5Walkthrough().run()

    section("SECTION D — VISUALIZATION")
    fig_path = PackedSequencesLabVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # --- the happy-path pipeline, row by row ---------------------------
    assert padded.shape == (3, 5, 4) and lengths.tolist() == [3, 5, 1]
    assert structure["data_shape"] == (9, 4)
    assert structure["batch_sizes"] == [3, 2, 2, 1, 1]
    assert structure["batch_sizes_sum"] == 9 and structure["consistent"]
    assert structure["sorted_indices"] == [1, 0, 2]
    assert structure["unsorted_indices"] == [1, 0, 2]
    assert torch.equal(rebuilt, packed.data)
    assert tuple(result["unpacked"].shape) == (3, 5, 6)
    assert result["out_lengths"].tolist() == [3, 5, 1]
    assert all(equivalence["per_row_output_ok"])
    assert all(equivalence["per_row_hidden_ok"])
    assert equivalence["pad_positions_zero"]
    assert equivalence["plain_hidden_differs"] == [True, False, True]
    assert equivalence["plain_hidden_diffs"][0] > 0.01
    for i in range(3):
        assert (result["unpacked"][i, int(lengths[i]):] == 0).all()
    # --- sortedness equivalence and the None fields ---------------------
    assert torch.equal(packed_false.data, packed_true.data)
    assert torch.equal(packed_false.batch_sizes, packed_true.batch_sizes)
    packed_true_report = lab.structure_report(packed_true)
    assert packed_true_report["sorted_indices"] is None
    assert packed_true_report["unsorted_indices"] is None
    # --- options ----------------------------------------------------------
    assert tuple(extended["unpacked"].shape) == (3, 7, 6)
    assert extended["out_lengths"].tolist() == [3, 5, 1]
    assert (extended["unpacked"][0, 5:] == 0).all()
    assert sentinel["unpacked"][0, 3, 0].item() == -9.0
    assert (sentinel["unpacked"][2, 1:, :] == -9.0).all()
    assert tuple(unpacked_tf.shape) == (5, 3, 6)
    assert tuple(unpacked_tf_bf.shape) == (3, 5, 6)
    # --- same-length batch --------------------------------------------------
    assert same_structure["batch_sizes"] == [3, 3, 3, 3, 3]
    assert same_structure["consistent"]
    assert same_structure["sorted_indices"] is None
    # --- honest accounting ---------------------------------------------------
    assert demo_accounting == {"batch": 3, "max_len": 5, "real_cells": 9,
                               "padded_cells": 15, "fraction": 0.6,
                               "skipped_percent": 40.0}
    assert skew_accounting["real_cells"] == 216
    assert skew_accounting["padded_cells"] == 1000
    assert skew_accounting["skipped_percent"] == 78.4
    # --- walkthrough promises ---------------------------------------------
    assert walked["structure"]["consistent"]
    assert all(walked["equivalence"]["per_row_output_ok"])
    assert all(walked["equivalence"]["per_row_hidden_ok"])
    assert walked["equivalence"]["pad_positions_zero"]
    # --- edge scenarios returned their documented lines ---------------------
    assert "lab guard" in edges.scenario_missing_value()
    assert "Cannot pack empty tensors" in edges.scenario_empty_input()
    assert "invalid data type 'str'" in edges.scenario_wrong_type()
    assert "order preserved" in edges.scenario_extreme_value()
    assert "greater than 0" in edges.scenario_zero_length()
    assert "must be sorted in decreasing order" in (
        edges.scenario_unsorted_enforce_sorted()
    )
    dtype_line = edges.scenario_lengths_dtype_trap()
    assert "ACCEPTED and truncated" in dtype_line
    assert "1D CPU int64" in dtype_line and "meta" in dtype_line
    exceed_line = edges.scenario_lengths_exceed_padding()
    assert "corrupt=True" in exceed_line
    assert "exceeds dimension size" in exceed_line
    # --- lab guards fire before any tensor is packed --------------------------
    try:
        lab.pack(padded, torch.tensor([5, 3, 9]))
        raise AssertionError("length > padded width was accepted")
    except ValueError:
        pass
    try:
        lab.pack(padded, torch.tensor([5, 3]))
        raise AssertionError("length count mismatch was accepted")
    except ValueError:
        pass
    try:
        lab.pack(padded, torch.tensor([5, 3, 1], device="meta"))
        raise AssertionError("meta-device lengths were accepted")
    except ValueError:
        pass
    try:
        lab.pad_sequences([torch.randn(4, 3)])
        raise AssertionError("wrong feature width was accepted")
    except ValueError:
        pass
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 92 verified")


if __name__ == "__main__":
    main()
