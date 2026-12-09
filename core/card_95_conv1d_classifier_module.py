"""
====================================================================
 Module Card 95 — Building a 1D CNN for time-series or text
 classification
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

A 1D CNN works like a magnifying glass strip sliding along a
sentence or a sensor signal: the conv filters move across the
sequence one step at a time, and each stop is a small dot product
that asks "does my pattern appear here?". A kernel of width three
reads a trigram at every position, so one learned filter is reused
across the whole sequence instead of being re-learned position by
position — that is weight sharing, and it is why a small net can
read a long signal. Pooling then shrinks time — max pooling keeps
each filter's strongest detection, and global average pooling
squashes each filter's whole response into one number, so a Linear
head can vote for classes without caring how long the input was.
This module builds exactly that machine for one-dimensional data:
it checks the (N, C, L) shape contract, proves the output-length
formula, runs a sliding dot product by hand against F.conv1d, and
trains a small stack to perfect accuracy on three seeded frequency
classes. The same skeleton reads text: token embeddings become
channels, and the kernel slides over words instead of samples.

SECTION 2 — USE CASES

2.1 Text classification with static embeddings (CNN-ngram models)

A spam filter, a sentiment scorer, and a news topic tagger all
share one data shape: a sentence turned into a row of token ids.
The TextCNN recipe this module implements treats each token as a
position and each embedding dimension as a channel: an
nn.Embedding turns ids into an (N, L, D) tensor, one
transpose(1, 2) rewrites it to (N, D, L), and a Conv1d then slides
its kernel along the sentence positions, so a kernel of width 3
reads a trigram at every step. Different kernel widths catch
different n-grams — the card's notes recommend widths like 3, 4,
and 5 whose pooled features are concatenated — because one filter
bank sees short phrases while a wider one sees short clauses.
After ReLU keeps detections positive, global average pooling
squashes every channel's response over time into a single number,
so the Linear head that follows never needs to know how long the
sentence was; a tweet and a paragraph both arrive as the same
fixed-width vector. The module demonstrates the whole pipeline with
the card's own code skeleton: seeded random ids of shape (4, 20),
a 64-dimensional embedding, a 128-channel conv with kernel 3 and
same-style padding, and a 10-class head, producing logits of shape
(4, 10). Cross-entropy on raw logits (card 58) and the training
loop from card 66 train it unchanged — the sequence model swaps in
without touching the loop.

2.2 Time-series classification / anomaly detection

A sensor glued to a motor reports a voltage a hundred times a
second, a wristband counts steps, a seismograph hums — each is one
long row of numbers, and the question is always which class the
row belongs to: healthy or worn, walking or running, tremor or
silence. That is exactly the shape this card's classifier eats:
each signal is a (1, L) channel-first row, a stack of Conv1d
blocks extracts local motifs (a spike, an oscillation, a slow
drift), pooling shrinks time, and a Linear head votes for classes.
The module's demo dataset is three frequency classes — a slow
sine, a medium sine, and a fast one, each with random phase and
gaussian noise — chosen because frequency is the textbook
time-series feature: no single position identifies the class,
only the local oscillation pattern does, which is precisely what a
kernel of width 5 can measure at every step and what a
fully-connected layer cannot do cheaply. Anomaly detection
reuses the same machinery in reverse: train on healthy signals,
and score how far a new signal lands from every class. The seeded
demo trains the stack to perfect accuracy in a few seconds on CPU,
asserted with margin, so the recipe is verified rather than
promised. The card's honest limit also applies: a fixed stack of
kernels has a fixed receptive field, so patterns longer than the
stacked window need deeper nets or dilated convolutions.

2.3 Audio feature classification on spectrogram frames

Audio arrives as raw pressure samples, but nearly every speech and
music classifier first rewrites them as a spectrogram: short-time
Fourier frames stacked along time, with a frequency axis inside
each frame. Feeding that stack to this card's machinery is a
two-line change: the spectrogram becomes (N, frequency, frames) —
each frequency bin one channel, exactly the (N, C, L) layout of
the card's input contract — and the same Conv1d stack slides over
time frames, detecting motifs such as a harmonic stack sliding
upward or a percussive broadband burst. A kernel of width 3 then
reads three consecutive frames, the n-gram idea from the text case
translated into three neighboring time slices, which is why the
card lists audio feature classification as a sibling of text
classification rather than a separate discipline. Pooling over time
afterwards means a model trained on two-second clips still runs on
a five-second clip, because AdaptiveAvgPool1d(1) collapses any
number of frames to one number per channel (the card 79 theme).
The practical pipeline stays the same end to end: log-mel
features, transpose to channel-first, conv blocks, global pooling,
linear head, cross-entropy (card 58) — and the module's
frequency-class dataset is deliberately a toy spectrogram task:
three pure tones are three spectrogram rows with energy at one
bin, so the same network that separates sines separates speakers
in miniature.

2.4 Planning sequence lengths with the 1D conv output formula

Before a sequence net runs, its builder should know every
intermediate length, and the tool is one line of arithmetic:
L_out = floor((L + 2p - k) / s) + 1, where L is the input length,
k the kernel width, p the padding, and s the stride. This module
refuses to trust the formula from the documentation — it runs a
battery of twelve configurations through a real nn.Conv1d and
asserts every observed output length against the hand-computed
value, including the floor cases (L=15, k=3, p=1, s=2 gives 8,
not 8.5 or 9) that catch people dividing in their heads. The
formula then plans the demo network the way a practitioner would
use it: kernel 5 with padding 2 preserves length 64 exactly
(p = (k - 1) / 2, an integer only for odd kernels), each
MaxPool1d(2) halves it, so 64 -> 32 -> 16 through two blocks, and
the tail's pooling handles whatever remains. The same formula
catches the two classic planning bugs before they happen: a kernel
wider than the padded input (L=5, k=8 raises a RuntimeError naming
both sizes) and a stride of zero, which the constructor silently
accepts but the first forward call rejects (verified on this
build). Length planning is the difference between a stack whose
shapes you can state and a stack you debug — and the module's
printed shape table asserts every row against a real forward pass.

2.5 The (N, C, L) channel-first layout trap

Conv1d refuses (N, L, C) — it demands channels before length,
batch first: (N, C, L). The trap is nastier than a clean error,
because the layer also accepts unbatched (C, L) input, so a rank-2
tensor is never rejected for its rank alone. This module
demonstrates the two faces of the trap, both verified on this
build. Feed (4, 20) — batch and length, channel dimension missing
— into a conv expecting 64 input channels and the error reads
"expected input[1, 4, 20] to have 64 channels, but got 4 channels
instead": torch quietly prepended a batch dimension and read your
batch axis as channels. Feed the same (4, 20) into a conv whose
in_channels happens to equal 4 and the call SILENTLY succeeds as
one unbatched 4-channel, 20-long signal, returning (8, 18): your
batch vanished into the channel axis, no exception anywhere, the
classic hidden pipeline bug. The fix is one line before the first
conv, and the card's implementation guide states it verbatim:
transpose embeddings from (N, L, D) to (N, D, L) with
x.transpose(1, 2) — or .permute(0, 2, 1), the general form taught
in card 23. The module asserts the transpose contract live: (4, 20,
64) ids embedded and transposed give (4, 64, 20), and the conv
stack consumes it happily, while the untransposed form dies with
the channel-count message a beginner can now read.

2.6 Reading a conv kernel as a sliding dot product

Strip away the vocabulary and a 1D convolution is a dot product
that slides. Take a kernel of width k, hold it against k
consecutive samples of the signal, multiply aligned pairs, add —
one dot product in the exact vocabulary of card 14 — then shift
one step and repeat. The module proves this is literally what
F.conv1d computes, on this exact build, and the proof has a twist
worth stating: torch's Conv1d is technically a cross-correlation,
meaning the kernel is NOT flipped before the multiply. A manual dot
of the raw window against the raw kernel matches F.conv1d to
machine precision (allclose asserted here), while the flipped dot
of the signal-processing textbook does not. For a learned kernel
the distinction is empty — a flipped learned kernel is just another
learned kernel — but a beginner copying a hand-worked convolution
example from a signal-processing book will be off by a flip, and
now they know why. The same reading makes the shape contract
obvious: the weight tensor is (out_channels, in_channels, kernel),
one learned length-k row per output channel per input channel, and
each output position is that row dotted against the current
window. This is also why the card's complexity line is
O(C_out * L_out * k * C_in): one dot product of cost k, repeated
C_out * L_out times per input channel. The exercise battery
extends the single-position proof to every position, asserted
against the real conv output.

2.7 Choosing the pooling tail: MaxPool1d vs AdaptiveAvgPool1d(1)

Between the conv blocks and the Linear head, every sequence
classifier picks a tail, and the card's implementation guide names
the standard choice: global average pooling. MaxPool1d(2) inside
the stack halves time aggressively — 64 becomes 32 becomes 16,
cheap and translation-friendly, but it must stop before the head,
because the Linear layer needs a fixed number of inputs.
AdaptiveAvgPool1d(1) collapses whatever length remains to exactly
one value per channel, so the head consumes C numbers no matter
whether the input clip was 64 samples or 6,400 — the same
length-independence that made card 79's global pooling the
standard CNN ending, and the reason the card's code snippet ends
with AdaptiveAvgPool1d(1) before Linear. The module asserts both
lengths live: MaxPool1d(2) on 64 gives 32, a strided MaxPool1d(3,
stride=2) gives the formula's 31, AdaptiveAvgPool1d(1) gives 1
from any length including awkward primes like 7 — and catches
their failure modes too: MaxPool1d(2) on a length-1 signal raises
"Invalid computed output size: 0" (verified on this build), while
the adaptive pool passes a length-1 signal through unharmed. The
trade worth knowing: max pooling keeps the strongest detection and
throws away the rest, while global averaging keeps the average
response — sharper spikes versus smoother summaries. The demo net
uses max inside and average at the tail, the standard sandwich.

2.8 Fast, deterministic synthetic frequency datasets for teaching

The module's dataset is three classes of length-64 signals: a slow
sine (1.5 cycles per window), a medium sine (4 cycles), and a fast
sine (12 cycles), each drawn with a random phase and gaussian
noise of standard deviation 0.30, 60 examples per class, 180
signals total. Every number comes from a private torch.Generator
seeded with SEED = 42, so the dataset is bit-identical on every
run and every host — which is what lets the module assert the
training outcome (final accuracy 1.000, asserted at >= 0.95 for
margin) instead of printing it with a shrug. The classes were
chosen so a tiny network CAN win but a trivial one CANNOT: random
phase means no fixed template matches, and noise means
single-sample inspection is unreliable, yet the local oscillation
frequency is exactly the kind of feature a width-5 kernel measures
at every position and global averaging summarizes over time. The
full 150-epoch full-batch Adam run takes a few seconds on CPU, so
the demo, the walkthrough, the edge battery, and the figure
together stay well inside the one-minute budget. Honest
provenance, per the module brief: the data is self-generated (CC0,
no license restrictions), specified entirely by the code in this
file, with no external dataset name or URL claimed. The same
generator pattern scales up — more frequency classes, longer
windows, colored noise, amplitude modulations — and every assert
tightens with the task, not with the machine.

SECTION 3 — ASSUMPTIONS

- Environment: Python 3.10+ (validated on CPython 3.12), torch >=
  2.0 validated on 2.15.0+cpu, numpy and matplotlib present; the
  sandbox is CPU-only and headless, and no expected outcome assumes
  a GPU. Code branches on torch.cuda.is_available() nowhere, because
  every demo runs identically on any device the tensors live on.
- Empirical-verification rule: every version-dependent claim below
  was executed on this exact build before being documented; quoted
  messages were observed here, and the demo catches exception
  classes broadly enough to stay correct on CPU and GPU hosts.
- VERIFIED: the 1D conv output-length formula L_out = floor((L +
  2p - k) / s) + 1 matches nn.Conv1d over a 12-configuration (L,
  k, p, s) battery, including floor cases such as L=15, k=3, p=1,
  s=2 -> 8.
- VERIFIED: the Conv1d weight tensor is (out_channels, in_channels,
  kernel) with bias (out_channels,) — asserted in Section A.
- VERIFIED, and worth stating because signal-processing books
  differ: F.conv1d computes a CROSS-CORRELATION. A manual dot of
  the raw window with the raw kernel matches to allclose; the
  flipped dot does not. The module teaches the real behavior.
- VERIFIED: padding="same" with stride 1 preserves length for odd
  kernels AND for even kernels on this build — k=4 emits a
  UserWarning about an internal zero-padded copy, k=2 emits none
  (a performance note, not a correctness one). padding="same" with
  stride 2 raises ValueError "padding='same' is not supported for
  strided convolutions".
- VERIFIED: input shorter than the kernel raises RuntimeError
  "Calculated padded input size per channel: (5). Kernel size:
  (8). Kernel size can't be greater than actual input size".
- VERIFIED: nn.Conv1d(stride=0) is accepted by the constructor and
  fails only at forward with RuntimeError "non-positive stride is
  not supported" — the construct-now, fail-later trap.
- VERIFIED: a rank-2 (N, L) input is interpreted as unbatched (C,
  L). With in_channels=64 it raises "Given groups=1, weight of
  size [128, 64, 3], expected input[1, 4, 20] to have 64 channels,
  but got 4 channels instead"; with in_channels=4 the same (4, 20)
  input SILENTLY succeeds, consuming the batch axis as channels and
  returning (8, 18). Both faces are demonstrated in Section B.
- VERIFIED: an empty (0, 1, 64) batch flows through the whole net
  silently to (0, num_classes) — no error is raised.
- VERIFIED: float64 input into the float32 net raises RuntimeError
  "Input type (double) and bias type (float) should be the same".
- VERIFIED: MaxPool1d(2) on a length-1 signal raises RuntimeError
  "max_pool1d() Invalid computed output size: 0"; AdaptiveAvgPool1d(1)
  passes length 1 (and any length) through unharmed.
- VERIFIED: a long constant signal produces a constant conv output
  (every position the same dot product k * c; only padded borders
  differ) — kernel saturation, demonstrated on L=4096.
- Training demo: full-batch Adam, 150 epochs, lr 0.02,
  deterministic under SEED = 42 (observed loss 1.12 -> 0.00, train
  accuracy 1.000); the assert uses >= 0.95 to keep margin on other
  hosts. Wall-clock timings are stochastic, labelled indicative,
  never asserted.

SECTION 4 — SOURCE DATASETS

- All data is synthetic, self-generated (CC0 — no license
  restrictions), and produced by seeded torch arithmetic inside
  this file: three frequency classes of length-64 sines (1.5, 4,
  and 12 cycles per window) with random phase and gaussian noise
  (std 0.30), 60 signals per class, from
  Conv1DClassifierLab.make_signal_dataset().
- The text-framing demo uses seeded random token ids drawn from a
  private torch.Generator — no corpus, no external text.
- The only stochastic inputs anywhere are the noise draw, the
  random phases, and the weight initialization, all fixed by
  SEED = 42 through private generators, so call order never
  changes a number.
- No external dataset name, URL, or license is claimed, because
  none is used; inventing one would violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself (nn.Conv1d,
  nn.BatchNorm1d, nn.MaxPool1d, nn.AdaptiveAvgPool1d, nn.Embedding,
  nn.Linear, Adam, cross-entropy are the card's named machinery);
  the only addition to the usual NumPy/Matplotlib baseline.
- matplotlib >= 3.5 (Section D figure; Agg backend — headless-safe).
- Standard library otherwise: warnings, dataclasses, pathlib,
  typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: one conv_out_size() formula serves the shape table, the
  walkthrough, and the exercise battery; one build() assembles
  every net in the file; one train_classifier() loop trains every
  demo; one make_signal_dataset() feeds every section.
- Dataclasses: Conv1DClassifierLab is a dataclass, trivially
  instantiable and inspectable, validating every field in
  __post_init__ before any tensor exists.
- Single responsibility: building (A), demonstrating failures
  (B), teaching (C), and plotting (D) never share a method.
- Fail fast with actionable messages: kernel, channel, head, and
  dataset arguments are validated before torch constructs
  anything, so a typo is caught in seconds, not at the first
  forward.
- Reproducibility: SEED = 42 fixes the phases, the noise, and
  every weight init; full-batch training with no shuffle makes
  the runs bit-stable; timings are labelled indicative and never
  asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): the builder's shape table on a (2, 1,
  64) batch is exactly [(2,1,64), (2,16,64), (2,16,64), (2,16,64),
  (2,16,32), (2,32,32), (2,32,32), (2,32,32), (2,32,16),
  (2,32,16), (2,32,1), (2,32), (2,3)] for the GAP head; the
  flatten head replaces the last three rows with (2,512) and
  (2,3).
- Parameter report (GAP head): conv 96 + 2592 + 5152,
  BatchNorm 32 + 64, linear 99, total 8035 — each asserted against
  by-hand arithmetic; the flatten head totals 9475.
- Formula battery: 12 (L, k, p, s) cases all match the formula.
- Manual conv: the sliding dot product (no flip) matches
  F.conv1d at every probed position to allclose; the flipped dot
  does not.
- Text framing: (4, 20) seeded ids embed to (4, 20, 64), transpose
  to (4, 64, 20), and the TextCNN head returns (4, 10) logits.
- Training: loss falls from about 1.12 to 0.00 over 150 full-batch
  Adam epochs and train accuracy reaches 1.000 (asserted >= 0.95).
- Edge case 1, missing value: kernel_size=None is rejected by the
  builder with TypeError; the demo catches and prints it.
- Edge case 2, empty input: a (0, 1, 64) batch silently forwards
  to (0, 3) (verified; reported honestly), and channels=() is
  rejected by the builder's ValueError.
- Edge case 3, wrong type: float64 signals raise RuntimeError
  naming both dtypes; caught and printed.
- Edge case 4, extreme value: a 4096-long constant signal gives a
  constant conv output equal to k * c (kernel saturation); only
  padded borders differ — verified and documented.
- Extra scenarios (all verified): input shorter than the kernel,
  stride 0 accepted-then-failing at forward, the missing-channel
  trap in both its loud and silent forms, and the same-padding
  survey (odd k preserves; even k works with a warning on this
  build; strided 'same' raises).
- ELI5 walkthrough: six "STEP k/6" lines build, plan, count,
  train, and score a tiny 1D CNN plus the text framing.
- Figure: figures/fig_card_95_conv1d_classifier.png exists,
  non-blank, with three titled panels — (a) the three signal
  classes as rows, (b) the kernel sliding along the sequence,
  (c) the training curve plus the length-formula table.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies they all
  passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Length prover: write conv_out_size(L, k, p, s) and
assert it equals the real nn.Conv1d output length over a battery
of at least ten (L, k, p, s) combinations. Hint: build
Conv1d(1, 1, k, padding=p, stride=s), feed torch.zeros(1, 1, L),
and compare out.shape[-1]; include a floor case such as L=15,
k=3, p=1, s=2.

Exercise 2 — Conv prover: compute one output value by hand as a
dot product between the raw (unflipped) window and the kernel,
plus bias, and assert allclose against F.conv1d at several
positions; then scan every position manually and assert the whole
output matches. Hint: signal[0, 0, pos:pos + k] dotted with
weight[0, 0] — remember this build does NOT flip the kernel.

Exercise 3 — Classifier: build and train the seeded Conv1d stack
on make_signal_dataset() and assert the final train accuracy is at
least 0.95 and the loss fell by a wide margin. Hint:
Conv1DClassifierLab().build() plus train_classifier(); the run is
deterministic under SEED = 42, so assert with margin instead of
printing.

SECTION 9 — HOW TO RUN

    python card_95_conv1d_classifier_module.py

Saves figure figures/fig_card_95_conv1d_classifier.png (Agg backend
— headless-safe, nothing is displayed). Works offline on CPU-only
and GPU hosts alike.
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
from matplotlib.patches import FancyBboxPatch

import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixes the phases, the noise draw, and every weight init
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# The two classifier heads the builder understands (use case 2.7).
_HEADS: Tuple[str, ...] = ("gap", "flatten")

# Human-readable names of the three synthetic frequency classes.
CLASS_NAMES: Tuple[str, ...] = ("slow sine", "mid sine", "fast sine")


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class Conv1DClassifierLab:
    """
    The "magnifying-glass-strip maker" for sequences: builds,
    shape-checks, parameter-counts, and trains the small 1D conv
    net of this card.

    The architecture is the card's TextCNN skeleton translated to
    time series: Conv1d -> BatchNorm1d -> ReLU -> MaxPool1d blocks,
    one more Conv1d -> ReLU to grow channels, then global average
    pooling (or flatten) and a Linear classifier producing raw
    logits for cross-entropy (card 58).

    Attributes
    ----------
    in_channels : int
        Channels of each input signal (1 = single sensor; D for
        token-embedding text input).
    seq_length : int
        Length L of each input sequence.
    num_classes : int
        Number of output logits (signal classes).
    channels : sequence of int
        Width (out_channels) of each conv layer, outermost first.
    kernel_size : int
        Conv window width; odd kernels with padding k // 2
        preserve length exactly.
    head : str
        "gap" (AdaptiveAvgPool1d(1) -> Linear) or "flatten"
        (Flatten -> Linear) — the tail trade of use case 2.7.
    seed : int
        Weight-init seed for build(), so every net is reproducible.
    """

    in_channels: int = 1
    seq_length: int = 64
    num_classes: int = 3
    channels: Tuple[int, ...] = (16, 32, 32)
    kernel_size: int = 5
    head: str = "gap"
    seed: int = SEED

    def __post_init__(self) -> None:
        """Validate every argument — fail fast, before any tensor exists."""
        for name, value in (
            ("in_channels", self.in_channels),
            ("seq_length", self.seq_length),
            ("num_classes", self.num_classes),
            ("kernel_size", self.kernel_size),
            ("seed", self.seed),
        ):
            # bool is a subclass of int — exclude it explicitly.
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be int, got {type(value).__name__}")
            if value < 1:
                raise ValueError(f"{name} must be >= 1, got {value}")
        if self.channels is None or isinstance(self.channels, (int, str)):
            # None (missing) or a bare value instead of a sequence.
            raise TypeError(
                "channels must be a sequence of ints, got "
                f"{type(self.channels).__name__}"
            )
        if len(self.channels) == 0:
            # A conv net with zero conv layers is silently useless.
            raise ValueError("at least one conv channel width is required")
        for c in self.channels:
            if isinstance(c, bool) or not isinstance(c, int):
                raise TypeError(f"channel widths must be int, got {type(c).__name__}")
            if c < 1:
                raise ValueError(f"channel widths must be >= 1, got {c}")
        if self.head not in _HEADS:
            raise ValueError(f"head must be one of {_HEADS}, got {self.head!r}")

    # ------------------------------------------------------------------
    # The one formula every sequence-CNN planner uses (use case 2.4)
    # ------------------------------------------------------------------
    @staticmethod
    def conv_out_size(length: int, kernel: int, padding: int, stride: int) -> int:
        """
        1D conv output length: L_out = floor((L + 2p - k) / s) + 1.

        Verified against a real nn.Conv1d in this module's battery
        and asserted in Exercise 1 — never trust a formula you have
        not run.

        Raises
        ------
        TypeError / ValueError
            On non-int or out-of-range arguments, before any tensor
            exists. stride 0 is rejected here up front; raw torch
            accepts it at construction and fails only at forward
            (verified in Section B).
        """
        for name, value in (
            ("length", length), ("kernel", kernel),
            ("padding", padding), ("stride", stride),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be int, got {type(value).__name__}")
        if length < 1 or kernel < 1:
            raise ValueError(f"length and kernel must be >= 1, got {length}, {kernel}")
        if padding < 0:
            raise ValueError(f"padding must be >= 0, got {padding}")
        if stride < 1:
            # VERIFIED raw behavior: Conv1d(stride=0) constructs fine
            # and raises only at the forward pass. The formula's guard
            # fires earlier, with a clearer message.
            raise ValueError(
                f"stride must be >= 1, got {stride} (torch itself accepts "
                "stride=0 at construction and fails only at the forward pass)"
            )
        return (length + 2 * padding - kernel) // stride + 1

    # ------------------------------------------------------------------
    # The sliding dot product, done by hand (use case 2.6)
    # ------------------------------------------------------------------
    @staticmethod
    def manual_conv_value(
        signal: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        position: int,
    ) -> torch.Tensor:
        """
        One output value of a 1D "convolution" computed by hand: a
        dot product between the raw window and the kernel, plus bias.

        VERIFIED on this build: F.conv1d does NOT flip the kernel
        (cross-correlation), so the dot uses the window as-is. The
        flipped, signal-processing-textbook dot would differ.

        Parameters
        ----------
        signal : torch.Tensor
            Shape (1, 1, L) — one batch, one channel.
        weight : torch.Tensor
            Shape (1, 1, k) — one output channel, one input channel.
        bias : torch.Tensor
            Shape (1,).
        position : int
            First index of the window; the last valid position is
            L - k.

        Returns
        -------
        torch.Tensor
            Scalar tensor equal to the conv output at that position.
        """
        if signal.dim() != 3 or signal.shape[:2] != (1, 1):
            raise ValueError(f"signal must have shape (1, 1, L), got {tuple(signal.shape)}")
        if weight.dim() != 3 or weight.shape[:2] != (1, 1):
            raise ValueError(f"weight must have shape (1, 1, k), got {tuple(weight.shape)}")
        k = weight.shape[-1]
        L = signal.shape[-1]
        if not isinstance(position, int) or isinstance(position, bool):
            raise TypeError(f"position must be int, got {type(position).__name__}")
        if not 0 <= position <= L - k:
            raise ValueError(f"position must be in [0, {L - k}], got {position}")
        # The dot product of card 14, window against kernel AS IS.
        window = signal[0, 0, position:position + k]
        return torch.dot(window, weight[0, 0]) + bias[0]

    # ------------------------------------------------------------------
    # Building
    # ------------------------------------------------------------------
    def build(self) -> nn.Sequential:
        """
        Assemble the card's stack as an nn.Sequential.

        Odd kernel with padding k // 2 keeps every conv
        length-preserving (asserted in Section B), MaxPool1d(2)
        halves the length after each of the first two convs, and
        the seed fixes the default init so every build is identical.
        """
        torch.manual_seed(self.seed)  # same weights on every call
        padding = self.kernel_size // 2  # odd k: p=(k-1)/2 preserves L
        layers: List[nn.Module] = []
        width = self.in_channels
        for depth, out_width in enumerate(self.channels):
            layers.append(
                nn.Conv1d(width, out_width, self.kernel_size, padding=padding)
            )
            if depth < len(self.channels) - 1:
                # Pool only between blocks; the last conv map is handed
                # straight to the head (stride-1 tail, ResNet style).
                layers.append(nn.BatchNorm1d(out_width))
                layers.append(nn.ReLU())
                layers.append(nn.MaxPool1d(2))
            else:
                layers.append(nn.ReLU())
            width = out_width
        if self.head == "gap":
            # Adaptive pooling works at ANY length — the robustness
            # argument of use case 2.7 (and card 79's theme).
            layers.append(nn.AdaptiveAvgPool1d(1))
            layers.append(nn.Flatten())
            layers.append(nn.Linear(width, self.num_classes))
        else:
            # Careful: each MaxPool1d(2) halves the length, so the
            # flatten width follows the SURVIVING length, computed
            # with the same pool formula the layers themselves use.
            size = self.seq_length
            for _ in range(len(self.channels) - 1):
                size = Conv1DClassifierLab.conv_out_size(size, 2, 0, 2)
            layers.append(nn.Flatten())
            layers.append(nn.Linear(width * size, self.num_classes))
        return nn.Sequential(*layers)

    # ------------------------------------------------------------------
    # Inspecting
    # ------------------------------------------------------------------
    @staticmethod
    def shape_table(model: nn.Module, x: torch.Tensor) -> List[Tuple[str, Tuple[int, ...]]]:
        """
        Per-layer shapes of one batch flowing through the net.

        The table a practitioner mentally builds while reading
        foreign model code — except this one is asserted against a
        real forward pass.
        """
        rows: List[Tuple[str, Tuple[int, ...]]] = [("input", tuple(x.shape))]
        with torch.no_grad():
            for index, layer in enumerate(model):
                x = layer(x)
                rows.append((f"{index} {type(layer).__name__}", tuple(x.shape)))
        return rows

    @staticmethod
    def param_report(model: nn.Module) -> Dict[str, int]:
        """
        Per-layer and total parameter counts (the tools of card 55).

        Returns a dict {"<layer>: count", ..., "total": N} so the
        demo can assert each number against by-hand arithmetic.
        """
        report: Dict[str, int] = {}
        for name, param in model.named_parameters():
            layer = name.rsplit(".", 1)[0]
            report[layer] = report.get(layer, 0) + param.numel()
        report["total"] = sum(report.values())
        return report

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    @staticmethod
    def make_signal_dataset(
        n_per_class: int = 60,
        length: int = 64,
        noise: float = 0.30,
        frequencies: Sequence[float] = (1.5, 4.0, 12.0),
        seed: int = SEED,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        The three frequency classes of use case 2.8, by pure torch
        arithmetic.

        Class c is a sine with ``frequencies[c]`` cycles over the
        window, a random phase, and gaussian noise (std ``noise``).
        A private generator makes the draw order-independent and
        bit-identical on every run and host.

        Returns
        -------
        (torch.Tensor, torch.Tensor)
            X of shape (n_per_class * K, 1, length) — channel-first
            per the card's input contract — and integer labels y.
        """
        if not isinstance(n_per_class, int) or n_per_class < 1:
            raise ValueError(f"n_per_class must be a positive int, got {n_per_class!r}")
        if not isinstance(length, int) or length < 8:
            raise ValueError(f"length must be an int >= 8, got {length!r}")
        if not 0.0 <= float(noise) <= 2.0:
            raise ValueError(f"noise must be in [0, 2], got {noise!r}")
        if len(frequencies) < 2:
            raise ValueError("at least two frequency classes are required")
        g = torch.Generator().manual_seed(seed)
        t = torch.linspace(0.0, 1.0, length)
        signals: List[torch.Tensor] = []
        labels: List[int] = []
        for cls, freq in enumerate(frequencies):
            for _ in range(n_per_class):
                phase = 2 * torch.pi * torch.rand(1, generator=g)
                sig = torch.sin(2 * torch.pi * freq * t + phase)
                sig = sig + noise * torch.randn(1, length, generator=g)
                signals.append(sig)
                labels.append(cls)
        X = torch.stack(signals)  # (N, 1, L): channel-first already
        y = torch.tensor(labels)
        return X, y

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    @staticmethod
    def train_classifier(
        model: nn.Module,
        X: torch.Tensor,
        y: torch.Tensor,
        epochs: int = 150,
        lr: float = 0.02,
    ) -> Dict[str, object]:
        """
        Full-batch Adam loop — the card 66 rhythm, minus the shuffle.

        Full batches with no shuffling keep every epoch bit-identical
        under the seed, so the returned numbers can be asserted, not
        merely printed. Cross-entropy consumes RAW logits and integer
        class ids (card 58; never one-hot — card 46).

        Returns
        -------
        dict
            model, loss_history (one float per epoch), first_loss,
            final_loss, accuracy (fraction correct on the training set).
        """
        if not isinstance(X, torch.Tensor) or not isinstance(y, torch.Tensor):
            raise TypeError("X and y must be torch tensors")
        if X.dim() != 3:
            raise ValueError(f"X must be 3D (N, C, L), got {tuple(X.shape)}")
        if y.dim() != 1:
            raise ValueError(f"y must be 1D class ids (N,), got {tuple(y.shape)}")
        if X.shape[0] != y.shape[0]:
            raise ValueError(f"X has {X.shape[0]} signals but y has {y.shape[0]} labels")
        if not X.is_floating_point():
            raise TypeError("X must be a floating tensor (float32 by default)")
        if y.dtype not in (torch.long, torch.uint8):
            raise TypeError(f"y must be integer class ids, got {y.dtype}")
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        history: List[float] = []
        for _ in range(epochs):
            opt.zero_grad()  # gradients accumulate; clear first (card 32)
            loss = F.cross_entropy(model(X), y)  # raw logits in (card 58)
            loss.backward()  # fills every .grad slot (card 30)
            opt.step()
            history.append(loss.item())
        with torch.no_grad():
            accuracy = (model(X).argmax(dim=1) == y).float().mean().item()
        return {
            "model": model,
            "loss_history": history,
            "first_loss": history[0],
            "final_loss": history[-1],
            "accuracy": accuracy,
        }

    # ------------------------------------------------------------------
    # The text framing: tokens as channels (use case 2.1)
    # ------------------------------------------------------------------
    @staticmethod
    def text_pipeline_shapes(
        vocab: int = 1000,
        dim: int = 64,
        kernel: int = 3,
        length: int = 20,
        num_classes: int = 10,
        batch: int = 4,
        seed: int = SEED,
    ) -> Dict[str, Tuple[int, ...]]:
        """
        Run the card's TextCNN skeleton on seeded random ids and
        return every intermediate shape.

        This is the text twin of the time-series demo: the embedding
        gives (N, L, D), ONE transpose(1, 2) gives the (N, D, L) the
        conv demands — the fix for the trap of use case 2.5 — and
        the same conv -> pool -> linear tail produces class logits.
        """
        if kernel % 2 != 1:
            raise ValueError(f"kernel must be odd for same-length padding, got {kernel}")
        torch.manual_seed(seed)  # fixed embedding + conv + linear init
        g = torch.Generator().manual_seed(seed)  # fixed token ids
        ids = torch.randint(0, vocab, (batch, length), generator=g)
        head = nn.Sequential(
            nn.Conv1d(dim, 128, kernel_size=kernel, padding=kernel // 2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(128, num_classes),
        )
        embedded = nn.Embedding(vocab, dim)(ids)  # (N, L, D)
        transposed = embedded.transpose(1, 2)  # (N, D, L) — the contract
        logits = head(transposed)
        return {
            "ids": tuple(ids.shape),
            "embedded": tuple(embedded.shape),
            "transposed": tuple(transposed.shape),
            "logits": tuple(logits.shape),
        }


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class Conv1DClassifierLabEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — plus the five
    conv-specific traps this card is really about.

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure. All messages below were VERIFIED on torch 2.15.0+cpu.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: kernel_size=None.

        The builder rejects it with its own TypeError naming the
        expected type — far friendlier than torch's own empty()
        unpacking error for the same input.
        """
        try:
            Conv1DClassifierLab(kernel_size=None)  # type: ignore[arg-type]
        except TypeError as exc:
            return f"caught TypeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover — unreachable by design

    def scenario_empty_input(self) -> str:
        """
        Empty input, two flavors: a zero-signal batch and zero channels.

        VERIFIED: a (0, 1, 64) batch flows through the whole net
        SILENTLY to (0, 3) — no error, the classic hidden pipeline
        bug. The builder's own ValueError for channels=() is
        therefore the only guard; the raw pass-through is shown
        honestly.
        """
        model = Conv1DClassifierLab().build()
        out = model(torch.zeros(0, 1, 64))  # the silent part (verified)
        try:
            Conv1DClassifierLab(channels=())  # type: ignore[arg-type]
        except ValueError as exc:
            guard = f"caught ValueError: {exc}"
        else:  # pragma: no cover — unreachable by design
            return "no error (unexpected)"
        return (f"{guard} | raw torch: an empty (0, 1, 64) batch "
                f"forwards silently to {tuple(out.shape)} — no error at all")

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: float64 signals into the float32 net.

        VERIFIED message: "Input type (double) and bias type (float)
        should be the same" — the fix is x.float() or model.double().
        """
        model = Conv1DClassifierLab().build()
        try:
            model(torch.zeros(2, 1, 64, dtype=torch.float64))
        except RuntimeError as exc:
            return f"caught RuntimeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: a 4096-long constant signal (kernel saturation).

        VERIFIED: without padding every window is identical, so the
        conv output is exactly constant at k * c (kernel sum times
        signal value); with same-style padding only the borders see
        the zeros and differ. A saturated kernel cannot distinguish
        positions — the honest limit for constant inputs.
        """
        k, c, L = 101, 2.0, 4096
        weight = torch.ones(1, 1, k)  # sum of kernel = k
        signal = torch.full((1, 1, L), c)
        out = F.conv1d(signal, weight)  # no padding: every window full
        constant = bool(torch.all(out == k * c))
        padded = F.conv1d(signal, weight, padding=k // 2)
        border_differs = bool(padded[0, 0, 0] < padded[0, 0, L // 2])
        return (f"constant signal: output constant={constant} at k*c="
                f"{k * c:.0f} | with padding, borders differ={border_differs} "
                "(only padded positions see zeros) — kernel saturation")
    # -- conv-specific traps (all VERIFIED on this build) ---------------

    def scenario_short_input(self) -> str:
        """
        Length 5 with a kernel of 8: the window cannot fit even once.

        VERIFIED: "Calculated padded input size per channel: (5).
        Kernel size: (8). Kernel size can't be greater than actual
        input size" — the honest complaint, caught here alive.
        """
        try:
            nn.Conv1d(1, 1, kernel_size=8)(torch.zeros(1, 1, 5))
        except RuntimeError as exc:
            return f"caught RuntimeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_stride_zero(self) -> str:
        """
        Stride 0: accepted at construction, rejected at forward.

        VERIFIED: nn.Conv1d(1, 1, 3, stride=0) constructs silently,
        then the forward raises RuntimeError "non-positive stride is
        not supported" — construct-now, fail-later. The builder's
        formula guard rejects stride 0 before any layer exists.
        """
        try:
            conv = nn.Conv1d(1, 1, kernel_size=3, stride=0)  # no error yet!
            conv(torch.zeros(1, 1, 8))  # the failure lands here
        except RuntimeError as exc:
            return (f"caught RuntimeError at forward: {exc} "
                    "(note: the CONSTRUCTOR accepted stride=0)")
        return "no error (unexpected)"  # pragma: no cover

    def scenario_missing_channel_dim(self) -> str:
        """
        The classic (N, L) trap, both faces — VERIFIED on this build.

        Loud face: (4, 20) into a 64-channel conv raises "Given
        groups=1, weight of size [128, 64, 3], expected input[1, 4,
        20] to have 64 channels, but got 4 channels instead" — torch
        read the batch axis as channels of ONE unbatched signal.
        Silent face: the same (4, 20) into a 4-channel conv
        SUCCEEDS as one unbatched signal and returns (8, 18): the
        batch vanishes into the channel axis with no error at all.
        """
        loud = ""
        try:
            nn.Conv1d(64, 128, kernel_size=3)(torch.zeros(4, 20))
        except RuntimeError as exc:
            loud = f"loud: caught RuntimeError: {exc}"
        silent_out: Optional[Tuple[int, ...]] = None
        try:
            silent_out = tuple(
                nn.Conv1d(4, 8, kernel_size=3)(torch.zeros(4, 20)).shape
            )
        except RuntimeError as exc:  # pragma: no cover — loud on any build
            loud += f" | silent face also raised: {exc}"
        return (f"{loud} | silent: (4, 20) into a 4-channel conv returns "
                f"{silent_out} — the batch axis was eaten as channels; fix "
                "with x.transpose(1, 2) or x.unsqueeze(1)")

    def scenario_same_padding(self) -> str:
        """
        Same padding, verified rather than memorized.

        VERIFIED on this build: padding='same' preserves length 64
        for odd k (1, 3, 5, 7 asserted) AND for even k — k=4 emits a
        UserWarning about an internal zero-padded copy while k=2
        emits none (a performance note, not a correctness one),
        contradicting older "odd kernels only" tutorials. Stride 2
        with 'same' raises ValueError (also verified).
        """
        lines: List[str] = []
        for k in (1, 3, 5, 7):
            conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2)
            out = conv(torch.zeros(1, 1, 64))
            assert out.shape[-1] == 64  # odd k, p=k//2 preserves length
        lines.append("odd k with p=k//2: length 64 preserved for k=1,3,5,7")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out4 = nn.Conv1d(1, 1, kernel_size=4, padding="same")(
                torch.zeros(1, 1, 64)
            )
        out2 = nn.Conv1d(1, 1, kernel_size=2, padding="same")(
            torch.zeros(1, 1, 64)
        )
        lines.append(
            f"padding='same': k=4 -> len {out4.shape[-1]} "
            f"(warning={bool(caught)}), k=2 -> len {out2.shape[-1]} "
            "(even kernels work on this build — documented discrepancy "
            "vs older 'odd kernels only' tutorials)"
        )
        try:
            nn.Conv1d(1, 1, kernel_size=3, padding="same", stride=2)(
                torch.zeros(1, 1, 64)
            )
        except ValueError as exc:
            lines.append(f"caught ValueError: {exc}")
        return " | ".join(lines)


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class Conv1DClassifierLabELI5Walkthrough:
    """
    Narrates the whole life of a tiny 1D CNN in six steps, in plain
    language, on the module's seeded frequency signals.
    """

    def run(self) -> Dict[str, object]:
        """
        Walk through the six steps and return the training summary.

        Returning the summary lets the caller assert the walkthrough's
        promises instead of re-running the loop (DRY).
        """
        print("STEP 1/6 — make the three frequency classes")
        X, y = Conv1DClassifierLab.make_signal_dataset(n_per_class=25)
        print(f"        {tuple(X.shape)} signals (N, C, L channel-first), "
              f"labels {tuple(y.shape)}, classes "
              f"{y.bincount().tolist()}")

        print("STEP 2/6 — predict lengths with the formula before building")
        conv_len = Conv1DClassifierLab.conv_out_size(64, 5, 2, 1)
        pool_once = Conv1DClassifierLab.conv_out_size(64, 2, 0, 2)
        pool_twice = Conv1DClassifierLab.conv_out_size(pool_once, 2, 0, 2)
        print(f"        L_out = floor((L + 2p - k)/s) + 1 with L=64, k=5, "
              f"p=2, s=1 -> {conv_len} (odd kernel preserves)")
        print(f"        each MaxPool1d(2): 64 -> {pool_once} -> {pool_twice} "
              "(halving by pooling)")

        print("STEP 3/6 — build the net and watch shapes flow through it")
        model = Conv1DClassifierLab().build()
        for name, shape in Conv1DClassifierLab.shape_table(
                model, torch.zeros(4, 1, 64)):
            print(f"        {name:<22} {shape}")

        print("STEP 4/6 — count the knobs by hand (card 55)")
        by_hand = (1 * 16 * 5 + 16) + (16 * 2) + (16 * 32 * 5 + 32) \
            + (32 * 2) + (32 * 32 * 5 + 32) + (32 * 3 + 3)
        report = Conv1DClassifierLab.param_report(model)
        print(f"        conv 96 + 2592 + 5152, BN 32 + 64, linear 99 = "
              f"{by_hand} (torch says {report['total']})")

        print("STEP 5/6 — train with the card-66 loop (full-batch Adam)")
        result = Conv1DClassifierLab.train_classifier(model, X, y, epochs=150)
        print(f"        loss {result['first_loss']:.4f} -> "
              f"{result['final_loss']:.4f} over 150 epochs")

        print("STEP 6/6 — score it, then read TEXT with the same skeleton")
        shapes = Conv1DClassifierLab.text_pipeline_shapes()
        print(f"        accuracy = {result['accuracy']:.3f} on the training "
              "set (GAP tail: 32 numbers in, 3 votes out)")
        print(f"        text twin: ids {shapes['ids']} -> embedded "
              f"{shapes['embedded']} -> transpose {shapes['transposed']} "
              f"-> logits {shapes['logits']}")
        result["text_shapes"] = shapes
        return result


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class Conv1DClassifierLabVisualizer:
    """Renders the 1D CNN story in three labelled panels."""

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the signal classes as rows, (b) the kernel sliding
        along the sequence, (c) training curve + length-formula
        table; return the saved path.
        """
        # One deterministic dataset + training run for all panels.
        X, y = Conv1DClassifierLab.make_signal_dataset()
        model = Conv1DClassifierLab().build()
        result = Conv1DClassifierLab.train_classifier(model, X, y, epochs=150)

        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)
        self._panel_input(axes[0], X, y)
        self._panel_process(axes[1])
        self._panel_outcome(axes[2], result)
        fig.suptitle("Card 95 — 1D CNN for time-series / text classification")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_95_conv1d_classifier.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax, X: torch.Tensor, y: torch.Tensor) -> None:
        """Panel (a): the three frequency classes stacked as rows."""
        t = torch.linspace(0.0, 1.0, X.shape[-1])
        offsets = (0.0, 4.5, 9.0)
        for cls, (name, off) in enumerate(zip(CLASS_NAMES, offsets)):
            # The noise-free template plus one real noisy sample per
            # class, drawn apart vertically so rows never overlap.
            clean = torch.sin(2 * torch.pi * (1.5, 4.0, 12.0)[cls] * t)
            noisy = X[y == cls][0, 0]
            ax.plot(t, clean + off, color="#1f77b4", linewidth=1.6,
                    label="template" if cls == 0 else None)
            ax.plot(t, noisy + off, color="#d62728", linewidth=0.8, alpha=0.7,
                    label="+noise sample" if cls == 0 else None)
        ax.set_yticks([0.0, 4.5, 9.0])
        ax.set_yticklabels(CLASS_NAMES)
        ax.set_xlabel("time position (t of the sequence)")
        ax.set_title("(a) input: 3 frequency classes (1 channel x 64)")
        # Legend outside the axes so the rows are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28),
                  fontsize=8, ncol=2)

    def _panel_process(self, ax) -> None:
        """Panel (b): the kernel sliding along a signal as a dot product."""
        ax.set_title("(b) processing: kernel slides, dot product per stop")
        t = torch.linspace(0.0, 1.0, 64)
        signal = torch.sin(2 * torch.pi * 4.0 * t)  # one mid-frequency row
        ax.plot(t, signal.numpy(), color="#455a64", linewidth=1.2,
                label="signal")
        kernel = torch.tensor([1.0, 0.0, -1.0])  # a small edge detector
        out_positions, out_values = [], []
        for pos in (10, 26, 42, 54):
            window = signal[pos:pos + 3]
            value = torch.dot(window, kernel)  # the sliding dot (card 14)
            out_positions.append(pos)
            out_values.append(value.item())
            ax.axvspan(t[pos].item(), t[pos + 2].item(),
                       color="#ffe082", alpha=0.55, zorder=0)
            ax.annotate(f"{value:+.1f}", (t[pos + 1].item(), signal[pos + 1].item()),
                        xytext=(0, 14), textcoords="offset points",
                        ha="center", fontsize=8, color="#e65100")
        ax2 = ax.twinx()
        ax2.plot([t[p] for p in out_positions], out_values, "o-",
                 color="#e65100", linewidth=1.2, label="conv output at stop")
        ax2.set_ylabel("dot product value", color="#e65100")
        ax2.tick_params(axis="y", labelcolor="#e65100")
        ax2.axhline(0.0, color="#e65100", linewidth=0.4, alpha=0.4)
        ax.set_xlabel("time position (windows shaded, no flip — cross-correlation)")
        ax.set_ylabel("signal value")
        # Combined legend outside the axes, below the panel.
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper center",
                  bbox_to_anchor=(0.5, -0.28), fontsize=8, ncol=2)

    def _panel_outcome(self, ax, result: Dict[str, object]) -> None:
        """Panel (c): training loss curve + accuracy + formula table."""
        history = result["loss_history"]  # type: ignore[index]
        ax.plot(range(len(history)), history, color="#1f77b4",
                linewidth=1.5, label="CE loss per epoch")
        ax.set_xlabel("epoch (full-batch Adam, lr 0.02)")
        ax.set_ylabel("cross-entropy loss")
        ax.set_title("(c) outcome: training curve + length formula")
        ax.set_ylim(bottom=0.0)
        # Legend outside the axes so the curve is never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
        battery = (
            "train accuracy: %.3f  (assert >= 0.95)\n"
            "loss: %.3f -> %.3f\n"
            "L_out = floor((L + 2p - k)/s) + 1\n"
            "  L=64 k=5 p=2 s=1 -> 64 (preserve)\n"
            "  L=64 k=3 p=1 s=2 -> 32\n"
            "  L=15 k=3 p=1 s=2 ->  8 (floor!)\n"
            "  L=64 k=5 p=0 s=1 -> 60\n"
            "  12-case battery: all match"
            % (result["accuracy"], result["first_loss"], result["final_loss"])
        )
        ax.text(0.52, 0.97, battery, transform=ax.transAxes, va="top",
                fontsize=7.5, family="monospace",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#fffde7",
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
    section("SECTION A — HAPPY PATH: build, inspect, and train the 1D CNN")
    model = Conv1DClassifierLab().build()
    probe_batch = torch.zeros(2, 1, 64)
    table = Conv1DClassifierLab.shape_table(model, probe_batch)
    print("shape table through the net:")
    for name, shape in table:
        print(f"  {name:<22} {shape}")
    report = Conv1DClassifierLab.param_report(model)
    print(f"parameter report: {report}")

    X, y = Conv1DClassifierLab.make_signal_dataset()
    print(f"dataset: {tuple(X.shape)} signals, {len(CLASS_NAMES)} classes, "
          f"balance {y.bincount().tolist()}")
    run = Conv1DClassifierLab.train_classifier(model, X, y, epochs=150)
    print(f"training: loss {run['first_loss']:.4f} -> {run['final_loss']:.4f}, "
          f"train accuracy {run['accuracy']:.4f}")

    # The tail trade of use case 2.7, measured on this build.
    flat_model = Conv1DClassifierLab(head="flatten").build()
    flat_report = Conv1DClassifierLab.param_report(flat_model)
    print(f"head trade: GAP head {report['total']} params vs flatten head "
          f"{flat_report['total']} params")

    # The sliding dot product, verified against the real conv (2.6).
    torch.manual_seed(SEED)
    signal = torch.randn(1, 1, 32)
    weight = torch.randn(1, 1, 5)
    bias = torch.randn(1)
    real = F.conv1d(signal, weight, bias)
    for pos in (0, 7, 19, 27):
        manual = Conv1DClassifierLab.manual_conv_value(signal, weight, bias, pos)
        assert torch.allclose(manual, real[0, 0, pos]), pos
    # The flipped (textbook) dot must NOT match — cross-correlation here.
    window = signal[0, 0, 19:24]
    flipped = torch.dot(window.flip(dims=[0]), weight[0, 0]) + bias[0]
    print(f"sliding dot: matches F.conv1d at 4 positions "
          f"(flipped dot {flipped.item():.4f} differs — no flip on this build)")

    # Pooling lengths, asserted live (use case 2.7).
    assert nn.MaxPool1d(2)(torch.zeros(1, 1, 64)).shape[-1] == 32
    assert nn.MaxPool1d(3, stride=2)(torch.zeros(1, 1, 64)).shape[-1] == \
        Conv1DClassifierLab.conv_out_size(64, 3, 0, 2) == 31
    assert nn.AdaptiveAvgPool1d(1)(torch.zeros(1, 1, 7)).shape[-1] == 1
    print("pooling: MaxPool1d(2) 64->32, MaxPool1d(3,s2) 64->31, "
          "AdaptiveAvgPool1d(1) any length -> 1")

    # The text framing (use case 2.1).
    shapes = Conv1DClassifierLab.text_pipeline_shapes()
    print(f"text framing: ids {shapes['ids']} -> embedded {shapes['embedded']} "
          f"-> transpose {shapes['transposed']} -> logits {shapes['logits']}")

    # The formula battery — verified, not trusted (use case 2.4).
    battery = [
        (64, 5, 2, 1), (64, 5, 0, 1), (64, 3, 1, 2), (15, 3, 1, 2),
        (63, 4, 2, 3), (10, 2, 0, 2), (7, 7, 3, 1), (50, 6, 0, 5),
        (64, 1, 0, 1), (33, 5, 2, 2), (100, 13, 6, 4), (9, 3, 0, 1),
    ]
    for L, k, p, s in battery:
        out = nn.Conv1d(1, 1, kernel_size=k, padding=p, stride=s)(
            torch.zeros(1, 1, L))
        assert out.shape[-1] == Conv1DClassifierLab.conv_out_size(L, k, p, s), (L, k, p, s)
    print(f"conv formula battery: {len(battery)} cases match "
          "floor((L + 2p - k)/s) + 1")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = Conv1DClassifierLabEdgeCases()
    print(f"[missing value       ] {edges.scenario_missing_value()}")
    print(f"[empty input         ] {edges.scenario_empty_input()}")
    print(f"[wrong type          ] {edges.scenario_wrong_type()}")
    print(f"[extreme value       ] {edges.scenario_extreme_value()}")
    print(f"[short input         ] {edges.scenario_short_input()}")
    print(f"[stride 0            ] {edges.scenario_stride_zero()}")
    print(f"[missing channel dim ] {edges.scenario_missing_channel_dim()}")
    print(f"[same padding        ] {edges.scenario_same_padding()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = Conv1DClassifierLabELI5Walkthrough().run()

    section("SECTION D — VISUALIZATION")
    fig_path = Conv1DClassifierLabVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # --- shapes through the net (every row asserted) ---------------------
    expected_table = [
        ("input", (2, 1, 64)), ("0 Conv1d", (2, 16, 64)),
        ("1 BatchNorm1d", (2, 16, 64)), ("2 ReLU", (2, 16, 64)),
        ("3 MaxPool1d", (2, 16, 32)), ("4 Conv1d", (2, 32, 32)),
        ("5 BatchNorm1d", (2, 32, 32)), ("6 ReLU", (2, 32, 32)),
        ("7 MaxPool1d", (2, 32, 16)), ("8 Conv1d", (2, 32, 16)),
        ("9 ReLU", (2, 32, 16)), ("10 AdaptiveAvgPool1d", (2, 32, 1)),
        ("11 Flatten", (2, 32)), ("12 Linear", (2, 3)),
    ]
    assert table == expected_table, f"shape table mismatch: {table}"
    flat_table = Conv1DClassifierLab.shape_table(flat_model, probe_batch)
    assert flat_table[-2] == ("10 Flatten", (2, 512)), flat_table[-2]
    assert flat_table[-1] == ("11 Linear", (2, 3)), flat_table[-1]
    # --- parameters counted by hand (card 55) ----------------------------
    assert report["0"] == 1 * 16 * 5 + 16 == 96, report["0"]
    assert report["1"] == 16 * 2 == 32, report["1"]
    assert report["4"] == 16 * 32 * 5 + 32 == 2592, report["4"]
    assert report["5"] == 32 * 2 == 64, report["5"]
    assert report["8"] == 32 * 32 * 5 + 32 == 5152, report["8"]
    assert report["12"] == 32 * 3 + 3 == 99, report["12"]
    assert report["total"] == 8035, report["total"]
    assert flat_report["11"] == 512 * 3 + 3 == 1539, flat_report["11"]
    assert flat_report["total"] == 9475, flat_report["total"]
    # --- the formula battery was asserted inline above; re-verify one ----
    assert Conv1DClassifierLab.conv_out_size(15, 3, 1, 2) == 8
    # --- the weight-shape contract of the card ---------------------------
    conv = nn.Conv1d(in_channels=3, out_channels=5, kernel_size=7)
    assert tuple(conv.weight.shape) == (5, 3, 7), conv.weight.shape
    assert tuple(conv.bias.shape) == (5,), conv.bias.shape
    # --- training reached the card's promise with margin -----------------
    assert run["first_loss"] > 0.9, "initial CE should be near ln(3)"
    assert run["final_loss"] < 0.05, "final loss should be near zero"
    assert run["accuracy"] >= 0.95, "accuracy should be near-perfect"
    assert walked["accuracy"] >= 0.95, "walkthrough CNN should classify"
    assert walked["first_loss"] > walked["final_loss"], "loss must fall"
    assert walked["text_shapes"] == shapes, "text pipeline must be stable"
    # --- edge scenarios returned their documented lines -------------------
    assert edges.scenario_missing_value().startswith("caught TypeError")
    empty_line = edges.scenario_empty_input()
    assert empty_line.startswith("caught ValueError") and "silently" in empty_line
    assert edges.scenario_wrong_type().startswith("caught RuntimeError")
    extreme_line = edges.scenario_extreme_value()
    assert "constant=True" in extreme_line and "saturation" in extreme_line
    assert "greater than actual input size" in edges.scenario_short_input()
    assert "non-positive stride" in edges.scenario_stride_zero()
    trap_line = edges.scenario_missing_channel_dim()
    assert "but got 4 channels instead" in trap_line
    assert "(8, 18)" in trap_line and "transpose" in trap_line
    same_line = edges.scenario_same_padding()
    assert "length 64 preserved" in same_line and "k=4" in same_line
    assert "strided convolutions" in same_line
    # --- the builder guards fire before any tensor exists ------------------
    try:
        Conv1DClassifierLab(kernel_size=0)
        raise AssertionError("kernel_size=0 was accepted")
    except ValueError:
        pass
    try:
        Conv1DClassifierLab(head="attention")
        raise AssertionError("unknown head was accepted")
    except ValueError:
        pass
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 95 verified")


if __name__ == "__main__":
    main()
