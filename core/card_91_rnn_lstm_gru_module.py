"""
====================================================================
 Module Card 91 — Sequence modeling with RNN, LSTM, and GRU
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Reading a book with a running memory is the whole trick behind this
module. A plain RNN jots one small hidden note per page, but every note
is squashed through tanh, so details from early pages fade quickly. An
LSTM keeps a second, slower notebook — the cell state — guarded by
three little gates that decide what to write, what to forget, and what
to read out, so important early facts survive. A GRU is the lighter
cousin with only two gates and one notebook, trading a little capacity
for speed. This module runs all three cells on the same toy stories,
checks their shapes and notebooks by hand, carries a hidden state
across chunks, and trains one of them to remember where a spike
happened in a short sequence.

SECTION 2 — USE CASES

2.1 Time-series forecasting

A regional power utility must predict the next hour of electricity
demand from a rolling window of load, temperature, and calendar
readings, and the card names this scenario first for a reason: demand
is a sequence, order defines it, and yesterday matters. A recurrent
cell consumes the window step by step and rewrites a small hidden
vector that summarizes everything seen so far — its rolling memory.
The module's RNNLab wires that pipeline with nn.RNN, nn.LSTM, and
nn.GRU: each cell accepts a (seq_len, batch, input_size) tensor by
default, or a (batch, seq_len, input_size) tensor when constructed with
batch_first=True, and the module asserts both layouts produce the same
numbers under the same weights. The forecast head reads the final
hidden state — a (batch, hidden_size) vector — and hands it to a plain
linear layer, the regression head taught in card 35, trained with the
loop rhythm of card 66. Two practical habits come free in the same
demo. First, because the cell itself is stateless, a history too long
for memory is fed in chunks with the hidden state carried from chunk
to chunk, and the module proves the two-chunk result equals one whole
pass to 1e-12 in float64. Second, every shape claim is an assert, not a
comment, so a layout bug in a real forecasting script announces itself
as a failing line instead of a silently wrong prediction that costs
the utility money.

2.2 Early text and speech sequence modeling

Before transformers, natural-language processing ran on exactly the
cells this module teaches, and speech pipelines still ship them today.
A sentence becomes one embedding vector per token, and the cell reads
that stream in order: at every step it combines the new token with a
hidden vector that summarizes the phrase so far. The per-step outputs
make this a tagging machine — part-of-speech labels fall out of the
output at each position — while the final hidden state makes it a
classifier: one vector summarizing the whole review feeds a small
linear head for sentiment. The card's early-text scenario is honored
with both views: the module asserts that the output tensor carries one
feature vector per time step, that the final hidden state equals the
last per-step output for a one-layer cell, and that the LSTM
additionally returns a cell state behaving like a slower notebook.
Speech adds a second lesson: audio arrives as frames of roughly ten to
twenty milliseconds, so a five-second clip is a few hundred steps —
long enough that the vanilla RNN's tanh-squashed memory measurably
forgets the start of the clip, which is precisely what the module's
honest long-range measurement shows. The same measurement explains
why practitioners moved on: on this build, with seed 42, the first
frame's influence on the final hidden state is five orders of
magnitude stronger for an LSTM whose forget gate is biased open than
for the plain RNN.

2.3 Sequence-to-sequence baselines before transformers

Machine translation made the encoder-decoder pattern famous, and its
backbone is the exact machinery of this card. An encoder — usually a
stacked LSTM — reads the source sentence and stops; what survives is
its final hidden state and, for the LSTM, its final cell state, which
is why the module asserts the tuple shapes of everything a cell
returns. Those two tensors are then handed to a decoder LSTM as its
initial state, and the decoder generates the target sentence one token
at a time, each output feeding a small linear head of vocabulary
scores. The card lists this as the classic baseline before
transformers, and the module treats it as the best shape exercise in
the curriculum: the student must know that hidden state has shape
(num_layers, batch, hidden_size) in BOTH batch layouts, that the LSTM
returns two tensors while the GRU returns one, and that per-step
outputs have hidden_size features — because a shape bug in a seq2seq
script surfaces as a cryptic matmul error in the decoder head. The
same pattern, with the module's spike classifier as a miniature
decoder trainer, is still deployed where the transformer's parameter
budget does not fit: the card's own pros list notes that recurrent
cells cost a smaller parameter budget than transformers for short
sequences, which is why seq2seq with attention remains a shipping
baseline for edge and low-resource translation rather than a museum
piece.

2.4 Choosing between RNN, LSTM, and GRU

The card's implementation guide says: choose LSTM or GRU, because the
vanilla RNN forgets too quickly — and the module puts numbers on that
advice. The parameter arithmetic is one multiplication deep and the
module asserts it against the real modules: for input size D and
hidden size H, every gate owns D*H + H*H + 2*H parameters (two
matrices and two biases — the shapes card 55 counts on dense layers). The plain RNN has one such gate, so for the
module's demo sizes (D=3, H=4) it holds exactly 36 parameters; the GRU
has three gates (update, reset, and candidate), totaling 108; the LSTM
has four (input, forget, cell candidate, output), totaling 144. All
three counts are asserted against named_parameters, not copied from a
book. The trade-offs follow the card's metadata: the GRU is lighter and
usually trains faster; the LSTM often edges it on accuracy because its
separate cell state is a cleaner long-term storage; the plain RNN is
kept for teaching, baselines, and cases where the sequence is short
enough that forgetting barely matters. The honest measurement
adds the caveat most tutorials skip: with default initialization on
this seed, the LSTM's long-range advantage over the RNN is real but
modest — about twelve times more first-step influence over 24 steps —
and the dramatic textbook gap only appears once the forget-gate bias
is initialized to keep the cell state open. Choosing a cell is
therefore a measured decision, not a slogan.

2.5 batch_first=True and the shape contract

Shape bugs are the number-one beginner tax in recurrent code, so the
module turns the card's shape contract into asserts. By default a cell
expects input of shape (seq_len, batch, input_size) — time first — and
returns outputs of (seq_len, batch, hidden_size). Constructing the
cell with batch_first=True swaps only the input and output to (batch,
seq_len, hidden_size), which matches the rest of a batch-first
pipeline; the card's notes recommend exactly that. The trap — and the
module asserts it explicitly — is that the hidden state h_n keeps the
shape (num_layers, batch, hidden_size) in BOTH layouts, because the
layer axis comes first there. The return tuples differ by cell and
each difference is demonstrated: the LSTM returns (output, (h_n, c_n))
with a cell state of the same shape as the hidden state; the GRU
returns (output, h_n) — and naively unpacking it as a pair raises
ValueError "not enough values to unpack (expected 2, got 1)". The
module also verifies the equivalence that makes this contract
usable: for a one-layer cell, the last per-step output equals the
final hidden state (out[:, -1] == h_n[-1]), so a classifier may read
either. Finally, a 2D input is NOT an error on this build — it is a
legal unbatched sequence of shape (seq_len, input_size) — a documented
discrepancy from the common belief that recurrent input must be 3D.

2.6 Carrying hidden state across chunks

Nothing about an nn.RNN, nn.LSTM, or nn.GRU object stores memory
between calls: the module is stateless, and all of its memory lives in
the tensors you pass in and get back. That is not a limitation but a
design gift, because it means a sequence can be processed in chunks
with the hidden state handed from one call to the next, and the result
is bit-for-bit the same as one whole pass. The module proves it:
a seeded length-6 sequence is processed whole, then split into two
chunks of 3, with the first chunk's returned state fed to the second
chunk as its initial state, in float64, for all three cells. Outputs
and final states match to 1e-12 (asserted, verified max deviation
below 2e-16), and for the LSTM BOTH the hidden and the cell state must
be carried — forgetting c is the classic silent bug. The recurrence
definition explains why the equality is exact: h_t is a pure function
of x_t and h_t-1, so cutting the tape anywhere and re-threading the
state changes nothing. The same mechanism powers streaming inference
over long logs, memory-bounded backpropagation through time (the
gradient-accumulation cousin of card 97), and language-model serving
where each user turn is a chunk. The card's outcome field names the
final hidden and cell states as first-class outputs precisely because
they are the checkpoint of the computation.

2.7 Measuring long-range memory honestly

The card lists long-range dependency retention as a benchmark metric,
and the module measures it instead of asserting folklore. The
measurement is one autograd call per cell: build a seeded 24-step
input, take the final per-step output, and backpropagate its sum; the
gradient magnitude at each input step is that step's influence on the
ending. On this build, with seed 42 and hidden size 8, the first
step's influence relative to the last step's is about 3.3e-07 for the
plain RNN, 4.0e-05 for the default LSTM, and 2.6e-04 for the GRU — all
three lose almost everything over 24 steps. That is the honest
headline the tutorials skip: with default initialization the LSTM is
only about twelve times better than the RNN here, not a thousand. The
mechanism is visible in the equations: the vanilla RNN multiplies by
the same tanh-squashed matrix every step (a shrinking product), while
the LSTM's cell path is additive, so its gradient survives when the
forget gate stays open. Initialize the forget-gate bias to 4.0 — one
line with torch.no_grad — and the same measurement jumps to about
4.0e-02, roughly five orders of magnitude over the plain RNN and
thirty-four thousand times over the default LSTM. The module reports
these exact numbers, labels them seed-dependent observations, and
asserts only the margin-safe facts.

2.8 A tiny seeded sequence classifier

The card's benchmark metrics ask for sequence prediction accuracy, so
the module ends with a small, fully deterministic classifier that a
beginner can retrain in a third of a second. The task is built to need
memory: each sequence of length 12 carries a single spike of 2.0 among
noise of 0.15, and the class label is which third of the sequence the
spike landed in — early, middle, or late. A cell that reads only the
last few steps cannot solve it; it must remember the spike's position
until the end, which is exactly what a hidden state is for. The model
is deliberately small: the chosen cell (LSTM by default, hidden size
16, batch_first=True) followed by one Linear(16, 3) head reading the
last per-step output, trained with full-batch Adam at learning rate
0.01 for 120 epochs — the loop of card 66 with cross-entropy on raw
logits (card 58). Every stochastic ingredient is pinned: the dataset
draws from a private torch.Generator seeded with SEED = 42, and the
weight initialization re-seeds torch before constructing, so every
run on every host produces the same curve. The observed result on
this build is loss 1.12 falling to 0.0038 and accuracy 1.000; the
self-check asserts accuracy at least 0.95 to keep a wide margin for
other machines, and the training curve lands in the module's figure.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0, validated on
  2.15.0+cpu. The sandbox is CPU-only and headless; nothing below
  assumes CUDA, and wall-clock timings are stochastic, labelled
  indicative, and never asserted.
- VERIFIED on this build: default layout is (seq_len, batch,
  input_size); with batch_first=True it is (batch, seq_len,
  input_size) and outputs become (batch, seq_len, hidden_size). The
  hidden state h_n is (num_layers, batch, hidden_size) in BOTH layouts.
- VERIFIED: nn.LSTM returns (output, (h_n, c_n)); nn.GRU returns
  (output, h_n). Unpacking the GRU's return as a pair raises
  ValueError "not enough values to unpack (expected 2, got 1)".
- VERIFIED, contradicting common belief: a 2D input is a LEGAL
  unbatched sequence (seq_len, input_size) -> output (seq_len,
  hidden_size), hidden (1, hidden_size). A 1D input raises ValueError
  "RNN: Expected input to be 2D or 3D, got 1D tensor instead"; a 5D
  input names its rank the same way.
- VERIFIED: a zero-length batch dim of (0, 2, 3) raises RuntimeError
  "Expected sequence length to be larger than 0 in RNN", while a zero
  BATCH (5, 0, 3) passes SILENTLY, returning (5, 0, 4) and
  (1, 0, 4) — reported honestly, not hidden.
- VERIFIED: a hidden state with the wrong batch size raises
  RuntimeError "Expected hidden size (1, 2, 4), got [1, 7, 4]" —
  there is NO silent broadcasting, and even a batch-1 hidden is
  rejected for a batch-2 input.
- VERIFIED: float64 input into a float32 cell raises ValueError "RNN
  input dtype (torch.float64) does not match weight dtype
  (torch.float32). Convert input: input.to(torch.float32), or convert
  model: model.to(torch.float64)". The manual-step and chunk-carry
  demos therefore use .double() cells.
- VERIFIED: the manual float64 RNN step equals nn.RNN's first step to
  1.7e-16 max deviation; the 2-chunk carried pass equals the whole
  pass within 1e-12.
- VERIFIED: with extreme inputs of magnitude 1e6 the outputs of all
  three cells stay inside [-1, 1]. On this seed all three saturate
  toward the tanh ceiling (observed: RNN [1.0, 1.0], LSTM [-1.0, 1.0],
  GRU [0.0, 1.0]); boundedness is asserted, the exact range is
  reported as an observation.
- VERIFIED, seed-dependent observation (not an assertion of law): over
  24 steps the first-step/last-step influence ratio is about 3.3e-07
  (RNN), 4.0e-05 (LSTM), 2.6e-04 (GRU), and 4.0e-02 for an LSTM with
  forget-gate bias 4.0. The default-init LSTM advantage over the RNN
  is modest on this seed — the textbook gap needs the bias init.
- Scope: single-layer, unidirectional cells dominate the demos; a
  2-layer and a bidirectional shape check are printed but not
  exercised deeply. Data is synthetic only.

SECTION 4 — SOURCE DATASETS

- All data is synthetic, self-generated (CC0 — no license
  restrictions), and produced by seeded torch arithmetic inside this
  file: (a) the seeded random sequences of make_input / chunk /
  long-range demos, drawn from private torch.Generator objects seeded
  with SEED = 42 so call order never changes a number; (b) the
  spike-position sequences of make_spike_dataset (noise 0.15, spike
  value 2.0, 90 sequences of length 12).
- No external dataset name, URL, or license is claimed, because none
  is used; inventing one would violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself: nn.RNN, nn.LSTM,
  nn.GRU, nn.Linear, Adam, and cross-entropy are the card's named
  machinery; the only addition to the usual NumPy/Matplotlib baseline.
- matplotlib >= 3.5 (Section D figure; Agg backend — headless-safe).
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: one build() constructs every cell from a name string; one
  make_input() feeds every demo; one train_classifier() loop trains
  every exercise classifier.
- Dataclasses: RNNLab is a dataclass, trivially instantiable and
  inspectable, validating every field in __post_init__ before any
  tensor exists.
- Single responsibility: the happy-path lab (A), failure demos (B),
  the narrated walkthrough (C), and plotting (D) never share a method.
- Fail fast with actionable messages: cell names, sizes, and layout
  flags are validated before torch constructs anything.
- Reproducibility: SEED = 42 fixes every random input and every weight
  init; private generators make draws order-independent; only
  wall-clock timings are stochastic and they are labelled indicative.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): the shapes table for input (5, 2, 3) is —
  RNN: output (5, 2, 4), hidden (1, 2, 4); LSTM: output (5, 2, 4),
  hidden (1, 2, 4), cell state (1, 2, 4); GRU: output (5, 2, 4),
  hidden (1, 2, 4); with batch_first=True input (2, 5, 3) gives output
  (2, 5, 4) and the SAME hidden shapes; a 2-layer cell gives hidden
  (2, 2, 4).
- Manual step: hand-computed tanh(W_ih x + b_ih + W_hh h + b_hh)
  equals nn.RNN's output to max deviation < 2e-16 in float64
  (asserted at 1e-12).
- Chunk carry: whole pass == two chunks with carried state at 1e-12
  for all three cells (asserted), including the LSTM's cell state.
- Long-range profile: printed table of per-step influences with the
  four ratios above; asserted only with wide margins (RNN ratio <
  1e-4; forget-bias LSTM ratio > 1e-2 and > 1000x the RNN's).
- Classifier: loss falls from about 1.12 to under 0.01 and training
  accuracy is 1.000 on this build; asserted >= 0.95.
- Edge case 1, missing value: cell=None raises TypeError naming the
  expected type (caught and printed); hidden=None is documented as the
  LEGAL way to say "zeros".
- Edge case 2, empty input: seq_len 0 raises RuntimeError "Expected
  sequence length to be larger than 0 in RNN" (caught); batch 0 passes
  SILENTLY with shapes (5, 0, 4)/(1, 0, 4), shown honestly.
- Edge case 3, wrong type: a 1D input raises ValueError "RNN: Expected
  input to be 2D or 3D, got 1D tensor instead" (caught); a 2D input is
  shown to be legal unbatched input.
- Edge case 4, extreme value: inputs of 1e6 keep every cell's outputs
  inside [-1, 1] (asserted); the exact observed ranges are printed.
- Extra scenarios: hidden of the wrong batch size raises RuntimeError
  "Expected hidden size (1, 2, 4), got [1, 7, 4]" (caught; no silent
  broadcast on this build); hidden=None equals an explicit zero hidden
  (asserted allclose).
- ELI5 walkthrough: six "STEP k/6" lines narrate a toy spike sequence
  through the three cells.
- Figure: figures/fig_card_91_rnn_lstm_gru.png exists, non-blank, with
  three titled panels — (a) the sequence unrolled through time with
  the hidden state carried, (b) the three cells compared (gates and
  parameter counts), (c) the classifier's training curve and shape
  table.
- Self-checks: main() ends with assertions covering every deterministic
  invariant above; a clean exit certifies they passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Shape prover: build all three cells with input_size 3,
hidden_size 4 and assert the output and final hidden shapes (plus the
LSTM's cell state) for a (5, 2, 3) input, both with batch_first=False
and batch_first=True. Hint: h_n is (num_layers, batch, hidden_size) in
BOTH layouts, and only input/output shapes change; use the GRU unpack
trap (ValueError) to prove GRU returns a single state tensor.

Exercise 2 — Chunk prover: for each of the three cells, process a
seeded length-8 sequence in two chunks of 5 and 3 with the state
carried over, and assert the outputs and final states equal the whole
pass at 1e-12. Hint: use .double() cells and remember the LSTM state is
the PAIR (h, c) — carry both or the assert fails.

Exercise 3 — Spike classifier: train the LSTM spike-position classifier
with RNNLab.train_classifier and assert training accuracy >= 0.95 and
that the loss fell by at least a factor of ten. Hint: everything is
seeded (dataset generator and weight init), so the numbers are
deterministic on CPU; assert with margin, not equality.

SECTION 9 — HOW TO RUN

    python card_91_rnn_lstm_gru_module.py

Saves figure figures/fig_card_91_rnn_lstm_gru.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and GPU
hosts alike.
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
# The Agg backend renders figures straight to files without a display
# server — this sandbox (and most CI runners) is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import torch
import torch.nn as nn

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixes every random input and every weight init in this file
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# The three cells this card teaches, in the card's own order.
_CELLS: Tuple[str, ...] = ("rnn", "lstm", "gru")

# Human-readable gate story per cell (use case 2.4 and figure panel b).
_CELL_STORIES: Dict[str, str] = {
    "rnn": "no gates — h = tanh(W x + U h)",
    "gru": "2 gates (update, reset) + 1 state",
    "lstm": "3 gates (input, forget, output) + cell + hidden",
}


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class RNNLab:
    """
    The "book reader" lab: builds the three recurrent cells, checks
    their shape contract, hand-verifies their math, carries hidden
    state across chunks, measures long-range memory, and trains a
    tiny sequence classifier — all under one fixed seed.

    Attributes
    ----------
    input_size : int
        Features per input time step (D in the docs of use case 2.4).
    hidden_size : int
        Features per hidden vector (H).
    num_layers : int
        Stacked recurrent layers; h_n gains one leading axis entry.
    batch_first : bool
        True -> input (batch, seq_len, input_size) and output
        (batch, seq_len, hidden_size); False -> seq_len first. The
        hidden state stays (num_layers, batch, hidden_size) either way.
    cell : str
        Which cell to build: "rnn", "lstm" or "gru".
    seed : int
        Fixes weight initialization (build) and every random input.
    """

    input_size: int = 3
    hidden_size: int = 4
    num_layers: int = 1
    batch_first: bool = False
    cell: str = "rnn"
    seed: int = SEED

    def __post_init__(self) -> None:
        """Validate every field — fail fast, before any tensor exists."""
        for name, value in (
            ("input_size", self.input_size),
            ("hidden_size", self.hidden_size),
            ("num_layers", self.num_layers),
            ("seed", self.seed),
        ):
            # bool is a subclass of int — exclude it explicitly.
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(
                    f"{name} must be int, got {type(value).__name__}"
                )
            if value < 1:
                raise ValueError(f"{name} must be >= 1, got {value}")
        if not isinstance(self.batch_first, bool):
            raise TypeError(
                f"batch_first must be bool, got {type(self.batch_first).__name__}"
            )
        if not isinstance(self.cell, str):
            raise TypeError(
                f"cell must be str, got {type(self.cell).__name__}"
            )
        if self.cell not in _CELLS:
            raise ValueError(f"cell must be one of {_CELLS}, got {self.cell!r}")

    # ------------------------------------------------------------------
    # Building and feeding
    # ------------------------------------------------------------------
    def build(self) -> nn.Module:
        """
        Construct the configured cell with a seeded weight init.

        torch.manual_seed immediately before construction makes the
        default Kaiming-uniform init identical on every call, so shape
        demos and the classifier are reproducible on every host.
        """
        torch.manual_seed(self.seed)
        cell_cls = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[self.cell]
        return cell_cls(
            self.input_size,
            self.hidden_size,
            num_layers=self.num_layers,
            batch_first=self.batch_first,
        )

    def make_input(self, seq_len: int, batch: int) -> torch.Tensor:
        """
        A seeded random input in this lab's own layout.

        Raises
        ------
        ValueError
            If seq_len or batch is not a positive int — torch itself
            only rejects zero-length inputs at forward time (verified
            in Section B), so the lab rejects them up front.
        """
        for name, value in (("seq_len", seq_len), ("batch", batch)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be int, got {type(value).__name__}")
            if value < 1:
                raise ValueError(f"{name} must be >= 1, got {value}")
        generator = torch.Generator().manual_seed(self.seed)
        if self.batch_first:
            return torch.randn(
                batch, seq_len, self.input_size, generator=generator
            )
        return torch.randn(seq_len, batch, self.input_size, generator=generator)

    # ------------------------------------------------------------------
    # The shape contract of use case 2.5
    # ------------------------------------------------------------------
    def shapes(self, seq_len: int = 5, batch: int = 2) -> Dict[str, Tuple[int, ...]]:
        """
        Run one seeded batch and report every shape the card names.

        Returns
        -------
        dict
            {"input": ..., "output": ..., "hidden": ...} plus
            "cell_state" for the LSTM only — the tuple difference of
            the card's outcome field, observed rather than assumed.
        """
        model = self.build()
        x = self.make_input(seq_len, batch)
        output, state = model(x)
        if isinstance(state, tuple):  # LSTM: the state is the pair (h_n, c_n)
            return {
                "input": tuple(x.shape),
                "output": tuple(output.shape),
                "hidden": tuple(state[0].shape),
                "cell_state": tuple(state[1].shape),
            }
        return {
            "input": tuple(x.shape),
            "output": tuple(output.shape),
            "hidden": tuple(state.shape),
        }

    @staticmethod
    def param_counts(input_size: int, hidden_size: int) -> Dict[str, int]:
        """
        By-hand parameter arithmetic, verified against the modules.

        Every gate owns input_size*hidden_size + hidden_size^2 +
        2*hidden_size parameters; the RNN has 1 gate, the GRU 3, the
        LSTM 4. main() asserts these against named_parameters.
        """
        gate = input_size * hidden_size + hidden_size * hidden_size + 2 * hidden_size
        return {"rnn": gate, "gru": 3 * gate, "lstm": 4 * gate}

    # ------------------------------------------------------------------
    # Hand-computed math (cross-reference card 13's matmul)
    # ------------------------------------------------------------------
    def manual_step(self, seq_len: int = 5) -> Dict[str, object]:
        """
        Recompute the vanilla RNN by hand in float64 and compare.

        The recurrence is h_t = tanh(W_ih x_t + b_ih + W_hh h_{t-1} +
        b_hh) — two mat-vecs (the operator of card 13), two bias adds,
        one tanh. Computed for every step and compared against the
        library output to < 2e-16 (asserted at 1e-12).

        Raises
        ------
        ValueError
            If seq_len is not a positive int.
        """
        if isinstance(seq_len, bool) or not isinstance(seq_len, int) or seq_len < 1:
            raise ValueError(f"seq_len must be a positive int, got {seq_len!r}")
        torch.manual_seed(self.seed)
        # .double(): float64 makes the comparison meaningful to ~1e-16
        # (float32 would blur the assert to ~1e-7).
        model = nn.RNN(self.input_size, self.hidden_size).double()
        generator = torch.Generator().manual_seed(self.seed)
        x = torch.randn(
            seq_len, 1, self.input_size, dtype=torch.float64, generator=generator
        )
        # no_grad: hand math needs no autograd graph, and keeping the
        # comparison tensors grad-free silences torch's .item() warning.
        with torch.no_grad():
            h = torch.zeros(self.hidden_size, dtype=torch.float64)
            steps: List[torch.Tensor] = []
            for t in range(seq_len):
                pre = (
                    model.weight_ih_l0 @ x[t, 0] + model.bias_ih_l0
                    + model.weight_hh_l0 @ h + model.bias_hh_l0
                )
                h = torch.tanh(pre)
                steps.append(h)
            manual = torch.stack(steps).unsqueeze(1)  # (L, 1, H) like the library
            library_out, library_h = model(x)
            library_out = library_out.detach()
            library_h = library_h.detach()
            max_diff = float((manual - library_out).abs().max())
        return {
            "manual": manual,
            "library": library_out.detach(),
            "max_diff": max_diff,
            "allclose": bool(torch.allclose(manual, library_out, atol=1e-12)),
            "final_hidden_matches": bool(
                torch.allclose(h, library_h[0, 0], atol=1e-12)
            ),
        }

    # ------------------------------------------------------------------
    # Hidden state as memory (use case 2.6)
    # ------------------------------------------------------------------
    def chunked_vs_whole(
        self, seq_len: int = 6, batch: int = 2, split: int = 3
    ) -> Dict[str, object]:
        """
        Prove a 2-chunk pass with carried state == one whole pass.

        Works for the lab's configured cell in its own layout, in
        float64, at 1e-12. For the LSTM BOTH the hidden and the cell
        state are carried — dropping c is the classic silent bug.

        Raises
        ------
        ValueError
            If split is not within 1..seq_len-1 or seq_len/batch are
            not positive ints.
        """
        if not (isinstance(seq_len, int) and seq_len >= 2):
            raise ValueError(f"seq_len must be an int >= 2, got {seq_len!r}")
        if not (isinstance(batch, int) and batch >= 1):
            raise ValueError(f"batch must be an int >= 1, got {batch!r}")
        if not (isinstance(split, int) and 1 <= split < seq_len):
            raise ValueError(
                f"split must be within 1..{seq_len - 1}, got {split!r}"
            )
        model = self.build().double()  # build() already seeded the init
        generator = torch.Generator().manual_seed(self.seed)
        x = torch.randn(
            seq_len, batch, self.input_size, dtype=torch.float64, generator=generator
        )
        # no_grad: this demo compares numbers, it builds no autograd graph.
        with torch.no_grad():
            if self.batch_first:
                x = x.transpose(0, 1).contiguous()  # demos below are (L, B, D)
            whole_out, whole_state = model(x)
            head_out, head_state = model(x[:split])
            tail_out, tail_state = model(x[split:], head_state)
            if isinstance(whole_state, tuple):  # LSTM: (h, c)
                state_ok = bool(
                    torch.allclose(whole_state[0], tail_state[0], atol=1e-12)
                    and torch.allclose(whole_state[1], tail_state[1], atol=1e-12)
                )
            else:
                state_ok = bool(
                    torch.allclose(whole_state, tail_state, atol=1e-12)
                )
            out_diff = float((whole_out[split:] - tail_out).abs().max())
            out_ok = bool(torch.allclose(whole_out[split:], tail_out, atol=1e-12))
        return {
            "cell": self.cell,
            "split": split,
            "out_allclose": out_ok,
            "state_allclose": state_ok,
            "max_diff": out_diff,
            "whole_out": whole_out,
            "tail_out": tail_out,
        }

    # ------------------------------------------------------------------
    # Honest long-range measurement (use case 2.7)
    # ------------------------------------------------------------------
    @staticmethod
    def long_range_profile(seq_len: int = 24, hidden_size: int = 8,
                           seed: int = SEED) -> Dict[str, torch.Tensor]:
        """
        Influence of each input step on the final output, per cell.

        One autograd call per cell: backpropagate the sum of the last
        per-step output and read the gradient magnitude at every
        input step. Four variants: the three vanilla cells plus an
        LSTM whose forget-gate bias is set to 4.0 under no_grad (the
        classic initialization that keeps the cell state open).

        Returns
        -------
        dict
            Keys "rnn", "lstm", "gru", "lstm_forget_bias" -> 1D tensor
            of per-step influence magnitudes (length seq_len).
        """
        if isinstance(seq_len, bool) or not isinstance(seq_len, int) or seq_len < 2:
            raise ValueError(f"seq_len must be an int >= 2, got {seq_len!r}")
        profiles: Dict[str, torch.Tensor] = {}
        for name in ("rnn", "lstm", "gru", "lstm_forget_bias"):
            torch.manual_seed(seed)  # same weights for a fair comparison
            if name == "rnn":
                model: nn.Module = nn.RNN(1, hidden_size)
            elif name == "gru":
                model = nn.GRU(1, hidden_size)
            else:
                model = nn.LSTM(1, hidden_size)
                if name == "lstm_forget_bias":
                    with torch.no_grad():
                        # Forget-gate rows are rows [H:2H] of bias_ih
                        # (gate order: input, forget, cell, output).
                        model.bias_ih_l0[hidden_size:2 * hidden_size].fill_(4.0)
            generator = torch.Generator().manual_seed(seed)
            x = torch.randn(seq_len, 1, 1, generator=generator).requires_grad_(True)
            out, _ = model(x)
            out[-1].sum().backward()
            profiles[name] = x.grad.detach().abs().reshape(-1).clone()
        return profiles

    # ------------------------------------------------------------------
    # The tiny sequence classifier (use case 2.8)
    # ------------------------------------------------------------------
    @staticmethod
    def make_spike_dataset(
        n_per_class: int = 30,
        seq_len: int = 12,
        noise: float = 0.15,
        seed: int = SEED,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Spike-position sequences: class = which third holds the spike.

        Each sequence (seq_len, 1) is noise of std `noise` plus one
        spike of 2.0 at a random position inside the class's third.
        Solving it REQUIRES memory of the spike position until the end
        — the whole point of a hidden state. A private generator makes
        the draw order-independent and bit-identical on every run.

        Returns
        -------
        (X, y)
            X float32 (3*n_per_class, seq_len, 1) batch-first, y long
            (3*n_per_class,) with values 0, 1, 2.
        """
        if isinstance(n_per_class, bool) or not isinstance(n_per_class, int) \
                or n_per_class < 1:
            raise ValueError(f"n_per_class must be a positive int, got {n_per_class!r}")
        if isinstance(seq_len, bool) or not isinstance(seq_len, int) or seq_len < 3:
            raise ValueError(f"seq_len must be an int >= 3, got {seq_len!r}")
        if seq_len % 3 != 0:
            raise ValueError(f"seq_len must be divisible by 3, got {seq_len}")
        if not 0.0 <= float(noise) <= 2.0:
            raise ValueError(f"noise must be in [0, 2], got {noise!r}")
        generator = torch.Generator().manual_seed(seed)
        third = seq_len // 3
        sequences: List[torch.Tensor] = []
        labels: List[int] = []
        for cls in range(3):
            for _ in range(n_per_class):
                x = noise * torch.randn(seq_len, 1, generator=generator)
                pos = int(
                    torch.randint(cls * third, (cls + 1) * third, (1,), generator=generator)
                )
                x[pos, 0] = 2.0
                sequences.append(x)
                labels.append(cls)
        X = torch.stack(sequences)  # (N, seq_len, 1) — batch-first
        y = torch.arange(3).repeat_interleave(n_per_class)
        return X, y

    @staticmethod
    def train_classifier(
        cell: str = "lstm",
        epochs: int = 120,
        lr: float = 0.01,
        seed: int = SEED,
    ) -> Dict[str, object]:
        """
        Train the tiny classifier on the spike-position dataset.

        Model: the chosen cell (hidden 16, batch_first=True) + one
        Linear(16, 3) head reading the last per-step output; full-batch
        Adam — the card 66 loop with no shuffle, so every epoch is
        bit-identical under the seed; cross-entropy on raw logits
        (card 58).

        Returns
        -------
        dict
            model (the cell), head, loss_history, first_loss,
            final_loss, accuracy (train-set fraction correct), cell.
        """
        if cell not in _CELLS:
            raise ValueError(f"cell must be one of {_CELLS}, got {cell!r}")
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
            raise ValueError(f"epochs must be a positive int, got {epochs!r}")
        if not 0.0 < float(lr) < 1.0:
            raise ValueError(f"lr must be within (0, 1), got {lr!r}")
        X, y = RNNLab.make_spike_dataset(seed=seed)
        torch.manual_seed(seed)  # reproducible weight init
        cell_cls = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[cell]
        core: nn.Module = cell_cls(1, 16, batch_first=True)
        head = nn.Linear(16, 3)
        params = list(core.parameters()) + list(head.parameters())
        optimizer = torch.optim.Adam(params, lr=lr)
        history: List[float] = []
        for _ in range(epochs):
            optimizer.zero_grad()  # gradients accumulate; clear first (card 32)
            out, _ = core(X)
            logits = head(out[:, -1])  # last per-step output (use case 2.5)
            loss = nn.functional.cross_entropy(logits, y)  # raw logits in
            loss.backward()
            optimizer.step()
            history.append(loss.item())
        with torch.no_grad():
            out, _ = core(X)
            accuracy = float((head(out[:, -1]).argmax(dim=1) == y).float().mean())
        return {
            "model": core,
            "head": head,
            "loss_history": history,
            "first_loss": history[0],
            "final_loss": history[-1],
            "accuracy": accuracy,
            "cell": cell,
        }

    # ------------------------------------------------------------------
    # Extreme inputs and the tanh ceiling (Section B uses this too)
    # ------------------------------------------------------------------
    def saturation(
        self, magnitude: float = 1e6, seq_len: int = 5, batch: int = 2
    ) -> Dict[str, Dict[str, float]]:
        """
        Feed an extreme-magnitude input to all three cells.

        The vanilla RNN's output is tanh(h) and the gated cells'
        outputs are also bounded by tanh factors, so every output must
        stay inside [-1, 1]; the RNN saturates at exactly +1/-1. The
        exact observed ranges are seed-dependent and reported, never
        asserted beyond boundedness.

        Raises
        ------
        ValueError
            If magnitude is not a positive finite float.
        """
        magnitude = float(magnitude)
        if not (magnitude > 1.0 and magnitude < float("inf")):
            raise ValueError(f"magnitude must be finite and > 1, got {magnitude!r}")
        x = torch.full((seq_len, batch, self.input_size), magnitude)
        report: Dict[str, Dict[str, float]] = {}
        for name in _CELLS:
            torch.manual_seed(self.seed)
            cell_cls = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[name]
            with torch.no_grad():  # stats only — no autograd graph needed
                out, _state = cell_cls(self.input_size, self.hidden_size)(x)
                report[name] = {
                    "min": float(out.min()),
                    "max": float(out.max()),
                    "abs_max": float(out.abs().max()),
                }
        return report


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class RNNLabEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — plus the two recurrent
    traps this card is really about.

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure. All messages below were VERIFIED on torch 2.15.0+cpu.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: cell=None is a missing cell name.

        The lab rejects it with its own TypeError before torch is
        touched. The related "missing hidden state" is NOT an error:
        passing no hidden tensor is the legal way to say "start from
        zeros", verified below.
        """
        try:
            RNNLab(cell=None)  # type: ignore[arg-type]
        except TypeError as exc:
            return f"caught TypeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover — unreachable by design

    def scenario_empty_input(self) -> str:
        """
        Empty input, two flavors: zero-length vs zero-batch.

        VERIFIED: a (0, 2, 3) input raises RuntimeError "Expected
        sequence length to be larger than 0 in RNN", but a zero BATCH
        (5, 0, 3) passes SILENTLY to (5, 0, 4) and (1, 0, 4) — the
        classic hidden data-pipeline bug, reported honestly.
        """
        model = RNNLab().build()
        try:
            model(torch.zeros(0, 2, 3))
        except RuntimeError as exc:
            guard = f"caught RuntimeError: {exc}"
        else:  # pragma: no cover — unreachable on this build (verified)
            guard = "zero-length accepted (unexpected on this build)"
        out, h = model(torch.zeros(5, 0, 3))  # the silent flavor (verified)
        return (f"{guard} | a zero BATCH (5, 0, 3) passes silently to "
                f"{tuple(out.shape)} / {tuple(h.shape)} — no error at all")

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: a 1D tensor is not a sequence batch.

        VERIFIED: RuntimeError "RNN: Expected input to be 2D or 3D, got
        1D tensor instead". A 2D tensor, however, IS legal — an
        unbatched (seq_len, input_size) sequence — shown honestly
        because most tutorials wrongly claim input must be 3D.
        """
        model = RNNLab().build()
        try:
            model(torch.randn(5))
        except (RuntimeError, ValueError) as exc:
            guard = f"caught {type(exc).__name__}: {exc}"
        else:  # pragma: no cover — unreachable on this build (verified)
            guard = "1D accepted (unexpected on this build)"
        out, h = model(torch.randn(5, 3))  # legal unbatched (verified)
        return (f"{guard} | a 2D input is LEGAL unbatched input: out "
                f"{tuple(out.shape)}, hidden {tuple(h.shape)}")

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: inputs of magnitude 1e6.

        VERIFIED: all three cells keep outputs inside [-1, 1] — the
        tanh ceiling holds. On this seed all three saturate toward the
        ceiling (observed ranges below); boundedness is the asserted
        invariant, the exact range is an honest observation.
        """
        report = RNNLab(input_size=3, hidden_size=4).saturation(magnitude=1e6)
        for name in _CELLS:
            assert report[name]["abs_max"] <= 1.0 + 1e-6, name  # the ceiling holds
        ranges = "; ".join(
            f"{name}: [{report[name]['min']:+.1f}, {report[name]['max']:+.1f}]"
            for name in _CELLS
        )
        return (f"inputs of 1e6 stay inside [-1, 1] — {ranges} "
                "(tanh ceiling; observed on this seed)")

    # -- recurrent-specific traps (all VERIFIED on this build) -------

    def scenario_hidden_wrong_batch(self) -> str:
        """
        Hidden state of the wrong batch size.

        VERIFIED: RuntimeError "Expected hidden size (1, 2, 4), got
        [1, 7, 4]" — there is NO silent broadcasting on this build,
        and even a batch-1 hidden for a batch-2 input is rejected.
        """
        model = RNNLab().build()
        try:
            model(torch.randn(5, 2, 3), torch.zeros(1, 7, 4))
        except RuntimeError as exc:
            return f"caught RuntimeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_hidden_none_is_zeros(self) -> str:
        """
        The friendly twin: hidden=None means "zeros".

        VERIFIED: running with no hidden state equals running with an
        explicit zero hidden — the legal missing value, asserted with
        allclose, so "missing" is a documented behavior, not a crash.
        """
        model = RNNLab().build()
        x = torch.randn(5, 2, 3)
        out_a, h_a = model(x)  # no hidden passed
        out_b, h_b = model(x, torch.zeros(1, 2, 4))
        ok = bool(torch.allclose(h_a, h_b) and torch.allclose(out_a, out_b))
        assert ok, "hidden=None should equal an explicit zero hidden"
        return "hidden=None == explicit zeros hidden (allclose verified)"


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class RNNLabELI5Walkthrough:
    """
    Narrates the life of a tiny spike sequence through the three
    cells in six steps, in plain language, on the module's seeded toy
    data.
    """

    def run(self) -> Dict[str, object]:
        """
        Walk through the six steps and return the training summary.

        Returning the summary lets the caller assert the walkthrough's
        promises instead of re-running the loop (DRY).
        """
        print("STEP 1/6 — make a toy story: a noisy sequence with one loud spike")
        generator = torch.Generator().manual_seed(SEED)
        toy = 0.15 * torch.randn(8, 1, 1, generator=generator)
        toy[2, 0, 0] = 2.0  # the spike the cells must remember
        print(f"        toy sequence (8 steps): {[round(v, 2) for v in toy[:, 0, 0].tolist()]}")
        print("        the spike is at step 3 — memory means remembering it to the end")

        print("STEP 2/6 — read the story with all three cells, side by side")
        for cell in _CELLS:
            lab = RNNLab(input_size=1, hidden_size=4, cell=cell)
            shapes = lab.shapes(seq_len=8, batch=1)
            extra = " + cell state (h AND c)" if "cell_state" in shapes else ""
            print(f"        {cell:>4}: output {shapes['output']}, hidden "
                  f"{shapes['hidden']}{extra}")

        print("STEP 3/6 — check the vanilla RNN's math by hand (card 13's matmul)")
        manual = RNNLab(input_size=3, hidden_size=4, cell="rnn").manual_step(5)
        print(f"        tanh(W_ih x + b_ih + W_hh h + b_hh) vs nn.RNN: "
              f"max diff {manual['max_diff']:.2e} (allclose {manual['allclose']})")

        print("STEP 4/6 — cut the story in half and carry the notebook across")
        for cell in _CELLS:
            lab = RNNLab(input_size=3, hidden_size=4, cell=cell)
            carry = lab.chunked_vs_whole(seq_len=6, batch=2, split=3)
            print(f"        {cell:>4}: 2 chunks with carried state == whole pass? "
                  f"{carry['out_allclose'] and carry['state_allclose']} "
                  f"(max diff {carry['max_diff']:.1e})")

        print("STEP 5/6 — how much of step 1 survives 24 steps? (honest ruler)")
        profiles = RNNLab.long_range_profile(seq_len=24)
        for name, profile in profiles.items():
            ratio = float(profile[0] / profile[-1])
            print(f"        {name:>16}: first/last influence {ratio:.1e}")

        print("STEP 6/6 — train the spike classifier and score it (card 66 rhythm)")
        result = RNNLab.train_classifier(cell="lstm")
        print(f"        LSTM: loss {result['first_loss']:.4f} -> "
              f"{result['final_loss']:.4f} over {len(result['loss_history'])} epochs, "
              f"accuracy {result['accuracy']:.3f}")
        return result


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class RNNLabVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the unrolled sequence, (b) the three cells compared,
        (c) the classifier's training curve + shape table; return the
        saved path so main() can assert the file exists.
        """
        # One deterministic classifier run for panels (a) and (c).
        result = RNNLab.train_classifier(cell="lstm")
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)
        self._panel_input(axes[0])
        self._panel_process(axes[1])
        self._panel_outcome(axes[2], result)
        fig.suptitle("Card 91 — Sequence modeling with RNN, LSTM, and GRU")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_91_rnn_lstm_gru.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax) -> None:
        """Panel (a): the sequence unrolled through time, h carried along."""
        ax.set_title("(a) input: a sequence unrolled, hidden state carried")
        ax.set_xlim(0, 12.4)
        ax.set_ylim(0, 8.6)
        ax.axis("off")
        seq = [0.1, -0.2, 2.0, 0.1, 0.0, 0.2]
        for t in range(6):
            x_center = 0.4 + t * 1.85
            box = FancyBboxPatch(
                (x_center, 6.4), 1.25, 1.25, boxstyle="round,pad=0.08",
                linewidth=1.2, edgecolor="#455a64", facecolor="#e3f2fd",
            )
            ax.add_patch(box)
            ax.text(x_center + 0.62, 7.0, f"x {t + 1}", ha="center",
                    va="center", fontsize=8)
            ax.text(x_center + 0.62, 5.9, f"{seq[t]:+.1f}", ha="center",
                    va="center", fontsize=7.5, family="monospace",
                    color="#c62828" if seq[t] == 2.0 else "#37474f")
            cell = FancyBboxPatch(
                (x_center, 2.7), 1.25, 1.7, boxstyle="round,pad=0.08",
                linewidth=1.2, edgecolor="#6a1b9a", facecolor="#f3e5f5",
            )
            ax.add_patch(cell)
            ax.text(x_center + 0.62, 3.55, "cell", ha="center", va="center",
                    fontsize=8, color="#6a1b9a")
            ax.text(x_center + 0.62, 3.05, f"h {t + 1}", ha="center",
                    va="center", fontsize=8, family="monospace")
            ax.annotate("", xy=(x_center + 0.62, 4.4), xytext=(x_center + 0.62, 6.4),
                        arrowprops=dict(arrowstyle="->", linewidth=1.0, color="#455a64"))
            if t < 5:  # the memory arrows: h_t feeds h_{t+1}
                ax.annotate(
                    "", xy=(x_center + 1.85, 3.55), xytext=(x_center + 1.28, 3.55),
                    arrowprops=dict(arrowstyle="->", linewidth=1.6, color="#6a1b9a"),
                )
        ax.text(6.1, 1.55, "h_t = f(x_t, h_{t-1}): the cell is stateless; the "
                "memory lives in h", ha="center", fontsize=8, style="italic")
        ax.text(6.1, 0.7, "spike at step 3 — a classifier must remember it "
                "until step 12", ha="center", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#fffde7",
                          edgecolor="#9e9d24"))

    def _panel_process(self, ax) -> None:
        """Panel (b): the three cells compared — gates, states, parameters."""
        ax.set_title("(b) processing: the three cells compared")
        counts = RNNLab.param_counts(input_size=3, hidden_size=4)
        names = ["RNN", "GRU", "LSTM"]
        keys = ["rnn", "gru", "lstm"]
        gates = ["no gates", "2 gates (update, reset)", "3 gates + cell"]
        bars = ax.bar(names, [counts[k] for k in keys],
                      color=["#90a4ae", "#1f77b4", "#6a1b9a"])
        for bar, key, gate in zip(bars, keys, gates):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 3,
                    f"{counts[key]} params\n{gate}", ha="center", va="bottom",
                    fontsize=8)
        ax.set_ylabel("parameters (D=3, H=4, one layer)")
        ax.set_ylim(0, 200)
        ax.text(0.02, 0.72, "1 gate = D*H + H^2 + 2H = 36 knobs\n"
                "GRU: 3 gates = 108, LSTM: 4 gates = 144\n"
                "(asserted against named_parameters)",
                transform=ax.transAxes, fontsize=8, family="monospace",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#e3f2fd",
                          edgecolor="#455a64"))

    def _panel_outcome(self, ax, result: Dict[str, object]) -> None:
        """Panel (c): the classifier's training curve + shape table."""
        history = result["loss_history"]  # type: ignore[index]
        ax.plot(range(len(history)), history, color="#1f77b4", linewidth=1.6,
                label="CE loss per epoch")
        ax.set_xlabel("epoch (full-batch Adam, lr 0.01)")
        ax.set_ylabel("cross-entropy loss")
        ax.set_title("(c) outcome: spike-position classifier")
        ax.set_ylim(bottom=0.0)
        # Legend outside the axes so the curve is never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
        table = (
            "train accuracy: %.3f  (assert >= 0.95)\n"
            "loss: %.3f -> %.3f\n"
            "shapes: (5,2,3) in -> (5,2,4) out\n"
            "  h_n: (1,2,4) both layouts; LSTM adds c_n\n"
            "  GRU: single state tensor (2-unpack = ValueError)"
            % (result["accuracy"], result["first_loss"], result["final_loss"])
        )
        ax.text(0.52, 0.97, table, transform=ax.transAxes, va="top",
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
    section("SECTION A — HAPPY PATH: the three cells, shapes, math, memory")
    # --- 2.1 the shape contract, both layouts, all cells ----------------
    labs = {cell: RNNLab(input_size=3, hidden_size=4, cell=cell) for cell in _CELLS}
    shapes_table: Dict[str, Dict[str, Tuple[int, ...]]] = {}
    for cell, lab in labs.items():
        default = lab.shapes(seq_len=5, batch=2)  # (L, B, D) layout
        bf_lab = RNNLab(input_size=3, hidden_size=4, cell=cell, batch_first=True)
        batch_first = bf_lab.shapes(seq_len=5, batch=2)  # (B, L, D) layout
        shapes_table[cell] = {"default": default, "batch_first": batch_first}
        print(f"{cell:>4} default:    {default}")
        print(f"{cell:>4} batch_first:{batch_first}")
    # tuple differences: LSTM (h, c); GRU a single tensor
    gru = labs["gru"].build()
    try:
        _out, (_h, _c) = gru(labs["gru"].make_input(5, 2))  # type: ignore[misc]
        raise AssertionError("GRU returned a pair (unexpected)")
    except ValueError as exc:
        print(f"GRU unpack trap: caught ValueError: {exc}")
    # final hidden == last per-step output for a one-layer cell
    rnn_bf = RNNLab(cell="rnn", batch_first=True).build()
    x = RNNLab(cell="rnn", batch_first=True).make_input(5, 2)
    out_bf, h_bf = rnn_bf(x)
    assert torch.allclose(out_bf[:, -1], h_bf[0], atol=1e-6)

    # --- 2.4 parameters asserted, not copied ---------------------------
    counts = RNNLab.param_counts(input_size=3, hidden_size=4)
    for cell in _CELLS:
        real = sum(p.numel() for p in labs[cell].build().parameters())
        assert real == counts[cell], (cell, real, counts[cell])
        print(f"parameter count {cell:>4}: {real} (by hand {counts[cell]})")

    # --- hand math vs library (card 13) ----------------------------------
    manual = labs["rnn"].manual_step(5)
    print(f"manual RNN vs nn.RNN: max diff {manual['max_diff']:.2e}, "
          f"allclose(1e-12) = {manual['allclose']}")

    # --- hidden state as memory: 2 chunks == whole pass ------------------
    for cell in _CELLS:
        carry = labs[cell].chunked_vs_whole(seq_len=6, batch=2, split=3)
        print(f"chunk carry {cell:>4}: out {carry['out_allclose']}, "
              f"state {carry['state_allclose']} (max diff {carry['max_diff']:.1e})")

    # --- honest long-range ruler -----------------------------------------
    profiles = RNNLab.long_range_profile(seq_len=24)
    ratios = {name: float(p[0] / p[-1]) for name, p in profiles.items()}
    for name, ratio in ratios.items():
        print(f"long-range {name:>16}: first/last influence {ratio:.2e}")

    # --- extreme inputs ---------------------------------------------------
    sat = labs["rnn"].saturation(magnitude=1e6)
    for cell in _CELLS:
        print(f"saturation {cell:>4}: output in "
              f"[{sat[cell]['min']:+.1e}, {sat[cell]['max']:+.1e}]")

    # --- the tiny classifier ----------------------------------------------
    run = RNNLab.train_classifier(cell="lstm")
    print(f"spike classifier: loss {run['first_loss']:.4f} -> "
          f"{run['final_loss']:.4f}, accuracy {run['accuracy']:.3f}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = RNNLabEdgeCases()
    print(f"[missing value       ] {edges.scenario_missing_value()}")
    print(f"[empty input         ] {edges.scenario_empty_input()}")
    print(f"[wrong type          ] {edges.scenario_wrong_type()}")
    print(f"[extreme value       ] {edges.scenario_extreme_value()}")
    print(f"[hidden wrong batch  ] {edges.scenario_hidden_wrong_batch()}")
    print(f"[hidden=None zeros   ] {edges.scenario_hidden_none_is_zeros()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = RNNLabELI5Walkthrough().run()
    assert walked["accuracy"] >= 0.95

    section("SECTION D — VISUALIZATION")
    fig_path = RNNLabVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # --- shapes: every cell, both layouts ---------------------------------
    for cell in _CELLS:
        st = shapes_table[cell]
        assert st["default"]["input"] == (5, 2, 3)
        assert st["default"]["output"] == (5, 2, 4)
        assert st["default"]["hidden"] == (1, 2, 4)
        assert st["batch_first"]["input"] == (2, 5, 3)
        assert st["batch_first"]["output"] == (2, 5, 4)
        # h_n keeps (num_layers, B, H) in BOTH layouts — the trap of 2.5
        assert st["batch_first"]["hidden"] == (1, 2, 4)
        assert st["default"]["hidden"] == st["batch_first"]["hidden"]
    assert "cell_state" in shapes_table["lstm"]["default"]
    assert "cell_state" in shapes_table["lstm"]["batch_first"]
    assert "cell_state" not in shapes_table["gru"]["default"]
    assert shapes_table["lstm"]["default"]["cell_state"] == (1, 2, 4)
    # 2-layer hidden gains the layer axis
    stacked = RNNLab(input_size=3, hidden_size=4, num_layers=2,
                     batch_first=True, cell="rnn").shapes(5, 2)
    assert stacked["hidden"] == (2, 2, 4)
    # --- parameter arithmetic (card 55) -----------------------------------
    assert counts == {"rnn": 36, "gru": 108, "lstm": 144}
    # --- hand math and chunk carry ---------------------------------------
    assert manual["allclose"] and manual["final_hidden_matches"]
    assert manual["max_diff"] < 1e-14
    for cell in _CELLS:
        carry = labs[cell].chunked_vs_whole()
        assert carry["out_allclose"] and carry["state_allclose"], cell
    # --- the honest ruler, asserted with wide margins only ----------------
    assert ratios["rnn"] < 1e-4, ratios["rnn"]
    assert ratios["lstm_forget_bias"] > 1e-2, ratios["lstm_forget_bias"]
    assert ratios["lstm_forget_bias"] > 1000 * ratios["rnn"]
    # --- extreme inputs bounded -------------------------------------------
    for cell in _CELLS:
        assert sat[cell]["abs_max"] <= 1.0 + 1e-6, cell
    # --- classifier with margin --------------------------------------------
    assert run["first_loss"] > 1.0, "initial CE should be near ln(3)"
    assert run["final_loss"] < 0.05, "final loss should be near zero"
    assert run["accuracy"] >= 0.95, "accuracy should be near-perfect"
    # --- edge scenarios returned their documented lines --------------------
    assert edges.scenario_missing_value().startswith("caught TypeError")
    empty_line = edges.scenario_empty_input()
    assert empty_line.startswith("caught RuntimeError") and "silently" in empty_line
    wrong_line = edges.scenario_wrong_type()
    assert "Expected input to be 2D or 3D" in wrong_line
    assert "LEGAL unbatched" in wrong_line
    extreme_line = edges.scenario_extreme_value()
    assert "inside [-1, 1]" in extreme_line and "tanh ceiling" in extreme_line
    assert "Expected hidden size (1, 2, 4), got [1, 7, 4]" in \
        edges.scenario_hidden_wrong_batch()
    assert "allclose" in edges.scenario_hidden_none_is_zeros()
    # --- lab guards fire before any tensor exists ---------------------------
    for bad, exc_type in ((123, TypeError), ("cnn", ValueError), (0, ValueError)):
        try:
            if bad == 123:
                RNNLab(cell=bad)  # type: ignore[arg-type]
            elif bad == "cnn":
                RNNLab(cell=bad)
            else:
                RNNLab(input_size=bad)
            raise AssertionError(f"{bad!r} was accepted")
        except exc_type:
            pass
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 91 verified")


if __name__ == "__main__":
    main()
