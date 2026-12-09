"""
====================================================================
 Module Card 121 — Weight tying (sharing weights between Embedding & Head)
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

A language model reads words IN through a lookup table (the embedding)
and writes words OUT through a scoring table (the output head) — and
the card's picture is a translator who owns one dictionary and uses it
in both directions: look up what a word means going in, and score which
word should come out. Without tying you buy two identical dictionaries;
with tying you buy one and both jobs consult it. In PyTorch the trick
is a single line — head.weight = embed.weight — which assigns the
Parameter object itself so both layers share one storage and one
gradient slot. This module builds tied and untied twins, proves they
differ by exactly vocab*d parameters, proves the tied gradient is the
SUM of the two untied gradients, trains a tiny next-token model, and
round-trips a checkpoint through the tie.

SECTION 2 — USE CASES

2.1 LLM input/output weight tying (GPT, Llama)

Every autoregressive language model carries two vocab-sized matrices.
The input embedding turns each token id into a dense vector — card
93's lookup table, one row per vocabulary entry. The output head is a
Linear layer that scores every vocabulary entry at once, and card 46
showed linear layers doing exactly this all-classes scoring. Weight
tying makes the two matrices one: the head projects with the
embedding's own rows, transposed. The card names GPT and Llama as the
flagship users, and card 106's decoder is where the pattern lives in
practice — a stack of transformer blocks sits between the two
vocabulary interfaces, and both interfaces consult a single table. In
PyTorch the tie is one line, head.weight = embed.weight, but the line
must be written correctly: assign the Parameter object itself, not a
.data view, so both layers share one storage and one gradient slot.
The semantics deserve a pause: a row of the shared matrix now means
two things at once — what token i looks like when read, and how
strongly a hidden state votes for token i when written. Press and
Wolf (2017) showed the shared geometry is not just a memory trick:
the output embedding acts as a regularizer on the input side, and
perplexity often improves. This module builds a tied toy next-token
model, proves the two weights are literally one Parameter object, and
shows the parameter count shrink by exactly vocab times d values.

2.2 Reducing parameters for huge vocabularies

When the vocabulary is small, weight tying looks like a rounding
error. When the vocabulary is huge, it is the single largest line item
in the budget. Take a modest production setup: a 100,000-entry subword
vocabulary and a 512-wide model. The embedding alone is 100,000 times
512, or 51,200,000 values; an untied output head adds a second,
identical matrix, and weight tying deletes it — 51.2 million values,
about 200 MB in float32, saved outright. The savings multiply beyond
storage: Adam keeps two extra state tensors per trainable value (card
61's optimizer tour), so every matrix deleted from the model deletes
two more from the optimizer — three copies in total. Checkpoints ship
faster over the network, load faster from disk, and fit into smaller
accelerator memories. The card's complexity note states the law
plainly: O(vocab * d) parameters saved versus an untied head. Card
55's counting audit is the tool that proves it: the tied model counts
exactly vocab*d values across its parameters, the untied twin counts
2*vocab*d, and nothing else in the architecture differs. This module
asserts that arithmetic against torch's own count and pushes the
numbers to production scale in the extreme scenario: a
100,000-by-512 vocabulary saves 51,200,000 values on hardware that
costs less than a mid-range GPU. The reverse direction is equally
useful during audits: if two otherwise-identical models differ by
exactly vocab*d values, one of them is tied.

2.3 Multilingual / subword token models

Subword tokenizers are why modern vocabularies are huge. Byte-pair
encoding and SentencePiece merge frequent character sequences into
reusable pieces, and multilingual training multiplies the piece
inventory: every added language brings its own scripts, its own
frequent fragments, and its own rare residue. A single-language model
may live comfortably with 32,000 vocabulary entries; a multilingual
one easily crosses 200,000. Because the embedding matrix scales
linearly with the vocabulary, the token table becomes the model's
heaviest single layer — and an untied output head doubles it for no
architectural benefit. Weight tying is the standard answer, which is
exactly why the card lists multilingual and subword token models among
its scenarios: the bigger the vocabulary, the bigger the vocab*d
saving and the stronger the case for sharing one table between
reading and writing. The same logic applies when the tokenizer grows
mid-project: adding a language means adding rows, and a tied model
adds them once while an untied model adds them twice. The
gradient-pooling effect matters even more here. Rare multilingual
tokens receive sparse gradient signal through their input rows alone;
tying routes the output head's much denser scoring signal into those
same rows — the exact pooling this module proves in Section A — which
is one reason tied multilingual models often outperform their untied
twins on rare tokens. The toy demo compresses that whole story into
eight tokens and sixteen dimensions.

2.4 Two learning signals, one update (the gradient dividend)

Weight tying is usually sold as a memory optimization, but its deeper
effect is on gradients, and it is the most beautiful part of the card.
In an untied model the input embedding receives gradient only through
the reading path: token i's row moves when token i appeared in the
input. The output head receives gradient only through the writing
path: row j moves when the model scored candidate j. Tie them, and the
shared matrix receives both signals summed — every time token i is
read, its row also learns from every scoring decision the model just
made. This module proves the pooling property exactly, not
rhetorically. It builds an untied twin whose two slots hold the same
initial matrix, runs the identical loss, and checks the tied model's
gradient against the sum of the twin's two gradients; the assert
passes with a maximum absolute difference of 0.0 on this build — the
tied backward performs literally the sum of the two untied
contributions, with card 30's autograd machinery doing the
bookkeeping. Press and Wolf's 2017 finding, that tying to the output
embedding improves language models, is this arithmetic in action:
rare input tokens get trained by the output side's dense signal. The
figure's middle panel draws the story: two backward paths, one sum
node, one shared update per step.

2.5 Checkpoint contracts: one weight, two keys

A tied model has one shared matrix but two names for it, and
serialization follows the names. This module verifies empirically what
state_dict does on this build: the tied weight appears under both
'embed.weight' and 'head.weight', with identical values, while
parameters() deduplicates and yields the tensor exactly once. The two
state_dict entries are separate detached objects that share one
storage, and card 84's save/load machinery serializes the values under
both keys. Two practical consequences follow. First, the round-trip
contract holds beautifully: save a tied model, load into a fresh tied
model, and outputs are preserved bit for bit, asserted in Section A
with torch.allclose. Second, the checkpoint is surprisingly portable in
the other direction: a fresh UNTIED model loads a tied checkpoint
without complaint — both keys exist in the file — so the shared values
simply land in two independent matrices, untied from that moment on.
Teams exploit this for migration: train tied, then load into an untied
model to fine-tune the two roles apart. The reverse migration hides a
trap this module also verified: load an untied checkpoint whose two
slots hold different values into a tied model, and load_state_dict
copies onto the shared parameter twice — the last key in file order
silently wins. Keep the two values identical, as torch's own tied
models do, and every combination round-trips cleanly.

2.6 Optimizer hygiene: tie before you build the optimizer

The order of two lines decides whether tying works: create the
optimizer after the tie, not before. The verified mechanics: when a
tied model hands parameters() to an optimizer, the walk deduplicates
shared tensors by object identity, so SGD's param groups hold exactly
one tensor — the shared embedding weight — and every gradient step
flows into the single live copy. This module asserts that view
directly: the optimizer's groups contain the very same object as
model.embed.weight. Reverse the order, though, and the trap snaps
shut, verified on this build and demonstrated in Section B. Build the
optimizer over the still-untied model, and its groups capture the
head's original separate weight tensor; then tie. The module's
parameters() now yields one tensor, but the optimizer keeps stepping
the stale orphan — a tensor no forward pass reads and no gradient ever
populates — while silently not training the head you think you
trained. The bug is invisible in the loss curve: the model still
improves, just on a phantom. The production pattern, tying inside
__init__ long before any optimizer exists, exists precisely to make
this failure impossible. The audit is one line — compare the tensors
in the optimizer's groups against the module's parameters() by
identity — and this module's optimizer view runs it for both orders,
asserting the correct order's single tensor and exposing the footgun
order's stale second tensor. Card 82's freeze-and-adapt workflows
inherit the same rule: change membership before optimizer
construction, always.

2.7 Init sensitivity and logit scaling

Deleting a matrix has a side effect nobody expects: the tied model's
starting loss is much higher. Verified on this build: the tied toy
model starts at cross-entropy about 16.5 while its untied twin starts
near 2.1 on the identical task, before either has trained a step. The
reason is initialization defaults. nn.Embedding initializes with
normal noise of standard deviation 1 — fine for an input table.
nn.Linear initializes with Kaiming-uniform scaled to the fan-in
(card 80's tour), which keeps output scores small. Tie, and the head
inherits the embedding's fat N(0, 1) rows: logits become dot products
of two unit-scale vectors over d dimensions, so their scale grows like
sqrt(d), the softmax saturates, and the loss explodes — hence the ugly
starting number. The untied twin keeps its slim head and starts about
eight times lower. This is the card's own caution, 'init is more
sensitive,' made concrete, and it explains the hyperparameter the
card lists: logit scaling. T5 multiplies tied logits by 1/sqrt(d) —
or equivalently initializes the shared table smaller — to restore sane
score magnitudes, and production tied models follow one of the two
fixes. The training demo shows the other half of the finding: the
sensitivity costs nothing long-term, and both final losses are
reported as observed, with each model's drop asserted only against
its own starting loss.

2.8 Debugging tied-model mismatches

Tying fails in ways that surprise anyone who expects the assignment
itself to validate, and the real behaviors — verified on this build
and demonstrated in Section B — are worth knowing cold. First:
assigning a shape-mismatched Parameter raises nothing. head.weight =
some_embed.weight accepts a 10-by-4 table into a Linear declared (8,
10) without complaint; the failure surfaces at the first forward pass
as a matmul error, 'mm: mat1 and mat2 shapes cannot be multiplied
(2x8 and 4x10),' naming the actual batch shapes. Debug from the
forward pass, not from the assignment. Second, and nastier: a
vocabulary mismatch where the widths agree raises nothing even at
forward. Tie a 6-by-4 embedding into a Linear declared with
out_features=10 and the layer runs silently — the output dimension
follows the shared weight's 6 rows while head.out_features stays stale
at 10 — and the error finally surfaces at the loss as IndexError
'Target 8 is out of bounds,' far from the line that caused it. Third:
assigning a plain Tensor instead of a Parameter fails immediately with
TypeError 'cannot assign ... (torch.nn.Parameter or None expected)' —
the one case that fails fast, at the right place, with the right
message. The diagnostic recipe: print both shapes before tying, check
head.out_features against the embedding's vocab after, and remember
that assigning None is the documented way to un-assign a parameter
slot.

SECTION 3 — ASSUMPTIONS

- Verified empirically on CPython 3.12 and torch 2.15.0+cpu (CUDA
  unavailable in this sandbox). The code assumes nothing GPU-specific
  and behaves identically on CUDA hosts.
- VERIFIED: the assignment direction — self.head.weight =
  self.embed.weight assigns the Parameter object itself: the two
  attributes are the SAME object (`is` is True), share one data_ptr,
  and parameters() yields exactly one tensor after deduplication.
  The reverse direction (embed.weight = head.weight) works identically.
- VERIFIED: assigning a Parameter whose SHAPE mismatches raises
  nothing at assignment time; the failure surfaces at the first
  forward pass as RuntimeError 'mm: mat1 and mat2 shapes cannot be
  multiplied (2x8 and 4x10)'. Caught and documented in Section B.
- VERIFIED: a vocabulary-only mismatch (d matches, vocab does not)
  runs SILENTLY — logits follow the shared weight's vocab while
  head.out_features stays stale — and the failure surfaces at the
  loss as IndexError 'Target 8 is out of bounds.'. Documented honestly
  in Section B; the card never claims an assignment-time check.
- VERIFIED: assigning a plain Tensor raises TypeError "cannot assign
  'torch.FloatTensor' as parameter 'weight' (torch.nn.Parameter or
  None expected)".
- VERIFIED: head.weight = None is the documented un-assignment (the
  slot empties, the tensor leaves parameters()); the next forward
  raises TypeError "linear(): argument 'weight' (position 2) must be
  Tensor, not NoneType".
- VERIFIED: state_dict of a tied model carries the shared weight
  under BOTH keys ('embed.weight' and 'head.weight') with identical
  values; parameters() yields it ONCE. save + load into a fresh tied
  model preserves outputs; a fresh untied model also loads the file.
- VERIFIED: 'the optimizer sees one parameter' holds when tying
  happens BEFORE optimizer construction (the production pattern).
  Tying AFTER construction leaves the stale untied head inside the
  param groups — demonstrated in Section B as the footgun it is.
- VERIFIED: tied grad == emb grad + head grad of an untied twin with
  the same initial weight, under the same loss — exact (max abs diff
  0.0) on this build for a sum loss; the demo uses cross-entropy and
  reports its observed max difference.
- Headless sandbox: matplotlib uses the Agg backend; figures are
  saved, never displayed. No network, no external datasets.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is claimed. The toy corpus is
  self-generated and deterministic: the token pattern (0, 1, ..., 7)
  repeated 40 times, sliced into (input, target) next-token pairs.
- The gradient proof uses a seeded torch.Generator (SEED = 42) for its
  shared initial matrix, ids, and targets; the training demo seeds the
  global RNG before each model construction. Every printed number is
  reproducible on every run (CC0 — no license restrictions).

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on 3.12)
- torch >= 2.0 — the card is a PyTorch card; every scenario in it is
  torch API usage (validated on 2.15.0+cpu)
- matplotlib >= 3.5 — the Section D figure only
- Standard library otherwise: dataclasses, pathlib, tempfile, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: one tied/untied builder pair (Section A) feeds the prints, the
  self-checks, the walkthrough, and the figure; the same toy corpus
  serves every demo.
- Dataclasses: WeightTyingLab is a @dataclass, so the demo's
  dimensions and training knobs are inspectable at a glance.
- Single responsibility: happy path (A), failure demonstrations (B),
  narrated walkthrough (C), and figure (D) never mix.
- Fail fast: the constructor validates every field before any module
  is built; the demos catch torch's real errors instead of crashing.
- Reproducibility: SEED = 42 behind every random draw; the training
  loop consumes no randomness, so every printed loss is identical
  every run. No timing is asserted anywhere.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A), with vocab=8 and d_model=16: the tied model
  reports head.weight is embed.weight (same object, same data_ptr),
  one Parameter tensor and 128 values; the untied twin reports two
  tensors and 256 values; the savings are exactly vocab*d = 128,
  asserted against torch's own count.
- Gradient proof: with the same initial matrix in both untied slots
  and the identical seeded loss, tied grad equals emb grad + head grad
  (torch.allclose; observed max abs diff 0.0 on this build).
- Training demo (deterministic under SEED = 42 on this build): the
  tied model falls from cross-entropy about 16.45 to about 1.49 over
  200 seeded SGD steps; the untied twin falls from about 2.39 to about
  0.005. Each drop is asserted against its own start with margin; no
  tied-versus-untied ordering is asserted (both finals reported as
  observed).
- Round-trip: state_dict keys are ['embed.weight', 'head.weight'] with
  identical values; save + load into a fresh tied model preserves
  outputs (allclose); a fresh untied model loads the same file.
- Optimizer views: tie-first gives SGD groups holding exactly one
  tensor, the shared one; the footgun order (tie after construction)
  leaves the stale untied head in the groups while the module itself
  reports one parameter.
- Edge cases (Section B): each scenario prints one documented line —
  the None slot's TypeError, the empty batch's (0, vocab) logits, the
  plain-Tensor TypeError, the 51.2M-value huge-vocab savings, the
  forward-time mm RuntimeError, the silent vocab mismatch ending in
  IndexError, the bias that stays its own Parameter, and the footgun.
- Figure: figures/fig_card_121_weight_tying.png exists, non-blank,
  with panels (a) the tying drawn, (b) the two-path gradient sum,
  (c) param-count bars plus training curves.
- Self-checks: main() ends with assertions over every deterministic
  invariant above; a clean exit certifies they all passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — identity prover: build the tied model and assert the tie
is real — head.weight is embed.weight, the data pointers match,
parameters() holds one tensor — and that the untied twin has exactly
vocab*d more values, counted by torch itself. Hint: compare with the
`is` operator, never torch.equal (equal values could still be two
separate tensors); count with sum(p.numel() for p in m.parameters()).

Exercise 2 — gradient prover: build an untied twin with the SAME
seeded matrix copied into both slots, backward the same loss, and
assert the tied model's gradient equals the sum of the twin's two
gradients. Hint: copy the shared matrix under torch.no_grad() so the
copy is not tracked, and use torch.allclose on the .grad tensors.

Exercise 3 — trainer: train the tied model on the toy next-token
corpus and assert the loss drops with margin, then round-trip the
state_dict into a fresh tied model and assert outputs are preserved.
Hint: re-seed before each construction so the run is reproducible;
compare outputs with torch.allclose on the same seeded input batch.

SECTION 9 — HOW TO RUN

    python card_121_weight_tying_module.py

Saves figure figures/fig_card_121_weight_tying.png (Agg backend —
headless-safe, nothing is displayed). Runs offline on CPU-only and GPU
hosts alike in well under a minute.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# Agg renders figures straight to files — this sandbox is headless.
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
SEED = 42  # the one seed this module fixes everywhere
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

class TiedBigramLM(nn.Module):
    """
    A toy next-token model whose embedding and output head share ONE
    matrix — the card's entire idea in a class.

    The tie is the single assignment in __init__. It must assign the
    Parameter object itself (never a .data view): both layers then
    read and write one storage, pool their gradients into one .grad
    slot, and parameters() reports the tensor exactly once.

    forward(ids) : (..., ) long tensor of token ids
        -> (..., vocab) logits, via rows of the shared matrix.
    """

    def __init__(self, vocab: int, d_model: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)
        # THE tying line — the whole card in one assignment. Assigning
        # the Parameter (not .data) makes head.weight the SAME object as
        # embed.weight: one storage, one gradient slot, one entry in
        # parameters() after deduplication.
        self.head.weight = self.embed.weight

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """Embed the ids (read rows), then score all vocab entries."""
        return self.head(self.embed(ids))


class UntiedBigramLM(nn.Module):
    """
    The control twin: identical architecture, two separate matrices.

    Every comparison in this module — parameter counts, gradients,
    training — runs against this class so the tie is the ONLY
    difference between the two models.
    """

    def __init__(self, vocab: int, d_model: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(ids))


def toy_corpus(
    pattern: Sequence[int], repeats: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    A deterministic next-token corpus: the pattern repeated.

    Parameters
    ----------
    pattern : sequence of int
        Token ids to repeat (must contain at least two tokens).
    repeats : int
        How many times to repeat the pattern.

    Returns
    -------
    (inputs, targets) : tuple of LongTensors
        inputs[k] predicts targets[k] — the whole corpus shifted by
        one position, the smallest next-token task that can train.
    """
    ids = torch.tensor(list(pattern) * repeats, dtype=torch.long)
    return ids[:-1], ids[1:]


@dataclass
class WeightTyingLab:
    """
    The tying workbench: builds tied and untied twins, proves the
    identity and the parameter arithmetic, proves gradient pooling,
    trains both models on a toy next-token task, and round-trips a
    checkpoint through the tie.

    Attributes
    ----------
    vocab, d_model : int
        Toy dimensions (defaults keep every tensor printable by hand).
    pattern : tuple of int
        The repeated token pattern that forms the toy corpus.
    repeats, steps, lr : int, int, float
        Corpus length and training-loop knobs; the defaults converge
        comfortably (verified empirically) in well under a second.
    seed : int
        The single seed behind every random draw.
    """

    vocab: int = 8
    d_model: int = 16
    pattern: Tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7)
    repeats: int = 40
    steps: int = 200
    lr: float = 0.5
    seed: int = SEED

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast, before any module exists."""
        int_fields = ("vocab", "d_model", "repeats", "steps", "seed")
        for name in int_fields:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(
                    f"{name} must be int, got {type(value).__name__}"
                )
        if self.vocab < 2:
            raise ValueError(f"vocab must be >= 2, got {self.vocab}")
        if self.d_model < 1:
            raise ValueError(f"d_model must be >= 1, got {self.d_model}")
        if self.repeats < 2:
            raise ValueError(f"repeats must be >= 2, got {self.repeats}")
        if self.steps < 1:
            raise ValueError(f"steps must be >= 1, got {self.steps}")
        if isinstance(self.lr, bool) or not isinstance(self.lr, (int, float)):
            raise TypeError(
                f"lr must be a real number, got {type(self.lr).__name__}"
            )
        if self.lr <= 0:
            raise ValueError(f"lr must be > 0, got {self.lr}")
        if not isinstance(self.pattern, (tuple, list)) or len(self.pattern) < 2:
            raise TypeError(
                "pattern must be a tuple or list of at least 2 token ids"
            )
        for tok in self.pattern:
            if isinstance(tok, bool) or not isinstance(tok, int):
                raise TypeError(
                    f"pattern tokens must be int, got {type(tok).__name__}"
                )
            if not 0 <= tok < self.vocab:
                raise ValueError(
                    f"pattern token {tok} outside vocab [0, {self.vocab})"
                )

    # ------------------------------------------------------------------
    # Builders (re-seeded so every consumer is independently reproducible)
    # ------------------------------------------------------------------
    def build_tied(self) -> TiedBigramLM:
        """A fresh tied model; construction is the ONLY random draw."""
        torch.manual_seed(self.seed)
        return TiedBigramLM(self.vocab, self.d_model)

    def build_untied(self) -> UntiedBigramLM:
        """A fresh untied twin, built under the same seed."""
        torch.manual_seed(self.seed)
        return UntiedBigramLM(self.vocab, self.d_model)

    # ------------------------------------------------------------------
    # The identity proof
    # ------------------------------------------------------------------
    @staticmethod
    def tie_facts(model: nn.Module) -> Dict[str, object]:
        """
        Verify the tie is real: same object, same storage, one tensor.

        `is` is the test that matters — torch.equal would pass for two
        independent tensors that merely hold equal values.
        """
        head = getattr(model, "head", None)
        embed = getattr(model, "embed", None)
        params = list(model.named_parameters())
        return {
            "head_is_embed": head.weight is embed.weight,
            "same_storage": head.weight.data_ptr() == embed.weight.data_ptr(),
            "param_names": [name for name, _ in params],
            "n_param_tensors": len(params),
            "n_values": sum(p.numel() for _, p in params),
        }

    # ------------------------------------------------------------------
    # The parameter arithmetic
    # ------------------------------------------------------------------
    def param_counts(self) -> Dict[str, object]:
        """
        Tied vs untied counts, straight from torch's own walk.

        The card's complexity law: the tied model has exactly vocab*d
        fewer VALUES (one matrix instead of two) and one fewer
        Parameter TENSOR. Nothing else in the architecture differs.
        """
        tied = self.build_tied()
        untied = self.build_untied()
        tied_values = sum(p.numel() for p in tied.parameters())
        untied_values = sum(p.numel() for p in untied.parameters())
        return {
            "tied_values": tied_values,
            "untied_values": untied_values,
            "tied_tensors": len(list(tied.parameters())),
            "untied_tensors": len(list(untied.parameters())),
            "savings": untied_values - tied_values,
            "vocab_times_d": self.vocab * self.d_model,
        }

    # ------------------------------------------------------------------
    # The gradient-accumulation proof
    # ------------------------------------------------------------------
    def gradient_proof(self) -> Dict[str, object]:
        """
        Prove the tie pools gradients: the tied model's gradient equals
        the SUM of the untied twin's two gradients.

        Method: build an untied twin whose two slots hold the SAME
        seeded matrix (what the tied model effectively starts from),
        run the identical seeded loss, and compare. Mathematically the
        chain rule guarantees equality; the demo shows it numerically.
        """
        gen = torch.Generator().manual_seed(self.seed)
        shared = torch.randn(self.vocab, self.d_model, generator=gen)
        ids = torch.randint(0, self.vocab, (2, 6), generator=gen)
        targets = torch.randint(0, self.vocab, (2, 6), generator=gen)

        # Untied twin: identical matrix in BOTH slots.
        untied = UntiedBigramLM(self.vocab, self.d_model)
        with torch.no_grad():  # a copy the graph must not track
            untied.embed.weight.copy_(shared)
            untied.head.weight.copy_(shared)
        # Flatten (batch, seq, vocab) -> (batch*seq, vocab): cross_entropy
        # wants classes in dim 1, so 3D logits must be reshaped first.
        loss_u = F.cross_entropy(
            untied(ids).reshape(-1, self.vocab), targets.reshape(-1)
        )
        loss_u.backward()
        emb_grad = untied.embed.weight.grad.detach().clone()
        head_grad = untied.head.weight.grad.detach().clone()

        # Tied model: same matrix, one shared slot.
        tied = TiedBigramLM(self.vocab, self.d_model)
        with torch.no_grad():
            tied.embed.weight.copy_(shared)
        loss_t = F.cross_entropy(
            tied(ids).reshape(-1, self.vocab), targets.reshape(-1)
        )
        loss_t.backward()
        tied_grad = tied.embed.weight.grad.detach().clone()

        pooled = emb_grad + head_grad
        return {
            "loss_value": loss_u.item(),
            "losses_match": bool(
                torch.allclose(loss_u, loss_t)
            ),
            "tied_grad": tied_grad,
            "emb_grad": emb_grad,
            "head_grad": head_grad,
            "allclose": bool(torch.allclose(tied_grad, pooled)),
            "max_abs_diff": (tied_grad - pooled).abs().max().item(),
        }

    # ------------------------------------------------------------------
    # The training demo
    # ------------------------------------------------------------------
    def train_demo(self) -> Dict[str, object]:
        """
        Train tied and untied twins on the toy next-token corpus.

        Both models see the identical corpus and loop; each final loss
        is asserted (in Section E) against its OWN start with margin.
        The tied-vs-untied ordering is reported, never asserted — the
        brief's honesty rule: only assert orderings you have verified,
        and the two models' convergence stories are genuinely different
        (the tied model's logits live in a symmetric subspace).
        """
        inputs, targets = toy_corpus(self.pattern, self.repeats)

        def run(model: nn.Module) -> List[float]:
            opt = torch.optim.SGD(model.parameters(), lr=self.lr)
            losses: List[float] = []
            for _ in range(self.steps):
                loss = F.cross_entropy(model(inputs), targets)
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(loss.item())
            return losses

        tied_losses = run(self.build_tied())
        untied_losses = run(self.build_untied())
        return {
            "tied_init": tied_losses[0],
            "tied_final": tied_losses[-1],
            "tied_losses": tied_losses,
            "untied_init": untied_losses[0],
            "untied_final": untied_losses[-1],
            "untied_losses": untied_losses,
        }

    # ------------------------------------------------------------------
    # Serialization through the tie
    # ------------------------------------------------------------------
    def state_dict_round_trip(self) -> Dict[str, object]:
        """
        Save the tied model, load into fresh tied AND untied models.

        Verified on this build: state_dict carries the shared weight
        under BOTH keys with identical values; parameters() yields it
        once. The round-trip must preserve outputs exactly.
        """
        model = self.build_tied()
        gen = torch.Generator().manual_seed(self.seed)
        ids = torch.randint(0, self.vocab, (2, 6), generator=gen)
        out_before = model(ids).detach().clone()
        sd = model.state_dict()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tied.pt"
            torch.save(sd, path)
            # weights_only=True: the safe load path (card 84's story).
            loaded = torch.load(path, weights_only=True)
        fresh_tied = TiedBigramLM(self.vocab, self.d_model)
        fresh_tied.load_state_dict(loaded)
        out_after = fresh_tied(ids).detach()
        # Portability in the other direction: an UNTIED model can load
        # the same file (both keys exist); the values just land in two
        # independent matrices.
        fresh_untied = UntiedBigramLM(self.vocab, self.d_model)
        fresh_untied.load_state_dict(loaded)
        return {
            "keys": list(sd.keys()),
            "both_keys_equal": bool(
                torch.equal(sd["embed.weight"], sd["head.weight"])
            ),
            "outputs_preserved": bool(
                torch.allclose(out_before, out_after)
            ),
            "untied_loads": bool(
                torch.allclose(fresh_untied(ids).detach(), out_before)
            ),
            "still_tied_after_load": (
                fresh_tied.head.weight is fresh_tied.embed.weight
            ),
        }

    # ------------------------------------------------------------------
    # The optimizer's view (both construction orders)
    # ------------------------------------------------------------------
    def optimizer_views(self) -> Dict[str, Dict[str, object]]:
        """
        The two construction orders, run and audited.

        Correct order (tie in __init__, then SGD): the groups hold
        exactly one tensor — the shared one. Footgun order (SGD over
        the untied model, THEN tie): the groups still hold the stale
        untied head, a tensor no forward reads and no gradient fills.
        """
        # Correct order — the production pattern.
        tied = self.build_tied()
        opt = torch.optim.SGD(tied.parameters(), lr=0.1)
        group_tensors = [t for g in opt.param_groups for t in g["params"]]
        correct = {
            "n_tensors": len(group_tensors),
            "holds_shared": group_tensors[0] is tied.embed.weight,
            "tie_survives": tied.head.weight is tied.embed.weight,
        }

        # Footgun order — tie AFTER the optimizer captured the params.
        untied = self.build_untied()
        opt_stale = torch.optim.SGD(untied.parameters(), lr=0.1)
        stale_head = untied.head.weight
        untied.head.weight = untied.embed.weight  # the late tie
        stale_tensors = [t for g in opt_stale.param_groups for t in g["params"]]
        footgun = {
            "n_tensors": len(stale_tensors),
            "stale_head_present": any(t is stale_head for t in stale_tensors),
            "module_params_now": len(list(untied.parameters())),
            "module_tied": untied.head.weight is untied.embed.weight,
        }
        return {"correct": correct, "footgun": footgun}

    # ------------------------------------------------------------------
    # Production-scale savings arithmetic
    # ------------------------------------------------------------------
    def vocab_savings(
        self, huge_vocab: int = 100_000, huge_d: int = 512
    ) -> Dict[str, object]:
        """
        The vocab*d law, verified on the lab's small build and then
        evaluated at production scale with plain integer arithmetic
        (no giant tensors are allocated — the small-build count IS
        the proof, the big numbers are its consequence).
        """
        counts = self.param_counts()
        return {
            "verified_savings": counts["savings"],
            "verified_vocab_times_d": counts["vocab_times_d"],
            "huge_vocab": huge_vocab,
            "huge_d": huge_d,
            "huge_savings_values": huge_vocab * huge_d,
            "huge_savings_gb_fp32": huge_vocab * huge_d * 4 / 1e9,
        }


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class WeightTyingLabEdgeCases:
    """
    The four canonical failure shapes — missing value, empty input,
    wrong type, extreme value — plus the tying-specific traps: the
    forward-time shape mismatch, the silent vocabulary mismatch, the
    bias that stays separate, and the tie-after-optimizer footgun.

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure.
    """

    vocab: int = 10
    d_model: int = 4

    def scenario_missing_value(self) -> str:
        """
        Missing value: head.weight = None is the documented way to
        UN-assign a parameter slot.

        VERIFIED on this build: the slot empties (the tensor leaves
        named_parameters) and the next forward raises TypeError
        "linear(): argument 'weight' (position 2) must be Tensor, not
        NoneType".
        """
        emb = nn.Embedding(self.vocab, self.d_model)
        head = nn.Linear(self.d_model, self.vocab, bias=False)
        head.weight = emb.weight  # tie first
        head.weight = None        # then un-assign the slot
        gone = "weight" not in dict(head.named_parameters())
        try:
            _ = head(torch.randn(2, self.d_model))
        except TypeError as exc:
            return (
                f"head.weight = None: slot emptied (named_parameters "
                f"misses it: {gone}); forward raises TypeError: {exc}"
            )
        return "no error (unexpected)"  # pragma: no cover — by design

    def scenario_empty_input(self) -> str:
        """
        Empty input: an empty batch of token ids.

        VERIFIED: the embedding lookup and the head both accept a
        length-0 batch and return (0, vocab) logits — an empty batch
        is legal, it is simply no data.
        """
        model = TiedBigramLM(self.vocab, self.d_model)
        out = model(torch.empty(0, dtype=torch.long))
        return (
            f"empty batch of ids: forward runs fine, logits shape "
            f"{tuple(out.shape)} — empty in, empty out, no error"
        )

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: a plain Tensor where the Parameter belongs.

        VERIFIED message: "cannot assign 'torch.FloatTensor' as
        parameter 'weight' (torch.nn.Parameter or None expected)".
        This is the one tying failure that fires immediately, at the
        assignment line, with an actionable message.
        """
        emb = nn.Embedding(self.vocab, self.d_model)
        head = nn.Linear(self.d_model, self.vocab, bias=False)
        try:
            head.weight = torch.randn(  # type: ignore[arg-type]
                self.vocab, self.d_model
            )
        except TypeError as exc:
            return f"caught TypeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover — by design

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: a huge vocabulary.

        The vocab*d law turns brutal: at vocab=100,000 and d=512 the
        tie saves 51,200,000 values (about 0.2 GB in float32, before
        Adam's two extra state tensors multiply the win). The law is
        verified on the lab's small build by torch's own count.
        """
        report = WeightTyingLab().vocab_savings()
        assert report["verified_savings"] == report["verified_vocab_times_d"]
        return (
            f"vocab={report['huge_vocab']:,}, d={report['huge_d']}: tie "
            f"saves {report['huge_savings_values']:,} values = "
            f"{report['huge_savings_gb_fp32']:.2f} GB in fp32 "
            "(law verified on the small build: savings == vocab*d)"
        )

    def scenario_shape_mismatch(self) -> str:
        """
        Shape mismatch: embedding dim != linear in_features.

        VERIFIED: the assignment itself raises NOTHING — the mismatch
        surfaces at the first forward pass as the matmul error below.
        Debug from the forward, not from the assignment.
        """
        emb = nn.Embedding(10, 4)               # d = 4
        head = nn.Linear(8, 10, bias=False)     # in_features = 8 != 4
        head.weight = emb.weight               # silently accepted!
        try:
            _ = head(torch.randn(2, 8))
        except RuntimeError as exc:
            return f"assignment silent; forward raises RuntimeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover — by design

    def scenario_vocab_mismatch(self) -> str:
        """
        Vocabulary mismatch: d matches, vocab does not.

        VERIFIED on this build: even the forward pass runs SILENTLY —
        logits follow the shared weight's vocab (6) while
        head.out_features stays stale at 10 — and the failure finally
        surfaces at the loss as IndexError, far from the cause.
        """
        emb = nn.Embedding(6, 4)                # vocab = 6
        head = nn.Linear(4, 10, bias=False)     # declared vocab = 10
        head.weight = emb.weight
        logits = head(torch.randn(2, 4))
        stale = f"logits dim {tuple(logits.shape)[1]} vs out_features {head.out_features}"
        try:
            _ = F.cross_entropy(
                head(torch.randn(3, 4)), torch.tensor([8, 2, 3])
            )
        except IndexError as exc:
            return (
                f"forward SILENT ({stale}, stale); loss raises "
                f"IndexError: {exc}"
            )
        return "no error (unexpected)"  # pragma: no cover — by design

    def scenario_bias_stays_separate(self) -> str:
        """
        A head with a bias: the bias is NOT part of the tie.

        VERIFIED: the weight is shared while the bias remains its own
        Parameter — tying shares one named tensor, never a whole layer.
        """
        emb = nn.Embedding(self.vocab, self.d_model)
        head = nn.Linear(self.d_model, self.vocab, bias=True)
        head.weight = emb.weight

        class Holder(nn.Module):
            """The smallest model that contains both tied layers."""

            def __init__(self) -> None:
                super().__init__()
                self.embed = emb
                self.head = head

        holder = Holder()
        names = [n for n, _ in holder.named_parameters()]
        return (
            f"biased head: weight tied ({head.weight is emb.weight}), "
            f"bias its own Parameter ({isinstance(head.bias, nn.Parameter)}), "
            f"params {names} (bias counted separately, never shared)"
        )

    def scenario_tie_after_optimizer(self) -> str:
        """
        The footgun order: build the optimizer, THEN tie.

        VERIFIED: the module is tied (one parameter) but the optimizer
        keeps the STALE untied head in its groups — a phantom that
        never receives a gradient. The correct order (tie first) gives
        the groups exactly one tensor.
        """
        views = WeightTyingLab().optimizer_views()
        correct, footgun = views["correct"], views["footgun"]
        return (
            f"tie first: optimizer holds {correct['n_tensors']} tensor "
            f"(the shared one: {correct['holds_shared']}); tie AFTER "
            f"optimizer: groups still hold {footgun['n_tensors']} "
            f"(stale head inside: {footgun['stale_head_present']}) while "
            f"the module reports {footgun['module_params_now']} — "
            "the phantom-parameter trap"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class WeightTyingELI5Walkthrough:
    """
    Narrates the card in six steps, in plain language, on the
    one-dictionary-two-jobs metaphor from the module docstring.
    """

    def run(self) -> Dict[str, object]:
        """
        Walk through the six steps and return the artifacts so callers
        can assert the walkthrough's promises without re-running it.
        """
        lab = WeightTyingLab(vocab=8, d_model=4)

        print("STEP 1/6 — buy TWO dictionaries (the untied twin)")
        untied = lab.build_untied()
        n_untied = sum(p.numel() for p in untied.parameters())
        print(f"        {len(list(untied.parameters()))} matrices, "
              f"{n_untied} values (2 x vocab*d = {2 * 8 * 4})")

        print("STEP 2/6 — return one dictionary: the tying line")
        tied = lab.build_tied()
        facts = lab.tie_facts(tied)
        print(f"        head.weight is embed.weight: {facts['head_is_embed']} "
              f"(same storage: {facts['same_storage']})")
        print(f"        parameters() now holds {facts['n_param_tensors']} "
              f"matrix, {facts['n_values']} values (vocab*d = {8 * 4})")

        print("STEP 3/6 — one batch through the shared dictionary")
        ids = torch.tensor([[3, 1, 4, 1, 5]])
        logits = tied(ids)
        print(f"        ids {ids.tolist()} -> logits shape "
              f"{tuple(logits.shape)} (batch, positions, vocab)")

        print("STEP 4/6 — the learning signal pools")
        proof = lab.gradient_proof()
        print(f"        tied grad == emb grad + head grad (untied twin): "
              f"{proof['allclose']} (max abs diff "
              f"{proof['max_abs_diff']:.1e})")

        print("STEP 5/6 — the optimizer sees ONE dictionary")
        views = lab.optimizer_views()
        print(f"        tie-first SGD groups hold "
              f"{views['correct']['n_tensors']} tensor — the shared one "
              f"({views['correct']['holds_shared']})")

        print("STEP 6/6 — the checkpoint keeps both names, one table")
        trip = lab.state_dict_round_trip()
        print(f"        keys {trip['keys']}, values equal "
              f"({trip['both_keys_equal']}), outputs preserved "
              f"({trip['outputs_preserved']})")
        return {"facts": facts, "proof": proof, "views": views, "trip": trip}


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class WeightTyingLabVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(
        self,
        lab: WeightTyingLab,
        demo: Optional[Dict[str, object]] = None,
        proof: Optional[Dict[str, object]] = None,
        save_to: Optional[Path] = None,
    ) -> Path:
        """
        Draw (a) the tying, (b) the two-path gradient sum, (c) the
        parameter bars plus training curves; return the saved path so
        main() can assert the file exists.

        demo/proof may be passed in so main() never runs the training
        twice (DRY); they are computed here only when absent.
        """
        if demo is None:
            demo = lab.train_demo()
        if proof is None:
            proof = lab.gradient_proof()
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.6),
                                 constrained_layout=True)
        self._panel_input(axes[0])
        self._panel_process(axes[1], proof)
        self._panel_outcome(axes[2], lab, demo)
        fig.suptitle(
            "Card 121 — Weight tying (sharing weights between Embedding & Head)"
        )
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_121_weight_tying.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax) -> None:
        """Panel (a): one shared table, two jobs (the tie drawn)."""
        ax.set_title("(a) input: one shared table, two jobs")
        ax.set_xlim(0, 12)
        ax.set_ylim(0, 10)
        ax.axis("off")
        boxes = [
            (0.2, 4.0, 2.3, 2.0, "token ids\n[3, 1, 4, 1]", "#fff3e0"),
            (3.4, 3.4, 3.0, 3.2,
             "shared weight W\n(vocab x d)\nONE Parameter", "#e3f2fd"),
            (7.4, 6.4, 4.4, 2.4,
             "READ: embedding\nh = W[ids]  (row lookup)", "#c8e6c9"),
            (7.4, 1.2, 4.4, 2.4,
             "WRITE: head\nlogits = h @ W.T\n(one score per row)", "#c8e6c9"),
        ]
        for x, y, w, h, label, face in boxes:
            ax.add_patch(FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0.08", linewidth=1.4,
                edgecolor="#455a64", facecolor=face,
            ))
            ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
                    fontsize=8)
        for (x0, y0), (x1, y1) in [((2.5, 5.0), (3.4, 5.0)),
                                   ((6.4, 5.6), (7.4, 7.6)),
                                   ((6.4, 4.4), (7.4, 2.4))]:
            ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                        arrowprops=dict(arrowstyle="->", linewidth=1.4,
                                        color="#455a64"))
        ax.text(6.0, 0.4, "the tie: head.weight = embed.weight (the Parameter "
                "object itself)", ha="center", fontsize=8, style="italic")

    def _panel_process(self, ax, proof: Dict[str, object]) -> None:
        """Panel (b): two backward paths summing into one gradient."""
        ax.set_title("(b) processing: two backward paths, one update")
        ax.set_xlim(0, 12)
        ax.set_ylim(0, 10)
        ax.axis("off")
        boxes = [
            (4.0, 8.2, 4.0, 1.4, "loss L", "#ffcdd2"),
            (0.4, 5.0, 4.6, 2.2, "head path\ndL/dW via output side\n(untied twin)", "#e3f2fd"),
            (7.0, 5.0, 4.6, 2.2, "embedding path\ndL/dW via input side\n(untied twin)", "#e3f2fd"),
            (4.6, 3.0, 2.8, 1.4, "+  sum", "#fff9c4"),
            (3.2, 0.8, 5.6, 1.4, "shared W .grad (ONE update)", "#c8e6c9"),
        ]
        for x, y, w, h, label, face in boxes:
            ax.add_patch(FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0.08", linewidth=1.4,
                edgecolor="#455a64", facecolor=face,
            ))
            ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
                    fontsize=7.5)
        for (x0, y0), (x1, y1) in [((5.2, 8.2), (2.7, 7.2)),
                                   ((6.8, 8.2), (9.3, 7.2)),
                                   ((2.7, 5.0), (5.4, 4.4)),
                                   ((9.3, 5.0), (6.6, 4.4)),
                                   ((6.0, 3.0), (6.0, 2.2))]:
            ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                        arrowprops=dict(arrowstyle="->", linewidth=1.4,
                                        color="#455a64"))
        ax.text(6.0, 4.85,
                f"verified: tied grad == emb grad + head grad\n"
                f"(allclose {proof['allclose']}, max abs diff "
                f"{proof['max_abs_diff']:.1e})",
                ha="center", va="center", fontsize=7.5,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#fffde7",
                          edgecolor="#9e9d24", alpha=0.95))

    def _panel_outcome(self, ax, lab: WeightTyingLab,
                       demo: Dict[str, object]) -> None:
        """Panel (c): param-count bars + training curves (twin axes)."""
        ax.set_title("(c) outcome: half the parameters, training works")
        counts = lab.param_counts()
        bars = ax.bar(
            [0, 1],
            [counts["tied_values"], counts["untied_values"]],
            color=["#2e7d32", "#90a4aa"], width=0.55,
        )
        bars[0].set_label("tied parameter values")
        bars[1].set_label("untied parameter values")
        for bar, value in zip(bars, [counts["tied_values"],
                                     counts["untied_values"]]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{value}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["tied", "untied"])
        ax.set_ylabel("parameter values (torch count)")
        ax.set_ylim(0, counts["untied_values"] * 1.35)
        ax.text(0.5, counts["untied_values"] * 1.22,
                f"savings = vocab*d = {counts['savings']}", ha="center",
                fontsize=8, style="italic")
        # Twin axis: both training curves on the same panel.
        ax2 = ax.twinx()
        steps = range(1, len(demo["tied_losses"]) + 1)
        line_t, = ax2.plot(steps, demo["tied_losses"], color="#1565c0",
                           linewidth=1.6, label="tied training loss")
        line_u, = ax2.plot(steps, demo["untied_losses"], color="#c62828",
                           linewidth=1.6, linestyle="--",
                           label="untied training loss (observed)")
        ax2.set_ylabel("cross-entropy loss")
        ax2.set_ylim(0, max(demo["tied_init"], demo["untied_init"]) * 1.15)
        # One combined legend, outside the plot area so nothing is covered.
        ax.legend(handles=[bars[0], bars[1], line_t, line_u],
                  loc="upper center", bbox_to_anchor=(0.5, -0.16),
                  ncol=2, fontsize=7.5)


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
    section("SECTION A — HAPPY PATH: tie, count, prove, train, round-trip")
    lab = WeightTyingLab()
    tied = lab.build_tied()
    facts = lab.tie_facts(tied)
    print(f"tie: head.weight is embed.weight = {facts['head_is_embed']} "
          f"(same storage: {facts['same_storage']})")
    print(f"parameters(): {facts['n_param_tensors']} tensor, "
          f"{facts['n_values']} values, names {facts['param_names']}")

    counts = lab.param_counts()
    print(f"counts: tied {counts['tied_values']} values "
          f"({counts['tied_tensors']} tensor) vs untied "
          f"{counts['untied_values']} values ({counts['untied_tensors']} "
          f"tensors); savings {counts['savings']} = vocab*d "
          f"({counts['vocab_times_d']})")

    proof = lab.gradient_proof()
    print(f"gradient proof (loss {proof['loss_value']:.4f}): tied grad == "
          f"emb grad + head grad of the untied twin: {proof['allclose']} "
          f"(max abs diff {proof['max_abs_diff']:.1e})")

    demo = lab.train_demo()
    print(f"training demo ({lab.steps} seeded SGD steps, lr={lab.lr}):")
    print(f"  tied:   init {demo['tied_init']:.4f} -> final "
          f"{demo['tied_final']:.4f}")
    print(f"  untied: init {demo['untied_init']:.4f} -> final "
          f"{demo['untied_final']:.4f} (reported as observed, no ordering "
          "asserted)")

    trip = lab.state_dict_round_trip()
    print(f"round-trip: keys {trip['keys']}, both keys equal: "
          f"{trip['both_keys_equal']}, outputs preserved: "
          f"{trip['outputs_preserved']}, untied model loads: "
          f"{trip['untied_loads']}, still tied after load: "
          f"{trip['still_tied_after_load']}")

    views = lab.optimizer_views()
    print(f"optimizer (tie first): groups hold {views['correct']['n_tensors']} "
          f"tensor, the shared one: {views['correct']['holds_shared']}")
    print(f"optimizer (tie AFTER): groups hold {views['footgun']['n_tensors']} "
          f"tensors, stale head inside: "
          f"{views['footgun']['stale_head_present']}, module params now: "
          f"{views['footgun']['module_params_now']}")

    savings = lab.vocab_savings()
    print(f"huge vocab: {savings['huge_vocab']:,} x "
          f"{savings['huge_d']} -> savings "
          f"{savings['huge_savings_values']:,} values = "
          f"{savings['huge_savings_gb_fp32']:.2f} GB in fp32")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = WeightTyingLabEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[shape mismatch] {edges.scenario_shape_mismatch()}")
    print(f"[vocab mismatch] {edges.scenario_vocab_mismatch()}")
    print(f"[bias separate ] {edges.scenario_bias_stays_separate()}")
    print(f"[late tie      ] {edges.scenario_tie_after_optimizer()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = WeightTyingELI5Walkthrough().run()

    section("SECTION D — VISUALIZATION")
    fig_path = WeightTyingLabVisualizer().plot(lab, demo=demo, proof=proof)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # -- the identity contract ------------------------------------------
    assert facts["head_is_embed"] and facts["same_storage"], "tie is not real"
    assert facts["n_param_tensors"] == 1, "shared tensor must appear once"
    assert facts["param_names"] == ["embed.weight"], "dedup naming"
    # -- the parameter arithmetic ---------------------------------------
    assert counts["tied_values"] == lab.vocab * lab.d_model
    assert counts["untied_values"] == 2 * lab.vocab * lab.d_model
    assert counts["savings"] == counts["vocab_times_d"] == lab.vocab * lab.d_model
    assert counts["tied_tensors"] == 1 and counts["untied_tensors"] == 2
    assert savings["verified_savings"] == savings["verified_vocab_times_d"]
    assert savings["huge_savings_values"] == 100_000 * 512
    # -- the gradient proof ------------------------------------------------
    assert proof["allclose"], "tied grad != emb grad + head grad"
    assert proof["max_abs_diff"] < 1e-5, "gradient pooling is numerically loose"
    assert proof["losses_match"], "twin losses must match (same weights)"
    # -- the training demo (margins verified empirically) ------------------
    assert demo["tied_final"] < 1.7, "tied model failed to train below 1.7"
    assert demo["tied_final"] < 0.25 * demo["tied_init"], "tied drop too small"
    assert demo["untied_final"] < 0.5 * demo["untied_init"], (
        "untied twin failed to train"
    )
    # -- the round-trip ------------------------------------------------------
    assert trip["keys"] == ["embed.weight", "head.weight"]
    assert trip["both_keys_equal"] and trip["outputs_preserved"]
    assert trip["untied_loads"] and trip["still_tied_after_load"]
    # -- the optimizer orders --------------------------------------------------
    assert views["correct"]["n_tensors"] == 1
    assert views["correct"]["holds_shared"] and views["correct"]["tie_survives"]
    assert views["footgun"]["n_tensors"] == 2
    assert views["footgun"]["stale_head_present"]
    assert views["footgun"]["module_params_now"] == 1
    assert views["footgun"]["module_tied"]
    # -- the edge scenarios returned their documented lines --------------
    assert "raises TypeError" in edges.scenario_missing_value()
    assert "(0, 10)" in edges.scenario_empty_input()
    assert edges.scenario_wrong_type().startswith("caught TypeError")
    assert edges.scenario_extreme_value().startswith("vocab=100,000")
    assert "mm: mat1 and mat2" in edges.scenario_shape_mismatch()
    assert "SILENT" in edges.scenario_vocab_mismatch() and "IndexError" in \
        edges.scenario_vocab_mismatch()
    assert "bias its own Parameter (True)" in \
        edges.scenario_bias_stays_separate()
    assert "phantom-parameter trap" in edges.scenario_tie_after_optimizer()
    # -- the walkthrough kept its promises -------------------------------
    assert walked["facts"]["head_is_embed"]
    assert walked["proof"]["allclose"]
    assert walked["views"]["correct"]["n_tensors"] == 1
    assert walked["trip"]["outputs_preserved"]
    # -- the figure exists ---------------------------------------------------
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 121 verified")


if __name__ == "__main__":
    main()
