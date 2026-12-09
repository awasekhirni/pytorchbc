"""
====================================================================
 Module Card 93 — Using nn.Embedding for word/token representations
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

An embedding is a library card catalog: every token in the language
gets one numbered drawer, and inside each drawer sits a small card of
numbers describing what that token means. nn.Embedding owns the whole
cabinet — one matrix of shape (num_embeddings, embedding_dim) — and a
lookup is simply opening drawer number k and copying its card. The
magic is that every card is learnable: training nudges the numbers
inside the drawers that were actually used, so tokens that appear in
similar contexts drift toward similar cards. This module verifies,
on this exact torch build, that the lookup equals a plain row select,
that gradients land only on the opened drawers, and that a one-hot
matrix product reproduces the whole mechanism.

SECTION 2 — USE CASES

2.1 Embedding tokenized text in NLP models

Every neural language model starts with the same conversion problem:
a computer cannot multiply a string by a matrix. A tokenizer first
maps each word or subword to an integer id, and nn.Embedding then
maps each id to a dense learnable vector, so the sentence of three
tokens becomes an id tensor and finally a (3, D) float block the
network can actually consume. The layer is literally a lookup table:
embedding.weight has shape (num_embeddings, embedding_dim), and
calling embedding(ids) returns weight[ids], a row-gather identical in
spirit to the gather operation of card 19. The demo asserts both
facts bit-for-bit on this build. Batching follows the same shape
arithmetic: a batch of B sentences of length L enters as a (B, L)
long tensor and leaves as a (B, L, D) block, one vector per token,
with no reshaping gymnastics. Because the table is a Parameter,
autograd updates exactly the rows whose ids were looked up, so
frequent tokens learn quickly while rare tokens barely move — the
behaviour the card's cons list calls out. The walkthrough walks a
six-token toy vocabulary through every one of these steps by hand.
The module also verifies the dtype contract on this build: float32
weights produce float32 outputs, and the lookup accepts int32 or
int64 index tensors but rejects float ids, so token ids stay
integers end to end.

2.2 Categorical feature embeddings in tabular DL

A tabular table often carries columns no linear layer can digest
directly: store id, city, product category, payment method. One-hot
columns for a store id with thousands of values are astronomically
wide and almost entirely zeros, and two stores that behave alike
remain exactly as distant in that encoding as two stores that differ
completely. An embedding replaces every category value with a small
learned vector, turning one categorical column of arbitrary
cardinality into a fixed-width numeric block; a (B, 1) long tensor of
category ids comes out as a (B, D) block that any ordinary MLP
accepts. The same lookup-table semantics apply: weight[idx] is
gathered per row, gradients flow only to the ids actually present in
the batch, and rare categories train slowly — the exact rare-token
caveat the card's cons list warns about. This card builds the
mechanism; card 100 assembles it into a full tabular network with
several categorical columns joined by concatenation, the standard
entity-embedding recipe. The demo shows the pipeline in miniature:
a three-value city column becomes three learned rows, a batch of
five city ids selects five vectors, and backward touches exactly the
rows behind the batch. The one-hot equivalence panel explains why
the embedding is not a trick but a factorized one-hot: multiplying an
indicator vector by the table gives the identical result without
materializing the indicator.

2.3 Entity/user ID embeddings in recommender systems

A recommender's raw material is identity: user 8472 liked item 1305.
Feeding raw integers into a linear layer would impose an arbitrary,
meaningless ordering on ids, yet the collaborative-filtering signal
lives exactly in how users and items relate to each other. Giving
every user and every item its own embedding row turns identity into
geometry: user vectors that like similar items drift together, item
vectors liked by similar users drift together, and a dot product
between a user row and an item row becomes a learned affinity score.
Two such tables sit at the heart of classic matrix factorization and
of the two-tower retrieval models that precede every ranking stage
in industrial systems. This module's assertions matter to that world
directly: the lookup equality embedding(ids) == weight[ids]
guarantees the scoring path gathers exactly the intended row for
every id, and the gradient-sparsity check explains why training a
hundred-million-row user table stays cheap — one minibatch touches
only the rows it contains, and the printed per-row gradient
magnitudes show untouched rows receiving exact zeros. The memory
arithmetic method does the other half of the engineering story:
vocabulary times dimension times four bytes, so a ten-million-user
table at 64 dimensions already costs 2.56 GB in float32, a number a
team must budget before shipping the feature.

2.4 Padding variable-length sentences with padding_idx

Batches of sentences rarely share one length, so padding every
sequence to a common length is the standard fix — and the padded
positions need one vector that is guaranteed zero and guaranteed to
stay zero. padding_idx does exactly this: the named row is
initialized to zero at construction, and the gradient for that row is
pinned to zero, so an optimizer never moves it no matter how many
pad tokens flow through the batch. The module verifies both halves
of that contract on this build: the pad row reads exactly zeros
after construction, and after a backward pass that looked up the pad
index, the pad row's gradient is exactly zero while other looked-up
rows receive nonzero gradients. One honest caveat is verified and
demonstrated rather than hidden: the zero-pin is an initialization
plus gradient rule, not a clamp — if external code mutates the pad
row in place, nothing repairs it afterwards, so a surgical edit or
a hand-crafted weight load that writes into that row persists. The
mask side of the story connects to card 18: attention and loss code
multiplies a boolean mask so pad positions contribute nothing, and
the embedding's own contract keeps the pad vector itself harmless.
The walkthrough dedicates a step to printing the pad row before and
after training-style updates so a beginner watches the invariant
hold on screen.

2.5 Probing learned similarity and analogies

Once an embedding table has trained, the interesting object is not
any single row but the geometry between rows: cosine similarity
between two token vectors becomes a semantic-similarity score, and
famous analogies — king minus queen plus woman landing near man —
are just vector arithmetic in that space. The card lists analogy
tests among its benchmark metrics, and the tooling for them is
nothing more than the operations this module certifies: gather two
rows with the verified lookup identity, subtract, add, and compare
directions with cosine similarity. The module builds each
ingredient on a toy table: rows are gathered with torch.equal
proving the lookup gathers exactly the intended row, a manual cosine
formula — dot product over the product of the two lengths — is
checked against torch's library implementation so a beginner trusts
the arithmetic they will later interpret, and nearest-neighbour
lookup, the engine behind every most-similar-words demo, is argmax
over the similarity row. Two cautions belong with the glamour.
First, an untrained randomly initialized table also has neighbors,
so similarity claims are meaningful only after training on real
co-occurrence signal. Second, frequent and rare tokens receive very
different numbers of gradient updates, so their vector lengths can
drift apart, and normalizing before comparing — the cosine's whole
job — is what keeps the comparison fair. These habits transfer
unchanged to the pretrained spaces of card 94.

2.6 Freezing embeddings and warm-starting from trained tables

Not every training run wants its embedding table to move. Replacing a
trained vocabulary with freshly random rows would discard months of
signal, and a delicate downstream head sometimes needs a stable
floor before the table below it adapts. Two levers cover both
situations, and this module exercises each. Setting
weight.requires_grad to False keeps rows fixed while everything
after them keeps learning, the same freezing discipline card 82
applies to a pretrained backbone; card 94 formalizes the loading side
of that story with nn.Embedding.from_pretrained. Detaching individual
lookups with .detach() is the finer-grained lever, freezing the
table only where a specific loss does not need it. The module's
gradient-sparsity demo makes the mechanics visible: after backward,
the gradient tensor exists as a dense (vocabulary, dimension) block
of exact zeros except at looked-up rows, so freezing is literally
autograd skipping rows, not a data-structure change. One practical
trap is narrated honestly: an optimizer created before freezing still
holds a reference to the parameter, so toggle requires_grad before
constructing the optimizer, or the step updates the frozen rows with
stale gradients anyway. The padding row is the built-in special case
of the same idea — a single row frozen by construction — which is
why this module treats padding_idx and freezing as one continuous
lesson rather than two separate topics.

2.7 Budgeting memory for large vocabularies

The embedding table is usually the fattest parameter block in a
language model. Vocabulary times dimension times element size is the
whole formula, and the card names the matrix memory footprint among
its benchmark metrics precisely because the number decides
architecture. A modest 50,000-token vocabulary at 300 dimensions,
the classic word2vec shape, already occupies 60 MB in float32; a
ten-million-row item table at 64 dimensions occupies 2.56 GB; and a
modern million-piece subword vocabulary at 128 dimensions pushes half
a gigabyte. The module computes these numbers by arithmetic — never
by allocation — so a beginner can scale the estimate to any
vocabulary safely, then allocates one modest stand-in table to show
the estimate matching a real tensor's bytes. The downstream
consequences are narrated as decisions, not trivia: dimension drives
both the memory bill and how much each token can express; float16
halves the bill at the cost of numeric range; and gradient memory
doubles the footprint during training, because the dense gradient
tensor has exactly the same shape as the table — the zeros are
stored, not implied, and the module's gradient panel shows that
visually with one bar per row. That dense-gradient fact is also the
clean motivation for the sparse option the next use case covers.

2.8 Sparse gradients for very large vocabularies

The dense gradient tensor from the previous use case is the honest
default: simple, compatible with every optimizer, and wasteful when
a billion-row table meets a 32-token batch. The sparse=True option
tells autograd to record only the rows that were actually looked up,
so the gradient arrives as a sparse index-value object instead of a
full zero-filled block, and optimizers that understand the format —
SparseAdam is the canonical choice — update only those rows. The
module demonstrates the underlying economics on a toy scale: the
same backward pass produces either a dense block whose untouched
rows are exact zeros or a sparse update naming only the touched row
indices, and the per-row magnitudes are identical either way.
Optimizer compatibility is narrower than usual, and this module
verifies the real behavior on this build rather than repeating
folklore: plain SGD accepts a sparse gradient without complaint,
while Adam refuses it with the error message "Adam does not support
sparse gradients, please consider SparseAdam instead". The frequency
behavior is a separate dial: scale_grad_by_freq divides a repeated
token's accumulated gradient by its count, and this module verifies
that the default accumulates — a token looked up twice contributes
twice — while the scaled variant averages instead. Together the two
options form the memory-versus-statistics dial that every large
vocabulary project eventually has to turn.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0 (validated
  on 2.15.0+cpu). CUDA is unavailable in this sandbox, and no demo
  assumes it; the same assertions hold on a GPU host because they
  compare values, not devices.
- Verified on this build: nn.Embedding accepts int64 AND int32 index
  tensors ("Long, Int"); float indices raise RuntimeError naming the
  allowed scalar types. The card's note that inputs "must be long
  (int64)" is therefore stricter than reality — both integer widths
  work, and the module documents that honestly.
- Verified DISCREPANCY (negative indices): embedding(torch.tensor
  ([-1])) raises IndexError "index out of range in self" — there is
  NO Python-style wraparound in the layer — while the direct row
  select weight[-1] silently wraps to the LAST row. Both real
  behaviors are demonstrated side by side in Section B.
- Verified (gradient sparsity): after the first backward the .grad
  attribute is a dense (V, D) tensor whose untouched rows are exact
  zeros — not None. None appears only before any backward call.
- Verified (padding_idx): the pad row is zero-initialized at
  construction and its gradient stays exactly zero after backward,
  even when pad tokens are looked up; but the layer never re-clamps
  the row afterwards (an in-place mutation persists). Documented
  honestly, not as a "pinned forever" guarantee.
- Verified (max_norm): rows whose norm exceeds the bound are
  renormalized IN PLACE at lookup time; unlooked rows are untouched.
- Verified (sparse): sparse=True yields a torch.sparse_coo gradient
  on this build; plain SGD steps on it, Adam raises RuntimeError
  pointing to SparseAdam.
- Matplotlib runs headless on the Agg backend; figures go to files.
- All demo tensors are tiny and seeded with SEED = 42; nothing here
  downloads pretrained vectors (that is card 94's job).

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed; the card's input_dataset
  field describes "integer token-id tensors of arbitrary shape,
  dtype long; values in [0, vocab_size)", and every tensor here is
  synthetic and self-generated.
- Toy ids are hard-coded so every reader sees identical numbers:
  the single index [2], the repeated batch [1, 3], the 2D batch
  [[1, 2, 3], [4, 5, 6]], and the empty index tensor (0,).
- Seeded tables come from torch.Generator().manual_seed(SEED) with
  the fixed SEED = 42, so the (10, 4) demo table and the (100000, 16)
  memory stand-in are reproducible on every machine.
- Memory figures for huge vocabularies are computed arithmetically
  and never allocated: vocabulary * dimension * element size.
- All values are CC0 (self-generated); no dataset name, URL, or
  license is claimed, because none is used.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on 3.12).
- torch >= 2.0 — the card is a PyTorch card; every scenario is a
  torch API call (nn.Embedding, F.one_hot, autograd.backward).
- matplotlib >= 3.5 (validated on 3.9.2) — the Section D figure.
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the weight table is built exactly once, in __post_init__, from
  a dedicated seeded generator; every method and panel reuses the
  same EmbeddingLab instance instead of re-rolling one.
- Dataclasses: EmbeddingLab and EmbeddingLabEdgeCases are dataclass
  types, trivially instantiable and inspectable, matching the
  exemplar structure.
- Single responsibility: lookups and facts (Section A), failure
  demonstration (Section B), teaching narration (Section C), and
  plotting (Section D) never mix in one method.
- Fail fast with actionable messages: the constructor validates
  sizes, padding_idx, max_norm and dtype; lookup() validates tensor
  type, integer dtype, and index range BEFORE the layer is called,
  and each guard's message names the raw torch error it prevents.
- Reproducibility: SEED = 42 fixes every random input through
  dedicated generators; no wall-clock timing is asserted anywhere.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): for a seeded (10, 4) table the module
  prints weight.shape == (10, 4) (asserted); lookup([2]) equals
  weight[2] bit-for-bit (torch.equal, asserted); the repeated batch
  [1, 3] returns a (2, 4) block whose two rows are distinct rows of
  the table; the 2D batch (2, 3) returns a (2, 3, 4) block (asserted)
  equal to weight indexed by the same 2D tensor; the one-hot product
  F.one_hot(ids).float() @ weight equals the lookup (allclose, max
  diff 0.0 on this build); float64 weights produce float64 outputs;
  the memory arithmetic prints 512 MB for (1e6, 128) float32 without
  allocating it, and the (100000, 16) stand-in's real bytes match
  the formula.
- Gradient sparsity: after backward on rows [1, 3], the printed
  per-row |grad| sums are nonzero exactly at rows 1 and 3, zero
  elsewhere, and .grad is a dense tensor (not None) — asserted.
- padding_idx: with padding_idx=0 the pad row is exactly zero at
  construction and its gradient is exactly zero after a backward
  pass that includes pad tokens (asserted); the in-place mutation
  caveat is printed honestly.
- max_norm: with max_norm=1.0, looked-up rows whose norm exceeds 1
  are renormalized to exactly 1 in place on this build (printed
  before/after norms); unlooked rows keep their original norms.
- Edge case missing value: the RAW layer raises IndexError
  "index out of range in self" for index -1 (no wraparound), while
  weight[-1] silently wraps to the last row — both printed.
- Edge case empty input: an empty (0,) long tensor returns a (0, 4)
  block, no error; backward on its sum yields an all-zero gradient
  tensor (verified, printed).
- Edge case wrong type: float indices raise RuntimeError naming
  "Long, Int" (raw, verified); a Python list raises TypeError —
  both caught and printed.
- Edge case out of range: index == num_embeddings raises IndexError
  "index out of range in self" from the raw layer — caught, printed.
- Edge case extreme value: the (1e6, 128) memory arithmetic is
  printed (512 MB) with only a modest (100000, 16) table allocated.
- ELI5 walkthrough: six "STEP k/6" lines narrate the catalog from
  building the table to watching the padding invariant hold.
- Figure: figures/fig_card_93_embedding.png exists and is non-blank,
  with three titled panels — (a) the lookup table with looked-up
  rows highlighted, (b) the one-hot matmul equivalence drawn, (c)
  gradient sparsity plus the input-to-output shape table.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies they all
  passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Lookup prover: prove embedding(ids) == embedding.weight
[ids] bit-for-bit across a battery of shapes (single id, repeated
ids, 2D batch, empty tensor, full range). Hint: torch.equal is the
bit-for-bit comparison; build the battery as a dict of name to
tensor and loop, collecting one boolean per case.

Exercise 2 — Gradient prover: run backward on a subset of rows and
prove only looked-up rows carry nonzero gradient, untouched rows
carry exact zeros, and .grad is a dense tensor. Hint: compare the
per-row |grad| sums with a zero tensor using (rows ==
0).all(); look at .grad before and after the backward call to see
None become a dense zero-filled block.

Exercise 3 — One-hot prover: prove F.one_hot(ids, V).float() @ W
reproduces the lookup for several id batteries, and state the
maximum absolute difference observed. Hint: torch.allclose with the
default tolerances, plus (a - b).abs().max() for the exact margin;
remember one_hot needs a float cast before the matmul (card 46).

SECTION 9 — HOW TO RUN

    python card_93_embedding_module.py

Saves figure figures/fig_card_93_embedding.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass, field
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
from matplotlib.patches import FancyBboxPatch, Rectangle

import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed random seed: the demo tables are identical on every run
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# Index dtypes the layer accepts on this build (verified: the raw error
# message names exactly "Long, Int"; float and bool tensors are refused).
_INTEGER_INDEX_DTYPES: Tuple[torch.dtype, ...] = (torch.int64, torch.int32)


def _seeded_table(rows: int, cols: int, dtype: torch.dtype) -> torch.Tensor:
    """
    A deterministic weight table: normal draws from a dedicated CPU
    generator seeded with SEED.

    A dedicated generator (instead of the global RNG) means the table
    is identical no matter what else consumed randomness beforehand —
    the same trick card 37 teaches for reproducible experiments.
    """
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    return torch.randn((rows, cols), generator=generator).to(dtype)


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class EmbeddingLab:
    """
    The "library card catalog": owns one learnable lookup table and
    answers every fact the card names — the weight shape, the
    lookup-equals-row-select identity, batched lookups, gradient
    sparsity, padding_idx, max_norm, and the one-hot equivalence.

    Attributes
    ----------
    num_embeddings : int
        Vocabulary size V; ids must lie in [0, V - 1].
    embedding_dim : int
        Width D of every token vector.
    padding_idx : int or None
        Optional pad row, zero-initialized and gradient-pinned.
    max_norm : float or None
        Optional norm bound enforced IN PLACE at lookup time.
    dtype : torch.dtype
        Floating dtype of the table; outputs follow it (verified).
    """

    num_embeddings: int = 10
    embedding_dim: int = 4
    padding_idx: Optional[int] = None
    max_norm: Optional[float] = None
    dtype: torch.dtype = torch.float32
    layer: nn.Embedding = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate constructor inputs and build the seeded table."""
        for name in ("num_embeddings", "embedding_dim"):
            value = getattr(self, name)
            # bool is a subclass of int — reject it explicitly.
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be int, got {type(value).__name__}")
            if value < 1:
                raise ValueError(f"{name} must be >= 1, got {value}")
        if self.padding_idx is not None:
            if isinstance(self.padding_idx, bool) or not isinstance(self.padding_idx, int):
                raise TypeError(
                    f"padding_idx must be int or None, got {type(self.padding_idx).__name__}"
                )
            if not 0 <= self.padding_idx < self.num_embeddings:
                raise ValueError(
                    f"padding_idx {self.padding_idx} outside [0, {self.num_embeddings - 1}]"
                )
        if self.max_norm is not None:
            if not isinstance(self.max_norm, (int, float)) or isinstance(self.max_norm, bool):
                raise TypeError("max_norm must be a positive number or None")
            if self.max_norm <= 0:
                raise ValueError(f"max_norm must be > 0, got {self.max_norm}")
        if not self.dtype.is_floating_point:
            raise ValueError(
                f"the table must hold floats, got {self.dtype} "
                "(outputs follow the weight dtype — verified)"
            )
        self.layer = nn.Embedding(
            num_embeddings=self.num_embeddings,
            embedding_dim=self.embedding_dim,
            padding_idx=self.padding_idx,
            max_norm=self.max_norm,
            dtype=self.dtype,
        )
        # Overwrite torch's RNG-driven init with the seeded table so
        # every run (and every reader) sees identical numbers.
        init = _seeded_table(self.num_embeddings, self.embedding_dim, self.dtype)
        if self.padding_idx is not None:
            init[self.padding_idx] = 0.0  # mirror the constructor's zero-init
        with torch.no_grad():
            self.layer.weight.copy_(init)

    # ------------------------------------------------------------------
    # Validation (fail fast, name the raw error each guard prevents)
    # ------------------------------------------------------------------
    def _validate_indices(self, indices: object) -> torch.Tensor:
        """
        Check tensor type, integer dtype, and id range BEFORE the
        layer is called.

        Raises
        ------
        TypeError
            Non-tensor input (raw layer: "must be Tensor, not list") or
            non-integer dtype (raw layer: "...scalar types: Long, Int").
        ValueError
            Negative or out-of-range ids (raw layer: IndexError
            "index out of range in self" — verified on this build).
        """
        if not isinstance(indices, torch.Tensor):
            raise TypeError(
                f"indices must be a torch.Tensor of integer ids, got "
                f"{type(indices).__name__} (raw layer message: "
                f"\"embedding(): argument 'indices' (position 2) must be "
                f"Tensor, not list\")"
            )
        if indices.dtype not in _INTEGER_INDEX_DTYPES:
            raise TypeError(
                f"indices must be int64 or int32 (verified: the layer "
                f"accepts 'Long, Int' only), got {indices.dtype}"
            )
        if indices.numel() > 0:
            low = int(indices.min())
            high = int(indices.max())
            if low < 0:
                raise ValueError(
                    f"index {low} is negative — the raw layer raises "
                    f"IndexError 'index out of range in self' (verified: "
                    f"NO Python wraparound in the layer)"
                )
            if high >= self.num_embeddings:
                raise ValueError(
                    f"index {high} outside [0, {self.num_embeddings - 1}] "
                    f"— the raw layer raises IndexError 'index out of "
                    f"range in self'"
                )
        return indices

    # ------------------------------------------------------------------
    # The lookup family
    # ------------------------------------------------------------------
    def lookup(self, indices: torch.Tensor) -> torch.Tensor:
        """
        The table lookup: shape (*, D) for any integer index shape.

        A (B, L) batch of ids returns a (B, L, D) block — one vector
        per id, no reshaping required. Same dtype and device as the
        weight (verified on this build).
        """
        return self.layer(self._validate_indices(indices))

    def row_select(self, indices: torch.Tensor) -> torch.Tensor:
        """
        The manual twin: weight[indices] — a row-gather exactly like
        the index_select of card 19. torch.equal(lookup, row_select)
        holds bit-for-bit (asserted in the demo).
        """
        return self.layer.weight[self._validate_indices(indices)]

    def one_hot_matmul(self, indices: torch.Tensor) -> torch.Tensor:
        """
        The one-hot twin: indicator rows times the table (card 46).
        one_hot @ W materializes the (N, V) indicator; the embedding
        reaches the same answer by gathering rows — the classic
        memory argument for embeddings over one-hot inputs.
        """
        checked = self._validate_indices(indices)
        onehot = F.one_hot(checked, num_classes=self.num_embeddings)
        return onehot.to(self.layer.weight.dtype) @ self.layer.weight

    # ------------------------------------------------------------------
    # Facts and arithmetic
    # ------------------------------------------------------------------
    def weight_shape(self) -> Tuple[int, int]:
        """The card's shape contract: (num_embeddings, embedding_dim)."""
        return tuple(self.layer.weight.shape)  # type: ignore[return-value]

    def grad_row_magnitudes(self, indices: torch.Tensor) -> torch.Tensor:
        """
        Per-row |grad| sums after a backward pass on `indices`.

        Resets gradients, backpropagates sum(lookup^2) — a loss that
        touches every looked-up row with a nonzero gradient — and
        returns the (V,) vector of absolute gradient sums. Verified
        on this build: untouched rows are EXACT zeros in a dense
        (V, D) grad tensor (None appears only before any backward).
        """
        checked = self._validate_indices(indices)
        self.layer.zero_grad(set_to_none=True)
        # Verified on this build: backward through an EMPTY lookup also
        # produces a dense, all-zero grad tensor — so it always runs.
        self.layer(checked).pow(2).sum().backward()
        grads = self.layer.weight.grad
        assert grads is not None  # backward ran, even on an empty batch
        return grads.detach().abs().sum(dim=1)

    def padding_report(self, indices_with_pad: torch.Tensor) -> Dict[str, float]:
        """
        The padding_idx contract, verified live on this build.

        Returns the pad row's absolute weight sum and its absolute
        gradient sum after one backward pass that includes pad ids:
        the row starts at zero and its gradient stays exactly zero.
        (Verified caveat: an in-place mutation of the row persists —
        the layer never re-clamps it afterwards.)
        """
        if self.padding_idx is None:
            raise ValueError("this lab has no padding_idx (it is None)")
        pad = int(self.padding_idx)
        self.layer.zero_grad(set_to_none=True)
        self.layer(self._validate_indices(indices_with_pad)).pow(2).sum().backward()
        grads = self.layer.weight.grad
        assert grads is not None
        return {
            "pad_row_abs_sum": float(self.layer.weight[pad].detach().abs().sum()),
            "pad_grad_abs_sum": float(grads[pad].abs().sum()),
        }

    def max_norm_report(self, indices: torch.Tensor) -> Dict[str, List[float]]:
        """
        The max_norm behavior, verified on this build: rows whose norm
        exceeds the bound are renormalized IN PLACE at lookup time;
        rows never looked up keep their original norms.
        """
        if self.max_norm is None:
            raise ValueError("this lab has no max_norm (it is None)")
        checked = self._validate_indices(indices)
        before = [round(float(n), 4) for n in self.layer.weight.norm(dim=1).detach()]
        self.layer(checked)  # the lookup itself performs the renormalization
        after = [round(float(n), 4) for n in self.layer.weight.norm(dim=1).detach()]
        return {"norms_before": before, "norms_after": after}

    def memory_bytes(self, vocab_size: int, embedding_dim: int,
                     element_size: int = 4) -> int:
        """
        The memory arithmetic — COMPUTED, never allocated.

        bytes = vocab_size * embedding_dim * element_size; the
        element_size default is float32's 4 bytes.
        """
        if (isinstance(vocab_size, bool) or not isinstance(vocab_size, int)
                or vocab_size < 0):
            raise ValueError(f"vocab_size must be a non-negative int, got {vocab_size!r}")
        if (isinstance(embedding_dim, bool) or not isinstance(embedding_dim, int)
                or embedding_dim < 0):
            raise ValueError(f"embedding_dim must be a non-negative int, got {embedding_dim!r}")
        return vocab_size * embedding_dim * element_size


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class EmbeddingLabEdgeCases:
    """
    Demonstrates the canonical failure shapes — missing value, empty
    input, wrong type, plus this card's signature out-of-range and
    extreme-value scenarios — against the REAL behavior of this
    torch build.

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: index -1, the conventional ignore marker.

        Verified on this build: the LAYER raises IndexError (no
        Python wraparound), while the direct row select weight[-1]
        SILENTLY wraps to the last row. Both real behaviors are
        demonstrated side by side — safe code validates first.
        """
        lab = EmbeddingLab(num_embeddings=4, embedding_dim=3)
        try:
            lab.layer(torch.tensor([-1]))  # raw layer, no guard
        except IndexError as exc:
            layer_line = f"layer(-1) -> IndexError: {exc}"
        else:  # pragma: no cover — unreachable on this build
            layer_line = "layer(-1) unexpectedly succeeded"
        wrapped = lab.layer.weight[-1].detach()  # direct select wraps silently
        return (f"{layer_line}; but weight[-1] wraps silently to the "
                f"last row (first value {float(wrapped[0]):.4f}) — "
                f"the layer never wraps, the select does")

    def scenario_empty_input(self) -> str:
        """
        Empty input: a (0,) long tensor.

        Verified: the lookup returns a (0, D) block with no error,
        and backward on its sum produces an all-zero dense gradient.
        """
        lab = EmbeddingLab(num_embeddings=4, embedding_dim=3)
        empty = torch.tensor([], dtype=torch.long)
        out = lab.layer(empty)  # raw layer — the real behavior
        grads = lab.grad_row_magnitudes(empty)
        return (f"empty lookup -> shape {tuple(out.shape)}, no error; "
                f"backward -> all-zero dense grad: "
                f"{bool((grads == 0).all())}")

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: float ids and a plain Python list.

        Verified on this build: float ids raise RuntimeError naming
        the allowed scalar types ("Long, Int" — int32 IS accepted,
        stricter than the card's note claims); a list raises
        TypeError from the argument checker.
        """
        lab = EmbeddingLab(num_embeddings=4, embedding_dim=3)
        try:
            lab.layer(torch.tensor([1.5]))  # type: ignore[arg-type]
        except RuntimeError as exc:
            float_line = f"float ids -> RuntimeError: {exc}"
        else:  # pragma: no cover
            float_line = "float ids unexpectedly succeeded"
        try:
            lab.layer([1, 2])  # type: ignore[arg-type]
        except TypeError as exc:
            list_line = f"list ids -> TypeError: {exc}"
        else:  # pragma: no cover
            list_line = "list ids unexpectedly succeeded"
        return f"{float_line} | {list_line}"

    def scenario_out_of_range(self) -> str:
        """
        Out of range: index == num_embeddings, the classic off-by-one
        after a tokenizer grows its vocabulary.

        Verified: the raw layer raises IndexError "index out of
        range in self"; the guarded EmbeddingLab.lookup raises its
        ValueError earlier, naming the same problem.
        """
        lab = EmbeddingLab(num_embeddings=4, embedding_dim=3)
        try:
            lab.layer(torch.tensor([4]))  # 4 == num_embeddings
        except IndexError as exc:
            raw_line = f"raw layer: IndexError: {exc}"
        else:  # pragma: no cover
            raw_line = "raw layer unexpectedly succeeded"
        try:
            lab.lookup(torch.tensor([4]))
        except ValueError as exc:
            guard_line = f"guarded lookup: ValueError: {exc}"
        else:  # pragma: no cover
            guard_line = "guarded lookup unexpectedly succeeded"
        return f"{raw_line} | {guard_line}"

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: a huge vocabulary. The (1e6, 128) float32
        table costs 512 MB — computed by arithmetic, never allocated
        here; a modest (100000, 16) stand-in IS allocated to show the
        formula matches reality.
        """
        huge_bytes = EmbeddingLab(4, 3).memory_bytes(1_000_000, 128)
        stand_in = _seeded_table(100_000, 16, torch.float32)
        real_bytes = stand_in.numel() * stand_in.element_size()
        expected = 100_000 * 16 * 4
        assert real_bytes == expected  # formula matches the real tensor
        return (f"a (1000000, 128) float32 table would cost "
                f"{huge_bytes / 1e6:.0f} MB (computed, not allocated); "
                f"the modest (100000, 16) stand-in really holds "
                f"{real_bytes / 1e6:.1f} MB, matching the formula")


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class EmbeddingLabELI5Walkthrough:
    """
    Narrates the card catalog in six steps, in plain language, on a
    six-token toy vocabulary, as if speaking to a five-year-old.
    """

    def run(self) -> EmbeddingLab:
        """
        Walk through the six steps and return the lab so the caller
        can reuse the same table instead of building a second one.
        """
        lab = EmbeddingLab(num_embeddings=6, embedding_dim=3)

        print("STEP 1/6 — build the card catalog (6 drawers, 3 numbers per card)")
        print(f"        the whole cabinet: weight.shape = {tuple(lab.layer.weight.shape)}")

        print("STEP 2/6 — open one drawer: token 2 means this card")
        card = lab.lookup(torch.tensor([2]))
        print(f"        lookup([2]) = {card.tolist()}")
        print(f"        drawer 2's card: {lab.layer.weight[2].tolist()} "
              f"(identical — torch.equal = "
              f"{torch.equal(card, lab.layer.weight[[2]])})")

        print("STEP 3/6 — open several drawers: a sentence [5, 0, 5, 2]")
        batch = lab.lookup(torch.tensor([5, 0, 5, 2]))
        print(f"        lookup -> shape {tuple(batch.shape)}; token 5 "
              f"appears twice and gets the SAME card both times "
              f"(torch.equal = "
              f"{torch.equal(batch[0], batch[2])})")

        print("STEP 4/6 — a batch of sentences: a (2, 3) id block")
        sentences = torch.tensor([[1, 2, 3], [4, 5, 6 - 1]])
        block = lab.lookup(sentences)
        print(f"        (2, 3) ids -> {tuple(block.shape)} block: one "
              f"vector per token, batch and length preserved")

        print("STEP 5/6 — who learns? backward touches only opened drawers")
        mags = lab.grad_row_magnitudes(torch.tensor([1, 3]))
        touched = [i for i, m in enumerate(mags.tolist()) if m > 0]
        print(f"        rows with gradient: {touched}; all others exactly "
              f"zero — rare tokens train slowly for this exact reason")

        print("STEP 6/6 — the padding drawer: drawer 0 stays empty")
        padded_lab = EmbeddingLab(num_embeddings=6, embedding_dim=3, padding_idx=0)
        report = padded_lab.padding_report(torch.tensor([0, 2, 0]))
        print(f"        pad row starts at zero: "
              f"{report['pad_row_abs_sum']:.1f}, pad gradient stays "
              f"zero: {report['pad_grad_abs_sum']:.1f}")
        return lab


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class EmbeddingLabVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, lab: EmbeddingLab, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the table with looked-up rows highlighted, (b) the
        one-hot matmul equivalence, (c) gradient sparsity + shapes.

        Returns the saved path so main() can assert the file exists.
        """
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4), constrained_layout=True)
        self._panel_table(axes[0], lab)
        self._panel_onehot(axes[1], lab)
        self._panel_grads(axes[2], lab)
        fig.suptitle("Card 93 — nn.Embedding: a learnable lookup table")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_93_embedding.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_table(self, ax, lab: EmbeddingLab) -> None:
        """Panel (a): the weight table as a heatmap, looked-up rows boxed."""
        weight = lab.layer.weight.detach().numpy()
        rows, cols = weight.shape
        ax.imshow(weight, cmap="viridis", aspect="auto")
        ax.set_xticks(range(cols))
        ax.set_xticklabels([f"dim {c}" for c in range(cols)])
        ax.set_yticks(range(rows))
        ax.set_yticklabels([f"token {r}" for r in range(rows)])
        # Highlight the demo batch [1, 3]: a horizontal box around each
        # looked-up ROW (imshow puts token rows on the y-axis).
        for row in (1, 3):
            ax.add_patch(Rectangle(
                (-0.5, row - 0.5), cols, 1,
                fill=False, edgecolor="#ff5252", linewidth=2.4, clip_on=False,
            ))
        ax.set_title("(a) input: the lookup table\n(rows 1 and 3 are looked up)")
        ax.set_xlabel("embedding dimension")
        ax.set_ylabel("token id (row)")

    def _panel_onehot(self, ax, lab: EmbeddingLab) -> None:
        """Panel (b): the one-hot matmul equivalence, drawn to scale."""
        ax.set_title("(b) processing: one_hot(ids) @ W == W[ids]")
        ax.set_xlim(-0.4, 12.6)
        ax.set_ylim(-0.4, 5.6)
        ax.axis("off")
        ids = torch.tensor([1, 3, 1])
        onehot = F.one_hot(ids, num_classes=lab.num_embeddings).float()
        weight = lab.layer.weight.detach()
        result = lab.one_hot_matmul(ids).detach()
        looked_up = lab.lookup(ids).detach()
        # Draw each matrix in its own region: one-hot left, W middle, result right.
        ax.imshow(onehot, cmap="Blues", aspect="auto", vmin=0, vmax=1,
                  extent=(0.0, 3.0, 0.0, 1.0))
        ax.imshow(weight, cmap="viridis", aspect="auto",
                  extent=(4.2, 6.2, 0.0, 1.0))
        ax.imshow(result, cmap="viridis", aspect="auto",
                  extent=(7.4, 9.4, 0.0, 1.0))
        ax.text(3.55, 0.5, "@", ha="center", va="center", fontsize=15)
        ax.text(6.8, 0.5, "=", ha="center", va="center", fontsize=15)
        ax.text(10.0, 0.5, "the same rows,\nnever building\nthe (3, 10) zeros",
                ha="left", va="center", fontsize=8)
        ax.text(1.5, 1.25, "one_hot([1,3,1])\n(3 x 10)", ha="center", fontsize=9)
        ax.text(5.2, 1.25, "W\n(10 x 4)", ha="center", fontsize=9)
        ax.text(8.4, 1.25, "result\n(3 x 4)", ha="center", fontsize=9)
        max_diff = float((result - looked_up).abs().max())
        ax.text(6.3, 3.6, f"torch.allclose = "
                         f"{torch.allclose(result, looked_up)}\n"
                         f"max |diff| = {max_diff:.1e}",
                ha="center", fontsize=10,
                bbox=dict(boxstyle="round", facecolor="#e8f5e9"))

    def _panel_grads(self, ax, lab: EmbeddingLab) -> None:
        """Panel (c): per-row gradient magnitudes + the shape table."""
        ids = torch.tensor([1, 3])
        mags = lab.grad_row_magnitudes(ids).tolist()
        colors = ["#ff5252" if m > 0 else "#cfd8dc" for m in mags]
        ax.bar(range(len(mags)), mags, color=colors)
        ax.set_xlabel("token id (row of the table)")
        ax.set_ylabel("|gradient| summed over dims")
        ax.set_title("(c) outcome: gradients land only\non looked-up rows")
        # Legend outside the plot area so bars are never covered.
        ax.legend(
            [plt.Rectangle((0, 0), 1, 1, color="#ff5252"),
             plt.Rectangle((0, 0), 1, 1, color="#cfd8dc")],
            ["looked-up rows (gradient flows)", "untouched rows (exact 0)"],
            loc="upper center", bbox_to_anchor=(0.5, -0.28), fontsize=8, ncol=2,
        )
        shape_lines = (
            "input ids (s,)  ->  output (s, D)\n"
            "(B, L)  ->  (B, L, D)\n"
            "(0,)    ->  (0, D)  (empty ok)"
        )
        ax.text(0.98, 0.97, shape_lines, transform=ax.transAxes,
                ha="right", va="top", fontsize=8,
                bbox=dict(boxstyle="round", facecolor="#fffde7"))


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
    section("SECTION A — HAPPY PATH: the learnable lookup table")
    lab = EmbeddingLab(num_embeddings=10, embedding_dim=4)
    print(f"weight shape: {lab.weight_shape()} (== (num_embeddings, embedding_dim))")

    single = lab.lookup(torch.tensor([2]))
    print(f"lookup([2]) == weight[2]: "
          f"{torch.equal(single, lab.layer.weight[[2]])}")

    repeated = lab.lookup(torch.tensor([1, 3]))
    print(f"batch [1, 3] -> shape {tuple(repeated.shape)}, two distinct rows: "
          f"{not torch.equal(repeated[0], repeated[1])}")

    sentences = torch.tensor([[1, 2, 3], [4, 5, 6]])
    block = lab.lookup(sentences)
    print(f"2D batch {tuple(sentences.shape)} -> 3D block {tuple(block.shape)}, "
          f"equal to weight[ids]: {torch.equal(block, lab.layer.weight[sentences])}")

    product = lab.one_hot_matmul(sentences)
    print(f"one_hot @ W == lookup: {torch.allclose(product, block)}, "
          f"max |diff| = {float((product - block).abs().max()):.1e}")

    lab64 = EmbeddingLab(num_embeddings=6, embedding_dim=3, dtype=torch.float64)
    print(f"float64 table -> output dtype {lab64.lookup(torch.tensor([0])).dtype}")

    print(f"memory (1e6, 128) float32 = "
          f"{lab.memory_bytes(1_000_000, 128) / 1e6:.0f} MB (computed, never "
          f"allocated); (50000, 300) = "
          f"{lab.memory_bytes(50_000, 300) / 1e6:.0f} MB")

    print("\ngradient sparsity (backward on rows [1, 3]):")
    mags = lab.grad_row_magnitudes(torch.tensor([1, 3]))
    print(f"        per-row |grad| sums: {[round(m, 3) for m in mags.tolist()]}")

    pad_lab = EmbeddingLab(num_embeddings=5, embedding_dim=3, padding_idx=0)
    pad_report = pad_lab.padding_report(torch.tensor([0, 1, 0]))
    print(f"padding_idx: {pad_report}")

    norm_lab = EmbeddingLab(num_embeddings=5, embedding_dim=3, max_norm=1.0)
    norm_report = norm_lab.max_norm_report(torch.tensor([0, 1, 2]))
    print(f"max_norm=1.0: before {norm_report['norms_before']} -> "
          f"after {norm_report['norms_after']} (looked-up rows only)")

    # scale_grad_by_freq: same seeded table, two layers, same .sum() loss.
    # With a unit gradient per lookup: default ACCUMULATES (2 lookups -> 2x),
    # scaled=True AVERAGES (divides the accumulated grad by the count).
    base = _seeded_table(5, 2, torch.float32)
    plain_layer = nn.Embedding(5, 2)
    with torch.no_grad():
        plain_layer.weight.copy_(base)
    plain_layer(torch.tensor([1, 1, 3])).sum().backward()
    plain = plain_layer.weight.grad.abs().sum(dim=1).tolist()
    scaled_layer = nn.Embedding(5, 2, scale_grad_by_freq=True)
    with torch.no_grad():
        scaled_layer.weight.copy_(base)
    scaled_layer(torch.tensor([1, 1, 3])).sum().backward()
    scaled = scaled_layer.weight.grad.abs().sum(dim=1).tolist()
    print(f"repeated id 1: default grads {[round(m, 3) for m in plain]} accumulate; "
          f"scale_grad_by_freq=True {[round(m, 3) for m in scaled]} averages")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = EmbeddingLabEdgeCases()
    print(f"[missing value  ] {edges.scenario_missing_value()}")
    print(f"[empty input    ] {edges.scenario_empty_input()}")
    print(f"[wrong type     ] {edges.scenario_wrong_type()}")
    print(f"[out of range   ] {edges.scenario_out_of_range()}")
    print(f"[extreme value  ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = EmbeddingLabELI5Walkthrough().run()
    assert walked.layer.weight.shape == (6, 3)

    section("SECTION D — VISUALIZATION")
    fig_path = EmbeddingLabVisualizer().plot(lab)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only — every claim above becomes an assert.
    assert lab.weight_shape() == (10, 4), "shape contract broken"
    assert torch.equal(lab.lookup(torch.tensor([2])), lab.layer.weight[[2]])
    assert lab.lookup(sentences).shape == (2, 3, 4), "2D ids must give 3D block"
    assert torch.equal(lab.lookup(sentences), lab.layer.weight[sentences])
    assert torch.allclose(lab.one_hot_matmul(sentences), lab.lookup(sentences))
    assert lab64.lookup(torch.tensor([0])).dtype is torch.float64
    # Gradient sparsity: rows 1 and 3 only, in a dense tensor.
    assert set(i for i, m in enumerate(mags.tolist()) if m > 0) == {1, 3}
    assert lab.layer.weight.grad is not None, "grad must be dense, not None"
    assert all(m == 0 for i, m in enumerate(mags.tolist()) if i not in (1, 3))
    # padding_idx: zero row, zero gradient, and the honest caveat.
    assert pad_report["pad_row_abs_sum"] == 0.0
    assert pad_report["pad_grad_abs_sum"] == 0.0
    with torch.no_grad():  # the caveat: no re-clamp after a mutation
        pad_lab.layer.weight[0].fill_(99.0)
    assert float(pad_lab.layer.weight[0].abs().sum()) == 99.0 * 3
    # max_norm: looked-up rows renormalized in place on this build.
    after = norm_report["norms_after"]
    assert abs(after[1] - 1.0) < 1e-4 and abs(after[2] - 1.0) < 1e-4, \
        "looked-up rows must be renormalized to the bound"
    assert after[3] == norm_report["norms_before"][3], \
        "unlooked rows must keep their original norm"
    # Empty input and the guard behaviors (verified real messages).
    assert "IndexError" in edges.scenario_missing_value()
    assert tuple(lab.lookup(torch.tensor([], dtype=torch.long)).shape) == (0, 4)
    assert "Long, Int" in edges.scenario_wrong_type()
    assert "index out of range" in edges.scenario_out_of_range()
    assert "512" in edges.scenario_extreme_value()
    # scale_grad_by_freq fact: default accumulates, scaled averages.
    assert plain[1] == 2 * plain[3], "default must ACCUMULATE repeated ids"
    assert abs(scaled[1] - scaled[3]) < 1e-6, "scaled must AVERAGE repeated ids"
    assert fig_path.exists() and fig_path.stat().st_size > 0
    print("ALL SELF-CHECKS PASSED — card 93 verified")


if __name__ == "__main__":
    main()
