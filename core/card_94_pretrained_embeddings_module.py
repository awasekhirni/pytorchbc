"""
====================================================================
 Module Card 94 — Loading pretrained embeddings into nn.Embedding
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Training an embedding from scratch is like asking a child to draw a
portrait of every person in the city from one glance. Pretrained
vectors are a ready-made gallery: somebody already sketched millions
of words by reading billions of words of text, and you buy the whole
gallery in one file. nn.Embedding.from_pretrained slots those
sketches straight into your model's lookup table instead of drawing
from scratch. This module loads a locally generated synthetic matrix
(nothing is downloaded), verifies the famous traps on this exact
build — shared storage, the freeze default, the pad row that does
not stay zero — and shows frozen versus trainable fine-tuning
side by side.

SECTION 2 — USE CASES

2.1 Bootstrapping text classifiers on small labelled sets

Labelled data is expensive; a hospital annotation project or a
small legal-tech dataset might afford a few thousand tagged
sentences, far too few to learn word meaning from scratch. A
pretrained embedding injects the missing experience for free: load
the vectors with nn.Embedding.from_pretrained, freeze them, and the
tiny labelled set only has to learn the classification head, not
the language. The card lists this bootstrapping as its first
scenario precisely because the payoff is largest where data is
scarcest — a randomly initialized table forces the head to fight the
noise of meaningless vectors, while a pretrained table arrives with
semantic structure the head can lean on from step one. The module's
fine-tune contrast makes the mechanism measurable: on a seeded task,
the frozen run still converges (the head does the adapting), and the
trainable run drives the loss lower still because the vectors
themselves bend toward the task. The verified freeze semantics
matter here more than anywhere: from_pretrained defaults to
freeze=True on this build, so the out-of-the-box behaviour is the
conservative one, and a beginner who expects the table to adapt must
pass freeze=False explicitly — the single most common surprise in this API, demonstrated in the
demo rather than assumed, and asserted in the self-checks so the
fact cannot silently drift on a future torch build.

2.2 Reproducing models that specify GloVe/word2vec init

A paper that says "we initialize with 300-dimensional GloVe
vectors" has specified an experiment someone else must be able to
repeat, and the repeat fails unless every loading detail matches. The
row order of the matrix must align exactly with the tokenizer's ids
— row 137 must be the vector for the token the tokenizer maps to
137 — because from_pretrained trusts you completely and will not
warn about a misaligned shuffle. This module demonstrates the
alignment machinery with an explicit token-to-index vocabulary dict
standing next to the matrix, so every lookup is a token, then an
index, then a row, and any mismatch is visible in the mapping rather
than buried in the weights. The freeze default is again a
reproduction detail: a paper that fine-tunes embeddings reproduces
badly against code that silently froze them, and the verified
on-build fact that freeze=True is the default is exactly the kind of
silent divergence that ruins replication. Storage sharing belongs in
the same lesson, because two published code paths that differ only
in whether they clone the matrix can produce different numbers after
an in-place edit — this module's aliasing prover makes the shared
byte visible with data_ptr so the trap cannot hide. Everything here
runs offline on a synthetic stand-in matrix with identical API
behavior.

2.3 Transfer of general semantic similarity to a new task

The one thing pretrained vectors know is relatedness: king sits near
queen, paris near france, kitten near cat, because those words
appeared in similar contexts across the training corpus. A new
task can borrow that geometry even with zero labels of its own:
nearest-neighbour lookup becomes a zero-shot similarity engine, and
cosine similarity between any two rows becomes a plug-in score for
clustering, deduplication, or search. The module builds the tooling
carefully because the tooling is the transfer: a manual cosine
formula — dot product over the product of the two vector lengths —
is verified against torch.nn.functional.cosine_similarity so a
beginner trusts the number they are about to interpret, and the
nearest-neighbour lookup is argmax over a full similarity row,
asserting it actually finds the known related token in the synthetic
vocabulary. One honest geometric caveat is verified and demonstrated
rather than glossed: the library clamps the denominator of cosine
similarity, so a zero vector yields a similarity of exactly 0.0
against anything, while the pure manual formula returns nan — both
real behaviors are printed side by side, because a zero row (a pad or
an out-of-vocabulary placeholder) is precisely where production
code meets this case. Normalizing the whole matrix with
F.normalize turns cosine into a plain dot product.

2.4 Vocabulary alignment and the out-of-vocabulary policy

The pretrained matrix is only half the asset; the other half is the
token-to-index mapping that says which row belongs to which word.
The two must be built together and never drift apart, and this card
keeps them side by side in one class so the alignment cannot rot.
The failure mode every beginner hits is out-of-vocabulary tokens: a
tokenizer happily emits ids for words the pretrained file never
contained, and something must decide what happens next. The module
demonstrates the two honest policies. Without an unknown-token row,
the vocabulary dict raises a KeyError — the loud, correct failure —
and the demo catches and prints it. With a designated row, the
policy maps any unknown token to that row's vector, which is the
standard production compromise: one shared embedding absorbs every
stranger instead of crashing. The demo also verifies what from_pretrained
itself does with the raw id path: an id past the end of the matrix
raises the embedding's ordinary IndexError, so the guard belongs in
your vocabulary layer, not in the lookup. The deeper alignment trap
— a matrix whose row order does not match the tokenizer — fails
silently, which is why the walkthrough prints the token, the index,
and the row together at every step.

2.5 Freezing versus fine-tuning pretrained vectors

Freeze or fine-tune is the central decision of transfer learning,
and card 82's backbone-freezing discipline applies to embedding
tables word for word. Freezing keeps the gallery exactly as
purchased: requires_grad stays False, backward computes nothing for
the table, and the small labelled set spends all its gradient budget
on the head — the right choice when data is tiny and the pretrained
geometry is already good for the task. Fine-tuning unlocks the
table, and the module's seeded contrast shows both outcomes on the
same task: the frozen run plateaus at the best the head alone can
reach, while the trainable run keeps dropping because the vectors
adapt. Two verified mechanics make the module's version of this
lesson trustworthy. First, from_pretrained defaults to freeze=True —
the conservative choice is the default, and adapting requires an
explicit opt-in. Second, calling backward on a graph that contains
only the frozen embedding raises a RuntimeError because nothing in
it requires grad; with a trainable head attached the same backward
runs fine and the embedding's gradient attribute stays exactly
None — the observable fingerprint of a frozen table, asserted in
the demo rather than narrated. The recommended production schedule
is narrated too: train the head first with the table frozen, then
unlock with a smaller learning rate.

2.6 Nearest-neighbour search over the vocabulary

Every "words similar to this word" box ever shipped is the same
three lines this module certifies: normalize the matrix, take a row,
argmax the dot products against every other row. Nearest-neighbour
lookup is also a debugging instrument for embeddings — if the
neighbors of a token are nonsense, no downstream metric will save
the model — and a data-cleaning tool, since duplicate entities in a
product table surface as rows whose nearest neighbour is each other
with similarity exactly one. The module proves the lookup finds what
it should: the synthetic vocabulary is built with related pairs, and
the demo asserts the partner of a known token is retrieved, then
demonstrates the duplicate case with twin rows at cosine exactly
1.0. Two practical cautions come with the tooling. A token is
always its own nearest neighbour at similarity 1.0, so honest
search excludes the query row, and the demo's duplicate case shows
why the exclusion is not always enough — the twin takes over at
exactly 1.0 anyway. And cosine, not raw dot, is the right score for
search: frequent tokens accumulate longer vectors and dominate raw
dot products, while cosine divides the length out; the module's
manual formula makes that division explicit before the library
version is trusted with it.

2.7 Normalizing the embedding space

Pretrained vectors arrive with arbitrary lengths: some rows come
from tokens seen ten million times, others from tokens seen fifty
times, and the training algorithm leaves those scales uneven. Raw
dot products inherit the imbalance, so the standard repair is
F.normalize: divide every row by its own length so all rows land on
the unit sphere, after which cosine similarity between any two rows
is just their dot product. The module verifies the arithmetic on
this build — every nonzero row's norm becomes exactly 1.0 after
normalization, asserted for the whole matrix at once — and verifies
the edge the same way: a zero row
stays exactly zero rather than becoming nan, because the divide is
clamped with a small epsilon. That zero-row fact connects directly
to padding: a pad row is a zero row by design, and normalized or
not it contributes a similarity of exactly 0.0 to everything under
the library's clamped cosine — the verified behavior the module
demonstrates rather than assumes. Working in a normalized space
also simplifies the nearest-neighbour machinery of the previous use
case: one matrix-level normalization up front turns every
similarity query into a single matrix-vector product, the shape of
computation that scales to hundred-thousand-word vocabularies in
interactive tools.

2.8 The aliasing trap: shared storage after loading

The most expensive silent bug in this API is also the easiest to
miss: from_pretrained does not copy your matrix. On this build the
loaded weight shares its underlying storage with the tensor you
passed in — verified with data_ptr equality — so mutating the
source matrix afterwards changes the model's weights, and mutating
the model's weights changes the source, even though the two objects
print as separate Parameters. The demo makes the sharing visible
both directions and then shows the standard escape: clone the
matrix before loading and the data pointers diverge, giving the
model its own private copy. Why the trap matters: a typical
pipeline loads vectors once, then reuses the same matrix to
initialize a second model or to compute corpus statistics, and an
in-place standardization on the shared tensor silently rewrites
the first model's embedding. The freeze flag does not help —
freezing stops gradients, not in-place edits, a distinction the
module states explicitly because the two protections are constantly
confused. The exercise set turns this use case into an assertion battery of
its own, and the walkthrough prints the two data pointers at load
time so the sharing is a fact on screen rather than a footnote, and
the demo then asserts both directions of the alias before moving on.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0 (validated
  on 2.15.0+cpu). CUDA is unavailable in this sandbox; no demo
  assumes it, and the same assertions hold on a GPU host.
- OFFLINE HONESTY: no pretrained vector file is downloaded. The
  "pretrained" matrix used throughout is a locally generated
  synthetic stand-in (seeded normal draws with a related-pair
  structure, SEED = 42) whose API behavior through
  nn.Embedding.from_pretrained is identical to a real GloVe matrix
  of the same shape; the card's GloVe/word2vec references name the
  real-world artifacts this stands in for.
- Verified on this build: from_pretrained SHARES storage with the
  passed tensor (equal data_ptr; mutations propagate both ways).
  There is no copy parameter on this build — clone BEFORE loading
  to break the alias (demonstrated).
- Verified: from_pretrained defaults to freeze=True
  (weight.requires_grad is False out of the box). Fine-tuning needs
  an explicit freeze=False.
- Verified: backward on a graph containing ONLY the frozen
  embedding raises RuntimeError ("element 0 of tensors does not
  require grad and does not have a grad_fn"); with a trainable head
  attached, backward runs and the embedding's .grad stays None.
- Verified DISCREPANCY (padding_idx): from_pretrained does NOT
  zero the pad row on this build (the row keeps its original
  values), although the pad row's gradient does stay zero. This
  class therefore zeroes the row explicitly before construction and
  documents the discrepancy rather than hiding it.
- Verified (zero vectors): F.cosine_similarity(x, 0) returns 0.0
  (clamped denominator) while the pure manual formula returns nan;
  both behaviors are demonstrated side by side.
- Verified (wrong type): from_pretrained with a Python list raises
  AttributeError "'list' object has no attribute 'dim'" — not a
  TypeError; caught broadly and documented honestly.
- Verified (empty vocabulary): a (0, D) matrix is accepted by
  from_pretrained, but any lookup raises RuntimeError
  "index_select(): self indexing axis dim should be positive".
- Matplotlib runs headless on the Agg backend; figures go to files.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is used; the environment is offline
  and nothing is downloaded. The card's input_dataset field
  describes "a pretrained embedding matrix of shape (vocab_size,
  embed_dim) as a float tensor; an aligned vocabulary mapping
  tokens to row indices".
- The stand-in "pretrained" matrix (50 tokens x 16 dims) is
  self-generated with torch.Generator().manual_seed(SEED), SEED =
  42, with a related-pair structure: every odd row is its even
  predecessor plus small noise, so nearest-neighbour lookups have a
  verifiable ground truth. It is CC0 (self-generated); it is stated
  everywhere as synthetic and never presented as GloVe.
- The walkthrough uses a hard-coded six-token toy vocabulary
  (<pad>, cat, kitten, dog, car, truck) with hand-designed 4-dim
  vectors, so every cosine value a reader computes by hand matches
  the printed one.
- No dataset name, URL, or license is claimed for any external
  artifact, because none is used.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on 3.12).
- torch >= 2.0 — the card is a PyTorch card; every scenario is a
  torch API call (nn.Embedding.from_pretrained, F.cosine_similarity,
  F.normalize, autograd.backward).
- matplotlib >= 3.5 (validated on 3.9.2) — the Section D figure.
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the synthetic matrix, the toy vocabulary, and the freeze
  facts are each built exactly once; every method and figure reuses
  the same PretrainedEmbeddings instance instead of re-rolling one.
- Dataclasses: PretrainedEmbeddings and PretrainedEmbeddingsEdgeCases
  are dataclass types, trivially instantiable and inspectable,
  matching the exemplar structure.
- Single responsibility: loading and lookup (Section A), failure
  demonstration (Section B), teaching narration (Section C), and
  plotting (Section D) never mix in one method.
- Fail fast with actionable messages: the constructor validates the
  matrix type, shape, dtype, the token list, and the padding row,
  and each guard's message names the raw torch behavior it prevents
  (all verified on this build, none copied from folklore).
- Reproducibility: SEED = 42 fixes the only random input; the
  fine-tune contrast is seeded so both runs start from the same
  matrix, and no wall-clock timing is asserted anywhere.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): the synthetic (50, 16) matrix loads
  through from_pretrained; weight shape is (50, 16) (asserted);
  the weight shares storage with the source (data_ptr equal —
  asserted), and a source mutation appears in the model while a
  clone-first load does not (asserted).
- Freeze facts: the default load has requires_grad False (asserted,
  verified default); backward with a trainable head leaves the
  embedding's .grad exactly None while the head receives gradients
  (asserted); backward on the frozen embedding alone raises
  RuntimeError (caught and printed).
- Vocabulary: token_index maps a token to its row; an OOV token
  raises KeyError (caught and printed); the unknown-token policy
  maps OOV to the designated row (demonstrated).
- Cosine: manual and library similarities agree within 1e-6 on
  ordinary rows (asserted); related pairs score visibly higher than
  unrelated pairs; nearest_neighbour("tok000") returns "tok001"
  (asserted — the synthetic ground truth).
- Fine-tune contrast (seeded quadratic task): both runs start from
  the same loss; the frozen run decreases and plateaus (first >
  final, asserted with margin), the trainable run decreases further
  (trainable final < frozen final, asserted).
- Normalization: F.normalize makes every nonzero row's norm exactly
  1.0 and leaves zero rows zero (asserted).
- Edge case missing value: OOV "serendipity" -> KeyError caught;
  with unk policy -> the unk row's index is returned (printed).
- Edge case empty input: a (0, 3) matrix is accepted by
  from_pretrained but any lookup raises RuntimeError — caught,
  printed; the class's own guard rejects the empty vocabulary with
  ValueError.
- Edge case wrong type: a Python list raises AttributeError
  "'list' object has no attribute 'dim'" — caught and printed
  honestly (not a TypeError on this build).
- Edge case dimension mismatch: copy_ of a (50, 4) matrix into a
  (100, 4) embedding raises RuntimeError "The size of tensor a
  (100) must match the size of tensor b (50)..." — caught, printed.
- Edge case zero row: library cosine returns 0.0 (clamped), the
  manual formula returns nan — both printed side by side.
- Edge case extreme value: duplicated rows give nearest-neighbour
  similarity exactly 1.0 (asserted) and the twin is found.
- ELI5 walkthrough: seven "STEP k/7" lines narrate the gallery from
  matrix to fine-tune decision.
- Figure: figures/fig_card_94_pretrained_embeddings.png exists and
  is non-blank, with three titled panels — (a) frozen vs trainable
  loading paths, (b) the token -> index -> vector pipeline, (c) the
  cosine-similarity matrix plus the nearest-neighbour table.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies they all
  passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Aliasing prover: prove from_pretrained shares storage
with the source matrix (data_ptr equality, two-way mutation), and
that cloning before loading breaks the alias. Hint:
tensor.data_ptr() is the identity of the underlying storage; mutate
one element and read the other object before and after.

Exercise 2 — Freeze prover: prove the default load is frozen
(requires_grad False), a head-only backward leaves the embedding's
.grad exactly None while the head learns, and backward on the
frozen embedding alone raises RuntimeError. Hint: build the head
with nn.Linear and compare .grad attributes after backward; wrap
the bare backward in try/except RuntimeError.

Exercise 3 — Neighbour prover: build the synthetic vocabulary and
prove nearest_neighbour finds each token's synthetic partner, that
self-similarity is exactly 1.0, and that duplicates are found at
similarity 1.0. Hint: normalize rows once, then a single
matrix-vector product gives every similarity; exclude the query
row before argmax.

SECTION 9 — HOW TO RUN

    python card_94_pretrained_embeddings_module.py

Saves figure figures/fig_card_94_pretrained_embeddings.png (Agg
backend — headless-safe, nothing is displayed). Works offline on
CPU-only and GPU hosts alike.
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
from matplotlib.patches import FancyBboxPatch

import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed random seed: the synthetic "pretrained" matrix is identical every run
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


def make_synthetic_vectors(
    n_pairs: int = 25, dim: int = 16, seed: int = SEED
) -> Tuple[List[str], torch.Tensor]:
    """
    The offline stand-in for a downloaded GloVe/word2vec file.

    Builds n_pairs related pairs: every odd row is its even partner
    plus small noise, so nearest-neighbour lookups have a verifiable
    ground truth. Tokens are named tok000..tok(2*n_pairs-1) to make
    the synthetic provenance unmistakable. Nothing is downloaded;
    the API behavior through from_pretrained is identical to a real
    pretrained matrix of the same shape.
    """
    generator = torch.Generator(device="cpu").manual_seed(seed)
    rows = n_pairs * 2
    matrix = torch.randn((rows, dim), generator=generator)
    noise = torch.randn((rows, dim), generator=generator) * 0.05
    matrix[1::2] = matrix[0::2] + noise[1::2]  # partner structure
    tokens = [f"tok{i:03d}" for i in range(rows)]
    return tokens, matrix


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class PretrainedEmbeddings:
    """
    The "gallery buyer": loads a pretrained matrix into
    nn.Embedding.from_pretrained with an aligned vocabulary, and
    answers the card's facts — aliasing, freeze semantics, cosine
    similarity, nearest neighbours, and the fine-tune contrast.

    Attributes
    ----------
    vectors : torch.Tensor
        Float matrix of shape (vocab_size, embed_dim) whose ROW ORDER
        matches `tokens` exactly.
    tokens : list of str
        The aligned vocabulary: tokens[i] lives in row i.
    freeze : bool
        Passed to from_pretrained. Verified default of the library:
        True — pass freeze=False explicitly to fine-tune.
    padding_idx : int or None
        Optional pad row. Verified on this build: from_pretrained
        does NOT zero the row, so this class zeroes it explicitly
        before construction (the gradient pin still applies).
    copy_vectors : bool
        When True, clone the matrix before loading — breaking the
        verified storage-sharing alias. Default False keeps the
        library's real behavior visible.
    unk_token : str or None
        Optional designated unknown-token row for the OOV policy.
    """

    vectors: torch.Tensor
    tokens: List[str]
    freeze: bool = True
    padding_idx: Optional[int] = None
    copy_vectors: bool = False
    unk_token: Optional[str] = None
    embedding: nn.Embedding = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate inputs and load the matrix through from_pretrained."""
        if not isinstance(self.vectors, torch.Tensor):
            # The RAW library error on this build (verified in Section B)
            # is AttributeError "'list' object has no attribute 'dim'".
            raise TypeError(
                f"vectors must be a torch.Tensor of shape (V, D), got "
                f"{type(self.vectors).__name__} (raw from_pretrained "
                f"message: \"'list' object has no attribute 'dim'\")"
            )
        if self.vectors.dim() != 2:
            raise ValueError(
                f"vectors must be 2D (vocab_size, embed_dim), got "
                f"shape {tuple(self.vectors.shape)}"
            )
        if not self.vectors.dtype.is_floating_point:
            raise ValueError(
                f"vectors must hold floats, got {self.vectors.dtype} "
                "(pretrained matrices are float)"
            )
        if not isinstance(self.tokens, list) or not all(
            isinstance(t, str) for t in self.tokens
        ):
            raise TypeError("tokens must be a list of str")
        if len(self.tokens) == 0:
            # Verified in Section B: the raw library ACCEPTS a (0, D)
            # matrix and only fails at lookup time, deep inside
            # index_select — the guard rejects it with a clear reason.
            raise ValueError(
                "the vocabulary is empty: a pretrained matrix with zero "
                "rows cannot serve any token"
            )
        if len(self.tokens) != self.vectors.shape[0]:
            raise ValueError(
                f"vocabulary misaligned: {len(self.tokens)} tokens for "
                f"{self.vectors.shape[0]} rows — row i must be tokens[i]"
            )
        if len(set(self.tokens)) != len(self.tokens):
            raise ValueError("tokens must be unique to build a token->index dict")
        if self.padding_idx is not None:
            if isinstance(self.padding_idx, bool) or not isinstance(self.padding_idx, int):
                raise TypeError("padding_idx must be int or None")
            if not 0 <= self.padding_idx < len(self.tokens):
                raise ValueError(
                    f"padding_idx {self.padding_idx} outside "
                    f"[0, {len(self.tokens) - 1}]"
                )
        if self.unk_token is not None and self.unk_token not in self.tokens:
            raise ValueError(f"unk_token {self.unk_token!r} is not in the vocabulary")

        loaded = self.vectors.clone() if self.copy_vectors else self.vectors
        if self.padding_idx is not None:
            # Verified on this build: from_pretrained does NOT zero the
            # pad row, so we do it ourselves — an explicit, documented
            # guard, not a silent assumption.
            loaded = loaded.clone()
            loaded[self.padding_idx] = 0.0
        self.embedding = nn.Embedding.from_pretrained(
            loaded, freeze=self.freeze, padding_idx=self.padding_idx
        )
        self._index_of: Dict[str, int] = {t: i for i, t in enumerate(self.tokens)}

    # ------------------------------------------------------------------
    # Vocabulary mapping (token -> index -> vector)
    # ------------------------------------------------------------------
    def token_index(self, token: str) -> int:
        """
        The row index of `token`.

        Raises
        ------
        KeyError
            For an out-of-vocabulary token — the loud, honest failure
            when no unk_token policy is configured (verified real
            behavior of a plain dict lookup).
        """
        try:
            return self._index_of[token]
        except KeyError:
            raise KeyError(
                f"token {token!r} is out of vocabulary "
                f"({len(self.tokens)} tokens); configure unk_token "
                f"for an unknown-token policy"
            ) from None

    def token_index_or_unk(self, token: str) -> int:
        """
        The OOV policy: map unknown tokens to the designated row.

        Raises KeyError when no unk_token was configured — the policy
        must be chosen, not guessed.
        """
        if self.unk_token is None:
            return self.token_index(token)  # no policy: the loud failure
        return self._index_of.get(token, self._index_of[self.unk_token])

    def vector_of(self, token: str) -> torch.Tensor:
        """The pretrained vector of `token` — a row of the table."""
        return self.embedding.weight[self.token_index(token)].detach()

    @property
    def vocab_size(self) -> int:
        """Number of rows in the loaded matrix."""
        return int(self.embedding.weight.shape[0])

    @property
    def embed_dim(self) -> int:
        """Width of every vector."""
        return int(self.embedding.weight.shape[1])

    # ------------------------------------------------------------------
    # Similarity geometry
    # ------------------------------------------------------------------
    @staticmethod
    def cosine_manual(a: torch.Tensor, b: torch.Tensor) -> float:
        """
        Cosine similarity by the pure formula: dot / (|a| * |b|).

        Zero-length vectors give nan here (0/0) — the honest pure
        result, contrasted in the demo with the library's clamped 0.0.
        """
        return float((a @ b) / (a.norm() * b.norm()))

    @staticmethod
    def cosine_library(a: torch.Tensor, b: torch.Tensor) -> float:
        """The library version (verified: clamps the denominator, so a
        zero vector scores exactly 0.0 instead of nan)."""
        return float(F.cosine_similarity(a, b, dim=0))

    def nearest_neighbour(self, token: str, exclude_self: bool = True) -> Tuple[str, float]:
        """
        The most related token by cosine similarity.

        Normalizes rows once, takes the query row's similarity against
        every row, optionally excludes the query itself, and argmaxes.
        The synthetic vocabulary's ground truth: partner pairs are
        mutual nearest neighbours.
        """
        rows = F.normalize(self.embedding.weight.detach(), dim=1)
        query = rows[self.token_index(token)]
        sims = rows @ query
        if exclude_self:
            sims[self.token_index(token)] = -2.0  # below any cosine
        best = int(sims.argmax())
        return self.tokens[best], float(sims[best])

    def normalized(self) -> torch.Tensor:
        """
        The unit-sphere matrix: F.normalize row-wise.

        Verified: nonzero rows reach norm exactly 1.0; zero rows stay
        exactly zero (clamped division, never nan).
        """
        return F.normalize(self.embedding.weight.detach(), dim=1)

    # ------------------------------------------------------------------
    # Storage and freeze facts
    # ------------------------------------------------------------------
    def shares_storage_with(self, other: torch.Tensor) -> bool:
        """True when the loaded weight and `other` share bytes (alias)."""
        return self.embedding.weight.data_ptr() == other.data_ptr()

    # ------------------------------------------------------------------
    # The fine-tune contrast
    # ------------------------------------------------------------------
    @staticmethod
    def fine_tune_contrast(
        steps: int = 250, lr: float = 0.05
    ) -> Dict[str, Dict[str, float]]:
        """
        Frozen vs trainable fine-tuning on a seeded quadratic task.

        The target is a nonlinear (quadratic) function of the token
        vectors, so a linear head on FROZEN vectors can only fit its
        best linear approximation and plateaus, while a TRAINABLE
        table can bend the vectors themselves and keeps improving.
        Both runs start from the same seeded matrix and the same
        head init, so the contrast is caused by the freeze flag
        alone. Returns {"frozen": {first, last}, "trainable": {...}}.
        """
        def run(freeze: bool) -> Dict[str, float]:
            generator = torch.Generator(device="cpu").manual_seed(SEED)
            base = torch.randn((6, 4), generator=generator)
            # The nonlinear target: sum of squared components.
            targets = (base ** 2).sum(dim=1, keepdim=True)
            torch.manual_seed(SEED)  # identical head init for both runs
            emb = nn.Embedding.from_pretrained(base.clone(), freeze=freeze)
            head = nn.Linear(4, 1)
            opt = torch.optim.SGD(
                list(emb.parameters()) + list(head.parameters()), lr=lr
            )
            ids = torch.arange(6)
            first: Optional[float] = None
            last = float("nan")
            for _ in range(steps):
                opt.zero_grad()
                loss = F.mse_loss(head(emb(ids)), targets)
                value = float(loss.detach())
                if first is None:  # keep the very first loss
                    first = value
                loss.backward()
                opt.step()
                last = value
            assert first is not None
            return {"first": first, "last": last}

        return {"frozen": run(freeze=True), "trainable": run(freeze=False)}


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class PretrainedEmbeddingsEdgeCases:
    """
    Demonstrates the canonical failure shapes — missing value, empty
    input, wrong type, plus this card's signature zero-row,
    dimension-mismatch, and duplicate-row scenarios — against the
    REAL behavior of this torch build.

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: an out-of-vocabulary token at inference time.

        Without a policy, the vocabulary dict raises KeyError (the
        loud, correct failure). With an <unk> row configured, the
        policy maps any stranger to that row. Both demonstrated.
        """
        tokens, matrix = make_synthetic_vectors(n_pairs=3, dim=4)
        plain = PretrainedEmbeddings(matrix, tokens)
        try:
            plain.token_index("serendipity")
        except KeyError as exc:
            plain_line = f"no policy -> KeyError: {exc}"
        else:  # pragma: no cover
            plain_line = "no policy -> unexpectedly succeeded"
        tokens_unk = ["<unk>"] + tokens
        matrix_unk = torch.cat([torch.zeros(1, 4), matrix])
        with_policy = PretrainedEmbeddings(matrix_unk, tokens_unk, unk_token="<unk>")
        unk_index = with_policy.token_index_or_unk("serendipity")
        return (f"{plain_line}; with unk_token policy -> row {unk_index} "
                f"('{tokens_unk[unk_index]}'), the standard production "
                f"compromise")

    def scenario_empty_input(self) -> str:
        """
        Empty input: a zero-row vocabulary.

        Verified on this build: from_pretrained ACCEPTS a (0, 3)
        matrix, but any lookup raises RuntimeError from the
        underlying index_select. The class's own guard rejects the
        empty vocabulary earlier with a clear ValueError.
        """
        empty = torch.zeros(0, 3)
        accepted = nn.Embedding.from_pretrained(empty)  # no error!
        try:
            accepted(torch.tensor([0]))
        except RuntimeError as exc:
            raw_line = f"lookup -> RuntimeError: {exc}"
        else:  # pragma: no cover
            raw_line = "lookup unexpectedly succeeded"
        try:
            PretrainedEmbeddings(empty, [])
        except ValueError as exc:
            guard_line = f"guarded loader -> ValueError: {exc}"
        else:  # pragma: no cover
            guard_line = "guarded loader unexpectedly succeeded"
        return (f"raw from_pretrained accepts shape "
                f"{tuple(accepted.weight.shape)}, but {raw_line}; "
                f"{guard_line}")

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: a Python list where the matrix belongs.

        Verified on this build: from_pretrained raises AttributeError
        "'list' object has no attribute 'dim'" — NOT a TypeError —
        because it calls .dim() before type-checking. Caught broadly
        and documented honestly.
        """
        try:
            nn.Embedding.from_pretrained([[1.0, 2.0], [3.0, 4.0]])
        except (AttributeError, TypeError) as exc:
            raw_line = f"{type(exc).__name__}: {exc}"
        else:  # pragma: no cover
            raw_line = "unexpectedly succeeded"
        return (f"raw from_pretrained(list) -> {raw_line} — this is why "
                f"the guarded loader type-checks first")

    def scenario_dimension_mismatch(self) -> str:
        """
        Dimension mismatch: loading a 50-token matrix into a model
        whose embedding was built for 100 tokens.

        Verified: copy_ raises RuntimeError naming both sizes; the
        row count must match exactly — there is no partial load.
        """
        big = nn.Embedding(100, 4)
        small = torch.randn(50, 4, generator=torch.Generator().manual_seed(SEED))
        try:
            big.weight.data.copy_(small)
        except RuntimeError as exc:
            return f"copy_ (50, 4) into (100, 4) -> RuntimeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_zero_row(self) -> str:
        """
        Zero row (a pad or an OOV placeholder): cosine against it.

        Verified on this build: the LIBRARY clamps the denominator
        and returns exactly 0.0, while the pure manual formula
        returns nan (0/0). Both real behaviors printed side by side.
        """
        tokens = ["pad", "a", "b"]
        matrix = torch.zeros(3, 4)
        matrix[1] = torch.tensor([1.0, 0.0, 0.5, 0.5])
        matrix[2] = torch.tensor([0.5, 0.5, 1.0, 0.0])
        lab = PretrainedEmbeddings(matrix, tokens, padding_idx=0)
        pad = lab.embedding.weight[0].detach()
        a = lab.embedding.weight[1].detach()
        return (f"library cosine(a, pad-row) = "
                f"{lab.cosine_library(a, pad):.1f} (clamped); "
                f"manual formula = "
                f"{lab.cosine_manual(a, pad)} — the discrepancy is "
                f"real and documented")

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: duplicated rows in the matrix.

        Verified: a token's nearest neighbour at cosine exactly 1.0
        is itself (excluded) or its duplicate — the property duplicate
        detection is built on.
        """
        tokens, matrix = make_synthetic_vectors(n_pairs=3, dim=4)
        matrix[5] = matrix[2]  # plant an exact duplicate
        lab = PretrainedEmbeddings(matrix, tokens)
        neighbour, score = lab.nearest_neighbour("tok002")
        assert neighbour == "tok005" and abs(score - 1.0) < 1e-6
        self_sim = lab.cosine_manual(
            lab.embedding.weight[2].detach(), lab.embedding.weight[5].detach()
        )
        return (f"planted duplicate: nearest_neighbour('tok002') -> "
                f"'{neighbour}' at cosine {score:.4f}; direct pair "
                f"similarity {self_sim:.4f}")


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class PretrainedEmbeddingsELI5Walkthrough:
    """
    Narrates the gallery purchase in seven steps, in plain language,
    on a hand-designed six-token toy vocabulary so every cosine
    value is checkable by hand.
    """

    # Hand-designed 4-dim vectors: pad at zero, cat/kitten related,
    # dog separate, car/truck related.
    TOY_TOKENS: List[str] = ["<pad>", "cat", "kitten", "dog", "car", "truck"]
    TOY_MATRIX: List[List[float]] = [
        [0.00, 0.00, 0.00, 0.00],
        [1.00, 0.90, 0.10, 0.00],
        [0.90, 0.95, 0.15, 0.05],
        [0.10, 0.20, 0.90, 0.10],
        [0.00, 0.10, 0.10, 1.00],
        [0.10, 0.05, 0.20, 0.90],
    ]

    def run(self) -> PretrainedEmbeddings:
        """Walk through the seven steps and return the loaded lab."""
        matrix = torch.tensor(self.TOY_MATRIX, dtype=torch.float32)
        lab = PretrainedEmbeddings(matrix, list(self.TOY_TOKENS),
                                   padding_idx=0, unk_token="<pad>")

        print("STEP 1/7 — the ready-made gallery (6 rows x 4 dims)")
        print(f"        matrix shape: ({lab.vocab_size}, {lab.embed_dim})")

        print("STEP 2/7 — token -> index: the aligned vocabulary")
        for token in ("cat", "kitten", "truck"):
            print(f"        {token:<8} -> row {lab.token_index(token)}")

        print("STEP 3/7 — index -> vector: the gallery lookup")
        print(f"        cat's card: {lab.vector_of('cat').tolist()}")

        print("STEP 4/7 — how related are two words? cosine similarity")
        cat_kitten = lab.cosine_manual(lab.vector_of("cat"), lab.vector_of("kitten"))
        cat_car = lab.cosine_manual(lab.vector_of("cat"), lab.vector_of("car"))
        print(f"        cos(cat, kitten) = {cat_kitten:.3f} "
              f"(related); cos(cat, car) = {cat_car:.3f} (not related)")

        print("STEP 5/7 — the most related word: nearest neighbour")
        neighbour, score = lab.nearest_neighbour("kitten")
        print(f"        nearest to 'kitten' is '{neighbour}' "
              f"(cosine {score:.3f})")

        print("STEP 6/7 — frozen out of the box: the verified default")
        print(f"        from_pretrained default freeze -> "
              f"requires_grad = {lab.embedding.weight.requires_grad}")
        head = nn.Linear(lab.embed_dim, 1)
        head(lab.embedding(torch.tensor([lab.token_index('cat')]))).sum().backward()
        print(f"        after a head-only backward, embedding .grad = "
              f"{lab.embedding.weight.grad} (stays None — frozen)")

        print("STEP 7/7 — fine-tune or not? the seeded contrast")
        contrast = PretrainedEmbeddings.fine_tune_contrast()
        frozen, trainable = contrast["frozen"], contrast["trainable"]
        print(f"        frozen:    loss {frozen['first']:.3f} -> {frozen['last']:.3f}")
        print(f"        trainable: loss {trainable['first']:.3f} -> "
              f"{trainable['last']:.3f} (unlocks the last gap)")
        return lab


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class PretrainedEmbeddingsVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, lab: PretrainedEmbeddings,
             save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) frozen vs trainable loading paths, (b) the
        token->index->vector pipeline, (c) the similarity matrix +
        nearest-neighbour table.

        Returns the saved path so main() can assert the file exists.
        """
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4), constrained_layout=True)
        self._panel_paths(axes[0], lab)
        self._panel_pipeline(axes[1], lab)
        self._panel_similarity(axes[2], lab)
        fig.suptitle("Card 94 — loading pretrained embeddings")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_94_pretrained_embeddings.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_paths(self, ax, lab: PretrainedEmbeddings) -> None:
        """Panel (a): the two loading paths — freeze vs fine-tune."""
        ax.set_title("(a) processing: loading paths")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.axis("off")
        ax.text(5.0, 5.5, "pretrained matrix (V, D)", ha="center",
                fontsize=10, fontweight="bold")
        # The matrix box on top, two branches below.
        ax.add_patch(FancyBboxPatch(
            (3.5, 4.6), 3.0, 0.7, boxstyle="round,pad=0.1",
            facecolor="#e3f2fd", edgecolor="#1565c0", linewidth=1.4,
        ))
        branches = [
            (0.6, "freeze=True\n(the verified default)",
             "requires_grad False\n.grad stays None\nhead-only learning",
             "#c8e6c9", "#2e7d32"),
            (5.4, "freeze=False\n(explicit opt-in)",
             "gradients flow\nvectors adapt\nlower final loss",
             "#ffe0b2", "#e65100"),
        ]
        for x, title, body, face, edge in branches:
            ax.add_patch(FancyBboxPatch(
                (x, 1.4), 4.0, 2.4, boxstyle="round,pad=0.1",
                facecolor=face, edgecolor=edge, linewidth=1.4,
            ))
            ax.text(x + 2.0, 3.25, title, ha="center", va="center",
                    fontsize=9, fontweight="bold")
            ax.text(x + 2.0, 2.1, body, ha="center", va="center", fontsize=8)
            ax.annotate(
                "", xy=(x + 2.0, 3.85), xytext=(5.0, 4.55),
                arrowprops=dict(arrowstyle="->", linewidth=1.4, color="#455a64"),
            )
        ax.text(5.0, 0.6, "both paths share storage with the source "
                         "(verified: equal data_ptr)",
                ha="center", fontsize=8, style="italic")

    def _panel_pipeline(self, ax, lab: PretrainedEmbeddings) -> None:
        """Panel (b): the token -> index -> vector pipeline, drawn."""
        ax.set_title("(b) processing: token -> index -> vector")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        stages = [
            (0.3, "token", ["'cat'", "'kitten'", "'truck'"]),
            (3.6, "index", ["1", "2", "5"]),
        ]
        for x, title, items in stages:
            ax.add_patch(FancyBboxPatch(
                (x, 2.2), 2.4, 6.0, boxstyle="round,pad=0.1",
                facecolor="#f5f5f5", edgecolor="#616161", linewidth=1.2,
            ))
            ax.text(x + 1.2, 8.6, title, ha="center", fontsize=10,
                    fontweight="bold")
            for k, item in enumerate(items):
                ax.text(x + 1.2, 6.9 - k * 1.6, item, ha="center",
                        va="center", fontsize=9)
        # The vector side: three real rows of the loaded matrix.
        rows = lab.embedding.weight[[1, 2, 5]].detach().numpy()
        ax.imshow(rows, cmap="viridis", aspect="auto",
                  extent=(6.8, 9.7, 2.2, 8.2))
        ax.text(8.25, 8.9, "vector (row of the table)", ha="center",
                fontsize=10, fontweight="bold")
        for x in (2.7, 6.0):  # arrows between the three stages
            ax.annotate("", xy=(x + 0.9, 5.2), xytext=(x, 5.2),
                        arrowprops=dict(arrowstyle="->", linewidth=1.6,
                                        color="#455a64"))
        ax.text(5.0, 1.1, "vocabulary dict aligns every token to its "
                          "row — misalignment fails silently",
                ha="center", fontsize=8, style="italic")

    def _panel_similarity(self, ax, lab: PretrainedEmbeddings) -> None:
        """Panel (c): the cosine-similarity matrix + neighbour table."""
        rows = F.normalize(lab.embedding.weight.detach(), dim=1)
        sims = (rows @ rows.T).numpy()
        image = ax.imshow(sims, cmap="coolwarm", vmin=-1.0, vmax=1.0,
                          aspect="auto")
        ax.set_title("(c) outcome: cosine similarity\n+ nearest neighbours")
        ax.set_xlabel("token id (row of the pretrained table)")
        ax.set_ylabel("token id (row of the pretrained table)")
        # Nearest-neighbour table as text, placed inside the panel corner.
        table_lines = ["query -> neighbour"]
        for token in ("tok000", "tok002", "tok004"):
            neighbour, score = lab.nearest_neighbour(token)
            table_lines.append(f"{token} -> {neighbour} ({score:.2f})")
        ax.text(0.02, 0.02, "\n".join(table_lines), transform=ax.transAxes,
                ha="left", va="bottom", fontsize=7,
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.85))
        # Colorbar outside the plot area, acting as the legend.
        figure = ax.figure
        figure.colorbar(image, ax=ax, shrink=0.85, label="cosine similarity")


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
    section("SECTION A — HAPPY PATH: load, look up, compare, fine-tune")
    tokens, matrix = make_synthetic_vectors(n_pairs=25, dim=16)
    lab = PretrainedEmbeddings(matrix, tokens)
    print(f"synthetic 'pretrained' matrix: ({lab.vocab_size}, {lab.embed_dim}) "
          f"tokens tok000..tok{lab.vocab_size - 1:03d} (locally generated "
          f"stand-in — nothing downloaded)")

    print(f"from_pretrained shares storage with the source: "
          f"{lab.shares_storage_with(matrix)} (equal data_ptr)")
    matrix[0, 0] += 100.0  # mutate the source...
    print(f"        after mutating the source matrix, the model's "
          f"weight[0, 0] moved too: "
          f"{float(lab.embedding.weight[0, 0]) == float(matrix[0, 0])}")
    matrix[0, 0] -= 100.0  # ...and undo, so later numbers stay clean
    cloned = PretrainedEmbeddings(matrix, tokens, copy_vectors=True)
    print(f"clone-first load shares storage: "
          f"{cloned.shares_storage_with(matrix)} (the alias is broken)")

    print(f"verified default freeze -> requires_grad = "
          f"{lab.embedding.weight.requires_grad} (True would need "
          f"freeze=False)")
    head = nn.Linear(lab.embed_dim, 1)
    ids = torch.tensor([lab.token_index("tok003")])
    head(lab.embedding(ids)).sum().backward()
    print(f"head-only backward: embedding .grad = "
          f"{lab.embedding.weight.grad} (None — frozen), head "
          f"grads flow: {head.weight.grad is not None and bool(head.weight.grad.abs().sum() > 0)}")

    print(f"token_index('tok007') = {lab.token_index('tok007')}; "
          f"vector_of('tok007')[:3] = "
          f"{[round(v, 3) for v in lab.vector_of('tok007')[:3].tolist()]}")

    cat_like = lab.vector_of("tok000")
    partner = lab.vector_of("tok001")
    stranger = lab.vector_of("tok048")
    manual = lab.cosine_manual(cat_like, partner)
    library = lab.cosine_library(cat_like, partner)
    print(f"cos(tok000, tok001) manual {manual:.4f} vs library "
          f"{library:.4f} (allclose: {abs(manual - library) < 1e-6})")
    print(f"cos(tok000, tok048) = "
          f"{lab.cosine_manual(cat_like, stranger):.4f} (unrelated pair)")

    neighbour, score = lab.nearest_neighbour("tok000")
    print(f"nearest_neighbour('tok000') -> '{neighbour}' "
          f"(cosine {score:.4f})")

    contrast = PretrainedEmbeddings.fine_tune_contrast()
    frozen, trainable = contrast["frozen"], contrast["trainable"]
    print(f"fine-tune contrast (seeded quadratic task): frozen "
          f"{frozen['first']:.3f} -> {frozen['last']:.3f}; trainable "
          f"{trainable['first']:.3f} -> {trainable['last']:.4f}")

    norms = lab.normalized().norm(dim=1)
    print(f"normalized: all nonzero row norms == 1: "
          f"{bool(torch.allclose(norms[norms > 0], torch.ones(int((norms > 0).sum()))))}")

    print("padding_idx honesty: from_pretrained does NOT zero the pad "
          "row on this build —")
    raw_pad = nn.Embedding.from_pretrained(matrix.clone(), padding_idx=0)
    guarded_pad = PretrainedEmbeddings(matrix.clone(), tokens, padding_idx=0)
    print(f"        raw load keeps row 0 at abs-sum "
          f"{float(raw_pad.weight[0].abs().sum()):.3f} (nonzero!); the "
          f"guarded class zeroes it explicitly: "
          f"{float(guarded_pad.embedding.weight[0].abs().sum()):.1f}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = PretrainedEmbeddingsEdgeCases()
    print(f"[missing value      ] {edges.scenario_missing_value()}")
    print(f"[empty input        ] {edges.scenario_empty_input()}")
    print(f"[wrong type         ] {edges.scenario_wrong_type()}")
    print(f"[dimension mismatch ] {edges.scenario_dimension_mismatch()}")
    print(f"[zero row           ] {edges.scenario_zero_row()}")
    print(f"[extreme value      ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = PretrainedEmbeddingsELI5Walkthrough().run()
    assert walked.vocab_size == 6 and walked.embed_dim == 4

    section("SECTION D — VISUALIZATION")
    fig_path = PretrainedEmbeddingsVisualizer().plot(lab)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only — every claim above becomes an assert.
    assert lab.vocab_size == 50 and lab.embed_dim == 16
    assert lab.shares_storage_with(matrix), "from_pretrained must alias"
    assert not cloned.shares_storage_with(matrix), "clone must break alias"
    assert lab.embedding.weight.requires_grad is False, "verified default freeze"
    assert lab.embedding.weight.grad is None, "frozen table keeps .grad None"
    assert head.weight.grad is not None and float(head.weight.grad.abs().sum()) > 0
    assert abs(manual - library) < 1e-6, "manual and library cosine agree"
    assert neighbour == "tok001", "the synthetic partner must be found"
    assert abs(score - lab.cosine_manual(cat_like, partner)) < 1e-4
    # Fine-tune contrast: both decrease; trainable beats frozen.
    assert frozen["last"] < frozen["first"] - 1.0, "frozen run must decrease"
    assert trainable["last"] < frozen["last"] - 0.01, \
        "trainable must beat the frozen plateau"
    assert bool(torch.allclose(norms[norms > 0],
                               torch.ones(int((norms > 0).sum()))))
    # The pad-row discrepancy, asserted honestly.
    assert float(raw_pad.weight[0].abs().sum()) > 0, \
        "verified: raw from_pretrained does NOT zero the pad row"
    # Edge behaviors (verified real messages on this build).
    assert "KeyError" in edges.scenario_missing_value()
    assert "index_select" in edges.scenario_empty_input()
    assert "AttributeError" in edges.scenario_wrong_type()
    assert "must match" in edges.scenario_dimension_mismatch()
    assert "nan" in edges.scenario_zero_row()
    assert "tok005" in edges.scenario_extreme_value()
    assert fig_path.exists() and fig_path.stat().st_size > 0
    print("ALL SELF-CHECKS PASSED — card 94 verified")


if __name__ == "__main__":
    main()
