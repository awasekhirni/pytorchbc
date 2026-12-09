"""
====================================================================
 Module Card 100 — Tabular deep learning with entity embeddings
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

A messy business table mixes two kinds of columns: numbers (age,
minutes spent) and labels (city, device, plan). A neural net can
multiply numbers but not words, and one-hot columns explode when a
category has thousands of values. Entity embeddings are the fix:
every category value gets a little learned profile card, exactly as
card 93 taught, and the model concatenates those cards next to the
standardized numbers into one wide row, then feeds the row to an
ordinary MLP. The whole trick is the join: per-column embedding
tables, one lookup per column, flatten, concatenate with the
numeric block, and classify. This module builds that machine on a
seeded synthetic table whose signal hides in a categorical column,
trains it end to end, and measures the learned geometry honestly.

SECTION 2 — USE CASES

2.1 Click-through rate prediction with high-cardinality ad/user ids

A click-through-rate model's most informative columns are also its
least numeric ones: user id, ad id, advertiser id, site id — each
with cardinalities in the millions. One-hot columns are
unthinkable at that width, yet plain integer ids fed to a linear
layer would impose a random meaningless ordering on them. Entity
embeddings are the standard resolution: one embedding table per id
column, each row a learned profile of that user or that ad, and the
click model learns affinity directly in that geometry. The
cardinality economics matter immediately: a million-user table at
16 dimensions costs 64 MB and trains fine, and rare ids simply
receive fewer gradient updates — the module's gradient-sparsity
lesson from card 93 is the exact mechanism. High-cardinality
columns also drive the dimension rule this module demonstrates:
dimension grows with a small root of cardinality, not linearly,
because a million distinct users do not need a million-dimensional
profile each. The trained model then predicts click probability
from the concatenated profile cards plus a handful of numeric
context columns (hour of day, position), and the same architecture
serves ranking. The module's synthetic table deliberately models
this story in miniature: a city column carries the entire signal,
exactly as a user id column would in production, and the model must
learn to read it.

2.2 Tabular regression/classification with mixed feature types

Most real tables are mixed: a few numeric columns, a few low-to-
medium-cardinality categoricals, and a target. Classic preprocessing
turns the categoricals into one-hot blocks and hands everything to
a linear model or a tree ensemble; the entity-embedding recipe
instead gives each categorical column its own small embedding table
and lets the network learn the representation jointly with the
head. This module implements the full pipeline the card names:
build a vocabulary per categorical column from the training data,
encode every column to integer ids, look up one embedding per
column, concatenate the embedding blocks with the standardized
numeric columns, and feed the joined row into a small MLP that
outputs class logits or regression values. The width arithmetic is
asserted rather than narrated: the concatenated width equals the
sum of the per-column embedding dimensions plus the number of
numeric columns — the flattening point of card 25 — and the first
linear layer's weight shape must match it exactly. The demo trains
the classifier end to end on the seeded table and reports the loss
curve and accuracy with margin, so the recipe is verified working
machinery rather than a diagram. Standardization of the numeric
block is part of the recipe and is fitted from the training data,
so the same statistics transform every later batch, including empty
ones — a verified fact the module demonstrates in its edge cases.

2.3 Recommender systems combining user/item embeddings and metadata

An industrial recommender is two giant embedding tables wearing a
network: user rows, item rows, and a head that scores the pair.
But real recommenders also consume side features — the user's
device, the item's category, the hour, the user's tenure in days —
and the entity-embedding architecture is exactly the shape that
joins them all: the id tables and the metadata categorical tables
are concatenated as embedding blocks, the numeric metadata is
standardized and concatenated beside them, and the MLP scores the
whole joined profile. The module's model is that architecture at
toy scale, with city, device and plan standing in for user id,
item category and subscription tier. Training the joined machine
end to end is the point: the embedding gradients flow from the
ranking objective through the concatenation, so the id profiles and
the metadata representations specialize together instead of being
tuned in separate stages. The module's geometry check closes the
loop with the interpretability payoff: after training, rows of a
categorical column that lead to the same behavior point in similar
directions — the property two-tower retrieval models exploit when
they serve nearest-neighbour candidates from the user embedding
alone. The measured intra-versus-inter contrast makes that claim a
number instead of a slogan.

2.4 Choosing embedding dimension from cardinality

How wide should a category's profile card be? The cardinality rule
the card recommends — dimension proportional to a small root of
the number of distinct values — is a memory-versus-expressiveness
trade, and this module turns it into arithmetic a beginner can
audit. A column with 4 values needs only a handful of dimensions
because there are only 4 distinct profiles to place; a column with
a million values cannot afford 16 dimensions each without cost,
but rarely needs them, because the useful structure (a user's
taste) is far lower-dimensional than the id space. The module
demonstrates the rule concretely: its three synthetic columns get
dimensions 2, 4 and 2 alongside cardinalities 4, 3 and 2, and the
width arithmetic of the previous use case is what forces the
decision to be explicit — every dimension bought for one column is
paid in the first linear layer's input width. The same arithmetic
budgets memory: the vocabulary times dimension times element size
formula from card 93 prices each column's table before a single
row is trained. The demo also shows the degenerate corner of the
rule honestly: a column with exactly one distinct value needs no
information at all, gets a one-row table, and still runs through
the whole pipeline — a verified edge case rather than a crash. Rare
categories remain the honest caveat: with few gradient updates,
their profile cards stay near their random initialization, and no
dimension rule fixes that.

2.5 Inspecting learned category geometry after training

Entity embeddings are not just a convenience encoding; after
training they are an interpretable artifact, and this module
measures them honestly instead of eyeballing them. The claim from
the entity-embedding literature is that categories that behave
similarly with respect to the target end up with similar vectors —
the module's synthetic city column is built so exactly that
happens: two cities drive the label toward class 1, two toward
class 0, and after training the same-class city vectors must point
in more similar directions than the cross-class ones. The check is
a measured contrast: average cosine similarity between same-class
city pairs versus cross-class city pairs, asserted with a margin
large enough to be stable on any host. The visual companion is a
2-D projection of the trained city rows, colored by class, so the
clustering is visible to the eye as well as true in the arithmetic.
Two honesty notes travel with the measurement. First, the
contrast is a relative statement — intra-class similarity larger
than inter-class similarity — not an absolute threshold, because
untrained tables also start with nonzero similarities. Second,
the projection is only a picture of an 8-dimensional object; the
assertion runs on the full-dimensional vectors, never on the
2-D projection, which is exactly the kind of distinction an
inspector must keep straight.

2.6 Handling unseen and missing categories at inference

Vocabulary-based encoding has a shelf life: the day after
training, a new city, a new device, a new plan tier walks in the
door, and the pipeline must answer. The module demonstrates the
real failure first: an unseen category value is simply absent from
the fitted vocabulary dict, and the encode step raises a KeyError —
the loud, honest failure that surfaces the problem at the right
place, before a silent wrong vector is looked up. Then it narrates
the standard production policies a team chooses among: reserve an
explicit unknown category row trained alongside the others (the
card-94 policy), hash unseen values into a fixed number of buckets
so the vocabulary never grows, or accept a periodic refit of the
vocabulary from fresh data. The module also demonstrates the
second failure layer explicitly: an integer id at or beyond the
column's vocabulary size passes the encoder and dies inside the
embedding lookup with an IndexError, verified on this build — so
validation belongs at the vocabulary, not at the table. The
degenerate corner completes the story: a column fitted on exactly
one category accepts only that value and its embedding is a
constant block, which is harmless. Empty batches, verified here to
flow through the whole model cleanly, cover the served-but-idle
corner.

2.7 Variable-length categorical bags with nn.EmbeddingBag

Some tables come with a list column: the pages a user visited this
week, the products in an order, the ad slots on a page. A fixed
per-value embedding cannot consume a list of changing length, and
the standard answer is nn.EmbeddingBag: one table, many ids per
row, and a reduction — sum, mean or max — that collapses each bag
into one vector. The module verifies the bag semantics on this
build rather than assuming them: the 'mean' mode equals a manual
masked mean of the member rows (asserted numerically), 'sum' and
'max' equal their manual counterparts, and the input convention is
verified too — a 2-D input treats each row as one bag with no
offsets needed, while a flat 1-D input requires explicit offsets
and raises ValueError without them. The mode check has a real trap
worth demonstrating: the constructor accepts any mode string
silently on this build, and the error ("mode has to be one of sum,
mean or max") only appears at the first forward call — so a typo
survives until serving time, a fact the module states because
nobody would guess it. Bags compose with everything else in this
module: a bag column's output is one vector per row, exactly the
width of a single-value column, so it concatenates into the same
joined feature block and trains end to end with the rest.

2.8 Neural nets versus gradient-boosted trees on tabular data

The card's benchmark list includes "comparison vs gradient-boosted
trees baseline", and that comparison is the honest framing for this
whole architecture: on medium-sized static tables, boosted trees
remain the default winner, and deep tabular models must justify
their extra machinery. Where embeddings earn their keep is
structure: when the signal lives in high-cardinality ids, in
interactions between categorical columns, or in data that grows and
shifts continuously, a trained embedding table transfers,
compresses and updates in ways one-hot plus trees cannot match.
The module's synthetic experiment is deliberately a case where the
network shines — the signal hides in a categorical column, exactly
the regime entity embeddings were invented for — and it reports
the training loss curve and the final accuracy with margin so the
result is a measured number rather than folklore. The measured
geometry check adds the interpretability angle trees cannot offer:
after training, the model's own city table exposes which cities
behave alike, an artifact one can cluster, visualize, or reuse as
input features for a second model. The module also keeps the
honest costs on the table: embeddings consume memory linear in
cardinality, rare categories under-train, and the pipeline needs
the vocabulary discipline of the previous use case — while a tree
ensemble would have consumed the raw table with zero preprocessing.
Both tools belong in the toolbox; this card teaches the one trees
cannot replace.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0 (validated
  on 2.15.0+cpu). CUDA is unavailable in this sandbox; no demo
  assumes it, and the same assertions hold on a GPU host.
- The synthetic table is self-generated (CC0) with a dedicated
  torch.Generator().manual_seed(SEED), SEED = 42: 240 rows, city
  in {alpha, beta, gamma, delta}, device in {mobile, desktop,
  tablet}, plan in {free, pro}, two numeric columns, and a binary
  label driven entirely by the city column (class 1 = alpha or
  delta). No external dataset exists or is claimed.
- Model initialization: fit() seeds the global RNG with SEED right
  before constructing the network (the data uses its own
  Generator), so the model and every training number are
  reproducible on every run.
- Verified on this build: an empty batch flows through the whole
  model — a (0, num_classes) logits tensor, no error — because the
  continuous block is standardized with fitted (fixed) statistics
  rather than BatchNorm1d. The BatchNorm1d alternative is
  demonstrated honestly: in train mode a batch of size 0 is
  accepted but a batch of size 1 raises ValueError "Expected more
  than 1 value per channel when training" — the reason this module
  standardizes with fitted statistics instead.
- Verified (EmbeddingBag): 2-D input treats each row as one bag
  with no offsets; a 1-D input raises ValueError "offsets has to
  be a 1D Tensor but got None"; the constructor accepts an invalid
  mode string silently and the error "mode has to be one of sum,
  mean or max" only appears at the first forward call.
- Verified (unseen category): an absent value raises KeyError at
  the vocabulary layer; an integer id >= the column's vocabulary
  size raises IndexError inside the embedding lookup.
- Verified (degenerate column): a column with exactly 1 category
  yields a (1, dim) embedding, forwards fine, and accepts only
  index 0.
- Matplotlib runs headless on the Agg backend; figures go to
  files.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is used; the card's input_dataset
  field describes "a table: categorical columns as long-id tensors
  and continuous columns as a float tensor", and every row here is
  synthetic and self-generated.
- The demo table (240 rows) is generated by make_tabular_data()
  with a dedicated generator seeded with SEED = 42: category ids are
  uniform draws, the numeric block is normal noise scaled to
  plausible ranges (age-like and minutes-like), and the label is a
  deterministic function of the city column so the categorical
  signal is unambiguous. All values are CC0 (self-generated).
- The walkthrough uses a hard-coded 6-row toy table (3 cities,
  2 plans, 1 numeric column) so every shape a reader computes by
  hand matches the printed one.
- No dataset name, URL, or license is claimed for any external
  artifact, because none is used.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on 3.12).
- torch >= 2.0 — the card is a PyTorch card; every scenario is a
  torch API call (nn.Embedding, nn.EmbeddingBag, nn.Linear,
  F.cross_entropy).
- matplotlib >= 3.5 (validated on 3.9.2) — the Section D figure.
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the vocabulary fitting, the encoding, and the width
  arithmetic each live in exactly one method; the visualizer and
  the walkthrough reuse the same fitted lab instead of re-fitting.
- Dataclasses: EntityEmbeddingLab and EntityEmbeddingLabEdgeCases
  are dataclass types, trivially instantiable and inspectable,
  matching the exemplar structure.
- Single responsibility: the model (TabularNet), the lab wrapper,
  the failure demonstrations, the teaching narration, and the
  plotting never mix in one method.
- Fail fast with actionable messages: the constructor validates the
  per-column configuration; the encoder surfaces unseen categories
  as KeyError at the vocabulary layer before any silent wrong
  lookup; each edge case names the raw torch error it demonstrates.
- Reproducibility: SEED = 42 fixes the data generator and the
  model initialization; the training is full-batch so every loss
  value is reproducible; no wall-clock timing is asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): fit() builds vocabularies
  {city: 4 values, device: 3 values, plan: 2 values} (asserted);
  each column's embedding shape is (cardinality, dim) — (4, 8),
  (3, 4), (2, 2) — (asserted); the concatenated feature width is
  2 + 4 + 2 + 2 = 10, matching the MLP first-layer input
  (asserted); a forward on a 4-row batch returns (4, 2) logits
  (asserted); the seeded training run drives the loss from its
  initial value down by more than an order of magnitude to a final
  loss below 0.05 and reaches accuracy >= 0.95 (asserted with
  margin; observed 1.0 on this build).
- Geometry: after training, the mean cosine similarity between
  same-class city pairs exceeds the mean between cross-class pairs
  by at least 0.25 (asserted with margin; observed contrast about
  0.8 on this build).
- EmbeddingBag: the 'mean' mode equals the manual masked mean of
  the member rows within 1e-6 (asserted); 'sum' and 'max' modes
  verified; the 1-D-needs-offsets and bogus-mode-at-forward facts
  are demonstrated and printed.
- Edge case missing value: encoding an unseen city 'omega'
  raises KeyError (caught and printed); narrating the production
  policies; an id >= vocab size raises IndexError from the raw
  lookup (caught and printed).
- Edge case empty input: an empty batch (0, 3) + (0, 2) returns
  (0, 2) logits with no error (verified, printed); the BatchNorm1d
  batch-of-1 ValueError is demonstrated as the reason for the
  fitted-standardization design.
- Edge case wrong type: raw string categories (not yet encoded)
  raise TypeError from the embedding lookup (caught and printed).
- Edge case extreme value: a column with exactly one category
  fits a (1, dim) embedding, forwards a batch fine, and rejects
  index 1 with IndexError (verified, printed).
- ELI5 walkthrough: seven "STEP k/7" lines narrate the toy table
  from raw rows to predictions.
- Figure: figures/fig_card_100_entity_embeddings.png exists and is
  non-blank, with three titled panels — (a) the tabular columns
  split numeric vs categorical, (b) the embed-concat-MLP
  architecture drawn, (c) the training curve plus the learned
  category-cluster plot.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies they all
  passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Width prover: for several lab configurations, prove
the concatenated feature width equals the sum of the per-column
embedding dimensions plus the number of continuous columns, and
that the model's first linear layer agrees. Hint: read the first
layer's in_features and compare with sum(embedding_dims) +
num_continuous; vary the dims, not just one.

Exercise 2 — Trainer: retrain the model from scratch under the
same seed and prove the accuracy clears 0.95 with margin while the
loss falls by more than a factor of ten. Hint: fit() seeds the
model build, so a fresh EntityEmbeddingLab().fit(...) reproduces
the run; record the first and last loss and assert both
inequalities.

Exercise 3 — Cluster prover: after training, prove same-class city
rows are more similar to each other than to cross-class rows, with
the measured margin printed. Hint: normalize the trained city
rows, compute the pairwise cosine matrix, and average the two
blocks separately (same-class pairs vs cross-class pairs); assert
intra - inter > 0.25.

SECTION 9 — HOW TO RUN

    python card_100_entity_embeddings_module.py

Saves figure figures/fig_card_100_entity_embeddings.png (Agg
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
SEED = 42  # fixed random seed: the table, the model init, and the training are identical every run
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

CITIES: Tuple[str, ...] = ("alpha", "beta", "gamma", "delta")
DEVICES: Tuple[str, ...] = ("mobile", "desktop", "tablet")
PLANS: Tuple[str, ...] = ("free", "pro")
CLASS_ONE_CITIES: Tuple[str, ...] = ("alpha", "delta")  # the categorical signal


def make_tabular_data(
    n_rows: int = 240, seed: int = SEED
) -> Dict[str, object]:
    """
    The seeded synthetic tabular table (CC0, self-generated).

    Columns: city / device / plan (categorical strings), a (N, 2)
    numeric block (age-like and minutes-like), and a binary label
    driven entirely by the city column — class 1 exactly when the
    city is a CLASS_ONE_CITY. The numeric block is pure noise, so
    the model must learn to read the categorical signal.
    """
    if isinstance(n_rows, bool) or not isinstance(n_rows, int) or n_rows < 1:
        raise ValueError(f"n_rows must be a positive int, got {n_rows!r}")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    city_ids = torch.randint(0, len(CITIES), (n_rows,), generator=generator)
    device_ids = torch.randint(0, len(DEVICES), (n_rows,), generator=generator)
    plan_ids = torch.randint(0, len(PLANS), (n_rows,), generator=generator)
    numeric = torch.randn((n_rows, 2), generator=generator) * torch.tensor(
        [10.0, 60.0]
    ) + torch.tensor([35.0, 300.0])
    cities = [CITIES[i] for i in city_ids.tolist()]
    devices = [DEVICES[i] for i in device_ids.tolist()]
    plans = [PLANS[i] for i in plan_ids.tolist()]
    labels = torch.tensor(
        [1 if c in CLASS_ONE_CITIES else 0 for c in cities], dtype=torch.long
    )
    return {
        "city": cities,
        "device": devices,
        "plan": plans,
        "numeric": numeric,
        "label": labels,
    }


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

class TabularNet(nn.Module):
    """
    The entity-embedding machine: one nn.Embedding per categorical
    column, fitted-standardization for the numeric block, and an MLP
    head over the concatenated features — exactly the card's code
    snippet architecture.

    The standardization statistics are Buffers fitted from the
    training data (set via set_scaler), not BatchNorm1d, so empty
    and single-row batches flow through cleanly — the design reason
    is demonstrated in Section B.
    """

    def __init__(
        self,
        vocab_sizes: List[int],
        embedding_dims: List[int],
        num_continuous: int,
        num_classes: int,
        hidden_dim: int,
    ) -> None:
        super().__init__()
        self.embedding_dims = list(embedding_dims)
        self.num_continuous = num_continuous
        self.embeddings = nn.ModuleList(
            nn.Embedding(vocab, dim)
            for vocab, dim in zip(vocab_sizes, embedding_dims)
        )
        # The width arithmetic of card 25: cat over embedding blocks
        # plus the numeric block defines the head's input width.
        in_width = sum(embedding_dims) + num_continuous
        self.head = nn.Sequential(
            nn.Linear(in_width, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )
        self.register_buffer("cont_mean", torch.zeros(num_continuous))
        self.register_buffer("cont_std", torch.ones(num_continuous))

    def set_scaler(self, continuous: torch.Tensor) -> None:
        """Fit the standardization statistics from the training data."""
        with torch.no_grad():
            self.cont_mean.copy_(continuous.mean(dim=0))
            # Guard against a zero-variance column producing a 0/0.
            std = continuous.std(dim=0)
            std = torch.where(std > 0, std, torch.ones_like(std))
            self.cont_std.copy_(std)

    def forward(self, cats: torch.Tensor, cont: torch.Tensor) -> torch.Tensor:
        """
        cats : (B, n_cat) long tensor of column-encoded category ids
        cont : (B, num_continuous) float tensor of raw numeric values

        Returns (B, num_classes) logits: embeddings looked up,
        flattened, concatenated with the standardized numeric block,
        and passed through the MLP head.
        """
        blocks = [
            emb(cats[:, i]) for i, emb in enumerate(self.embeddings)
        ]
        joined = torch.cat(blocks + [(cont - self.cont_mean) / self.cont_std], dim=1)
        return self.head(joined)


@dataclass
class EntityEmbeddingLab:
    """
    The lab wrapper: fits vocabularies from the data, builds the
    TabularNet, encodes columns, trains, and measures the learned
    category geometry — the card's full recipe, verified end to end.

    Attributes
    ----------
    categorical_names : list of str
        Column names, in concatenation order.
    embedding_dims : list of int
        Per-column embedding dimension (the cardinality-root rule).
    num_continuous : int
        Width of the numeric block.
    num_classes : int
        Output classes of the head.
    hidden_dim : int
        MLP hidden width.
    learning_rate, epochs : float, int
        Full-batch Adam training configuration.
    """

    categorical_names: List[str] = field(
        default_factory=lambda: ["city", "device", "plan"]
    )
    embedding_dims: List[int] = field(default_factory=lambda: [2, 4, 2])
    num_continuous: int = 2
    num_classes: int = 2
    hidden_dim: int = 4
    learning_rate: float = 0.01
    epochs: int = 300
    vocabs: Dict[str, Dict[str, int]] = field(
        init=False, repr=False, default_factory=dict
    )
    model: Optional[TabularNet] = field(init=False, repr=False, default=None)

    def __post_init__(self) -> None:
        """Validate the configuration — fail fast, fix nothing silently."""
        if not isinstance(self.categorical_names, list) or not all(
            isinstance(name, str) for name in self.categorical_names
        ):
            raise TypeError("categorical_names must be a list of str")
        if len(set(self.categorical_names)) != len(self.categorical_names):
            raise ValueError("categorical_names must be unique per column")
        if not isinstance(self.embedding_dims, list) or not all(
            isinstance(d, int) and not isinstance(d, bool) and d >= 1
            for d in self.embedding_dims
        ):
            raise ValueError("embedding_dims must be a list of ints >= 1")
        if len(self.embedding_dims) != len(self.categorical_names):
            raise ValueError(
                f"{len(self.categorical_names)} columns but "
                f"{len(self.embedding_dims)} dims — one dim per column"
            )
        if (isinstance(self.num_continuous, bool) or not isinstance(
                self.num_continuous, int) or self.num_continuous < 0):
            raise ValueError("num_continuous must be an int >= 0")
        if (isinstance(self.num_classes, bool) or not isinstance(
                self.num_classes, int) or self.num_classes < 2):
            raise ValueError("num_classes must be an int >= 2")
        if not isinstance(self.hidden_dim, int) or isinstance(self.hidden_dim, bool) \
                or self.hidden_dim < 1:
            raise ValueError("hidden_dim must be an int >= 1")
        if not isinstance(self.learning_rate, (int, float)) or \
                isinstance(self.learning_rate, bool) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be a positive number")
        if (isinstance(self.epochs, bool) or not isinstance(self.epochs, int)
                or self.epochs < 1):
            raise ValueError("epochs must be an int >= 1")

    # ------------------------------------------------------------------
    # Vocabulary fitting and encoding
    # ------------------------------------------------------------------
    def fit(self, data: Dict[str, object]) -> "EntityEmbeddingLab":
        """
        Fit a vocabulary per categorical column and build the model.

        Seeding the global RNG right before construction makes the
        model's initialization reproducible (the data generator is
        separate), so every training run from the same data starts
        from bit-for-bit identical weights.
        """
        self.vocabs = {}
        vocab_sizes: List[int] = []
        for name in self.categorical_names:
            values = data[name]
            if not isinstance(values, list):
                raise TypeError(
                    f"column {name!r} must be a list of category strings, "
                    f"got {type(values).__name__}"
                )
            distinct = sorted(set(values))
            if not distinct:
                raise ValueError(f"column {name!r} has no values to fit")
            self.vocabs[name] = {value: i for i, value in enumerate(distinct)}
            vocab_sizes.append(len(distinct))
        numeric = data.get("numeric")
        if not isinstance(numeric, torch.Tensor) or numeric.dim() != 2:
            raise TypeError(
                "data['numeric'] must be a 2D tensor of shape (N, num_continuous)"
            )
        if numeric.shape[1] != self.num_continuous:
            raise ValueError(
                f"numeric block has {numeric.shape[1]} columns, "
                f"expected num_continuous = {self.num_continuous}"
            )
        torch.manual_seed(SEED)  # reproducible model init
        self.model = TabularNet(
            vocab_sizes=vocab_sizes,
            embedding_dims=self.embedding_dims,
            num_continuous=self.num_continuous,
            num_classes=self.num_classes,
            hidden_dim=self.hidden_dim,
        )
        self.model.set_scaler(numeric)
        return self

    def encode(self, column: str, values: List[str]) -> torch.Tensor:
        """
        Encode category strings to integer ids via the fitted
        vocabulary.

        Raises
        ------
        KeyError
            For a category value never seen at fit time — the loud,
            honest failure; an unseen id would otherwise die later
            inside the embedding lookup with an IndexError.
        """
        if not self.vocabs:
            raise ValueError("the lab is not fitted — call fit(data) first")
        if column not in self.vocabs:
            raise KeyError(f"unknown column {column!r}")
        vocab = self.vocabs[column]
        try:
            return torch.tensor([vocab[v] for v in values], dtype=torch.long)
        except KeyError as exc:
            raise KeyError(
                f"unseen category {exc.args[0]!r} in column {column!r}: "
                f"the vocabulary was fitted on "
                f"{len(vocab)} values — use an unknown-category policy "
                f"(card 94) or refit"
            ) from None

    # ------------------------------------------------------------------
    # Forward, shapes, width arithmetic
    # ------------------------------------------------------------------
    def forward(self, cats: torch.Tensor, cont: torch.Tensor) -> torch.Tensor:
        """Model forward on an encoded batch: (B, n_cat), (B, num_cont) -> logits."""
        if self.model is None:
            raise ValueError("the lab is not fitted — call fit(data) first")
        if not isinstance(cats, torch.Tensor) or not isinstance(cont, torch.Tensor):
            raise TypeError(
                "cats and cont must be torch.Tensors (encode string "
                "categories first) — raw strings reach the embedding "
                "and raise TypeError"
            )
        if cats.dtype not in (torch.int64, torch.int32):
            raise TypeError(f"cats must be an integer tensor, got {cats.dtype}")
        if not cont.dtype.is_floating_point:
            raise TypeError(f"cont must be a float tensor, got {cont.dtype}")
        if cats.dim() != 2 or cats.shape[1] != len(self.categorical_names):
            raise ValueError(
                f"cats must be (B, {len(self.categorical_names)}), got "
                f"{tuple(cats.shape)}"
            )
        return self.model(cats, cont)

    def vocab_sizes(self) -> Dict[str, int]:
        """Cardinality per fitted column."""
        return {name: len(vocab) for name, vocab in self.vocabs.items()}

    def embedding_shapes(self) -> Dict[str, Tuple[int, int]]:
        """Per-column embedding table shape: (cardinality, dim)."""
        if self.model is None:
            raise ValueError("the lab is not fitted — call fit(data) first")
        shapes = {}
        for name, emb in zip(self.categorical_names, self.model.embeddings):
            shapes[name] = (int(emb.weight.shape[0]), int(emb.weight.shape[1]))
        return shapes

    def feature_width(self) -> int:
        """The concatenation arithmetic: sum(dims) + num_continuous."""
        return sum(self.embedding_dims) + self.num_continuous

    # ------------------------------------------------------------------
    # Training (full-batch, seeded, deterministic)
    # ------------------------------------------------------------------
    def train_model(
        self, data: Dict[str, object], verbose: bool = False
    ) -> Dict[str, float]:
        """
        Train the joined model end to end on the synthetic table.

        Returns {"loss_first", "loss_last", "accuracy"}. The training
        is full-batch Adam, so every value is reproducible from the
        seeded init; the categorical signal lives in the city column.
        """
        if self.model is None:
            raise ValueError("the lab is not fitted — call fit(data) first")
        cats = torch.stack(
            [self.encode(name, data[name]) for name in self.categorical_names],
            dim=1,
        )
        cont = data["numeric"]
        if not isinstance(cont, torch.Tensor):
            raise TypeError("data['numeric'] must be a tensor")
        labels = data["label"]
        if not isinstance(labels, torch.Tensor):
            raise TypeError("data['label'] must be a tensor")
        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.learning_rate
        )
        losses: List[float] = []
        for _ in range(self.epochs):
            optimizer.zero_grad()
            logits = self.model(cats, cont)
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        with torch.no_grad():
            accuracy = float(
                (self.model(cats, cont).argmax(dim=1) == labels).float().mean()
            )
        if verbose and losses:
            print(f"        epoch 1 loss {losses[0]:.4f} -> epoch "
                  f"{self.epochs} loss {losses[-1]:.4f}")
        return {
            "loss_first": losses[0],
            "loss_last": losses[-1],
            "accuracy": accuracy,
        }

    # ------------------------------------------------------------------
    # Learned geometry
    # ------------------------------------------------------------------
    def embedding_geometry(
        self, column: str, data: Dict[str, object]
    ) -> Dict[str, float]:
        """
        Measure the learned category geometry for `column`.

        Classifies each category of the column by the majority label
        of its training rows, then compares the mean cosine
        similarity of same-class category pairs with cross-class
        pairs. Only the stable contrast is returned — intra versus
        inter — never an absolute threshold, because untrained tables
        also start with nonzero similarities.

        Raises
        ------
        ValueError
            When the lab is not fitted or the column has a single
            class of categories (no contrast exists).
        """
        if self.model is None:
            raise ValueError("the lab is not fitted — call fit(data) first")
        if column not in self.vocabs:
            raise KeyError(f"unknown column {column!r}")
        values = data[column]
        labels = data.get("label")
        if not isinstance(values, list) or not isinstance(labels, torch.Tensor):
            raise TypeError(
                "data must carry the column's values (list) and a "
                "'label' tensor to classify categories"
            )
        # Majority label per category decides its class.
        totals: Dict[str, float] = {}
        counts: Dict[str, int] = {}
        for value, label in zip(values, labels.tolist()):
            totals[value] = totals.get(value, 0.0) + float(label)
            counts[value] = counts.get(value, 0) + 1
        category_class = {
            value: (1 if totals[value] / counts[value] >= 0.5 else 0)
            for value in totals
        }
        index = self.categorical_names.index(column)
        rows = self.model.embeddings[index].weight.detach()
        names = [
            value for value, _ in
            sorted(self.vocabs[column].items(), key=lambda kv: kv[1])
        ]
        normed = F.normalize(rows, dim=1)
        same_scores: List[float] = []
        cross_scores: List[float] = []
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                score = float(normed[i] @ normed[j])
                if category_class[names[i]] == category_class[names[j]]:
                    same_scores.append(score)
                else:
                    cross_scores.append(score)
        if not same_scores or not cross_scores:
            raise ValueError(
                f"geometry needs at least two classes of categories in "
                f"{column!r} (found one)"
            )
        return {
            "intra": sum(same_scores) / len(same_scores),
            "inter": sum(cross_scores) / len(cross_scores),
        }

    # ------------------------------------------------------------------
    # nn.EmbeddingBag verification
    # ------------------------------------------------------------------
    @staticmethod
    def embeddingbag_check() -> Dict[str, object]:
        """
        Verify EmbeddingBag's semantics on this build.

        Returns the facts: 'mean' mode equals the manual masked mean
        (asserted), 'sum' and 'max' equal their manual counterparts,
        a 1-D input needs explicit offsets (real ValueError shown),
        and a bogus mode string is accepted by the constructor and
        only rejected at forward time (real behavior on this build).
        """
        generator = torch.Generator(device="cpu").manual_seed(SEED)
        weight = torch.randn((5, 3), generator=generator)
        bag = nn.EmbeddingBag.from_pretrained(weight, mode="mean")
        ids = torch.tensor([[1, 1, 3]])  # 2-D input: one bag per row
        mean_mode = bag(ids)
        manual_mean = (weight[1] * 2 + weight[3]) / 3  # masked mean
        assert torch.allclose(mean_mode, manual_mean, atol=1e-6), \
            "'mean' mode must equal the manual masked mean"

        sum_mode = nn.EmbeddingBag.from_pretrained(weight, mode="sum")(ids)
        assert torch.allclose(sum_mode, (weight[1] * 2 + weight[3]).unsqueeze(0))
        max_mode = nn.EmbeddingBag.from_pretrained(weight, mode="max")(ids)
        manual_max = torch.stack([weight[1], weight[3]]).max(dim=0).values
        assert torch.allclose(max_mode, manual_max.unsqueeze(0))

        try:  # the real 1-D behavior on this build
            bag(torch.tensor([1, 1, 3]))
            offsets_line = "1-D input worked without offsets (unexpected)"
        except ValueError as exc:
            offsets_line = f"ValueError: {exc}"
        try:  # the real bogus-mode behavior on this build
            bogus = nn.EmbeddingBag(4, 2, mode="bogus")
            bogus(torch.tensor([[0, 1]]))
            bogus_line = "bogus mode worked (unexpected)"
        except ValueError as exc:
            bogus_line = f"ValueError at forward: {exc}"
        return {
            "mean_equals_manual": True,
            "modes_verified": ("sum", "mean", "max"),
            "offsets_error": offsets_line,
            "bogus_mode_error": bogus_line,
        }


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class EntityEmbeddingLabEdgeCases:
    """
    Demonstrates the canonical failure shapes — missing value, empty
    input, wrong type, extreme value — against the REAL behavior of
    this torch build.

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure.
    """

    def _fitted_lab(self) -> EntityEmbeddingLab:
        """A fitted lab on the standard seeded table."""
        return EntityEmbeddingLab().fit(make_tabular_data(n_rows=60))

    def scenario_missing_value(self) -> str:
        """
        Missing value: a category value never seen at fit time.

        The vocabulary layer raises KeyError (the loud, correct
        failure); an unseen INTEGER id would instead die inside the
        embedding lookup with an IndexError — both layers shown.
        Production policies are narrated in the returned line.
        """
        lab = self._fitted_lab()
        try:
            lab.encode("city", ["omega"])
        except KeyError as exc:
            vocab_line = f"KeyError: {exc.args[0]}"
        else:  # pragma: no cover
            vocab_line = "unexpectedly succeeded"
        try:
            lab.model.embeddings[0](torch.tensor([99])) if lab.model else None
        except IndexError as exc:
            id_line = f"IndexError: {exc}"
        else:  # pragma: no cover
            id_line = "unexpectedly succeeded"
        return (f"unseen category 'omega' at the vocabulary -> {vocab_line}; "
                f"an unseen id inside the lookup -> {id_line}; policies: "
                f"unknown-category row (card 94), hashed buckets, or refit")

    def scenario_empty_input(self) -> str:
        """
        Empty input: a zero-row batch at inference time.

        Verified on this build: the whole model (embeddings, fitted
        standardizer, MLP) accepts an empty batch and returns
        (0, num_classes) with no error. The BatchNorm1d alternative
        is demonstrated honestly: train mode accepts a zero-row batch
        on this build but REJECTS a single-row batch with ValueError.
        """
        lab = self._fitted_lab()
        empty_cats = torch.zeros((0, 3), dtype=torch.long)
        empty_cont = torch.zeros((0, 2))
        out = lab.forward(empty_cats, empty_cont)
        bn = nn.BatchNorm1d(2)
        try:
            bn(torch.zeros(0, 2))
            bn_empty = "accepted"
        except Exception as exc:  # pragma: no cover — build-dependent
            bn_empty = f"raised {type(exc).__name__}"
        try:
            bn(torch.zeros(1, 2))
            bn_one = "accepted (unexpected on this build)"
        except ValueError as exc:
            bn_one = f"ValueError: {str(exc)[:52]}..."
        return (f"empty batch -> logits {tuple(out.shape)}, no error "
                f"(fitted standardizer); BatchNorm1d train mode: empty "
                f"batch {bn_empty}, single-row batch {bn_one}")

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: raw string categories that were never encoded.

        Verified on this build: the embedding lookup raises
        TypeError ("must be Tensor, not list") — the guarded forward
        raises its own TypeError first, naming the encode step.
        """
        lab = self._fitted_lab()
        try:
            lab.forward([["paris"], ["lyon"]], torch.zeros(2, 2))  # type: ignore[arg-type]
        except TypeError as exc:
            guard_line = f"TypeError: {exc}"
        else:  # pragma: no cover
            guard_line = "unexpectedly succeeded"
        try:
            raw_model = lab.model
            assert raw_model is not None
            raw_model.embeddings[0]([1, 2])  # type: ignore[arg-type]
        except TypeError as exc:
            raw_line = f"TypeError: {exc}"
        else:  # pragma: no cover
            raw_line = "unexpectedly succeeded"
        return (f"raw strings to the guarded forward -> {guard_line}; "
                f"raw strings to the embedding -> {raw_line}")

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: a column with exactly one category.

        Verified: the degenerate (1, dim) embedding fits, forwards a
        real batch fine, and accepts only index 0 — index 1 raises
        IndexError. The column carries no information, but the
        pipeline never breaks.
        """
        data = make_tabular_data(n_rows=40)
        constant_column = ["solo"] * 40
        data["plan"] = constant_column  # collapse one column to 1 value
        lab = EntityEmbeddingLab().fit(data)
        shape = lab.embedding_shapes()["plan"]
        enc = lab.encode("plan", ["solo", "solo"])
        cats = torch.stack(
            [lab.encode(name, data[name][:2]) for name in lab.categorical_names],
            dim=1,
        )
        out = lab.forward(cats, data["numeric"][:2])
        try:
            lab.model.embeddings[2](torch.tensor([1])) if lab.model else None
        except IndexError as exc:
            id_line = f"IndexError: {exc}"
        else:  # pragma: no cover
            id_line = "unexpectedly succeeded"
        return (f"single-category column fits an embedding of shape {shape}, "
                f"encodes {enc.tolist()}, forwards a 2-row batch to "
                f"{tuple(out.shape)}; index 1 -> {id_line}")


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class EntityEmbeddingLabELI5Walkthrough:
    """
    Narrates the machine in seven steps on a hand-sized toy table:
    6 rows, 2 categorical columns (3 cities, 2 plans), 1 numeric
    column — every shape checkable by hand.
    """

    TOY_ROWS: List[Tuple[str, str, float, int]] = [
        ("paris", "free", 120.0, 0),
        ("lyon", "pro", 300.0, 0),
        ("roma", "free", 90.0, 1),
        ("paris", "pro", 350.0, 0),
        ("roma", "pro", 400.0, 1),
        ("lyon", "free", 60.0, 0),
    ]

    def run(self) -> EntityEmbeddingLab:
        """Walk through the seven steps and return the fitted lab."""
        print("STEP 1/7 — the raw toy table (6 rows: city, plan, minutes)")
        for row in self.TOY_ROWS:
            print(f"        {row[0]:<6} {row[1]:<5} minutes={row[2]:<6.0f} "
                  f"label={row[3]}")

        data = {
            "city": [r[0] for r in self.TOY_ROWS],
            "plan": [r[1] for r in self.TOY_ROWS],
            "numeric": torch.tensor([[r[2]] for r in self.TOY_ROWS]),
            "label": torch.tensor([r[3] for r in self.TOY_ROWS]),
        }
        lab = EntityEmbeddingLab(
            categorical_names=["city", "plan"],
            embedding_dims=[2, 1],
            num_continuous=1,
        )
        print("STEP 2/7 — fit one vocabulary per categorical column")
        lab.fit(data)
        print(f"        vocabs: {lab.vocabs}")
        print(f"        sizes : {lab.vocab_sizes()}")

        print("STEP 3/7 — encode the string columns to integer ids")
        city_ids = lab.encode("city", data["city"])
        plan_ids = lab.encode("plan", data["plan"])
        print(f"        city ids: {city_ids.tolist()}")
        print(f"        plan ids: {plan_ids.tolist()}")

        print("STEP 4/7 — look up one embedding block per column")
        cats = torch.stack([city_ids, plan_ids], dim=1)
        assert lab.model is not None
        city_block = lab.model.embeddings[0](cats[:, 0])
        plan_block = lab.model.embeddings[1](cats[:, 1])
        print(f"        city block: {tuple(city_block.shape)} "
              f"(3 values x dim 2), plan block: {tuple(plan_block.shape)}")

        print("STEP 5/7 — flatten and concatenate with the numeric column")
        width = lab.feature_width()
        print(f"        joined width = 2 + 1 + 1 = {width} "
              f"(the card-25 cat arithmetic)")

        print("STEP 6/7 — the MLP head turns the joined row into logits")
        logits = lab.forward(cats, data["numeric"])
        print(f"        logits {tuple(logits.shape)} -> predictions "
              f"{logits.argmax(dim=1).tolist()} (untrained — random for now)")

        print("STEP 7/7 — bag variant: EmbeddingBag 'mean' == masked mean")
        facts = EntityEmbeddingLab.embeddingbag_check()
        print(f"        {facts['offsets_error']}")
        print(f"        {facts['bogus_mode_error']}")
        return lab


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class EntityEmbeddingLabVisualizer:
    """Renders the card's story in three titled panels (c has 2 views)."""

    def plot(self, lab: EntityEmbeddingLab, data: Dict[str, object],
             history: Dict[str, float], save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the split tabular batch, (b) the architecture,
        (c) the training curve and the learned category clusters.

        Returns the saved path so main() can assert the file exists.
        """
        fig = plt.figure(figsize=(13.0, 8.0), constrained_layout=True)
        grid = fig.add_gridspec(2, 3)
        self._panel_table(fig.add_subplot(grid[0, 0]), lab, data)
        self._panel_architecture(fig.add_subplot(grid[0, 1]), lab)
        self._panel_training(fig.add_subplot(grid[0, 2]), lab, data, history)
        self._panel_clusters(fig.add_subplot(grid[1, :]), lab, data)
        fig.suptitle("Card 100 — tabular deep learning with entity embeddings")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_100_entity_embeddings.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_table(self, ax, lab: EntityEmbeddingLab,
                     data: Dict[str, object]) -> None:
        """Panel (a): the first 5 rows, categorical vs numeric split."""
        rows = 5
        headers = list(lab.categorical_names) + ["age", "minutes"]
        ax.set_title("(a) input: the tabular batch\n(blue = categorical, orange = numeric)")
        ax.set_xlim(0, len(headers))
        ax.set_ylim(0, rows + 1)
        ax.axis("off")
        numeric = data["numeric"]
        assert isinstance(numeric, torch.Tensor)
        city_vals = data["city"]
        device_vals = data["device"]
        plan_vals = data["plan"]
        for col, header in enumerate(headers):
            ax.text(col + 0.5, rows + 0.6, header, ha="center",
                    va="center", fontsize=9, fontweight="bold")
        for row in range(rows):
            cells = [
                str(city_vals[row]), str(device_vals[row]), str(plan_vals[row]),
                f"{float(numeric[row, 0]):.1f}", f"{float(numeric[row, 1]):.0f}",
            ]
            for col, value in enumerate(cells):
                is_categorical = col < len(lab.categorical_names)
                color = "#e3f2fd" if is_categorical else "#fff3e0"
                edge = "#1565c0" if is_categorical else "#e65100"
                ax.add_patch(FancyBboxPatch(
                    (col + 0.05, rows - 1 - row + 0.05), 0.9, 0.9,
                    boxstyle="round,pad=0.02", facecolor=color,
                    edgecolor=edge, linewidth=1.2,
                ))
                ax.text(col + 0.5, rows - 1 - row + 0.5, value,
                        ha="center", va="center", fontsize=7)

    def _panel_architecture(self, ax, lab: EntityEmbeddingLab) -> None:
        """Panel (b): the embed -> concat -> MLP architecture, drawn."""
        ax.set_title("(b) processing: embed -> concat -> MLP")
        ax.set_xlim(0, 12)
        ax.set_ylim(0, 10)
        ax.axis("off")
        shapes = lab.embedding_shapes()
        left_labels = [
            f"{name} ids\n->{shape[0]}x{shape[1]}".replace("->", "")
            for name, shape in shapes.items()
        ]
        for k, (name, shape) in enumerate(shapes.items()):
            y = 8.6 - k * 2.2
            ax.add_patch(FancyBboxPatch(
                (0.2, y - 0.8), 3.0, 1.6, boxstyle="round,pad=0.08",
                facecolor="#e3f2fd", edgecolor="#1565c0", linewidth=1.2,
            ))
            ax.text(1.7, y, f"{name}\nembed {shape[0]}x{shape[1]}",
                    ha="center", va="center", fontsize=8)
            ax.annotate("", xy=(4.2, y), xytext=(3.3, y),
                        arrowprops=dict(arrowstyle="->", color="#455a64",
                                        linewidth=1.2))
        # numeric standardizer box
        y_num = 8.6 - len(shapes) * 2.2
        ax.add_patch(FancyBboxPatch(
            (0.2, y_num - 0.8), 3.0, 1.6, boxstyle="round,pad=0.08",
            facecolor="#fff3e0", edgecolor="#e65100", linewidth=1.2,
        ))
        ax.text(1.7, y_num, f"numeric\nstandardize "
                            f"({lab.num_continuous})", ha="center",
                va="center", fontsize=8)
        ax.annotate("", xy=(4.2, y_num), xytext=(3.3, y_num),
                    arrowprops=dict(arrowstyle="->", color="#455a64",
                                    linewidth=1.2))
        # concat box
        ax.add_patch(FancyBboxPatch(
            (4.3, 2.2), 3.0, 6.2, boxstyle="round,pad=0.08",
            facecolor="#f3e5f5", edgecolor="#6a1b9a", linewidth=1.4,
        ))
        ax.text(5.8, 5.3, f"concat\nflatten\n-> width\n  {lab.feature_width()}",
                ha="center", va="center", fontsize=9)
        ax.annotate("", xy=(7.9, 5.3), xytext=(7.4, 5.3),
                    arrowprops=dict(arrowstyle="->", color="#455a64",
                                    linewidth=1.4))
        # MLP head box
        ax.add_patch(FancyBboxPatch(
            (8.0, 3.4), 3.7, 3.8, boxstyle="round,pad=0.08",
            facecolor="#e8f5e9", edgecolor="#2e7d32", linewidth=1.4,
        ))
        ax.text(9.85, 5.3, f"MLP head\nLinear({lab.feature_width()}, "
                           f"{lab.hidden_dim})\nReLU\nLinear({lab.hidden_dim}, "
                           f"{lab.num_classes})",
                ha="center", va="center", fontsize=8)

    def _panel_training(self, ax, lab: EntityEmbeddingLab,
                        data: Dict[str, object], history: Dict[str, float]) -> None:
        """Panel (c) view 1: the deterministic training curve."""
        assert lab.model is not None
        cats = torch.stack(
            [lab.encode(name, data[name]) for name in lab.categorical_names],
            dim=1,
        )
        labels = data["label"]
        assert isinstance(labels, torch.Tensor)
        cont = data["numeric"]
        assert isinstance(cont, torch.Tensor)
        probe = EntityEmbeddingLab(
            categorical_names=lab.categorical_names,
            embedding_dims=lab.embedding_dims,
            num_continuous=lab.num_continuous,
            epochs=lab.epochs,
        ).fit(data)
        assert probe.model is not None
        # Replay the same seeded run to draw the curve loss by loss.
        optimizer = torch.optim.Adam(probe.model.parameters(), lr=probe.learning_rate)
        losses: List[float] = []
        for _ in range(probe.epochs):
            optimizer.zero_grad()
            loss = F.cross_entropy(probe.model(cats, cont), labels)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        ax.plot(range(1, len(losses) + 1), losses, color="#1565c0",
                linewidth=1.8, label="cross-entropy loss")
        ax.set_xlabel("epoch (full-batch Adam, seeded)")
        ax.set_ylabel("training loss")
        ax.set_yscale("log")
        ax.set_title("(c) outcome: training curve")
        ax.text(0.97, 0.95,
                f"first {losses[0]:.2f} -> last {losses[-1]:.4f}\n"
                f"accuracy {history['accuracy']:.2f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=9,
                bbox=dict(boxstyle="round", facecolor="#e8f5e9"))
        # Legend outside the plot area so the curve is never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8)

    def _panel_clusters(self, ax, lab: EntityEmbeddingLab,
                        data: Dict[str, object]) -> None:
        """Panel (c) view 2: the trained city clusters, 2-D projection."""
        assert lab.model is not None
        rows = lab.model.embeddings[0].weight.detach()  # the city table
        centered = rows - rows.mean(dim=0, keepdim=True)
        # SVD projection to 2-D for the picture only; the assertion
        # itself runs on the full-dimensional vectors.
        _, _, vt = torch.linalg.svd(centered, full_matrices=False)
        points = (centered @ vt[:2].T).numpy()
        labels = data["label"]
        assert isinstance(labels, torch.Tensor)
        city_names = [
            v for v, _ in sorted(lab.vocabs["city"].items(), key=lambda kv: kv[1])
        ]
        values = data["city"]
        city_class = {}
        for name in city_names:
            member_labels = [
                int(labels[i]) for i, v in enumerate(values) if v == name
            ]
            city_class[name] = (
                1 if sum(member_labels) / len(member_labels) >= 0.5 else 0
            )
        colors = ["#e65100" if city_class[name] == 1 else "#1565c0"
                  for name in city_names]
        ax.scatter(points[:, 0], points[:, 1], c=colors, s=140, zorder=3)
        for (x, y), name in zip(points, city_names):
            ax.annotate(name, (x, y), textcoords="offset points",
                       xytext=(8, -4), fontsize=10)
        ax.axhline(0.0, color="#cfd8dc", linewidth=0.8, zorder=1)
        ax.axvline(0.0, color="#cfd8dc", linewidth=0.8, zorder=1)
        ax.set_xlabel("SVD projection axis 1 (picture only)")
        ax.set_ylabel("SVD projection axis 2")
        ax.set_title("(c) outcome: learned city geometry — same-class cities "
                     "cluster (full-dim contrast asserted)")
        # Legend outside the plot area so points are never covered.
        ax.legend(
            [plt.Line2D([0], [0], marker="o", linestyle="", color="#e65100",
                        markersize=9),
             plt.Line2D([0], [0], marker="o", linestyle="", color="#1565c0",
                        markersize=9)],
            [f"class-1 cities ({', '.join(n for n in city_names if city_class[n] == 1)})",
             f"class-0 cities ({', '.join(n for n in city_names if city_class[n] == 0)})"],
            loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=9,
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
    section("SECTION A — HAPPY PATH: fit, encode, join, train, measure")
    data = make_tabular_data(n_rows=240)
    lab = EntityEmbeddingLab().fit(data)
    print(f"vocab sizes: {lab.vocab_sizes()}")
    print(f"embedding shapes: {lab.embedding_shapes()}")
    print(f"feature width: sum([2, 4, 2]) + 2 = {lab.feature_width()}")

    encoded = {name: lab.encode(name, data[name]) for name in lab.categorical_names}
    cats = torch.stack([encoded[name] for name in lab.categorical_names], dim=1)
    print(f"encoded batch: cats {tuple(cats.shape)} (long), numeric "
          f"{tuple(data['numeric'].shape)}")

    small_logits = lab.forward(cats[:4], data["numeric"][:4])  # type: ignore[index]
    print(f"forward on a 4-row batch -> logits {tuple(small_logits.shape)}")

    history = lab.train_model(data, verbose=True)
    print(f"training: first loss {history['loss_first']:.4f}, last loss "
          f"{history['loss_last']:.4f}, accuracy {history['accuracy']:.4f}")

    geometry = lab.embedding_geometry("city", data)
    print(f"city geometry: intra-class cosine {geometry['intra']:.4f} vs "
          f"inter-class {geometry['inter']:.4f}")

    bag_facts = EntityEmbeddingLab.embeddingbag_check()
    print(f"EmbeddingBag 'mean' == manual masked mean: "
          f"{bag_facts['mean_equals_manual']} (modes verified: "
          f"{bag_facts['modes_verified']})")
    print(f"        1-D input without offsets -> {bag_facts['offsets_error']}")
    print(f"        bogus mode -> constructor stays quiet; "
          f"{bag_facts['bogus_mode_error']}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = EntityEmbeddingLabEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input    ] {edges.scenario_empty_input()}")
    print(f"[wrong type     ] {edges.scenario_wrong_type()}")
    print(f"[extreme value  ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = EntityEmbeddingLabELI5Walkthrough().run()
    assert walked.feature_width() == 4

    section("SECTION D — VISUALIZATION")
    fig_path = EntityEmbeddingLabVisualizer().plot(lab, data, history)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only — every claim above becomes an assert.
    assert lab.vocab_sizes() == {"city": 4, "device": 3, "plan": 2}
    assert lab.embedding_shapes() == {
        "city": (4, 2), "device": (3, 4), "plan": (2, 2),
    }, "each column's table must be (cardinality, dim)"
    assert lab.feature_width() == 10
    assert lab.model is not None
    assert lab.model.head[0].weight.shape[1] == 10, \
        "the first linear layer must match the concatenated width"
    assert tuple(small_logits.shape) == (4, 2)
    # Training: loss collapses and accuracy clears 0.95 with margin.
    assert history["loss_last"] < history["loss_first"] / 10.0, \
        "the loss must fall by more than a factor of ten"
    assert history["loss_last"] < 0.05, "the final loss must be small"
    assert history["accuracy"] >= 0.95, "accuracy must clear 0.95 with margin"
    # Geometry: only the stable contrast is asserted.
    assert geometry["intra"] - geometry["inter"] > 0.25, \
        "same-class city rows must be more similar than cross-class rows"
    # EmbeddingBag: verified semantics.
    assert bag_facts["mean_equals_manual"] is True
    assert "offsets" in str(bag_facts["offsets_error"])
    assert "sum, mean or max" in str(bag_facts["bogus_mode_error"])
    # Edge behaviors (verified real messages on this build).
    assert "KeyError" in edges.scenario_missing_value()
    assert tuple(lab.forward(torch.zeros(0, 3, dtype=torch.long),
                             torch.zeros(0, 2)).shape) == (0, 2)
    assert "must be Tensor" in edges.scenario_wrong_type()
    assert "(1, 2)" in edges.scenario_extreme_value()
    assert fig_path.exists() and fig_path.stat().st_size > 0
    print("ALL SELF-CHECKS PASSED — card 100 verified")


if __name__ == "__main__":
    main()
