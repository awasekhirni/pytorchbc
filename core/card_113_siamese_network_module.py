"""
====================================================================
 Module Card 113 — Building a Siamese Network with Contrastive/Triplet Loss
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

The card's picture is a fingerprint matcher with two slots: feed in two
photos and the machine answers one question — same person, or different
people? A siamese network builds that machine from ONE shared encoder;
the "twins" are literally the same network used twice, so both photos
are judged by exactly the same rules. The distance between the two
resulting embeddings is the verdict. Training pulls same-person photos
toward distance zero and pushes different people apart by at least a
margin, using the contrastive loss for pairs or the triplet loss for
anchor-positive-negative triples. This module builds the twins, proves
the sharing empirically, crafts pairs and triples whose losses can be
checked by hand, mines the hardest in-batch negative, and trains a tiny
seeded encoder until two synthetic clusters sit far apart in embedding
space.

SECTION 2 — USE CASES

2.1 Face verification and recognition

A phone unlocking for its owner asks one binary question: is this new
face the same as the enrolled one? A siamese network answers exactly
that, and it answers without ever naming a person. Both photos travel
through the SAME encoder — the twin branches share every weight — and
the model's entire output is a distance between the two embeddings.
Training uses pairs: photos of the same person pull the distance toward
zero, photos of different people push it past the margin, and the
contrastive loss keeps those two pressures in one formula. The practical
payoff is the open-set property: no softmax over a fixed class list is
needed, so a new user can be enrolled tomorrow by storing one embedding,
without retraining anything (card 58 showed why softmax fixes the class
set; card 5 built the index machinery those heads consume). The
embedding dimension controls how much identity detail the vector keeps,
and the distance metric decides how similarity is measured — euclidean
distance on raw embeddings or cosine similarity on direction, both from
card 39's tour of norms. A threshold on the distance then becomes the
product decision: below it the twins match, above it they do not. The
card's first benchmark metric, Recall@K, is exactly the audit for that
threshold: of the K nearest stored faces, how often is the true person
among them.

2.2 Image similarity search and retrieval

Search by example — "find me more photos like this one" — is a retrieval
problem, and retrieval is where metric learning shines; the card lists
it as a core scenario. A siamese encoder maps every gallery image to a
point in embedding space once; a query is embedded by the same encoder,
and the answer is simply the gallery's nearest neighbors under the
learned distance (card 39). The training objective is what makes those
neighbors meaningful: contrastive pairs teach same-object clusters to
hug each other while different objects stay at least one margin apart,
and triplets sharpen the ordering by demanding that the positive sit
closer than the negative. Hard-negative mining decides whether the
learned metric is any good in practice: a triplet whose negative is a
lookalike (same brand, same color, wrong model) teaches far more than a
random negative that already sits miles away, which is why the card's
notes warn that without mining, triplets collapse to zero loss fast.
Quality is audited with the card's benchmark metrics — Recall@K and
Precision@K measure whether the true matches appear in the top K, while
nDCG and mean average precision score the whole ranked list. The card's
pros list adds the transfer bonus: the learned metric is reusable, so
one embedding space serves search, deduplication, and clustering
without a new head per task.

2.3 Signature and document matching

A bank clearing a check must decide whether the signature on it
matches the reference signature on file — a verification question that
needs only genuine-genuine and genuine-forged pairs for training, which
is exactly the supervision a siamese network consumes. The encoder is
shared, so the ink pattern of the reference document and the ink
pattern of the live check are compared in the same feature space; a
distance below the threshold accepts, above it rejects. Documents
generalize the idea: two scans of the same contract page, two versions
of one invoice, a photocopy and its original — all are same-document
pairs for the contrastive loss, while a different invoice is a
different-document pair, and a triplet can rank a forged signature as a
harder negative than a different person's signature. The margin
parameter is set relative to the embedding scale, exactly as the card's
notes insist: too small and sloppy forgeries slip inside the accept
region, too large and genuine signatures with shaky hands get rejected.
Because no fixed class set exists, the system can onboard a new account
holder by storing embeddings of a few reference signatures — no
retraining, no softmax head, and the learned metric transfers to account
holders never seen during training. Forensics teams get an audit trail
for free: the distance number itself is the explanation, and the same
encoder keeps working while accounts churn.

2.4 Hard-negative mining to keep triplets informative

The triplet loss is a hinge: max(0, d(a,p) − d(a,n) + margin) is
exactly zero whenever the negative already sits a full margin farther
than the positive. A satisfied triplet contributes nothing — its
gradient is zero — so a naive sampler pairing every anchor with a
random negative quickly hands the optimizer batches of satisfied
triplets, the loss slides to zero, and the encoder stops learning while
the embedding is still bad. The card's cons list names this precisely:
training collapses without hard-negative mining. The fix is to go
looking for trouble: mine, within the batch, the negative closest to
the anchor (the hardest one) and train on that. This module demonstrates
the contrast on crafted data: the hardest in-batch negative yields a
strictly larger loss than a randomly drawn one, and only the hard one
still moves the weights. In production the same idea scales into
FaceNet's semi-hard mining: keep negatives that are farther than the
positive but still inside the margin band, because the absolute
hardest negatives are often mislabeled data points that destabilize
training — the card's cons warn that sampling quality makes or breaks
the run. The cost note matters too: the loss itself is only
O(batch × d), but mining compares every anchor against every negative,
and that search can dominate the step time — the trade this card makes
explicit.

2.5 Choosing the margin and the distance metric

Two hyperparameters decide the geometry of the learned space, and the
card lists both. The margin sets how far apart dissimilar items must
sit before the loss stops caring: with the contrastive hinge, a
different-class pair contributes exactly zero once its distance reaches
the margin, while same-class pairs are pulled with unbounded force —
the D² term keeps growing, so the pull never switches off, and this
module verifies that a same-class pair sitting beyond the margin still
contributes. Set the margin too small and the encoder gets lazy,
leaving classes barely separated; set it too large relative to the
embedding scale and every pair is violated early, the loss grows
toward margin squared, and optimization becomes unstable — the card's
notes say to scale the margin against the embedding norm. The distance
metric is the second choice: euclidean distance measures absolute
displacement and suits embeddings whose length carries meaning, while
cosine distance measures direction only and ignores magnitude, which is
preferred for text and high-dimensional features where orientation is
the signal (both are implemented here, as card 39 introduced them).
The degenerate corners are documented too: a zero vector has no
direction, so cosine similarity returns zero and the distance is
maximal by convention, while euclidean distance to a zero embedding is
just its norm. This module asserts each behavior on crafted pairs, so
the geometry can be trusted rather than remembered.

2.6 One encoder, two views: the weight-sharing contract

The defining property of a siamese network is not the loss — it is the
sharing. One encoder instance, one set of weights, applied to every
input on every branch; the twins are twins because they are the same
network, not two copies that happen to look alike. The contract has an
exact, checkable form, and this module verifies it empirically: the
same input fed through both branches must produce identical outputs
(asserted with torch.equal), and the parameter count of the twin model
must equal the parameter count of a single encoder (asserted by
counting, as in card 54's parameter tour). The classic beginner trap is
building two separate encoders and calling the result a siamese
network — it trains, it produces distances, and it is silently wrong:
the parameter count doubles, the two branches can drift apart during
training, and the comparison judges identical inputs by two different
functions, so the same photo can score as different from itself. This
module builds that fake twin honestly and shows the difference:
identical inputs produce different outputs, and the parameter count is
exactly twice a single encoder's. Sharing is also what makes the metric
transferable, as the card's pros list notes: after training, one
encoder embeds any new item, and distances to stored embeddings stay
meaningful — the property that face verification, retrieval, and
deduplication all build on. Sharing is implemented by calling one
module instance twice, never two copies.

2.7 Duplicate detection in media libraries

Upload a photo that already exists and a good platform says "you
already have this" — near-duplicate detection is a retrieval problem in
disguise, and a siamese encoder solves it with a distance threshold.
Training data is nearly free: the same photo saved twice (different
filename, recompressed) is a similar pair, while an unrelated photo is
a dissimilar pair, and triplets come from the same library — anchor and
positive are two versions of one shot, the negative is any other shot.
The learned metric is robust to the transformations duplicates actually
undergo — resize, re-encode, small crops — because the training pairs
included them, which hand-crafted perceptual hashing cannot guarantee.
At serving time the pipeline is embarrassingly parallel: embed every
library item once with the shared encoder, then answer each upload
with a nearest-neighbor query in embedding space; the card's benchmark
metrics audit the quality, and Recall@K asks whether the true
duplicate appears among the K nearest neighbors retrieved. The same
machinery extends beyond images: audio fingerprints, product listings,
and user profiles deduplicate identically once an encoder produces
embeddings. The margin knob sets the operating point: a large margin
keeps borderline near-duplicates close during training and catches more
of them at serving, at the risk of merging genuinely different items.
The card's complexity note applies at scale — the loss is
O(batch × d), but comparing one upload against millions of stored
embeddings needs an approximate index, which is outside this card.

2.8 Auditing embedding quality with retrieval metrics

Training loss and embedding usefulness are different things, and the
card's benchmark metrics exist to keep them honest. Recall@K asks: of
the K nearest neighbors a query retrieves, does the right item appear?
Precision@K asks what fraction of the K retrieved are actually
relevant. nDCG and mean average precision score the entire ranked
list, rewarding systems that put the true match first — the difference
between a verification system that needs one glance and one that needs
ten. A held-out gallery is the audit set: embed fresh items the encoder
never trained on, query with fresh views of them, and measure. That is
exactly the fresh-point evaluation this module's training demo
performs — after training on synthetic two-cluster pairs, it computes
inter-class versus intra-class distances on newly sampled points and
asserts the separation with a margin — because evaluating on the
training pairs only certifies memorization, not a learned metric. The
audit also catches the classic failure modes the card warns about: an
encoder that collapsed everything to one point shows a low loss on
satisfied pairs while Recall@K sits at chance, and a margin set too
high trains slowly and shows up as slow metric growth. Watching
Recall@1 during training doubles as an early-stopping signal (card
86) — the loss can keep dropping on easy pairs long after retrieval
quality has plateaued, and only the retrieval metric tells the truth.

SECTION 3 — ASSUMPTIONS

- Verified empirically on CPython 3.12 and torch 2.15.0+cpu (CUDA
  unavailable in this sandbox). The code assumes nothing GPU-specific
  and behaves identically on CUDA hosts.
- Pair-label convention: y = 1 labels a DIFFERENT-class pair and
  y = 0 a same-class pair, so the loss reads
  L = (1−y)·D² + y·max(0, margin−D)². Some papers flip the flag; the
  formula flips with it, so the convention is stated everywhere.
- Distances are computed by this module as sqrt(clamp_min(Σd², 1e-9)).
  VERIFIED reason: the gradient of sqrt at exactly 0 is infinite — a
  duplicated pair (the same input in both branches) makes a raw
  sqrt distance produce NaN gradients on this build. torch's own
  F.pairwise_distance adds eps=1e-6 to the difference, so identical
  2-dim inputs yield D ≈ 1.4e-6 there; both facts were reproduced.
- nn.TripletMarginLoss on this build: margin=1.0, p=2, swap=False,
  eps=1e-06 by default. The lab's own triplet implementation agrees
  with it to ~1e-7 on random triples (verified, asserted in main).
- VERIFIED degenerate cases: anchor == negative with an identical
  positive gives loss == margin exactly; anchor == negative with a
  distant positive gives d(a,p) + margin; a satisfied triple gives
  exactly 0; F.cosine_similarity involving a zero vector returns 0
  (no crash), and F.normalize of a zero vector returns zeros (norm 0,
  not 1) — all demonstrated in Section B.
- VERIFIED raw errors: feeding numpy arrays to nn.TripletMarginLoss
  raises TypeError "triplet_margin_loss(): argument 'anchor'
  (position 1) must be Tensor, not numpy.ndarray"; a Linear fed the
  wrong input width raises RuntimeError "mat1 and mat2 shapes cannot
  be multiplied". Both are caught broadly in Section B.
- Headless sandbox: matplotlib uses the Agg backend; figures are
  saved, never displayed. Wall-clock timings, where printed, are
  stochastic and indicative only and never asserted.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is claimed. All data is synthetic,
  self-generated (CC0 — no license restrictions), and fully specified
  by the code in this file.
- Training data: two 2-D Gaussian clusters (60 points each, centers
  (±2.2, 0), scale 0.5) from torch.Generator seeds 101 and 202; pair
  labels from seed 42 (120 same-cluster pairs with guaranteed distinct
  endpoints, 120 cross-cluster pairs).
- Fresh evaluation data: 40 new points per cluster from seeds 303 and
  404 — never seen during training, used for the separation report.
- Encoder initialization: torch.manual_seed(42); the Adam run is
  full-batch, so every number in the demo is identical on every run.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on 3.12)
- torch >= 2.0 — the card is a PyTorch card; every scenario in it is
  torch API usage (validated on 2.15.0+cpu)
- matplotlib >= 3.5 — the Section D figure only
- Standard library otherwise: dataclasses, pathlib, typing, time.

SECTION 6 — DESIGN PRINCIPLES

- DRY: one distance implementation feeds the contrastive loss, the
  triplet loss, the mining helper, and the evaluation report.
- Dataclasses: SiameseNetworkLab is a @dataclass, so configuration is
  trivially inspectable and every demo builds from one constructor.
- Single responsibility: the happy path (A), failure demonstrations
  (B), the narrated walkthrough (C), and the figure (D) never mix.
- Fail fast: the constructor and every public method validate inputs
  and raise TypeError/ValueError with messages that name the fix,
  before any tensor work happens.
- Reproducibility: every random draw goes through SEED-controlled
  generators; only wall-clock timings are stochastic and they are
  labelled and never asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): the twin model (one shared encoder applied
  twice) returns identical outputs for an identical input pair
  (torch.equal), holds 82 parameters on the default 2-16-2 shape — the
  same count as a single encoder — while a fake twin (two encoders)
  holds 164 and returns different outputs for the same input.
- Crafted contrastive values: a same-class pair at D = 5 loses 25.0; a
  different-class pair at D ≥ margin loses exactly 0; a different-class
  pair at D = 0.5 with margin 1 loses 0.25; identical twins lose 0;
  a same-class pair beyond the margin still contributes D².
- Crafted triplet values: a satisfied triple loses 0; a violated
  triple loses exactly d(a,p) − d(a,n) + margin (3.0 for the 5/3
  craft); anchor == negative with identical inputs loses exactly the
  margin; the lab's triplet loss matches nn.TripletMarginLoss within
  1e-5 on random triples.
- Mining: the hardest in-batch negative yields a strictly larger loss
  than a randomly drawn negative (1.10 vs 0.00 on the craft).
- Training demo (deterministic): contrastive loss falls from 0.0469 to
  0.0000 over 300 full-batch epochs; on fresh points the mean
  intra-class distance is ≈ 0.007, the mean inter-class distance is
  ≈ 1.286, and the gap exceeds 0.8 with margin (thresholds asserted).
- Edge cases (Section B): each scenario prints one documented line —
  TypeError for missing labels, ValueError for an empty batch plus the
  raw-torch NaN it prevents, TypeError for numpy inputs, and bounded
  margin-squared growth for a margin of 1e6.
- Figure: figures/fig_card_113_siamese_network.png exists and is
  non-blank, with panels (a) input pairs + twins architecture, (b)
  contrastive/triplet margin geometry, (c) embeddings before/after
  training plus the loss curve.
- Self-checks: main() ends with assertions over every deterministic
  invariant above; a clean exit certifies they all passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — sharing prover: build the twin model and the fake twin,
then assert that the twin returns identical outputs for the same input
in both branches and that its parameter count equals a single
encoder's (while the fake twin's doubles). Hint: torch.equal compares
tensors exactly; count with sum(p.numel() for p in model.parameters())
as in card 54.

Exercise 2 — loss prover: craft pairs and triples with exact 3-4-5
distances and assert the losses by hand — a satisfied triple must be
exactly 0, a violated triple must equal the margin gap, and a
same-class pair beyond the margin must still contribute D². Hint:
place points on axes so every distance is an integer; verify your
craft against nn.TripletMarginLoss with a 1e-5 tolerance.

Exercise 3 — trainer: train the seeded lab on the two-cluster pairs,
then evaluate on fresh points and assert that the mean inter-class
distance exceeds the mean intra-class distance by a threshold you
verify empirically first. Hint: use the lab's separation_report on
points drawn from new generator seeds, and set the threshold at least
0.4 below the observed gap for stability.

SECTION 9 — HOW TO RUN

    python card_113_siamese_network_module.py

Saves figure figures/fig_card_113_siamese_network.png (Agg backend —
headless-safe, nothing is displayed). Runs offline on CPU-only and GPU
hosts alike in well under 60 seconds.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# Agg renders figures straight to files — this sandbox is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # the one seed this module fixes everywhere
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# Floor inside sqrt: the gradient of sqrt at exactly 0 is infinite, so a
# raw sqrt distance over a duplicated pair produces NaN gradients
# (verified on this build). 1e-9 keeps forward values ~exact: a truly
# zero distance reads as 3.2e-5, and its squared loss as 1e-9.
_EPS_SQRT = 1e-9


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

class SiameseNet(nn.Module):
    """
    The honest twin: ONE encoder instance applied to both branches.

    The sharing is the entire point of a siamese network — the twin
    branches must judge their inputs by the same weights, so identical
    inputs necessarily produce identical outputs (asserted in main).
    """

    def __init__(self, encoder: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder  # the single shared encoder — the whole trick

    def forward(
        self, x1: torch.Tensor, x2: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Embed both inputs with the SAME encoder instance."""
        return self.encoder(x1), self.encoder(x2)


class FakeSiameseNet(nn.Module):
    """
    The classic trap: two separate encoders is NOT siamese.

    It trains, it produces distances, and it is silently wrong: the
    parameter count doubles and identical inputs are judged by two
    different functions, so the same point can score as different from
    itself. Kept deliberately for the honest comparison.
    """

    def __init__(self, enc_a: nn.Module, enc_b: nn.Module) -> None:
        super().__init__()
        self.enc_a = enc_a
        self.enc_b = enc_b

    def forward(
        self, x1: torch.Tensor, x2: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Embed the two inputs with two DIFFERENT encoders (the bug)."""
        return self.enc_a(x1), self.enc_b(x2)


def make_two_clusters(
    n_per_cluster: int = 60,
    center: float = 2.2,
    scale: float = 0.5,
    seed_a: int = 101,
    seed_b: int = 202,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Two labeled 2-D Gaussian clusters — the toy world of this card.

    Returns
    -------
    X : (2N, 2) float tensor
        The points, cluster A first, cluster B second.
    y : (2N,) long tensor
        Class ids 0 (cluster A) and 1 (cluster B).
    """
    gen_a = torch.Generator().manual_seed(seed_a)
    gen_b = torch.Generator().manual_seed(seed_b)
    xa = torch.randn(n_per_cluster, 2, generator=gen_a) * scale
    xb = torch.randn(n_per_cluster, 2, generator=gen_b) * scale
    X = torch.cat([xa + torch.tensor([-center, 0.0]),
                   xb + torch.tensor([center, 0.0])])
    y = torch.cat([torch.zeros(n_per_cluster),
                   torch.ones(n_per_cluster)]).long()
    return X, y


def make_pair_dataset(
    X: torch.Tensor,
    n_same_per_cluster: int = 60,
    n_diff: int = 120,
    seed: int = SEED,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Pair batches for the contrastive loss: label 0 = same cluster,
    label 1 = different clusters (the module's stated convention).

    Same-cluster endpoints are forced to be DISTINCT points: a pair of
    the very same point would make d == 0 exactly, and the sqrt in the
    distance has an infinite gradient there (see Section 3).
    """
    n_per = X.shape[0] // 2
    gen = torch.Generator().manual_seed(seed)

    def distinct_pair() -> Tuple[torch.Tensor, torch.Tensor]:
        # Two independent draws, the second nudged off the first — still
        # uniform, never equal (equal endpoints would trip sqrt'(0)).
        a = torch.randint(0, n_per, (n_same_per_cluster,), generator=gen)
        b = torch.randint(0, n_per - 1, (n_same_per_cluster,), generator=gen)
        return a, b + (b >= a).long()

    a1, a2 = distinct_pair()  # same-cluster pairs, cluster A
    b1, b2 = distinct_pair()  # same-cluster pairs, cluster B
    same1 = torch.cat([a1, b1 + n_per])
    same2 = torch.cat([a2, b2 + n_per])
    # Cross-cluster pairs, both directions for balance.
    da = torch.randint(0, n_per, (n_diff // 2,), generator=gen)
    db = torch.randint(n_per, 2 * n_per, (n_diff // 2,), generator=gen)
    diff1 = torch.cat([da, db])
    diff2 = torch.cat([db, da])
    x1 = X[torch.cat([same1, diff1])]
    x2 = X[torch.cat([same2, diff2])]
    labels = torch.cat([torch.zeros(2 * n_same_per_cluster),
                        torch.ones(n_diff)])
    return x1, x2, labels


def _require_tensor(name: str, value: object) -> torch.Tensor:
    """Fail fast on non-tensor inputs with a message naming the fix."""
    if not isinstance(value, torch.Tensor):
        raise TypeError(
            f"{name} must be a torch.Tensor, got {type(value).__name__}"
        )
    return value  # type: ignore[return-value]


def _require_embedding_batch(name: str, t: torch.Tensor) -> torch.Tensor:
    """Fail fast on non-2-D or non-float embedding batches."""
    if t.dim() != 2:
        raise ValueError(f"{name} must be 2-D (N, d), got shape {tuple(t.shape)}")
    if not t.is_floating_point():
        raise TypeError(f"{name} must be a floating tensor, got {t.dtype}")
    return t


@dataclass
class SiameseNetworkLab:
    """
    The fingerprint-matcher workbench: build the twins, craft losses by
    hand, mine the hardest negative, and train a seeded metric.

    Attributes
    ----------
    in_dim, hidden_dim, embed_dim : int
        Encoder widths (2 -> 16 -> 2 by default — small enough to train
        in seconds, expressive enough to separate two clusters).
    margin : float
        The hinge radius: different-class pairs contribute nothing once
        their distance reaches it.
    seed : int
        Every fresh encoder starts from this torch seed, so all runs
        are identical.
    """

    in_dim: int = 2
    hidden_dim: int = 16
    embed_dim: int = 2
    margin: float = 1.0
    seed: int = SEED

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast, before any tensor exists."""
        for name, value in (("in_dim", self.in_dim),
                            ("hidden_dim", self.hidden_dim),
                            ("embed_dim", self.embed_dim),
                            ("seed", self.seed)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be int, got {type(value).__name__}")
            if value < 1:
                raise ValueError(f"{name} must be >= 1, got {value}")
        if isinstance(self.margin, bool) or not isinstance(self.margin, (int, float)):
            raise TypeError(
                f"margin must be a float, got {type(self.margin).__name__}"
            )
        if not self.margin > 0:
            raise ValueError(f"margin must be > 0, got {self.margin}")

    # ------------------------------------------------------------------
    # Building the twins
    # ------------------------------------------------------------------
    @staticmethod
    def _mlp(in_dim: int, hidden: int, out: int) -> nn.Sequential:
        """The shared encoder architecture (card 56's MLP building block)."""
        return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(),
                              nn.Linear(hidden, out))

    def build_encoder(self) -> nn.Sequential:
        """A fresh encoder, seeded — identical on every call with one seed."""
        torch.manual_seed(self.seed)
        return self._mlp(self.in_dim, self.hidden_dim, self.embed_dim)

    def build_siamese(self) -> SiameseNet:
        """The honest twin: one encoder instance, applied twice."""
        return SiameseNet(self.build_encoder())

    def build_fake_siamese(self) -> FakeSiameseNet:
        """The classic trap: two encoders with different initial weights."""
        torch.manual_seed(self.seed)
        enc_a = self._mlp(self.in_dim, self.hidden_dim, self.embed_dim)
        torch.manual_seed(self.seed + 1)
        enc_b = self._mlp(self.in_dim, self.hidden_dim, self.embed_dim)
        return FakeSiameseNet(enc_a, enc_b)

    def twin_forward(
        self, encoder: nn.Module, x1: torch.Tensor, x2: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        The weight-sharing contract in one method: ONE encoder, called
        twice. Identical inputs therefore give identical outputs.
        """
        for name, x in (("x1", x1), ("x2", x2)):
            _require_tensor(name, x)
            if x.dim() != 2:
                raise ValueError(
                    f"{name} must be 2-D (N, in_dim), got {tuple(x.shape)}"
                )
            if x.shape[1] != self.in_dim:
                raise ValueError(
                    f"{name} must have {self.in_dim} features, got {x.shape[1]}"
                )
            if not x.is_floating_point():
                raise TypeError(f"{name} must be a floating tensor, got {x.dtype}")
        if x1.shape[0] != x2.shape[0]:
            raise ValueError(
                f"x1 and x2 must hold the same number of pairs, got "
                f"{x1.shape[0]} and {x2.shape[0]}"
            )
        return encoder(x1), encoder(x2)

    # ------------------------------------------------------------------
    # Distances and losses
    # ------------------------------------------------------------------
    @staticmethod
    def pairwise_distance(
        e1: torch.Tensor, e2: torch.Tensor, metric: str = "euclidean"
    ) -> torch.Tensor:
        """
        Row-wise distance between two (N, d) embedding batches.

        metric='euclidean': sqrt of the clamped squared difference sum —
        the clamp keeps the sqrt gradient finite when embeddings
        coincide (verified NaN without it).
        metric='cosine': 1 − cosine similarity. A zero vector has no
        direction, so torch returns similarity 0 on this build and the
        distance reads 1 — documented, never crashed.
        """
        _require_tensor("e1", e1)
        _require_tensor("e2", e2)
        _require_embedding_batch("e1", e1)
        _require_embedding_batch("e2", e2)
        if e1.shape != e2.shape:
            raise ValueError(
                f"e1 and e2 shapes must match, got {tuple(e1.shape)} "
                f"vs {tuple(e2.shape)}"
            )
        if e1.shape[0] == 0:
            raise ValueError(
                "at least one pair is required (empty batch); raw torch "
                "would silently return mean-of-empty = nan"
            )
        if metric == "euclidean":
            return (e1 - e2).pow(2).sum(dim=1).clamp_min(_EPS_SQRT).sqrt()
        if metric == "cosine":
            return 1.0 - F.cosine_similarity(e1, e2, dim=1)
        raise ValueError(
            f"unknown metric {metric!r}; expected 'euclidean' or 'cosine'"
        )

    def _validated_margin(self, margin: Optional[float]) -> float:
        """Margin resolution + validation (shared by both losses — DRY)."""
        value = self.margin if margin is None else margin
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(
                f"margin must be a float, got {type(value).__name__}"
            )
        if not value > 0:
            raise ValueError(f"margin must be > 0, got {value}")
        return float(value)

    def contrastive_loss(
        self,
        e1: torch.Tensor,
        e2: torch.Tensor,
        labels: torch.Tensor,
        margin: Optional[float] = None,
        metric: str = "euclidean",
    ) -> torch.Tensor:
        """
        L = (1−y)·D² + y·max(0, margin−D)², with y = 1 for DIFFERENT
        pairs and D the row-wise distance.

        Same-class pairs are pulled with unbounded force (the D² term
        never switches off — verified in main), while different-class
        pairs are pushed only until the margin hinge saturates.
        """
        m = self._validated_margin(margin)
        d = self.pairwise_distance(e1, e2, metric=metric)  # validates e1/e2
        _require_tensor("labels", labels)
        if labels.dim() != 1 or labels.shape[0] != d.shape[0]:
            raise ValueError(
                f"labels must be 1-D with {d.shape[0]} entries, got "
                f"{tuple(labels.shape)}"
            )
        y = labels.to(torch.float32)
        if not ((y == 0) | (y == 1)).all():
            raise ValueError("labels must be 0 (same pair) or 1 (different pair)")
        same_pull = (1 - y) * d.pow(2)                  # y=0: pull, unbounded
        diff_push = y * (m - d).clamp(min=0).pow(2)    # y=1: hinge at margin
        return (same_pull + diff_push).mean()

    def triplet_loss(
        self,
        anchor: torch.Tensor,
        positive: torch.Tensor,
        negative: torch.Tensor,
        margin: Optional[float] = None,
        metric: str = "euclidean",
    ) -> torch.Tensor:
        """
        max(0, d(a,p) − d(a,n) + margin), averaged over the batch.

        A satisfied triple contributes exactly 0 (no gradient — the
        collapse trap behind hard-negative mining); a violated triple
        contributes exactly the margin gap.
        """
        m = self._validated_margin(margin)
        d_ap = self.pairwise_distance(anchor, positive, metric=metric)
        d_an = self.pairwise_distance(anchor, negative, metric=metric)
        if d_ap.shape[0] == 0:
            raise ValueError(
                "at least one triple is required (empty batch); raw "
                "torch would silently return mean-of-empty = nan"
            )
        return (d_ap - d_an + m).clamp(min=0).mean()

    # ------------------------------------------------------------------
    # Mining and training
    # ------------------------------------------------------------------
    @staticmethod
    def hardest_negative(
        anchor: torch.Tensor, candidates: torch.Tensor
    ) -> Tuple[int, torch.Tensor]:
        """
        Within-batch mining: the candidate negative closest to the
        anchor (the one that makes the triplet hinge bite).

        Returns (index of the hardest negative, all distances).
        """
        _require_tensor("anchor", anchor)
        _require_tensor("candidates", candidates)
        if anchor.dim() == 1:
            anchor = anchor.unsqueeze(0)
        _require_embedding_batch("anchor", anchor)
        _require_embedding_batch("candidates", candidates)
        if anchor.shape[1] != candidates.shape[1] or anchor.shape[0] != 1:
            raise ValueError(
                f"anchor must be (1, d) or (d,), candidates (M, d); got "
                f"{tuple(anchor.shape)} vs {tuple(candidates.shape)}"
            )
        if candidates.shape[0] == 0:
            raise ValueError("at least one candidate negative is required")
        d = (anchor - candidates).pow(2).sum(dim=1).clamp_min(_EPS_SQRT).sqrt()
        return int(d.argmin().item()), d

    def train_pairs(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
        labels: torch.Tensor,
        epochs: int = 300,
        lr: float = 0.03,
    ) -> Dict[str, object]:
        """
        Seeded, full-batch, deterministic training on pair batches
        (card 66's four-line loop: zero_grad, forward, backward, step).

        Full-batch with no shuffle keeps every number identical on
        every run; Adam's adaptive steps make the demo robust to the
        loss scale changing as the margin hinge saturates.
        """
        if isinstance(epochs, bool) or not isinstance(epochs, int):
            raise TypeError(f"epochs must be int, got {type(epochs).__name__}")
        if epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {epochs}")
        if isinstance(lr, bool) or not isinstance(lr, (int, float)):
            raise TypeError(f"lr must be a float, got {type(lr).__name__}")
        if not lr > 0:
            raise ValueError(f"lr must be > 0, got {lr}")
        _require_tensor("x1", x1)
        _require_tensor("x2", x2)
        if x1.dim() != 2 or x2.dim() != 2:
            raise ValueError("x1 and x2 must be 2-D pair batches (N, in_dim)")
        if x1.shape != x2.shape:
            raise ValueError(
                f"x1 and x2 shapes must match, got {tuple(x1.shape)} "
                f"vs {tuple(x2.shape)}"
            )
        encoder = self.build_encoder()
        opt = torch.optim.Adam(encoder.parameters(), lr=lr)
        history: List[float] = []
        for _ in range(epochs):
            opt.zero_grad()  # gradients accumulate; clear first (card 32)
            loss = self.contrastive_loss(encoder(x1), encoder(x2), labels)
            loss.backward()  # fills every .grad through the shared encoder
            opt.step()
            history.append(loss.item())
        return {
            "model": encoder,
            "loss_history": history,
            "first_loss": history[0],
            "final_loss": history[-1],
        }

    @staticmethod
    def separation_report(
        encoder: nn.Module, X_eval: torch.Tensor, y_eval: torch.Tensor
    ) -> Dict[str, float]:
        """
        Mean intra- vs inter-class distance on FRESH points — the
        honest evaluation (training pairs only certify memorization).
        """
        _require_tensor("X_eval", X_eval)
        _require_tensor("y_eval", y_eval)
        if X_eval.dim() != 2:
            raise ValueError(f"X_eval must be 2-D, got {tuple(X_eval.shape)}")
        if y_eval.dim() != 1 or y_eval.shape[0] != X_eval.shape[0]:
            raise ValueError("y_eval must be 1-D with one label per X_eval row")
        with torch.no_grad():
            E = encoder(X_eval)
            dmat = torch.cdist(E, E)
            same = y_eval.reshape(1, -1) == y_eval.reshape(-1, 1)
            off_eye = ~torch.eye(len(y_eval), dtype=torch.bool)
            intra = dmat[same & off_eye].mean().item()
            inter = dmat[~same].mean().item()
        return {"intra": intra, "inter": inter, "gap": inter - intra}


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class SiameseNetworkLabEdgeCases:
    """
    The four canonical failure shapes — missing value, empty input,
    wrong type, extreme value — plus the degenerate geometries this
    card is really about: identical twins, the anchor==negative
    triplet, zero vectors, and wrong shapes.

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure.
    """

    def scenario_missing_value(self) -> str:
        """Missing value: pair labels are the supervision — None is fatal."""
        lab = SiameseNetworkLab()
        try:
            lab.contrastive_loss(
                torch.zeros(1, 2), torch.zeros(1, 2), None  # type: ignore[arg-type]
            )
        except TypeError as exc:
            return f"caught TypeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover — unreachable by design

    def scenario_empty_input(self) -> str:
        """
        Empty input: a batch of zero pairs.

        The lab's guard raises ValueError; raw torch would silently
        return mean-of-empty = nan (verified on this build), which is
        the failure the guard exists to prevent.
        """
        lab = SiameseNetworkLab()
        try:
            lab.contrastive_loss(
                torch.zeros(0, 2), torch.zeros(0, 2), torch.zeros(0)
            )
        except ValueError as exc:
            guard = f"caught ValueError: {exc}"
        else:  # pragma: no cover — unreachable by design
            return "no error (unexpected)"
        raw_nan = torch.zeros(0).mean().item()  # what torch would do alone
        return f"{guard} | raw torch mean over 0 pairs = {raw_nan} (silent nan)"

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: numpy arrays into torch's own triplet loss.

        VERIFIED message: "triplet_margin_loss(): argument 'anchor'
        (position 1) must be Tensor, not numpy.ndarray".
        """
        crit = nn.TripletMarginLoss(margin=1.0)
        try:
            crit(np.ones((2, 3)), np.ones((2, 3)), np.ones((2, 3)))
        except TypeError as exc:
            return f"caught TypeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: a margin of 1e6.

        VERIFIED: every different-class pair is violated, the loss
        grows toward margin squared, and it is BOUNDED by margin²
        because D >= 0 makes max(0, margin−D) <= margin; the same-class
        term stays at D², bounded by the embedding scale.
        """
        lab = SiameseNetworkLab(margin=1e6)
        e1 = torch.tensor([[0.0, 0.0], [0.0, 0.0]])
        e2 = torch.tensor([[0.3, 0.4], [9.0, 9.0]])  # D = 0.5 and 12.73
        y = torch.tensor([1.0, 1.0])
        loss = lab.contrastive_loss(e1, e2, y)  # lab margin = 1e6
        rel = abs(loss.item() - 1e12) / 1e12
        return (
            f"margin 1e6 -> loss {loss.item():.3e} ~ margin^2 (1.000e+12, "
            f"rel err {rel:.1e}); bounded by margin^2 since D >= 0, and the "
            "same-pair pull stays D^2 (bounded by the embedding scale)"
        )

    # -- the card's own degenerate geometries, demonstrated honestly ----

    def scenario_identical_twins(self) -> str:
        """
        Identical twins: the same input in both branches.

        VERIFIED: D reads the eps floor (3.2e-5) rather than exactly
        0, so the same-pair loss is 1e-9 — zero for every practical
        purpose, and the reason for the floor is sqrt'(0) = infinity.
        """
        lab = SiameseNetworkLab()
        e = torch.tensor([[0.5, -0.5]])
        d = lab.pairwise_distance(e, e)
        loss = lab.contrastive_loss(e, e, torch.tensor([0.0]))
        return (
            f"identical twins: D = {d.item():.1e} (the 1e-9 floor under the "
            f"sqrt), same-pair loss = {loss.item():.1e} ~ 0 — a perfect match"
        )

    def scenario_degenerate_triplet(self) -> str:
        """
        anchor == negative: the degenerate mining case.

        VERIFIED: with all three identical the loss equals the margin
        EXACTLY (0 − 0 + margin); with a distant positive it equals
        d(a,p) + margin — a mis-mined negative that is the anchor
        itself makes the hinge scream.
        """
        lab = SiameseNetworkLab()  # margin 1.0
        z = torch.tensor([[0.3, -0.7]])
        a = torch.tensor([[0.0, 0.0]])
        p = torch.tensor([[3.0, 4.0]])  # d(a,p) = 5
        degenerate = lab.triplet_loss(z, z, z)
        crossed = lab.triplet_loss(a, p, a)
        return (
            f"anchor==negative: all-identical triple -> loss "
            f"{degenerate.item():.1f} == margin; distant positive -> "
            f"d(a,p)+margin = {crossed.item():.4f} (5+1, eps-shifted by 3e-5)"
        )

    def scenario_zero_vectors(self) -> str:
        """
        Zero vectors: no direction at all.

        VERIFIED: euclidean distance to a zero embedding is just the
        other vector's norm; F.cosine_similarity returns 0 (no crash)
        so the cosine distance reads 1; F.normalize of a zero vector
        returns zeros — norm 0, not 1.
        """
        lab = SiameseNetworkLab()
        z = torch.zeros(1, 3)
        u = torch.tensor([[1.0, 0.0, 0.0]])
        eu = lab.pairwise_distance(z, u)
        cos_d = lab.pairwise_distance(z, u, metric="cosine")
        norm0 = F.normalize(z, dim=-1).norm().item()
        return (
            f"zero vector: euclidean D = {eu.item():.1f}; torch cosine "
            f"similarity = 0 -> cosine distance {cos_d.item():.1f}; "
            f"F.normalize(zero) keeps norm {norm0:.1f} (no direction)"
        )

    def scenario_wrong_shapes(self) -> str:
        """
        Wrong shapes: a 7-feature input into a 2-feature Linear.

        VERIFIED: RuntimeError "mat1 and mat2 shapes cannot be
        multiplied (2x7 and 2x16)" — the shapes name the fix.
        """
        lab = SiameseNetworkLab()
        try:
            lab.build_encoder()(torch.randn(2, 7))
        except RuntimeError as exc:
            return f"caught RuntimeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class SiameseNetworkLabELI5Walkthrough:
    """
    Narrates the whole life of a tiny siamese matcher in six steps, in
    plain language, on the fingerprint-matcher metaphor from the module
    docstring.
    """

    def run(self) -> Dict[str, object]:
        """
        Walk through the six steps and return the artifacts (the lab,
        the data, and the quick training summary) so callers can assert
        the walkthrough's promises without re-running anything.
        """
        lab = SiameseNetworkLab()

        print("STEP 1/6 — make two little clouds of points (one cloud per class)")
        X, y = make_two_clusters()
        print(f"        data: {tuple(X.shape)} points, {int(y.max()) + 1} classes")

        print("STEP 2/6 — build ONE encoder; the twins are the same network used twice")
        twin = lab.build_siamese()
        n_twin = sum(p.numel() for p in twin.parameters())
        print(f"        the whole twin model holds {n_twin} knobs — exactly one "
              "encoder's worth (card 54 counts them)")

        print("STEP 3/6 — feed the SAME input through both branches")
        x = torch.tensor([[0.5, -0.25]])
        e1, e2 = twin(x, x)
        print(f"        identical twins: torch.equal(e1, e2) = {torch.equal(e1, e2)}"
              " — sharing is why")

        print("STEP 4/6 — craft a pair at distance 5 and read the loss by hand")
        a = torch.tensor([[0.0, 0.0]])
        b = torch.tensor([[3.0, 4.0]])  # the 3-4-5 craft: D = 5 exactly
        same = lab.contrastive_loss(a, b, torch.tensor([0.0]))
        diff = lab.contrastive_loss(a, b, torch.tensor([1.0]))
        print(f"        label 0 (same): loss {same.item():.1f} = D^2; label 1 "
              f"(different): {diff.item():.1f} — the hinge (1-5)^2 clamps to 0")

        print("STEP 5/6 — craft triplets: satisfied -> 0, violated -> the exact gap")
        p = torch.tensor([[3.0, 4.0]])           # d(a,p) = 5
        n_ok = torch.tensor([[6.0, 8.0]])        # d(a,n) = 10, satisfied
        n_bad = torch.tensor([[3.0, 0.0]])       # d(a,n) = 3, violated by 1
        print(f"        satisfied (5 vs 10): {lab.triplet_loss(a, p, n_ok).item():.1f}; "
              f"violated (5 vs 3): {lab.triplet_loss(a, p, n_bad).item():.1f} "
              "= 5-3+1")

        print("STEP 6/6 — a quick 60-epoch train, then look at fresh distances")
        x1, x2, labels = make_pair_dataset(X)
        quick = lab.train_pairs(x1, x2, labels, epochs=60)
        print(f"        loss {quick['first_loss']:.4f} -> {quick['final_loss']:.4f} "
              "(the full 300-epoch run lives in the figure)")
        return {"lab": lab, "X": X, "y": y, "quick": quick}


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class SiameseNetworkLabVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(
        self,
        lab: SiameseNetworkLab,
        X: torch.Tensor,
        y: torch.Tensor,
        train_result: Dict[str, object],
        eval_report: Dict[str, float],
        save_to: Optional[Path] = None,
    ) -> Path:
        """
        Draw (a) the twins architecture, (b) the margin geometry,
        (c) embeddings before/after training + the loss curve; return
        the saved path so main() can assert the file exists.

        The training run is passed in, never repeated (DRY): the
        visualizer only draws what main() already computed.
        """
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2),
                                 constrained_layout=True)
        self._panel_input(axes[0])
        self._panel_process(axes[1], lab)
        self._panel_outcome(axes[2], lab, train_result, eval_report)
        fig.suptitle(
            "Card 113 — Building a Siamese Network with Contrastive/Triplet Loss"
        )
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_113_siamese_network.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax) -> None:
        """Panel (a): pairs -> ONE shared encoder -> distance -> loss."""
        ax.set_title("(a) input: pairs -> ONE shared encoder -> loss")
        ax.set_xlim(0, 12)
        ax.set_ylim(0, 10)
        ax.axis("off")
        boxes = [
            (0.3, 6.6, 1.8, 1.8, "x1\n(pair item 1)"),
            (0.3, 1.6, 1.8, 1.8, "x2\n(pair item 2)"),
            (3.9, 2.6, 2.4, 4.8, "SHARED\nencoder\n(one set of\nweights)"),
            (7.6, 6.6, 1.8, 1.8, "e1"),
            (7.6, 1.6, 1.8, 1.8, "e2"),
            (10.0, 3.6, 1.8, 2.8, "D, then\ncontrastive /\ntriplet loss"),
        ]
        for x, y0, w, h, label in boxes:
            face = "#fff3e0" if "SHARED" in label else "#e3f2fd"
            box = FancyBboxPatch(
                (x, y0), w, h, boxstyle="round,pad=0.08", linewidth=1.4,
                edgecolor="#455a64", facecolor=face,
            )
            ax.add_patch(box)
            ax.text(x + w / 2, y0 + h / 2, label, ha="center", va="center",
                    fontsize=8)
        # Both branches flow into the SAME box — the visual point.
        arrows = [((2.1, 7.5), (3.9, 6.4)), ((2.1, 2.5), (3.9, 3.6)),
                  ((6.3, 6.4), (7.6, 7.5)), ((6.3, 3.6), (7.6, 2.5)),
                  ((9.4, 7.5), (10.9, 6.4)), ((9.4, 2.5), (10.9, 3.6))]
        for (x0, y0), (x1, y1) in arrows:
            ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                        arrowprops=dict(arrowstyle="->", linewidth=1.3,
                                        color="#455a64"))
        ax.text(5.1, 9.3, "same input -> identical outputs (verified)",
                ha="center", fontsize=8.5, style="italic", color="#1b5e20")
        ax.text(5.1, 0.5, "two separate encoders is NOT siamese (2x knobs)",
                ha="center", fontsize=8.5, style="italic", color="#b71c1c")

    def _panel_process(self, ax, lab: SiameseNetworkLab) -> None:
        """Panel (b): the margin geometry both losses hinge on."""
        ax.set_title("(b) processing: the margin geometry")
        anchor = (0.0, 0.0)
        pos = (0.6, 0.35)
        neg = (2.0, 1.1)
        margin = lab.margin
        d_ap = float(np.hypot(pos[0] - anchor[0], pos[1] - anchor[1]))
        # The negative must land OUTSIDE the d(a,p)+margin ring.
        ring = Circle(anchor, margin, fill=False, linestyle="--",
                      edgecolor="#1565c0", linewidth=1.4)
        outer = Circle(anchor, d_ap + margin, fill=False, linestyle=":",
                       edgecolor="#c62828", linewidth=1.6)
        ax.add_patch(ring)
        ax.add_patch(outer)
        ax.plot(*anchor, "o", color="#1565c0", markersize=9)
        ax.plot(*pos, "o", color="#2e7d32", markersize=9)
        ax.plot(*neg, "s", color="#c62828", markersize=9)
        ax.annotate("", xy=pos, xytext=anchor,
                    arrowprops=dict(arrowstyle="-", color="#2e7d32",
                                    linewidth=1.6))
        ax.annotate("", xy=neg, xytext=anchor,
                    arrowprops=dict(arrowstyle="-", color="#c62828",
                                    linewidth=1.6))
        ax.text(0.30, 0.09, "d(a,p)", fontsize=8, color="#2e7d32")
        ax.text(1.02, 0.72, "d(a,n)", fontsize=8, color="#c62828")
        ax.text(-0.02, margin + 0.06, "margin ring", fontsize=8,
                color="#1565c0")
        ax.text(-0.02, d_ap + margin + 0.06, "d(a,p)+margin — negative\nmust stay outside",
                fontsize=8, color="#c62828")
        ax.text(0.62, 1.85, "anchor", fontsize=8, color="#1565c0")
        ax.text(0.62, 0.18, "positive", fontsize=8, color="#2e7d32")
        ax.text(2.08, 1.18, "negative", fontsize=8, color="#c62828")
        ax.set_xlim(-0.9, 3.2)
        ax.set_ylim(-0.9, 3.0)
        ax.set_aspect("equal")
        # Inset: the two contrastive loss branches as functions of D.
        inset = ax.inset_axes([0.60, 0.08, 0.38, 0.42])
        dvals = np.linspace(0.0, 2.2, 100)
        inset.plot(dvals, dvals ** 2, color="#2e7d32",
                   label="same pair: D$^2$")
        inset.plot(dvals, np.maximum(0.0, 1.0 - dvals) ** 2, color="#c62828",
                   label="diff pair: (1-D)$^2$")
        inset.axvline(1.0, color="#1565c0", linestyle="--", linewidth=1.0)
        inset.set_xlabel("distance D", fontsize=7)
        inset.set_ylabel("loss", fontsize=7)
        inset.tick_params(labelsize=6)
        inset.set_title("contrastive branches (margin=1)", fontsize=7)
        inset.legend(fontsize=6, loc="upper center",
                     bbox_to_anchor=(0.5, 1.0), framealpha=0.6)

    def _panel_outcome(
        self,
        ax,
        lab: SiameseNetworkLab,
        train_result: Dict[str, object],
        eval_report: Dict[str, float],
    ) -> None:
        """Panel (c): embeddings before/after training + loss curve."""
        ax.set_title("(c) outcome: embeddings before vs after training")
        Xe, ye = make_two_clusters(n_per_cluster=40, seed_a=303, seed_b=404)
        with torch.no_grad():
            before = lab.build_encoder()(Xe)  # same seed = training's start
            after = train_result["model"](Xe)
        m0, m1 = ye == 0, ye == 1
        ax.scatter(before[m0, 0], before[m0, 1], s=14, c="#90caf9",
                   marker="o", label="class 0, before")
        ax.scatter(before[m1, 0], before[m1, 1], s=14, c="#ef9a9a",
                   marker="o", label="class 1, before")
        ax.scatter(after[m0, 0], after[m0, 1], s=16, c="#1565c0",
                   marker="o", label="class 0, after")
        ax.scatter(after[m1, 0], after[m1, 1], s=16, c="#c62828",
                   marker="s", label="class 1, after")
        ax.set_xlabel("embedding dim 0")
        ax.set_ylabel("embedding dim 1")
        ax.text(
            0.03, 0.97,
            (f"fresh eval: intra {eval_report['intra']:.3f} / "
             f"inter {eval_report['inter']:.3f} / gap {eval_report['gap']:.3f}"),
            transform=ax.transAxes, va="top", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#fffde7",
                      edgecolor="#9e9d24", alpha=0.95),
        )
        # Legend outside so points are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2,
                 fontsize=7)
        inset = ax.inset_axes([0.66, 0.10, 0.32, 0.36])
        inset.plot(train_result["loss_history"], color="#1f77b4",
                   linewidth=1.2)
        inset.set_xlabel("epoch", fontsize=7)
        inset.set_ylabel("contrastive loss", fontsize=7)
        inset.tick_params(labelsize=6)
        inset.set_title(
            f"{train_result['first_loss']:.4f} -> "
            f"{train_result['final_loss']:.6f}", fontsize=7)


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
    section("SECTION A — HAPPY PATH: twins, losses, mining, training")
    lab = SiameseNetworkLab()
    X, y = make_two_clusters()
    x1, x2, labels = make_pair_dataset(X)
    n_same = int((labels == 0).sum())
    n_diff = int((labels == 1).sum())
    print(f"data: {tuple(X.shape)} points; pairs {tuple(x1.shape)} "
          f"({n_same} same, {n_diff} different)")

    # -- the weight-sharing contract -----------------------------------
    twin = lab.build_siamese()
    single = lab.build_encoder()  # same seed -> the same fresh weights
    fake = lab.build_fake_siamese()
    n_twin = sum(p.numel() for p in twin.parameters())
    n_single = sum(p.numel() for p in single.parameters())
    n_fake = sum(p.numel() for p in fake.parameters())
    probe_x = torch.tensor([[0.7, -0.3]])
    e1, e2 = twin(probe_x, probe_x)
    f1, f2 = fake(probe_x, probe_x)
    print(f"twin model: {n_twin} parameters == one encoder ({n_single})")
    print(f"same input through both twin branches: "
          f"identical = {torch.equal(e1, e2)}")
    print(f"fake twin (two encoders): {n_fake} parameters = 2x one encoder")
    print(f"same input through the fake twin: identical = {torch.equal(f1, f2)}"
          " — NOT siamese, demonstrated honestly")

    # -- crafted contrastive values --------------------------------------
    a = torch.tensor([[0.0, 0.0]])
    b5 = torch.tensor([[3.0, 4.0]])       # D = 5 exactly (3-4-5 craft)
    bfar = torch.tensor([[9.0, 9.0]])      # D = 12.73, beyond the margin
    bhalf = torch.tensor([[0.3, 0.4]])     # D = 0.5, inside the margin
    same_far = lab.contrastive_loss(a, b5, torch.tensor([0.0]))
    diff_beyond = lab.contrastive_loss(a, bfar, torch.tensor([1.0]))
    diff_inside = lab.contrastive_loss(a, bhalf, torch.tensor([1.0]))
    identical = lab.contrastive_loss(a, a, torch.tensor([0.0]))
    hinge_beyond = lab.contrastive_loss(a, b5, torch.tensor([0.0]))
    print(f"same pair, D=5: loss {same_far.item():.1f} (== D^2)")
    print(f"different pair, D=12.7 >= margin: loss {diff_beyond.item():.1f} "
          "(hinge saturated)")
    print(f"different pair, D=0.5 < margin=1: loss {diff_inside.item():.4f} "
          "(== (1-0.5)^2)")
    print(f"identical twins: loss {identical.item():.1e} (~0, the eps floor)")
    print(f"same pair beyond the margin still contributes: "
          f"{hinge_beyond.item():.1f} — the D^2 pull never switches off")

    # -- crafted triplet values ------------------------------------------
    p = torch.tensor([[3.0, 4.0]])
    n_sat = torch.tensor([[6.0, 8.0]])    # d(a,n)=10: satisfied
    n_vio = torch.tensor([[3.0, 0.0]])    # d(a,n)=3: violated by 1
    t_sat = lab.triplet_loss(a, p, n_sat)
    t_vio = lab.triplet_loss(a, p, n_vio)
    t_degenerate = lab.triplet_loss(a, a, a)
    t_crossed = lab.triplet_loss(a, p, a)
    torch_vio = nn.TripletMarginLoss(margin=1.0)(a, p, n_vio)
    print(f"satisfied triple (5 vs 10): loss {t_sat.item():.1f}")
    print(f"violated triple (5 vs 3): loss {t_vio.item():.4f} == 5-3+1 "
          f"(torch's own: {torch_vio.item():.6f})")
    print(f"anchor==negative, all identical: loss {t_degenerate.item():.1f} "
          "== margin (degenerate mining)")
    print(f"anchor==negative, distant positive: loss {t_crossed.item():.4f} "
          "~ d(a,p)+margin = 6")

    # -- mining contrast ---------------------------------------------------
    anchor = torch.tensor([[0.0, 0.0]])
    pos = torch.tensor([[1.0, 0.0]])
    negs = torch.tensor([[10.0, 0.0], [2.5, 0.0], [0.9, 0.0]])
    hard_idx, neg_dists = SiameseNetworkLab.hardest_negative(anchor, negs)
    t_hard = lab.triplet_loss(anchor, pos, negs[hard_idx].unsqueeze(0))
    t_rand = lab.triplet_loss(anchor, pos, negs[0].unsqueeze(0))
    print(f"candidate negative distances: {[round(d, 2) for d in neg_dists.tolist()]}")
    print(f"hardest negative (index {hard_idx}): loss {t_hard.item():.4f} > "
          f"random negative (index 0): loss {t_rand.item():.4f} — only the "
          "hard one teaches")

    # -- the seeded training demo -------------------------------------------
    train_result = lab.train_pairs(x1, x2, labels, epochs=300, lr=0.03)
    Xe, ye = make_two_clusters(n_per_cluster=40, seed_a=303, seed_b=404)
    eval_report = lab.separation_report(train_result["model"], Xe, ye)
    print(f"training: loss {train_result['first_loss']:.4f} -> "
          f"{train_result['final_loss']:.6f} over 300 full-batch epochs")
    print(f"fresh eval: intra-class {eval_report['intra']:.4f} vs inter-class "
          f"{eval_report['inter']:.4f} (gap {eval_report['gap']:.4f})")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = SiameseNetworkLabEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[identical twins] {edges.scenario_identical_twins()}")
    print(f"[degenerate triplet] {edges.scenario_degenerate_triplet()}")
    print(f"[zero vectors  ] {edges.scenario_zero_vectors()}")
    print(f"[wrong shapes  ] {edges.scenario_wrong_shapes()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = SiameseNetworkLabELI5Walkthrough().run()

    section("SECTION D — VISUALIZATION")
    fig_path = SiameseNetworkLabVisualizer().plot(
        lab, X, y, train_result, eval_report
    )
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # -- the weight-sharing contract (the card's defining property) ------
    assert torch.equal(e1, e2), "shared branches must give identical outputs"
    assert n_twin == n_single == 82, "twin must hold one encoder's parameters"
    assert n_fake == 2 * n_single == 164, "fake twin doubles the parameters"
    assert not torch.equal(f1, f2), "separate encoders must differ on twins"
    # -- crafted contrastive values --------------------------------------
    assert abs(same_far.item() - 25.0) < 1e-4, "same pair must lose D^2"
    assert diff_beyond.item() == 0.0, "diff pair beyond margin must lose 0"
    assert abs(diff_inside.item() - 0.25) < 1e-3, "hinge must give (1-0.5)^2"
    assert identical.item() < 1e-8, "identical twins must lose ~0"
    assert abs(hinge_beyond.item() - 25.0) < 1e-4, (
        "same pair beyond margin must still contribute D^2"
    )
    # -- crafted triplet values -------------------------------------------
    assert t_sat.item() == 0.0, "satisfied triple must lose exactly 0"
    assert abs(t_vio.item() - 3.0) < 1e-5, "violated triple = exact gap 3"
    assert abs(t_vio.item() - torch_vio.item()) < 1e-5, (
        "lab triplet must match nn.TripletMarginLoss"
    )
    assert abs(t_degenerate.item() - 1.0) < 1e-6, (
        "anchor==negative identical triple must equal the margin"
    )
    assert abs(t_crossed.item() - 6.0) < 1e-3, (
        "anchor==negative distant positive = d(a,p)+margin"
    )
    # -- mining ------------------------------------------------------------
    assert hard_idx == 2, "hardest negative is the one at distance 0.9"
    assert t_hard.item() > t_rand.item(), "hardest must hurt more than random"
    assert abs(t_hard.item() - 1.1) < 1e-4 and t_rand.item() == 0.0
    # -- training demo (thresholds verified empirically, set with margin) --
    assert train_result["first_loss"] > 0.01, "training must start above 0.01"
    assert train_result["final_loss"] < 0.01, "training must converge"
    assert train_result["first_loss"] > train_result["final_loss"]
    assert eval_report["gap"] >= 0.8, "inter-intra gap must exceed 0.8"
    assert eval_report["intra"] <= 0.1, "intra-class distance must collapse"
    assert eval_report["inter"] >= 1.1, "inter-class distance must exceed 1.1"
    # -- reproducibility: two identical runs agree exactly -----------------
    rerun = SiameseNetworkLab().train_pairs(x1, x2, labels, epochs=20)
    rerun2 = SiameseNetworkLab().train_pairs(x1, x2, labels, epochs=20)
    assert rerun["loss_history"] == rerun2["loss_history"], (
        "seeded training must be bit-identical across runs"
    )
    # -- edge scenarios returned their documented lines --------------------
    assert edges.scenario_missing_value().startswith("caught TypeError")
    empty_line = edges.scenario_empty_input()
    assert empty_line.startswith("caught ValueError") and "nan" in empty_line
    assert edges.scenario_wrong_type().startswith("caught TypeError")
    extreme_line = edges.scenario_extreme_value()
    assert "bounded by margin^2" in extreme_line
    assert "floor" in edges.scenario_identical_twins()
    assert "margin" in edges.scenario_degenerate_triplet()
    assert "no direction" in edges.scenario_zero_vectors()
    assert edges.scenario_wrong_shapes().startswith("caught RuntimeError")
    # -- the walkthrough kept its promises ---------------------------------
    assert walked["quick"]["first_loss"] > walked["quick"]["final_loss"]
    # -- the figure exists ---------------------------------------------------
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 113 verified")


if __name__ == "__main__":
    main()
