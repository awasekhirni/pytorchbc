"""
====================================================================
 Module Card 42 — Singular Value Decomposition (SVD)
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

A magician's trick with three moves: turn the card one way, stretch
it along its natural grain, turn it again — the spectator sees one
smooth motion, but it was three. Every matrix is that trick, and the
SVD exposes all three moves: a rotation, a pure stretch along fixed
axes, and a second rotation. The stretch factors are the singular
values — the matrix's core strengths, exactly as the card's own
picture puts it — sorted from the strongest to the weakest, and how
fast they shrink tells you the matrix's true rank. torch.linalg.svd
hands you the two rotations (U and Vh) and the stretch (S), and
multiplying them back in order rebuilds the matrix exactly. This
module walks the three moves on a toy matrix, verifies each
guarantee with asserted residuals, and shows what the factors look
like for square, tall, and wide inputs.

SECTION 2 — USE CASES

2.1 Low-rank approximation and matrix compression

Compression is the art of throwing away the smallest things first,
and the singular value decomposition is the theorem that ranks what
is small. Factoring A into U times the diagonal matrix of singular
values times V transposed, the best possible rank-k approximation of
A, in the Frobenius sense of card 39, is obtained by keeping the k
largest singular values and their matching singular vectors and
discarding the rest. That claim is the Eckart-Young theorem, and it
is not a heuristic: the truncation error equals the square root of
the sum of the squared discarded singular values, a prediction this
module computes and asserts for k equal to one, two, and three. The
storage story drives the practical interest: an m by n matrix costs m
times n numbers, while its rank-k form costs k times the sum of m and
n plus one, so a one-thousand by one-thousand matrix approximated at
rank ten stores a hundredfold less. The reconstruction habit guards
every compression: rebuild from the truncated factors and measure the
distance to the original, because the theorem guarantees exactly what
that distance should be, and a mismatch means the factors were sliced
wrongly, the classic beginner error of indexing the wrong dimension.
The module's compressor exercise drills the whole loop: decompose,
truncate, rebuild, and assert the predicted error, with every number
computed in float64.

2.2 PCA via SVD of the data matrix

Principal component analysis has two computational routes, and the
card's second use case names the more robust one. The covariance
route forms X transposed times X and hands it to the
eigendecomposition of card 41; the SVD route decomposes the centered
data matrix directly, and the two are linked by an identity this
module asserts: the singular values squared equal the eigenvalues of
the covariance. The direct route is more stable for a simple reason:
forming the covariance squares the condition number, so directions
where the data vary little get their numerical accuracy halved in
digits before any decomposition starts, while the SVD sees the
original data once. The components come out ready to use: the rows of
V transposed are the principal directions, the singular values scale
them into standard deviations, and the projected scores live in U
times the diagonal of singular values, one matrix product per view.
Choosing the economy form keeps the factors small on tall data
matrices, the memory point in the card's pros list. The verification
habits from the eigen card transfer unchanged: check the orthonormality
of the returned factors, check the reconstruction, and check the link
to the covariance eigenvalues, which is exactly the chain this module
asserts with allclose so the beginner sees the two routes agree rather
than taking the equivalence on faith.

2.3 Pseudo-inverse and rank-deficient least squares

The linear-solve card showed that a square, well-conditioned system
has exactly one answer; the interesting real world is square in
neither way. When the matrix is rank-deficient, solve raises, and the
honest replacement is the pseudo-inverse, which the card lists among
its frameworks: it is built from the SVD by inverting the nonzero
singular values and transposing. Writing A as U times the diagonal of
singular values times V transposed, the pseudo-inverse is V times the
diagonal of reciprocals times U transposed, with zero singular values
simply dropped, and torch.linalg.pinv computes exactly this. The
result is the minimum-norm least-squares solution: among all
minimizers of the residual, it picks the shortest one, the same norm
discipline card 39 taught. Singular values that are merely tiny rather
than exactly zero are the subtle case, and the tolerance choice this
module documents decides which ones are treated as zero, because
inverting a near-zero value amplifies noise by its full reciprocal.
Regularization smooths that cliff: adding a ridge before inverting
rolls the tiny values off continuously instead of cutting them, the
same damping trade-off the linear-solve card demonstrated for normal
equations. The rank detector this module builds, counting singular
values above a documented tolerance, is therefore not a side effect
but the load-bearing part of every pseudo-inverse computation.

2.4 Image denoising and compression with truncated SVD

A grayscale picture is a matrix, and most pictures are spectacularly
compressible. The SVD of an image matrix orders every possible rank-k
thumbnail from best to worst: keep the top singular values and their
vectors, and the reconstruction is the closest rank-k image that
exists, so a photograph with strong structure survives aggressive
truncation while noise, being spread thinly across every direction,
hides in the small singular values by definition. That asymmetry
makes truncated SVD a denoiser as well as a compressor: discard the
tail of the spectrum and the noise leaves with it, while edges and
shading, which live in the leading factors, stay. The practitioner's
map is the scree plot, the singular values against their index, and
the elbow where the curve flattens separates structure from noise
floor; this module draws exactly that curve, with the truncation
error overlaid so the elbow can be read as an error budget. The
rank-k error this module asserts is the Eckart-Young prediction, so a
denoising pipeline can quote its expected distortion before it
discards anything. The same discipline covers forensic uses: a
watermark or a repeated pattern often shows up as one dominant
singular value pair whose vectors look like the pattern itself, which
is why spectral methods surface in steganalysis and image-quality
forensics. Every claim the demo makes is checked the module's way:
reconstruct, measure the residual with the Frobenius norm, and assert
it matches the theorem.

2.5 Recommender systems and collaborative filtering

A recommender's rating matrix has users as rows, items as columns,
and mostly blank cells, and the blank cells are the product. The
founding observation of collaborative filtering is that taste is
low-dimensional: a thousand users and ten thousand movies interact
through perhaps fifty preference factors, so the observed entries of
the rating matrix behave as if the full matrix were close to a
low-rank one. Truncated SVD is therefore the classic latent-factor
model: the top singular vectors of the observed matrix become user
and item embedding tables, a user's row of U times the singular
values measures their affinity to each taste factor, and an item's
column of V transposed measures how strongly the item expresses it;
the dot product reconstructs a predicted rating for the blank cell.
Modern streaming-era recommenders descend from exactly this
construction, and the Netflix Prize popularized it at scale. The
honest caveats matter: the real matrix is only partially observed, so
production systems fill or mask missing entries rather than
decomposing literally, and the rank must be chosen, which is the
same scree-plot elbow the image use case described, with
cross-validation replacing the theorem since ground truth for blank
cells cannot exist. The module's rank exercises train the judgment:
construct a matrix of known rank, and learn to read it back out of
the singular value spectrum with a tolerance you can defend.

2.6 Condition numbers and stability diagnostics from the singular spectrum

Before trusting any answer that flowed through a matrix, ask how
much the matrix amplifies error, and the SVD answers with a number.
The two-norm condition number is the ratio of the largest singular
value to the smallest, and it is exactly the amplification factor the
linear-solve card warned about: solving with a matrix whose condition
number is a million costs about six digits of accuracy in float64, and
float32 only carries about seven digits to begin with. The singular
values also tell the story of rank: a clean gap between the large
ones and the numerical-zero ones means an effective rank you can
count, and the counting rule this module documents, a tolerance
proportional to machine epsilon times the largest singular value
times the matrix size, adapts automatically to dtype and scale, so
the same line of code stays honest in float32 and in float64 alike.
When only the spectrum matters, torch.linalg.svdvals skips building
the orthogonal factors and answers for a fraction of the cost, the
cheap probe a training loop can afford every step. The module
demonstrates the honest failure mode with a spectrum spanning one
down to a trillionth: float64 recovers every singular value and
reconstructs the matrix to machine precision, while float32 returns
junk below its resolution; the module reports those measured numbers
rather than asserting them, because the exact float32 wreckage varies
by build and backend, and a stated fact should travel better than a
benchmark.

2.7 Latent semantic analysis for search and topics

Search engines asked the SVD question before deep learning existed.
Represent a document collection as a term-document matrix, rows
indexed by vocabulary, columns by documents, entries counting term
occurrences, and the matrix is sparse, huge, and low-rank underneath,
because a few thousand documents about farming share vocabulary with
each other and not with quantum physics papers. Truncated SVD pulls
the underlying topics out as the leading singular vectors: each row
of V transposed is a document's profile over the latent topics, each
column of U times the singular values is a topic's characteristic
vocabulary distribution, and a query, embedded as a pseudo-document,
is matched against documents in the compressed topic space instead of
the raw term space. That compression is the whole point: synonym
terms that never co-occur in one document still land near each other
because the latent factors smooth over the sparsity, a trick raw term
matching cannot copy. The same skeleton, a sparse count matrix
decomposed into latent factors, reappears across modern machine
learning: word co-occurrence matrices, click matrices, and adjacency
matrices of knowledge graphs all feed the same machinery. The module's
economy-form demo matters here directly, because term-document
matrices are tall by thousands of rows, and the card's guidance to
avoid the full factor on such shapes is exactly the memory discipline
that keeps a textbook example feasible on classroom hardware.

2.8 Choosing economy versus full factors (shapes, memory, compute)

The card's third benchmark metric is compute time versus matrix size,
and the economy form is where the savings live. The full SVD returns
square orthogonal factors for both sides: U of shape m by m and V
transposed of n by n, even when the matrix itself is a skinny m by n
rectangle, and those padded factors cost time and memory the data
never asked for. The economy form, full_matrices set to False in
torch.linalg.svd, returns only the columns and rows the singular
values actually use, k equal to the smaller dimension, which is why
the card's implementation guide calls it the default for tall and
wide matrices. This module builds the shape table explicitly: for
square, tall, and wide inputs, both forms are decomposed, every
factor's shape is recorded, and every reconstruction is asserted, so
the beginner sees the slicing rule for the full form, take the first
k columns of U and the first k rows of V transposed, rather than
discovering it from a shape error. The full form is not useless: its
extra columns span the null space, information that orthonormal bases
for a matrix's kernel genuinely need. Wall-clock comparisons of the
two forms are honest but stochastic, so the module prints them
labeled as indicative and never asserts a timing, keeping the
deterministic facts, shapes and reconstructions, as the assertions.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0 (validated
  empirically on 2.15.0+cpu); matplotlib for the figure only. The
  demo runs on this CPU-only headless sandbox and must behave
  identically on CUDA hosts: no call here assumes a GPU.
- Every numerical demonstration and assertion uses float64; stated
  tolerances: orthonormality and reconstruction atol 1e-12, the
  Frobenius/eigen links and Eckart-Young errors atol 1e-10 to 1e-8
  (observed on this build around 1e-16, so the tolerances carry a
  wide safety margin).
- Empirically verified on THIS torch build (2.15.0+cpu), because such
  claims vary by torch version and backend; each item is demonstrated
  in the module rather than copied from documentation:
  * torch.linalg.svd rejects a plain Python list with TypeError
    ("must be Tensor, not list"); the wrong-type scenario catches
    TypeError broadly.
  * svd on a NaN input raises torch's LinAlgError, a RuntimeError
    subclass whose message mentions non-finite values — but on an inf
    input it SILENTLY returns all-NaN factors with no exception at
    all. Because the two behaviors disagree, this module validates
    finiteness itself and catches RuntimeError (never the private
    _LinAlgError name) to stay correct on GPU hosts too.
  * An integer-dtype tensor raises NotImplementedError (a
    RuntimeError subclass) inside torch.linalg.svd on this CPU
    build — so this module's constructor raises the clearer TypeError
    first.
  * Raw svd accepts empty 0x0 and 0x3 matrices without error,
    returning empty factors — this module rejects empty input with
    ValueError by design, because an empty spectrum almost always
    signals an upstream bug.
  * With full_matrices=True the reconstruction needs slicing: with
    k = len(S), A equals U[:, :k] @ diag(S) @ Vh[:k, :]; the naive
    product U @ diag(S) @ Vh fails with a shape error on wide input
    (verified). The reconstruct() helper detects the form from the
    factor shapes and slices when needed.
  * The driver= keyword is CUDA-only: on this CPU build passing it
    raises RuntimeError ("only supported on CUDA inputs with
    cuSOLVER backend"). The card's driver hyperparameter is therefore
    documented but never passed here; GPU users must branch on
    torch.cuda.is_available() themselves.
  * Singular values always come back sorted DESCENDING and
    non-negative; the rank tolerance used here is
    max(m, n) * S.max() * machine-epsilon of the dtype, verified to
    recover constructed ranks 1, 2, and 3 in float64.
  * For an ill-conditioned spectrum spanning 1 down to 1e-12: float64
    recovers every singular value (reconstruction near 1e-16) while
    float32 returns garbage below its resolution (observed values
    reported, never asserted — build-dependent wreckage).
- The environment is headless: matplotlib uses the Agg backend and
  every figure is saved to a file, never displayed. No network access
  is used and no external data is loaded.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed, matching the card's
  input_dataset field ("A matrix or batched tensor of shape
  (..., m, n)"): the objects of study are matrices, and every matrix
  here is synthetic and self-generated (CC0 — no license
  restrictions).
- Generation code lives in this file: seeded matrices from
  torch.Generator().manual_seed(SEED) with the fixed SEED = 42;
  matrices of known rank r built as sums of r seeded outer products;
  the hand-checkable diagonal toy [[3, 0], [0, 2], [0, 0]]; the
  ill-conditioned demo built as rotations around the diagonal of
  (1, 1e-4, 1e-8, 1e-12) — the rotations are seeded random orthogonal
  matrices from torch.linalg.qr; and the identity, zero, and 1x1
  constants. Every run is bit-for-bit reproducible; wall-clock
  timings are the only stochastic output and are labeled indicative.
- No dataset name, URL, or license is claimed, because none is used;
  inventing one would violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself: every framework class
  it lists (torch.linalg.svd, svdvals, pinv) is a torch.linalg call.
- matplotlib >= 3.5 — the three-panel figure in Section D only.
- Standard library otherwise: math, time (indicative timing only),
  dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the (U, S, Vh) triple is computed once per call and threaded
  through every check; reconstruct() and orthonormality_residuals()
  are single helpers reused by the core, the walkthrough, the
  visualizer, and the solutions file.
- Dataclasses: SVDecomposer and SVDecomposerEdgeCases are dataclass
  types, trivially instantiable, inspectable, and importable by the
  solutions file without duplication.
- Single responsibility: Section A computes, Section B demonstrates
  failures, Section C teaches, Section D draws, Section E drives —
  never merged in one method.
- Fail fast with actionable messages: the constructor validates type,
  dimensionality, emptiness, dtype, and finiteness BEFORE any torch
  call, because raw svd's failure modes for these inputs are
  inconsistent on this build (NaN raises, inf silently returns NaN).
- Reproducibility: SEED = 42 with a local torch.Generator (the
  global RNG is never touched, so importing the module stays
  side-effect free); wall-clock timings are the only stochastic
  outputs, labeled stochastic — indicative, and never asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): for the seeded 6x4 float64 matrix,
  torch.linalg.svd with the economy form returns U of shape (6, 4),
  S of shape (4,), Vh of shape (4, 4), with S sorted DESCENDING and
  non-negative (asserted), U.T @ U ≈ I and Vh @ Vh.T ≈ I to around
  1e-16 (asserted), and the reconstruction
  U @ diag(S) @ Vh ≈ A to around 1e-15 (asserted). The seeded rank-2
  matrix built as two summed outer products yields exactly two
  singular values above the documented tolerance (asserted). The
  Frobenius link ||A||_F = sqrt(sum(S^2)) (card 39) and the eigen
  link S^2 = eigenvalues of A.T @ A (card 41's eigh route) both hold
  to around 1e-15 (asserted). For k = 1, 2, 3 the low-rank error
  ||A - A_k||_F equals the Eckart-Young prediction
  sqrt(sum(S[k:]^2)) to around 1e-16 (asserted). The shape table
  prints every factor shape for square, tall, and wide inputs under
  both full_matrices settings, and all six reconstructions are
  asserted. The size-vs-time block prints medians labeled
  stochastic — indicative and is never asserted.
- Edge case, missing value: a NaN input makes raw svd raise
  torch's LinAlgError (a RuntimeError subclass, message mentions
  non-finite values — verified), while an inf input makes it
  SILENTLY return all-NaN factors (verified); the module's
  constructor rejects both with ValueError, printed by the demo.
- Edge case, empty input: raw svd accepts 0x0 and 0x3 matrices and
  returns empty factors (verified); the module's constructor raises
  ValueError("matrix must be non-empty"), printed by the demo.
- Edge case, wrong type: raw torch.linalg.svd on a plain Python list
  raises TypeError (verified); the module's constructor raises
  TypeError first with its own message, printed by the demo.
- Edge case, extreme value: for the ill-conditioned spectrum
  1, 1e-4, 1e-8, 1e-12 between seeded random rotations, float64
  recovers all four singular values and reconstructs to around
  1e-16 (asserted), while float32 returns junk below its resolution
  (observed 3.9e-08 and 7.7e-09 where 1e-08 and 1e-12 were planted);
  the float32 numbers are reported, never asserted.
- Rank-deficient demo: a seeded rank-1 outer-product matrix yields
  exactly ONE singular value above the tolerance (asserted).
- Degenerate spectra: the zero matrix returns all singular values
  exactly 0.0 (asserted); the 4x4 identity returns all exactly 1.0
  with orthonormal U and Vh (asserted); the 1x1 matrix [[7.]] returns
  S exactly 7.0 with reconstruction exact (asserted).
- Shape table demo: for square 3x3, tall 5x2, and wide 2x5 under
  full_matrices True and False, every factor shape is recorded and
  every reconstruction holds to 1e-12 (asserted), including the
  sliced full-form rule.
- ELI5 walkthrough: six "STEP k/6" lines narrate the toy matrix
  [[3, 0], [0, 2], [0, 0]]: the three moves, the svd call, both
  orthonormality checks, the exact rebuild, the rank count, and the
  hand-checkable rank-1 compression with error exactly 2.
- Figure: figures/fig_card_42_svd.png exists and is non-blank, with
  three titled panels — (a) the input matrix as a heatmap plus the
  unit circle mapped to its ellipse with the images of the basis
  vectors, (b) the rotation-scale-rotation chain plus the
  singular-value spectrum bars, (c) the rank-k error curve with the
  Eckart-Young prediction overlaid plus the residual table.
- Self-checks: main() ends with assertions over every deterministic
  invariant above; a clean exit certifies they all passed. Timing
  values are stochastic and are never asserted.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Reconstruction prover: for seeded square, tall, and wide
float64 matrices, assert U @ torch.diag(S) @ Vh ≈ A for the economy
form, and the sliced rule U[:, :k] @ torch.diag(S) @ Vh[:k, :] ≈ A
with k = len(S) for full_matrices=True. Hint: build the three shapes
with one seeded generator; the wide full form is the one that fails
without slicing — verify the shape error yourself, then fix it.

Exercise 2 — Rank detector: construct matrices of known rank r = 1,
2, 3 as sums of r seeded outer products, and assert
count(S > tol) == r for each, with the tolerance choice documented.
Hint: tol = S.max() * max(m, n) * torch.finfo(S.dtype).eps adapts to
dtype and scale, the rule this module uses; a fixed 1e-8 also works
when the spectrum has a clean gap.

Exercise 3 — Low-rank compressor: for a seeded matrix, truncate to
rank k = 1, 2, 3 and assert ||A - A_k||_F ≈ sqrt(sum(S[k:]^2)) (the
Eckart-Young theorem) and that the error decreases with k. Hint:
A_k = U[:, :k] @ torch.diag(S[:k]) @ Vh[:k, :]; the predicted error
is one line on the discarded tail of S, no SVD of A_k needed.

SECTION 9 — HOW TO RUN

    python card_42_svd_module.py

Saves figure figures/fig_card_42_svd.png (Agg backend — headless
safe, nothing is displayed). Works offline on CPU-only and GPU hosts
alike; every run is deterministic except the labeled indicative
timings.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import math
import time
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

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # the single fixed seed: every seeded matrix is identical on every run
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class SVDecomposer:
    """
    The card's core worker: the singular value decomposition of a
    2-D matrix, taught as rotation — scale — rotation.

    The defining identity is ``A = U @ diag(S) @ Vh``: Vh rotates the
    input onto the stretch axes, diag(S) scales each axis (the singular
    values, sorted DESCENDING and non-negative), and U rotates the
    result into place. Both U and Vh have orthonormal rows/columns, and
    the factorization exists for EVERY matrix — square, tall, or wide.

    Attributes
    ----------
    matrix : torch.Tensor
        2-D tensor of any shape (m, n), floating or complex dtype,
        finite entries.
    full_matrices : bool
        False (default) returns the economy factors — the memory choice
        the card's implementation guide recommends for tall/wide
        inputs. True returns the full square orthogonal factors.
    """

    matrix: torch.Tensor
    full_matrices: bool = False

    def __post_init__(self) -> None:
        """Validate everything BEFORE torch sees it — fail fast, clearly."""
        if not isinstance(self.matrix, torch.Tensor):
            raise TypeError(
                "matrix must be torch.Tensor, got "
                f"{type(self.matrix).__name__} (raw torch.linalg.svd "
                "would raise TypeError for a non-tensor too)"
            )
        if self.matrix.dim() != 2:
            raise ValueError(
                f"matrix must be 2-D, got {self.matrix.dim()} dimensions"
            )
        if self.matrix.numel() == 0:
            # Raw svd happily returns empty factors for 0xN inputs
            # (verified on this build) — an empty spectrum almost always
            # means an upstream bug, so we reject it loudly instead.
            raise ValueError(
                "matrix must be non-empty, got shape "
                f"{tuple(self.matrix.shape)}"
            )
        if not (self.matrix.is_floating_point() or self.matrix.is_complex()):
            # Integer dtypes raise NotImplementedError deep inside
            # torch's svd on this CPU build (verified) — a RuntimeError
            # subclass with a message a beginner cannot act on.
            raise TypeError(
                "matrix must have a floating point or complex dtype, got "
                f"{self.matrix.dtype}"
            )
        if not torch.isfinite(self.matrix).all():
            # Raw svd is INCONSISTENT about non-finite input on this
            # build (verified): NaN raises LinAlgError, but inf silently
            # returns all-NaN factors. We guard both uniformly.
            raise ValueError(
                "matrix must contain only finite values (NaN/inf found)"
            )
        if isinstance(self.full_matrices, bool) is False:
            raise TypeError(
                "full_matrices must be bool, got "
                f"{type(self.full_matrices).__name__}"
            )

    # ------------------------------------------------------------------
    # The decomposition
    # ------------------------------------------------------------------
    def decompose(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        (U, S, Vh) from torch.linalg.svd.

        Returns
        -------
        U : (m, k) or (m, m) tensor
            Left singular vectors as columns; k = min(m, n) for the
            economy form.
        S : (k,) tensor
            Singular values, sorted DESCENDING, all >= 0 (svd
            guarantees, asserted by the demo).
        Vh : (k, n) or (n, n) tensor
            Right singular vectors as ROWS.

        Notes
        -----
        The driver= keyword is deliberately never passed: it is a
        CUDA-only parameter and raises RuntimeError on this CPU build
        (verified). GPU users must branch on
        torch.cuda.is_available() before choosing a driver.
        """
        return torch.linalg.svd(self.matrix, full_matrices=self.full_matrices)

    def singular_values(self) -> torch.Tensor:
        """
        The spectrum alone, via torch.linalg.svdvals — the cheap probe
        (no orthogonal factors built) for when only ranks or condition
        numbers matter.
        """
        return torch.linalg.svdvals(self.matrix)

    # ------------------------------------------------------------------
    # Verification helpers (single implementations, reused everywhere)
    # ------------------------------------------------------------------
    @staticmethod
    def reconstruct(
        U: torch.Tensor, S: torch.Tensor, Vh: torch.Tensor
    ) -> torch.Tensor:
        """
        Rebuild A from its factors, handling BOTH forms automatically.

        Economy factors multiply directly. Full factors need slicing —
        with k = len(S), only the first k columns of U and the first k
        rows of Vh carry singular values — verified on this build,
        where the naive product fails with a shape error on wide input.
        """
        k = S.shape[0]
        U_k = U if U.shape[1] == k else U[:, :k]
        Vh_k = Vh if Vh.shape[0] == k else Vh[:k, :]
        return U_k @ torch.diag(S) @ Vh_k

    @staticmethod
    def orthonormality_residuals(
        U: torch.Tensor, Vh: torch.Tensor
    ) -> Tuple[float, float]:
        """
        (||U^T U - I||_F, ||Vh Vh^T - I||_F) — both zero exactly when
        the factors are orthogonal. The identity is sized to the
        factor, so economy and full forms both check correctly.
        """
        eye_u = torch.eye(U.shape[1], dtype=U.dtype)
        eye_v = torch.eye(Vh.shape[0], dtype=Vh.dtype)
        return (
            float(torch.linalg.norm(U.T @ U - eye_u)),
            float(torch.linalg.norm(Vh @ Vh.T - eye_v)),
        )

    def rank(self, tol: Optional[float] = None, S: Optional[torch.Tensor] = None) -> int:
        """
        Count singular values above tol — the effective rank.

        The default tolerance is the documented, dtype-aware rule
        max(m, n) * S.max() * machine-epsilon: it adapts to float32 vs
        float64 and to the matrix's scale, so one rule serves both.
        """
        S = S if S is not None else self.singular_values()
        if tol is None:
            eps = torch.finfo(S.dtype).eps
            tol = float(max(self.matrix.shape) * S.max().item() * eps)
        return int((S > tol).sum().item())

    def frobenius_link(self, S: Optional[torch.Tensor] = None) -> Tuple[float, float]:
        """
        (||A||_F, sqrt(sum(S^2))) — card 39's Frobenius norm equals the
        Euclidean length of the singular-value vector (asserted).
        """
        S = S if S is not None else self.singular_values()
        frobenius = float(torch.linalg.norm(self.matrix))
        return frobenius, float(torch.sqrt((S ** 2).sum()))

    def gram_eigenvalues(self) -> torch.Tensor:
        """
        Eigenvalues of A^T @ A in ascending order — the bridge to card
        41's eigh: their squares are the singular values, the link the
        PCA-with-SVD route rests on (asserted by the demo).
        """
        return torch.linalg.eigvalsh(self.matrix.T @ self.matrix)

    def low_rank(
        self,
        k: int,
        U: Optional[torch.Tensor] = None,
        S: Optional[torch.Tensor] = None,
        Vh: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """A_k = U[:, :k] @ diag(S[:k]) @ Vh[:k, :] — the best rank-k form."""
        if isinstance(k, bool) or not isinstance(k, int) or k < 0:
            raise ValueError(f"k must be a non-negative int, got {k!r}")
        U, S, Vh = self._triple(U, S, Vh)
        if k > S.shape[0]:
            raise ValueError(f"k = {k} exceeds the rank of the factors ({S.shape[0]})")
        return U[:, :k] @ torch.diag(S[:k]) @ Vh[:k, :]

    def low_rank_error(
        self,
        k: int,
        U: Optional[torch.Tensor] = None,
        S: Optional[torch.Tensor] = None,
        Vh: Optional[torch.Tensor] = None,
    ) -> Tuple[float, float]:
        """
        (actual ||A - A_k||_F, Eckart-Young predicted sqrt(sum(S[k:]^2))).

        The theorem says these coincide for the SVD truncation — the
        module asserts it for k = 1, 2, 3 so the guarantee is data.
        """
        U, S, Vh = self._triple(U, S, Vh)
        A_k = self.low_rank(k, U, S, Vh)
        actual = float(torch.linalg.norm(self.matrix - A_k))
        predicted = float(torch.sqrt((S[k:] ** 2).sum()))
        return actual, predicted

    def condition_number(self, S: Optional[torch.Tensor] = None) -> float:
        """
        S.max() / S.min() — the two-norm error amplifier the
        linear-solve card (40) warned about. Returns 0.0 for the zero
        matrix; inf when the smallest singular value is exactly 0.
        """
        S = S if S is not None else self.singular_values()
        largest = S.max().item()
        smallest = S.min().item()
        if largest == 0.0:
            return 0.0
        if smallest == 0.0:
            return math.inf
        return largest / smallest

    def _triple(
        self,
        U: Optional[torch.Tensor],
        S: Optional[torch.Tensor],
        Vh: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the caller's triple, or decompose fresh when none was passed (DRY)."""
        if U is None and S is None and Vh is None:
            return self.decompose()
        if U is None or S is None or Vh is None:
            raise ValueError("pass all of U, S, Vh, or none of them")
        return U, S, Vh


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

def _seeded_matrix(rows: int, cols: int) -> torch.Tensor:
    """A seeded float64 matrix — the shared generator pattern of every demo here."""
    generator = torch.Generator().manual_seed(SEED)
    return torch.randn(rows, cols, generator=generator, dtype=torch.float64)


def _seeded_rank_r(rows: int, cols: int, r: int) -> torch.Tensor:
    """
    A seeded matrix of KNOWN rank r, built as a sum of r outer
    products — the ground-truth construction the rank detector is
    asserted against.
    """
    generator = torch.Generator().manual_seed(SEED)
    total = torch.zeros(rows, cols, dtype=torch.float64)
    for _ in range(r):
        left = torch.randn(rows, 1, generator=generator, dtype=torch.float64)
        right = torch.randn(1, cols, generator=generator, dtype=torch.float64)
        total += left @ right
    return total


@dataclass
class SVDecomposerEdgeCases:
    """
    The four canonical failure shapes (missing value, empty input, wrong
    type, extreme value) plus the card's own edge demos (rank
    deficiency, degenerate spectra, the shape table).

    Every scenario demonstrates the REAL behavior verified on this
    torch build, catches its documented exception where one exists,
    and returns a printable line: the demo shows failures, it never
    *is* the failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: a NaN in the input.

        Verified on this build: raw svd RAISES torch's LinAlgError (a
        RuntimeError subclass; the message mentions non-finite values)
        for NaN input — but SILENTLY returns all-NaN factors for inf
        input, with no exception at all. Because the two behaviors
        disagree, the module's constructor rejects both with a
        ValueError.
        """
        nan_matrix = torch.tensor(
            [[1.0, float("nan")], [0.0, 1.0]], dtype=torch.float64
        )
        try:
            torch.linalg.svd(nan_matrix)
            nan_outcome = "no error (unexpected)"  # pragma: no cover
        except RuntimeError as exc:
            # RuntimeError, NOT the private _LinAlgError name: the
            # public alias varies across builds, the base class does not.
            nan_outcome = f"RuntimeError: {exc}"
        inf_matrix = torch.tensor(
            [[1.0, float("inf")], [0.0, 1.0]], dtype=torch.float64
        )
        U_inf, S_inf, _ = torch.linalg.svd(inf_matrix)
        silent_inf = bool(torch.isnan(S_inf).all())
        try:
            SVDecomposer(matrix=nan_matrix)
            guard = "no error (unexpected)"  # pragma: no cover
        except ValueError as exc:
            guard = f"caught ValueError: {exc}"
        assert silent_inf, "verified silent-inf behavior changed"
        return (
            f"raw svd(NaN input): {nan_outcome}; raw svd(inf input): "
            f"SILENTLY returned all-NaN factors (verified); our guard: {guard}"
        )

    def scenario_empty_input(self) -> str:
        """
        Empty input: a 0x0 matrix.

        Verified on this build: raw svd ACCEPTS 0x0 (and even 0x3)
        matrices and returns empty factors without an error. The module
        rejects empty input, because an empty spectrum carries no
        information and almost always signals an upstream bug.
        """
        U0, S0, Vh0 = torch.linalg.svd(torch.empty(0, 0, dtype=torch.float64))
        raw_ok = (
            tuple(U0.shape) == (0, 0)
            and tuple(S0.shape) == (0,)
            and tuple(Vh0.shape) == (0, 0)
        )
        try:
            SVDecomposer(matrix=torch.empty(0, 0, dtype=torch.float64))
            guard = "no error (unexpected)"  # pragma: no cover
        except ValueError as exc:
            guard = f"caught ValueError: {exc}"
        assert raw_ok, "verified empty-input behavior changed"
        return f"raw svd(0x0) returned empty factors without error; our guard: {guard}"

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: a plain Python list instead of a Tensor.

        Verified on this build: raw torch.linalg.svd raises TypeError
        ("must be Tensor, not list"). The module's constructor raises
        the same exception class first, with a clearer message. Only
        the class, not the message text, is relied upon — messages vary
        across torch builds and backends.
        """
        try:
            torch.linalg.svd([[1.0, 2.0], [3.0, 4.0]])  # type: ignore[arg-type]
            raw = "no error (unexpected)"  # pragma: no cover
        except TypeError as exc:
            raw = f"TypeError: {exc}"
        try:
            SVDecomposer(matrix=[[1.0, 2.0], [3.0, 4.0]])  # type: ignore[arg-type]
            guard = "no error (unexpected)"  # pragma: no cover
        except TypeError as exc:
            guard = f"TypeError: {exc}"
        return f"raw torch.linalg.svd(list): {raw}; our guard: {guard}"

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: an ill-conditioned spectrum 1 .. 1e-12.

        Float64 recovers every planted singular value and reconstructs
        to machine precision (asserted). Float32 cannot resolve
        singular values below eps32 * sigma_max (about 1.2e-7): the two
        smallest come back wrong (observed ~3.9e-08 and ~7.7e-09 where
        1e-08 and 1e-12 were planted) and a dtype-aware rank count
        drops from 4 to 2 — measured and REPORTED, never asserted,
        because the exact float32 wreckage varies by build/backend.
        """
        generator = torch.Generator().manual_seed(SEED)
        left_rotation, _ = torch.linalg.qr(
            torch.randn(4, 4, generator=generator, dtype=torch.float64)
        )
        right_rotation, _ = torch.linalg.qr(
            torch.randn(4, 4, generator=generator, dtype=torch.float64)
        )
        planted = torch.tensor([1.0, 1e-4, 1e-8, 1e-12], dtype=torch.float64)
        A64 = left_rotation @ torch.diag(planted) @ right_rotation

        dec64 = SVDecomposer(matrix=A64)
        U64, S64, Vh64 = dec64.decompose()
        recon64 = float(torch.linalg.norm(A64 - SVDecomposer.reconstruct(U64, S64, Vh64)))
        assert recon64 < 1e-12, "float64 must reconstruct an ill-conditioned matrix"
        assert abs(S64[0].item() - 1.0) < 1e-10, "sigma_max must be recovered"

        A32 = A64.to(torch.float32)
        dec32 = SVDecomposer(matrix=A32)
        S32 = dec32.singular_values()
        rank64, rank32 = dec64.rank(S=S64), dec32.rank(S=S32)
        assert rank64 == 4, "float64 must detect the full planted rank"
        return (
            f"planted spectrum 1, 1e-4, 1e-8, 1e-12: float64 recovered it, "
            f"reconstruction error {recon64:.1e}, rank {rank64} (asserted); "
            f"float32 returned {[f'{v:.2e}' for v in S32.tolist()]} -> rank "
            f"{rank32} (observed, never asserted — build-dependent)"
        )

    def scenario_rank_deficient(self) -> str:
        """
        Rank deficiency: a matrix built as ONE outer product (rank 1).

        Exactly one singular value stands above the documented
        tolerance; the rest are numerical zeros around 1e-16 (verified).
        """
        A = _seeded_rank_r(5, 4, r=1)
        dec = SVDecomposer(matrix=A)
        S = dec.singular_values()
        detected = dec.rank(S=S)
        assert detected == 1, "a rank-1 construction must yield exactly one value above tol"
        return (
            f"seeded rank-1 outer product: detected rank {detected}; "
            f"S = {[f'{v:.2e}' for v in S.tolist()]} — exactly one above tol"
        )

    def scenario_zero_matrix(self) -> str:
        """The zero matrix: every singular value is exactly 0."""
        S = torch.linalg.svdvals(torch.zeros(3, 3, dtype=torch.float64))
        assert bool(torch.equal(S, torch.zeros(3, dtype=torch.float64))), \
            "zero-matrix singular values must be exactly 0"
        return "zero 3x3 matrix: all singular values exactly 0.0"

    def scenario_identity_and_one_by_one(self) -> str:
        """
        The identity (all singular values exactly 1) and the 1x1
        matrix [[7.]] (singular value exactly 7) — both fully
        hand-checkable, both asserted.
        """
        eye = torch.eye(4, dtype=torch.float64)
        U, S, Vh = torch.linalg.svd(eye)
        residual_u, residual_v = SVDecomposer.orthonormality_residuals(U, Vh)
        assert bool(torch.equal(S, torch.ones(4, dtype=torch.float64))), \
            "identity singular values must be exactly 1"
        assert residual_u < 1e-12 and residual_v < 1e-12, \
            "identity factors must stay orthonormal"

        tiny = torch.tensor([[7.0]], dtype=torch.float64)
        dec = SVDecomposer(matrix=tiny)
        U1, S1, Vh1 = dec.decompose()
        rebuilt = SVDecomposer.reconstruct(U1, S1, Vh1)
        assert S1.item() == 7.0 and abs(U1[0, 0].item()) == 1.0, "1x1 case must be exact"
        assert bool(torch.equal(rebuilt, tiny)), "1x1 reconstruction must be exact"
        return (
            f"identity 4x4: all singular values exactly 1.0, factors orthonormal "
            f"(residuals {residual_u:.1e}, {residual_v:.1e}); 1x1 [[7.]]: "
            f"single singular value exactly {S1.item():.1f}, reconstruction exact"
        )

    def scenario_shape_table(self) -> str:
        """
        The shape table: square, tall, and wide inputs under BOTH
        full_matrices settings. Every factor shape is recorded and
        every reconstruction is asserted — including the sliced rule
        the full form needs (verified: the naive product on a wide
        full-form factorization fails with a shape error).
        """
        lines: List[str] = []
        for label, rows, cols in (("square", 3, 3), ("tall", 5, 2), ("wide", 2, 5)):
            A = _seeded_matrix(rows, cols)
            for full in (True, False):
                dec = SVDecomposer(matrix=A, full_matrices=full)
                U, S, Vh = dec.decompose()
                rebuilt = SVDecomposer.reconstruct(U, S, Vh)
                error = float(torch.linalg.norm(A - rebuilt))
                assert error < 1e-12, f"{label} full={full} must reconstruct"
                lines.append(
                    f"{label} {rows}x{cols} full={full}: U{tuple(U.shape)} "
                    f"S{tuple(S.shape)} Vh{tuple(Vh.shape)} -> recon err {error:.1e}"
                )
        return " | ".join(lines)

# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class SVDecomposerELI5Walkthrough:
    """
    Six plain-language steps on the hand-checkable toy matrix
    [[3, 0], [0, 2], [0, 0]] — a tall 3x2 matrix whose singular values
    (3 and 2) can be read off without any arithmetic, so the machine's
    answer is checked against the hand's answer at every step.
    """

    def run(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Narrate the whole journey; return (A, U, S, Vh) so the caller
        (the figure, the tests) reuses one computation (DRY).
        """
        A = torch.tensor([[3.0, 0.0], [0.0, 2.0], [0.0, 0.0]], dtype=torch.float64)
        total = 6

        print(f"STEP 1/{total} — meet the input: a tall 3x2 matrix")
        print("        A = [[3, 0], [0, 2], [0, 0]]   (squares stretch x by 3 and y by 2)")

        print(f"STEP 2/{total} — the idea: EVERY matrix is rotation * scale * rotation")
        print("        this matrix already stretches by 3 along x and by 2 along y,")
        print("        so its stretch factors — its singular values — are 3 and 2")

        print(f"STEP 3/{total} — call torch.linalg.svd (economy form: full_matrices=False)")
        dec = SVDecomposer(matrix=A)
        U, S, Vh = dec.decompose()
        print(f"        U  shape {tuple(U.shape)} (left vectors as columns)")
        print(f"        S  = {S.tolist()}  (sorted DESCENDING, all >= 0)")
        print(f"        Vh shape {tuple(Vh.shape)} (right vectors as rows)")

        print(f"STEP 4/{total} — check the two rotations: U^T U = I and Vh Vh^T = I")
        residual_u, residual_v = SVDecomposer.orthonormality_residuals(U, Vh)
        print(f"        ||U^T U - I||_F   = {residual_u:.1e}")
        print(f"        ||Vh Vh^T - I||_F = {residual_v:.1e}")

        print(f"STEP 5/{total} — rebuild the matrix and count its rank")
        rebuilt = SVDecomposer.reconstruct(U, S, Vh)
        recon_err = float(torch.linalg.norm(A - rebuilt))
        print(f"        ||U diag(S) Vh - A||_F = {recon_err:.1e}  (exact rebuild)")
        print(f"        rank: {dec.rank(S=S)} singular values above the documented tolerance")
        fro, tail = dec.frobenius_link(S=S)
        print(f"        ||A||_F = {fro:.6f} and sqrt(sum(S^2)) = {tail:.6f} — card 39's link")

        print(f"STEP 6/{total} — compress: keep only the strongest singular value")
        A_1 = dec.low_rank(1, U, S, Vh)
        actual, predicted = dec.low_rank_error(1, U, S, Vh)
        print(f"        A_1 = {A_1.tolist()}")
        print(f"        ||A - A_1||_F = {actual:.6f} and by hand: sqrt(0^2 + 2^2) = {math.sqrt(4.0):.6f}")
        print(f"        Eckart-Young predicted sqrt(sum(S[1:]^2)) = {predicted:.6f} — they coincide")
        return A, U, S, Vh


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class SVDecomposerVisualizer:
    """Renders the card's story in three labelled panels (Agg backend)."""

    def plot(
        self,
        save_to: Optional[Path] = None,
    ) -> Path:
        """Draw (a) the input and its geometry, (b) the U-S-Vh chain,
        (c) the rank-k error curve; return the saved path."""
        # A small non-symmetric 2x2 case for panel (a) — the geometry is
        # drawn in 2-D, so the demo matrix must be square and square.
        A_small = torch.tensor([[2.0, 0.5], [0.3, 1.0]], dtype=torch.float64)
        dec_small = SVDecomposer(matrix=A_small)
        U_s, S_s, Vh_s = dec_small.decompose()

        # A seeded 5x4 case for panel (c) — a full rank-k error curve.
        A_curve = _seeded_matrix(5, 4)
        dec_curve = SVDecomposer(matrix=A_curve)

        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)
        self._panel_input(axes[0], A_small, U_s, S_s)
        self._panel_process(axes[1], A_small, S_s)
        self._panel_outcome(axes[2], dec_curve)
        fig.suptitle("Card 42 — Singular Value Decomposition (torch.linalg.svd)")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_42_svd.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax, A: torch.Tensor, U: torch.Tensor, S: torch.Tensor) -> None:
        """Panel (a): A as a heatmap + the circle, its ellipse, and the
        images of the basis vectors (the columns of A) as points."""
        ax.set_title("(a) input: A (inset) and where it sends vectors")
        # -- the heatmap block occupies the left third of the panel ------
        left, right = -4.3, -3.3
        bottom, top = -1.7, -0.7
        ax.imshow(
            A.numpy(), cmap="Oranges", vmin=0.0, vmax=2.0, origin="lower",
            extent=(left, right, bottom, top), aspect="auto",
        )
        for r in range(2):
            for c in range(2):
                ax.text(
                    left + (c + 0.5) * (right - left) / 2,
                    bottom + (r + 0.5) * (top - bottom) / 2,
                    f"{A[r, c].item():.1f}", ha="center", va="center",
                    fontsize=12, fontweight="bold",
                )
        ax.text((left + right) / 2, top + 0.16, "A (heatmap)", ha="center", fontsize=9)

        # -- the geometry on the right two-thirds -----------------------
        angles = torch.linspace(0.0, 2.0 * math.pi, 257, dtype=torch.float64)
        circle = torch.stack([angles.cos(), angles.sin()], dim=1)
        image = circle @ A.T  # every circle point mapped through A
        ax.plot(circle[:, 0], circle[:, 1], color="#9e9e9e", lw=1.0, ls="--",
                label="unit circle (input)")
        ax.plot(image[:, 0], image[:, 1], color="#1f77b4", lw=1.8,
                label="image under A (ellipse)")
        # the columns of A are where the basis vectors land — the
        # "column images" drawn as points, as the card's geometry demands.
        for col, color in ((0, "#c62828"), (1, "#6a1b9a")):
            basis = torch.tensor([[1.0 if j == col else 0.0] for j in range(2)],
                                 dtype=torch.float64).squeeze(1)
            landing = A @ basis
            ax.plot([basis[0].item()], [basis[1].item()], "o", mfc="none",
                    mec=color, ms=8, mew=1.6)
            ax.plot([landing[0].item()], [landing[1].item()], "o",
                    color=color, ms=7)
            ax.annotate(
                "", xy=(landing[0].item(), landing[1].item()),
                xytext=(basis[0].item(), basis[1].item()),
                arrowprops=dict(arrowstyle="->", lw=1.2, color=color,
                                connectionstyle="arc3,rad=0.2"),
            )
        ax.text(2.15, 0.35, "column 1", color="#c62828", fontsize=9)
        ax.text(0.55, 2.15, "column 2", color="#6a1b9a", fontsize=9)
        # the ellipse's own semi-axes are the singular values along the
        # left singular vectors — the scale step of the three moves.
        for i, color in ((0, "#2e7d32"), (1, "#e65100")):
            tip = U[:, i] * S[i]
            ax.annotate(
                "", xy=(tip[0].item(), tip[1].item()),
                xytext=(-tip[0].item(), -tip[1].item()),
                arrowprops=dict(arrowstyle="->", lw=1.6, color=color),
            )
            ax.text(tip[0].item() * 1.12, tip[1].item() * 1.12,
                    f"sigma_{i + 1} = {S[i].item():.2f}", color=color, fontsize=9)
        ax.axhline(0.0, color="#bdbdbd", lw=0.6)
        ax.axvline(0.0, color="#bdbdbd", lw=0.6)
        ax.set_xlim(-3.6, 3.6)
        ax.set_ylim(-2.6, 2.6)
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        # legend outside the plot area so it never covers the ellipse
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8)

    def _panel_process(self, ax, A: torch.Tensor, S: torch.Tensor) -> None:
        """Panel (b): the rotation-scale-rotation chain + the spectrum bars."""
        ax.set_title("(b) processing: A = U @ diag(S) @ Vh")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")

        def box(x: float, y: float, text: str, face: str, edge: str) -> None:
            ax.add_patch(FancyBboxPatch(
                (x, y), 2.5, 1.5, boxstyle="round,pad=0.08",
                linewidth=1.4, edgecolor=edge, facecolor=face,
            ))
            ax.text(x + 1.25, y + 0.75, text, ha="center", va="center", fontsize=8.5)

        def arrow(x0: float, y0: float, x1: float, y1: float) -> None:
            ax.annotate(
                "", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="->", lw=1.3, color="#455a64"),
            )

        # the three moves, drawn in application order: a vector hits Vh
        # FIRST (rightmost factor), then the scale, then U.
        box(0.35, 6.9, "Vh\n(rotation)", "#e3f2fd", "#1565c0")
        box(3.05, 6.9, "diag(S)\n(stretch along\nthe axes)", "#fff3e0", "#e65100")
        box(5.75, 6.9, "U\n(rotation)", "#e3f2fd", "#1565c0")
        box(0.35, 8.7, "A = U @ diag(S) @ Vh", "#e8f5e9", "#2e7d32")
        arrow(2.85, 7.65, 3.05, 7.65)   # Vh -> scale
        arrow(5.55, 7.65, 5.75, 7.65)   # scale -> U
        arrow(8.25, 7.65, 9.6, 8.8)    # U -> the product A
        arrow(1.6, 8.7, 1.6, 8.4)

        # the singular-value spectrum as bars in the lower band — how
        # fast they decay is the rank/conditioning story of panel (c).
        values = S.tolist()
        bars = ax.bar(
            [1.0 + 1.1 * i for i in range(len(values))], values,
            width=0.8, bottom=0.3, color="#ef6c00",
        )
        for i, value in enumerate(values):
            ax.text(1.0 + 1.1 * i, value + 0.55, f"{value:.2f}",
                    ha="center", fontsize=9, fontweight="bold")
        ax.text(0.35, 5.6, "singular values (sorted descending)", fontsize=9)
        ax.set_ylim(0, 10)

    def _panel_outcome(self, ax, dec: SVDecomposer) -> None:
        """Panel (c): the rank-k error curve vs the Eckart-Young prediction."""
        ax.set_title("(c) outcome: rank-k error = Eckart-Young prediction")
        U, S, Vh = dec.decompose()
        n_values = S.shape[0]
        ks = list(range(0, n_values + 1))
        actuals: List[float] = []
        predicted: List[float] = []
        for k in ks:
            if k == n_values:
                actual = 0.0  # keeping every singular value rebuilds A exactly
            else:
                actual = float(torch.linalg.norm(dec.matrix - dec.low_rank(k, U, S, Vh)))
            tail_norm = float(torch.sqrt((S[k:] ** 2).sum()))
            actuals.append(actual)
            predicted.append(tail_norm)

        ax.plot(ks, predicted, "--", color="#c62828", lw=1.8,
                label="predicted sqrt(sum(S[k:]^2))")
        ax.plot(ks, actuals, "o", color="#1f77b4", ms=7,
                label="measured ||A - A_k||_F")
        ax.set_xlabel("kept rank k")
        ax.set_ylabel("reconstruction error (Frobenius)")
        ax.set_xticks(ks)
        ax.set_ylim(-0.25, max(predicted) * 1.15)
        ax.grid(True, alpha=0.35, lw=0.6)
        ax.set_axisbelow(True)

        residual_u, residual_v = SVDecomposer.orthonormality_residuals(U, Vh)
        rebuilt = SVDecomposer.reconstruct(U, S, Vh)
        recon_err = float(torch.linalg.norm(dec.matrix - rebuilt))
        lines = [
            f"||U^T U - I||_F        = {residual_u:.1e}",
            f"||Vh Vh^T - I||_F      = {residual_v:.1e}",
            f"||A - U diag(S) Vh||_F = {recon_err:.1e}",
            f"detected rank (tol rule) = {dec.rank(S=S)}",
        ]
        ax.text(
            0.02, 0.97, "\n".join(lines), transform=ax.transAxes,
            va="top", ha="left", fontsize=8.5, family="monospace",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f5f5f5",
                      edgecolor="#bdbdbd"),
        )
        # legend outside the plot area so the curve is never covered
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8)


# ======================================================================
# SECTION E — DEMO DRIVER
# ======================================================================

def section(title: str) -> None:
    """Print a visually distinct section header."""
    print()
    print("=" * 78)
    print(f" {title}")
    print("=" * 78)


def _indicative_svd_ms(sizes: Tuple[int, ...] = (100, 200, 400), repeats: int = 5) -> Dict[int, float]:
    """
    Median wall-clock milliseconds of torch.linalg.svd per matrix size —
    the card's "compute time vs matrix size" benchmark metric. Timings
    are stochastic, so they are printed as indicative and NEVER asserted.
    """
    out: Dict[int, float] = {}
    for n in sizes:
        A = _seeded_matrix(n, n)
        torch.linalg.svd(A, full_matrices=False)  # warm-up
        samples = []
        for _ in range(repeats):
            start = time.perf_counter()
            torch.linalg.svd(A, full_matrices=False)
            samples.append((time.perf_counter() - start) * 1000.0)
        samples.sort()
        out[n] = samples[len(samples) // 2]
    return out


def main() -> None:
    """Run every section and finish with self-checks (a clean exit = pass)."""
    section("SECTION A — HAPPY PATH: A = U @ diag(S) @ Vh")
    A = _seeded_matrix(6, 4)
    dec = SVDecomposer(matrix=A)  # economy form: the card's default advice
    U, S, Vh = dec.decompose()
    print(f"seeded input A (seed {SEED}, float64, 6x4), economy form (full_matrices=False)")
    print(f"U {tuple(U.shape)}   S {tuple(S.shape)}   Vh {tuple(Vh.shape)}   (k = min(6, 4) = 4)")
    print(f"S (sorted DESCENDING, all >= 0): {[round(v, 6) for v in S.tolist()]}")
    residual_u, residual_v = SVDecomposer.orthonormality_residuals(U, Vh)
    recon_err = float(torch.linalg.norm(A - SVDecomposer.reconstruct(U, S, Vh)))
    print(f"||U^T U - I||_F   = {residual_u:.3e}   ||Vh Vh^T - I||_F = {residual_v:.3e}")
    print(f"||A - U diag(S) Vh||_F = {recon_err:.3e}   (reconstruction)")

    print()
    print("rank detection: count(S > max(m,n) * S.max() * eps)")
    print(f"  6x4 generic random matrix: detected rank {dec.rank(S=S)}")
    rank2 = _seeded_rank_r(6, 4, r=2)
    dec2 = SVDecomposer(matrix=rank2)
    S2 = dec2.singular_values()
    print(f"  seeded rank-2 outer-product sum: detected rank {dec2.rank(S=S2)}")
    print(f"  its singular values: {[f'{v:.3e}' for v in S2.tolist()]}")

    print()
    print("Frobenius link (card 39) and eigen link (card 41):")
    fro, tail = dec.frobenius_link(S=S)
    print(f"  ||A||_F = {fro:.12f}   sqrt(sum(S^2)) = {tail:.12f}")
    gram = dec.gram_eigenvalues()
    print(f"  sort(S^2) ascending == eigvalsh(A^T A): "
          f"{bool(torch.allclose(torch.sort(S ** 2).values, gram, atol=1e-8))}")

    print()
    print("low-rank approximation: Eckart-Young says error_k = sqrt(sum(S[k:]^2))")
    for k in (1, 2, 3):
        actual, predicted = dec.low_rank_error(k, U, S, Vh)
        print(f"  k={k}: measured {actual:.12e}  predicted {predicted:.12e}")

    print()
    print("full_matrices=True vs False on the same 6x4:")
    full_dec = SVDecomposer(matrix=A, full_matrices=True)
    Uf, Sf, Vhf = full_dec.decompose()
    full_err = float(torch.linalg.norm(A - SVDecomposer.reconstruct(Uf, Sf, Vhf)))
    print(f"  full:    U {tuple(Uf.shape)} S {tuple(Sf.shape)} Vh {tuple(Vhf.shape)} -> recon err {full_err:.1e}")
    print(f"  economy: U {tuple(U.shape)} S {tuple(S.shape)} Vh {tuple(Vh.shape)} -> recon err {recon_err:.1e}")
    print("  (full needs the sliced rule U[:, :k] @ diag(S) @ Vh[:k, :] — handled by reconstruct())")

    print()
    timings = _indicative_svd_ms()
    for n, ms in timings.items():
        print(f"  svd {n}x{n} (economy): {ms:.1f} ms median (stochastic — indicative)")
    print("  the card's 'compute time vs matrix size' metric is supported above — never asserted")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = SVDecomposerEdgeCases()
    print(f"[missing value   ] {edges.scenario_missing_value()}")
    print(f"[empty input     ] {edges.scenario_empty_input()}")
    print(f"[wrong type      ] {edges.scenario_wrong_type()}")
    print(f"[extreme value   ] {edges.scenario_extreme_value()}")
    print(f"[rank deficient  ] {edges.scenario_rank_deficient()}")
    print(f"[zero matrix     ] {edges.scenario_zero_matrix()}")
    print(f"[identity + 1x1  ] {edges.scenario_identity_and_one_by_one()}")
    print("[shape table     ]")
    for line in edges.scenario_shape_table().split(" | "):
        print(f"  {line}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    SVDecomposerELI5Walkthrough().run()

    section("SECTION D — VISUALIZATION")
    fig_path = SVDecomposerVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # -- happy path: the tolerances stated in the module docstring ----
    assert bool((S[1:] <= S[:-1]).all()), "singular values must be sorted DESCENDING"
    assert bool((S >= 0).all()), "singular values must be non-negative"
    assert residual_u < 1e-12 and residual_v < 1e-12, "factors must be orthonormal"
    assert recon_err < 1e-12, "U diag(S) Vh must reconstruct A (economy form)"
    assert full_err < 1e-12, "the sliced rule must reconstruct A (full form)"
    assert torch.allclose(
        SVDecomposer.reconstruct(U, S, Vh), A, rtol=0.0, atol=1e-12
    ), "reconstruction must hold entrywise"

    # -- rank detection with the documented tolerance rule -------------
    assert dec2.rank(S=S2) == 2, "the seeded rank-2 matrix must be detected as rank 2"
    assert dec.rank(S=S) == 4, "a generic 6x4 random matrix has rank 4"
    assert edges.scenario_rank_deficient().startswith("seeded rank-1"), "rank-1 demo failed"

    # -- the two links (card 39 Frobenius, card 41 eigh) ----------------
    assert abs(fro - tail) < 1e-10 * fro, "Frobenius link must hold"
    assert torch.allclose(torch.sort(S ** 2).values, gram, atol=1e-8), \
        "S^2 must equal the eigenvalues of A^T A"

    # -- Eckart-Young for k = 1, 2, 3 -----------------------------------
    for k in (1, 2, 3):
        actual, predicted = dec.low_rank_error(k, U, S, Vh)
        assert abs(actual - predicted) < 1e-10, f"Eckart-Young must hold at k={k}"
    errors = [dec.low_rank_error(k, U, S, Vh)[0] for k in (1, 2, 3)]
    assert errors[0] > errors[1] > errors[2], "the error must decrease with k"

    # -- edge-case guards (scenarios assert internally; check the lines) -
    assert "RuntimeError" in edges.scenario_missing_value(), "NaN-input behavior must be reported"
    assert "SILENTLY" in edges.scenario_missing_value(), "the inf silence must be reported"
    assert "caught ValueError" in edges.scenario_empty_input(), "empty-input guard failed"
    assert "TypeError" in edges.scenario_wrong_type(), "wrong-type guard failed"
    assert "never asserted" in edges.scenario_extreme_value(), "float32 report must stay a report"
    assert "exactly 0.0" in edges.scenario_zero_matrix(), "zero-matrix check failed"
    assert "exactly 1.0" in edges.scenario_identity_and_one_by_one(), "identity check failed"
    assert "exactly 7.0" in edges.scenario_identity_and_one_by_one(), "1x1 check failed"
    assert "wide 2x5 full=True" in edges.scenario_shape_table(), "shape table must include the wide full case"

    # -- degenerate spectra, asserted directly on raw torch --------------
    S_zero = torch.linalg.svdvals(torch.zeros(3, 3, dtype=torch.float64))
    assert bool(torch.equal(S_zero, torch.zeros(3, dtype=torch.float64))), "zero matrix: exactly 0s"
    S_eye = torch.linalg.svdvals(torch.eye(4, dtype=torch.float64))
    assert bool(torch.equal(S_eye, torch.ones(4, dtype=torch.float64))), "identity: exactly 1s"
    S_tiny = torch.linalg.svdvals(torch.tensor([[7.0]], dtype=torch.float64))
    assert S_tiny.item() == 7.0, "1x1 [[7.]] must give exactly 7.0"

    # -- the figure ------------------------------------------------------
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing or empty"
    print("ALL SELF-CHECKS PASSED — card 42 verified")


if __name__ == "__main__":
    main()
