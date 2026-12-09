"""
====================================================================
 Module Card 41 — Eigenvalues and eigenvectors
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Stretch a rubber sheet in some directions and it stays a grid, but
almost every arrow drawn on it ends up both longer and tilted. A few
special arrows keep their direction and only change length: those are
the eigenvectors, and their stretch factors are the eigenvalues — the
matrix's natural axes, exactly as the card's own picture puts it.
torch.linalg.eigh finds these axes for a symmetric matrix and hands
them back sorted smallest-first, with the eigenvector arrows stored
as orthonormal columns. Multiply the pieces back together and you
recover the matrix exactly; raise the eigenvalues to a power and you
get the matrix power for free. This module finds the axes by hand on
a 2x2 example, verifies every defining property with asserted
residuals, and shows the two honest traps: silent triangle reading on
non-symmetric input, and eigenvector directions that swing wildly
when two eigenvalues nearly coincide.

SECTION 2 — USE CASES

2.1 Principal component analysis from the covariance eigenpairs

Principal component analysis is the flagship job of eigh, and the
technical card lists it first for that reason. The recipe is short:
center the data matrix X by subtracting the column means, form the
covariance C equal to X transposed times X divided by the number of
rows, a symmetric positive-semidefinite matrix, and call
torch.linalg.eigh on it. Because a covariance matrix is symmetric by
construction, eigh is the right tool: it returns real eigenvalues
sorted ascending and an orthonormal eigenvector basis, exactly the
guarantees the card's pros list states. Reading the output is then
trivial in that sorted order: the largest eigenvalue is the variance
captured by the first principal direction, its eigenvector is that
direction, and the ratio of the top eigenvalues to the trace is the
explained-variance budget every PCA report quotes. The matmul that
builds C is the card 13 pattern, and the norms used to measure
projections come from card 39. Two habits make the analysis
trustworthy: verify C is symmetric before decomposing, and verify
the defining property A v equals lambda v afterwards, the residual
check this module asserts on every eigenpair. The exercises drill
exactly that discipline, and the companion SVD card shows the same
analysis applied to X directly, which avoids squaring the condition
number when features are nearly collinear. For exploratory analysis
of tabular features, this route remains the cheapest and most
interpretable one.

2.2 Vibrational mode analysis in differentiable physics

Every structure that can wobble has natural frequencies, and finding
them is an eigenproblem. For a mass-spring system the dynamics read M
times the second derivative of x equals minus K times x, with mass
matrix M and stiffness matrix K; when the masses are normalized to the
identity this becomes K v equals lambda v, and the symmetric stiffness
matrix of most physical structures makes eigh the right solver. The
eigenvalues are the squared angular frequencies, so the mode
frequencies are their square roots, and each eigenvector is the shape
the structure takes while vibrating at that frequency: a bridge deck
bending in a smooth arc, a molecule's atoms stretching and compressing
in place. Sorting matters here in the way only eigh provides: the
lowest modes, which carry the most energy and dominate the response,
come out first and in guaranteed order, so a simulation can truncate
after the modes it cares about. Because torch.linalg.eigh is
differentiable, a physics-informed network can backpropagate through
the frequency computation itself and fit stiffness parameters to
observed spectra, with the honest caveat from the card's cons list
that gradients through repeated eigenvalues are numerically unstable,
so degenerate modes need care. The card's benchmark mindset applies
directly: check the residual of K v minus lambda v for every mode in
float64, since a frequency error of a few percent can move a resonance
onto an excitation frequency engineers specifically designed the
structure to avoid.

2.3 Spectral graph clustering

A graph's cluster structure hides inside its Laplacian, and eigh is
the reading device. Build the symmetric Laplacian L equal to D minus A
from the adjacency matrix A and the degree matrix D, decompose with
eigh, and the smallest eigenvalues separate from the rest with a gap
exactly where good clusters exist. The workhorse is the Fiedler vector,
the eigenvector of the second-smallest eigenvalue: split its entries
by sign and you have a graph bisection that cuts few edges. This is
spectral clustering, and the ascending sort eigh guarantees is not
cosmetic, because the algorithm is literally to take the eigenvectors
of the smallest k eigenvalues, so a sorted output turns a fragile
search into a simple slice. The approach segments images with pixels
as nodes and similarity as weights, finds communities in social and
citation networks, and reveals modules in protein interaction graphs,
and it works even when clusters are non-convex, where distance-based
methods like k-means fail. The symmetric Laplacian makes eigh the
natural tool over the general eig, matching the card's implementation
guide. The verification habits transfer: check that L is symmetric,
check the orthonormality of the eigenvector block used for the
embedding, and remember that disconnected components appear as
exactly repeated zero eigenvalues, the repeated-eigenvalue situation
the card's cons list warns about for gradients, demonstrated in this
module's identity-matrix edge case.

2.4 Cheap matrix powers and functions of a matrix

Once a symmetric matrix is diagonalized as A equal to V times diag of
w times V transposed, every power of it costs one diagonal rescale:
A to the k equals V times diag of w to the k times V transposed. That
single identity replaces k minus one matrix multiplications, each
cubic in n, with one decomposition plus a cheap elementwise
exponentiation of the eigenvalues, which is the difference between
seconds and hours when powers are needed repeatedly, as in
random-walk analyses on graphs, Markov chain mixing studies, and
kernel methods built from polynomial expansions. The same trick
computes any function applied entrywise to the eigenvalues: the
matrix exponential, central to linear differential-equation solvers,
the matrix square root of a covariance, and polynomial preconditioners
in iterative solvers. The module demonstrates the identity concretely
by computing the fifth power both ways on the hand-checkable 2x2
example and asserting the two agree to machine precision, with the
powered eigenvalues readable by hand as one and two hundred
forty-three. The honest boundary matters just as much: the shortcut
needs V orthogonal and w real, which eigh provides only for symmetric
input. For a non-symmetric matrix the eigenvalues can be complex and
the eigenvector matrix is not orthogonal, so the transposed route
returns a confidently wrong answer, and the module demonstrates that
failure with the measured error so the boundary is data, not folklore.

2.5 Stability analysis of dynamical systems

Will it blow up? For a linear system the answer lives in the
eigenvalues. The trajectory x at the next step equals A times x, and
it grows along each eigendirection by its eigenvalue, so any
eigenvalue with magnitude above one means exponential divergence, the
numerical-instability death of a simulation, while magnitudes below
one decay and a pair of complex conjugates means oscillation,
reported as complex output by the general eig route. Continuous-time
systems asking about growth rates pose the same question about the
sign of the real part. Because stability is judged per direction, the
eigendecomposition is not just a computation but an explanation: it
names the exact directions that destabilize, which is what a control
engineer needs to dampen. Neural ODEs and recurrent networks inherit
the question wholesale, since a repeated linear layer is a matrix
power and exploding gradients are the same spectral radius exceeding
one, which is why initialization schemes are analyzed through
spectral lenses. Symmetric A gives real eigenvalues and the fast,
stable eigh route; non-symmetric dynamics fall to the general eig,
whose complex dtype on real input this module demonstrates
empirically. The card's stability benchmark mindset applies: compute
in float64 and check the residual of A v minus lambda v per
eigenpair, because a stability verdict computed from slightly wrong
eigenvalues is a verdict about the wrong system.

2.6 Condition numbers and residual-based trust checks

The card's third benchmark metric is numerical stability versus
condition number, and this module turns it into a habit. For a
symmetric positive-definite matrix the condition number is the ratio
of the largest to the smallest eigenvalue, the error amplifier the
linear-solve card paid attention to, now computed directly from the
spectrum eigh returns. A well-conditioned float64 decomposition owes
residuals around one part in ten quadrillion; float32 owes around one
part in ten million; anything dramatically worse usually means the
input, not the library, is at fault. The module asserts both residual
flavors on every run: the defining property per eigenpair and the
reconstruction error of the full matrix, so a clean exit certifies
the decomposition is trustworthy. The subtle case the module
demonstrates honestly is nearly-equal eigenvalues: perturb such a
matrix by one part in a hundred million and the eigenvalues move by
at most the perturbation size, Weyl's theorem in action and asserted,
while the eigenvector directions swing by degrees, because the
eigenspaces are ill-conditioned even though the values are not. That
is why the module asserts only the well-conditioned facts, namely
residuals, reconstruction, and eigenvalue movement, and never asserts
eigenvector directions near degeneracy, the discipline that separates
verified numerics from wishful thinking and keeps the checks portable
across CPU and GPU hosts.

2.7 Whitening and decorrelation of features

Raw features often arrive correlated and unevenly scaled, and eigh
provides the exact linear change of coordinates that fixes both. Form
the covariance of the centered data, decompose it, and the eigenvector
matrix V is a rotation into coordinates where the features are
uncorrelated, a decorrelation. Push further by rescaling each new axis
by one over the square root of its eigenvalue, and every direction
now has unit variance: whitening, the preprocessing step that puts
gradient-based training on an isotropic loss surface, where the
optimizer's step size means the same thing in every direction. The
scale factors are exactly the norms of card 39 applied to the data
along each eigenvector; the near-zero-eigenvalue directions that would
blow up the division are the near-collinear features, and the standard
repair, adding a small ridge to the diagonal, is the regularization
trick the linear-solve card demonstrated on normal equations. Two
classic variants differ only by a final rotation: PCA whitening keeps
the eigenbasis, while ZCA rotates back to the original coordinates so
a whitened image still looks like the input. The recipe is guarded by
the same verification habit used everywhere else in the card: check
the covariance was truly symmetric before calling eigh, and
afterwards check V transposed times V against the identity, because a
whitening transform built from a drifted V silently rescales the wrong
directions, which no loss curve will ever explain.

2.8 Loss-surface curvature and second-order optimization

The Hessian of a twice-differentiable loss is symmetric, and its
eigendecomposition is a full map of the optimization landscape. The
eigenvalues are the curvatures along each eigenvector direction: all
positive means a local minimum, all negative a maximum, and mixed
signs a saddle, the object that haunts deep-network training. Their
spread, the condition number of the Hessian, predicts how badly plain
gradient descent zigzags, which is why second-order methods exist: a
Newton step divides each direction's gradient by its curvature,
exactly the eigenvalue, converting an ill-conditioned bowl into a
round one. Cubic regularization adds a trust region sized by the most
negative eigenvalue, and the eigenvalue nearest zero marks the
flattest escape direction, the slow manifold that explains plateaus.
Because torch.linalg.eigh is batched and differentiable, a training
loop can probe the Hessian spectrum of a batch of samples in one
call, and the card's pros list makes exactly that point. The cons list
is equally honest and worth internalizing early: backward through
repeated eigenvalues is numerically unstable, so a loss built naively
on the smallest eigenvalue of a near-degenerate Hessian produces noisy
gradients, the same ill-conditioned eigenspace the module's
extreme-value scenario measures in degrees. The habit to keep is to
verify residuals in float64 before trusting a curvature-driven step,
because an optimizer steered by wrong curvatures diverges confidently
and quickly.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0 (validated
  empirically on 2.15.0+cpu); matplotlib for the figure only. The
  demo runs on this CPU-only headless sandbox and must behave
  identically on CUDA hosts: no call here assumes a GPU, and nothing
  branches on device availability.
- Every numerical demonstration and assertion uses float64; stated
  tolerances: orthonormality and reconstruction atol 1e-12,
  per-eigenpair residuals below 1e-10 (values observed on this build
  are around 1e-16, so the tolerances carry a wide safety margin).
- Empirically verified on THIS torch build (2.15.0+cpu), because such
  claims vary by torch version and backend; each item is demonstrated
  in the module rather than copied from documentation:
  * torch.linalg.eigh rejects a plain Python list with TypeError
    ("must be Tensor, not list"); the wrong-type scenario catches
    TypeError broadly.
  * eigh on a NON-symmetric input neither errors nor warns: it
    silently reads only one triangle (default UPLO='L' reads the
    lower one). Verified bitwise: eigh(A) equals eigh(A.tril()).
    Consequence demonstrated: a NaN or inf sitting in the ignored
    (upper) triangle changes nothing about the answer.
  * torch.linalg.eigvals on a real non-symmetric matrix returns a
    complex128 tensor even when every imaginary part is zero; the
    rotation matrix [[0, 1], [-1, 0]] returns the pair plus/minus i.
  * An integer-dtype tensor raises NotImplementedError (a
    RuntimeError subclass) inside torch.linalg.eigh on this CPU
    build — so this module's own constructor raises the clearer
    TypeError first, and demos catch broad exception classes to stay
    correct on GPU hosts too.
  * Raw eigh accepts an empty 0x0 tensor (returns empty factors) and
    returns all-NaN factors silently for NaN input: no exception.
    This module therefore validates emptiness and finiteness itself.
  * The card's "eigh is faster and more stable than eig" is supported
    here by a wall-clock comparison labeled stochastic — indicative,
    printed and never asserted.
- eigh's UPLO parameter ('L' by default) selects which triangle is
  read; this module always passes it explicitly to make the triangle
  semantics visible instead of implicit.
- The environment is headless: matplotlib uses the Agg backend and
  every figure is saved to a file, never displayed. No network access
  is used and no external data is loaded.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed, matching the card's
  input_dataset field ("A square matrix A"): the objects of study are
  matrices, and every matrix here is synthetic and self-generated
  (CC0 — no license restrictions).
- Generation code lives in this file: seeded symmetric matrices built
  as B + B.T from torch.Generator().manual_seed(SEED) with the fixed
  SEED = 42; the hand-checkable constant [[2, 1], [1, 2]]; the
  identity, zero, and 1x1 constants; and two fixed demo matrices for
  the symmetrization-trap and eigenvector-sensitivity scenarios.
  Every run is bit-for-bit reproducible; wall-clock timings are the
  only stochastic output and are labeled as indicative.
- No dataset name, URL, or license is claimed, because none is used;
  inventing one would violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself: every framework class
  it lists (torch.linalg.eig, eigh, eigvals) is a torch.linalg call.
- matplotlib >= 3.5 — the three-panel figure in Section D only.
- Standard library otherwise: math, time (indicative timing only),
  dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the eigenpair computation exists once per call and threads
  through every check; reconstruct() and orthonormality_residual()
  are single helpers reused by the core, the walkthrough, the
  visualizer, and the solutions file.
- Dataclasses: EigenDecomposer and EigenDecomposerEdgeCases are
  dataclass types, trivially instantiable, inspectable, and
  importable by the solutions file without duplication.
- Single responsibility: Section A computes, Section B demonstrates
  failures, Section C teaches, Section D draws, Section E drives —
  never merged in one method.
- Fail fast with actionable messages: the constructor validates type,
  dimensionality, squareness, emptiness, dtype, finiteness, and the
  tolerance BEFORE any torch call, so a beginner reads a clear message
  instead of a cryptic library error.
- Reproducibility: SEED = 42 with a local torch.Generator (the global
  RNG is never touched, so importing the module stays side-effect
  free); wall-clock timings are the only stochastic outputs, labeled
  stochastic — indicative, and never asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): for the seeded 6x6 symmetric float64
  matrix, torch.linalg.eigh returns w sorted ascending (monotone
  non-decreasing, printed and asserted) and V with orthonormal columns
  (||V^T V - I||_F around 1e-16), the reconstruction
  ||A - V diag(w) V^T||_F lands around 1e-15, and every per-eigenpair
  residual ||A v_i - w_i v_i||_2 is below 1e-10 (observed around
  1e-16). The hand-checkable 2x2 example [[2, 1], [1, 2]] yields
  w = [1.0, 3.0] with eigenvectors matching [1, -1]/sqrt(2) and
  [1, 1]/sqrt(2) up to sign, asserted. A^5 computed as
  V diag(w^5) V^T with w^5 = [1, 243] matches five explicit matmuls to
  around 1e-15, asserted. torch.linalg.eigvals on the non-symmetric
  rotation matrix returns the complex pair (0±1j), and on
  [[1, 2], [3, 4]] a complex-dtype tensor with zero imaginary parts —
  both printed, the complexity asserted. The eigh-vs-eig timing block
  prints medians labeled stochastic — indicative and is never
  asserted.
- Edge case, missing value: a NaN in the lower triangle makes raw
  eigh return all-NaN eigenvalues silently (no exception, verified);
  a NaN in the upper triangle is IGNORED entirely (w = [1, 1],
  verified); the module's constructor rejects non-finite input with
  ValueError, printed by the demo.
- Edge case, empty input: raw eigh accepts a 0x0 tensor and returns
  empty factors (verified); the module's constructor raises
  ValueError("matrix must be non-empty"), printed by the demo.
- Edge case, wrong type: raw torch.linalg.eigh on a plain Python list
  raises TypeError (verified, message names Tensor); the module's
  constructor raises TypeError first with its own message, printed by
  the demo.
- Edge case, extreme value: for a gap of 2e-8 between eigenvalues, a
  symmetric perturbation of norm 1e-8 moves the eigenvalues by at
  most 1e-8 (Weyl's inequality, asserted) but rotates an eigenvector
  axis by roughly 22.5 degrees (observed 157.5 raw, which is 22.5
  modulo the arbitrary eigenvector sign); residuals stay around
  1e-16, asserted — directions ill-conditioned, values accurate.
- Trap demo, symmetrization: eigh on a non-symmetric matrix equals
  eigh on its lower triangle BITWISE (torch.equal, asserted); using
  UPLO='U' instead changes the eigenvalues by more than 1 unit on the
  demo matrix; an inf inside the ignored triangle still returns a
  clean-looking spectrum, printed.
- Degenerate spectra: identity 4x4 — all eigenvalues exactly 1.0
  with V orthonormal (asserted); zero 3x3 — all eigenvalues exactly
  0.0 (asserted); 1x1 [[5.]] — eigenvalue exactly 5.0 and eigenvector
  [[1.0]] (asserted).
- ELI5 walkthrough: six "STEP k/6" lines narrate the 2x2 example with
  the hand arithmetic shown and end with the matrix-power payoff.
- Figure: figures/fig_card_41_eigen.png exists and is non-blank, with
  three titled panels — (a) the input matrix as a heatmap plus the
  unit circle and its elliptical image with eigenvector semi-axes,
  (b) the eigh pipeline with the reconstruction path, (c) the
  eigenvalue spectrum plus the orthonormality, reconstruction, and
  per-eigenpair residual table.
- Self-checks: main() ends with assertions over every deterministic
  invariant above; a clean exit certifies they all passed. Timing
  values are stochastic and are never asserted.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Eigenpair prover: build a seeded symmetric float64
matrix A = B + B.T, decompose it with torch.linalg.eigh, and assert
the defining property A @ v_i ≈ w_i * v_i for EVERY eigenpair i with a
stated tolerance. Hint: eigh stores eigenvectors as COLUMNS of V, so
compare A @ V[:, i] against w[i] * V[:, i] with torch.linalg.norm;
float64 residuals land around 1e-16, so a tolerance of 1e-10 carries a
wide margin.

Exercise 2 — Reconstruction prover: for the same seeded matrix,
assert V @ torch.diag(w) @ V.T ≈ A and V.T @ V ≈ I with documented
tolerances, and print both residual norms. Hint: torch.eye(n,
dtype=torch.float64) builds the reference identity; pass rtol=0.0 and
an explicit atol to torch.allclose so the tolerance is a stated fact,
not a hidden default.

Exercise 3 — Matrix power via eigen: assert
V @ torch.diag(w ** 5) @ V.T ≈ A @ A @ A @ A @ A, then show where the
trick breaks for a NON-symmetric matrix. Hint: torch.linalg.eig
returns complex eigenvalues and a non-orthogonal V, so the V.T
shortcut is wrong there; measure the error of both routes (V.T versus
torch.linalg.inv(V)) on a small non-symmetric matrix and document what
you observe instead of asserting the broken route.

SECTION 9 — HOW TO RUN

    python card_41_eigen_module.py

Saves figure figures/fig_card_41_eigen.png (Agg backend — headless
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
from typing import Dict, Optional, Tuple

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
class EigenDecomposer:
    """
    The card's core worker: eigenvalues and eigenvectors of a square
    matrix, taught the honest way.

    The defining property is the whole concept: an eigenvector v of A
    satisfies ``A @ v = lambda * v`` — the matrix only SCALES v, it never
    turns it. For symmetric input the professional route is
    ``torch.linalg.eigh`` (real eigenvalues, sorted ascending, orthonormal
    eigenvector columns); the general route ``torch.linalg.eigvals`` is
    exposed too because the card's cons list warns it returns complex
    values even for real input — this class demonstrates that honestly.

    Attributes
    ----------
    matrix : torch.Tensor
        Square 2-D tensor, floating or complex dtype, finite entries.
    tol : float
        Positive tolerance used by symmetry checks and by the asserted
        residuals (documented per method; float64 runs land near 1e-16,
        so the default carries a wide safety margin).
    """

    matrix: torch.Tensor
    tol: float = 1e-10

    def __post_init__(self) -> None:
        """Validate everything BEFORE torch sees it — fail fast, clearly."""
        if not isinstance(self.matrix, torch.Tensor):
            raise TypeError(
                "matrix must be torch.Tensor, got "
                f"{type(self.matrix).__name__} (raw torch.linalg.eigh "
                "would raise TypeError for a non-tensor too)"
            )
        if self.matrix.dim() != 2:
            raise ValueError(
                f"matrix must be 2-D, got {self.matrix.dim()} dimensions"
            )
        if self.matrix.shape[0] != self.matrix.shape[1]:
            raise ValueError(
                "matrix must be square, got shape "
                f"{tuple(self.matrix.shape)} (eigenvalues are defined "
                "only for square matrices)"
            )
        if self.matrix.numel() == 0:
            # Raw eigh happily returns empty factors for a 0x0 input
            # (verified on this build) — an empty spectrum almost always
            # means an upstream bug, so we reject it loudly instead.
            raise ValueError("matrix must be non-empty, got shape (0, 0)")
        if not (self.matrix.is_floating_point() or self.matrix.is_complex()):
            # Integer dtypes raise NotImplementedError deep inside torch's
            # eigh on this CPU build (verified) — a RuntimeError subclass
            # with a message a beginner cannot act on. We fail earlier and
            # clearer.
            raise TypeError(
                "matrix must have a floating point or complex dtype, got "
                f"{self.matrix.dtype}"
            )
        if not torch.isfinite(self.matrix).all():
            # Raw eigh returns all-NaN factors for NaN input WITHOUT
            # raising (verified) — silent garbage, so we guard ourselves.
            raise ValueError(
                "matrix must contain only finite values (NaN/inf found)"
            )
        if (
            isinstance(self.tol, bool)
            or not isinstance(self.tol, float)
            or not math.isfinite(self.tol)
            or self.tol <= 0.0
        ):
            raise ValueError(
                f"tol must be a positive finite float, got {self.tol!r}"
            )

    # ------------------------------------------------------------------
    # The two decomposition routes
    # ------------------------------------------------------------------
    def eigenpairs(self, uplo: str = "L") -> Tuple[torch.Tensor, torch.Tensor]:
        """
        The symmetric route: (w, V) from torch.linalg.eigh.

        Returns
        -------
        w : (n,) tensor
            Real eigenvalues sorted ASCENDING (an eigh guarantee — asserted
            by the demo; PCA therefore reads the top components with a
            simple slice from the end).
        V : (n, n) tensor
            Eigenvectors as COLUMNS, orthonormal for symmetric input.

        Notes
        -----
        eigh never looks at the full matrix: it reads ONLY the triangle
        selected by UPLO (default 'L' — the lower one) and silently
        symmetrizes from it. For genuinely symmetric input this is
        harmless; for non-symmetric input it is a trap this module
        demonstrates in the symmetrization-trap scenario. The parameter
        is passed explicitly here so the semantics stay visible.
        """
        if uplo not in ("L", "U"):
            raise ValueError(f"uplo must be 'L' or 'U', got {uplo!r}")
        w, V = torch.linalg.eigh(self.matrix, UPLO=uplo)
        return w, V

    def general_eigenvalues(self) -> torch.Tensor:
        """
        The general route: torch.linalg.eigvals on any square matrix.

        Returns
        -------
        (n,) tensor
            Eigenvalues, possibly complex. Verified on this build: a
            complex128 tensor is returned even when every imaginary part
            is exactly zero, and the rotation matrix [[0, 1], [-1, 0]]
            yields the purely imaginary pair plus/minus i.
        """
        return torch.linalg.eigvals(self.matrix)

    # ------------------------------------------------------------------
    # Symmetry helpers
    # ------------------------------------------------------------------
    def is_symmetric(self, atol: Optional[float] = None) -> bool:
        """True when the matrix equals its transpose within atol (default tol)."""
        limit = self.tol if atol is None else atol
        return bool(torch.allclose(self.matrix, self.matrix.T, rtol=0.0, atol=limit))

    def symmetric_part(self) -> torch.Tensor:
        """(A + A^T) / 2 — the honest symmetrization eigh's UPLO reading approximates only by ignoring one triangle."""
        return 0.5 * (self.matrix + self.matrix.T)

    # ------------------------------------------------------------------
    # Verification helpers (single implementations, reused everywhere)
    # ------------------------------------------------------------------
    @staticmethod
    def reconstruct(w: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        """V @ diag(w) @ V^T — the diagonalization reassembled."""
        return V @ torch.diag(w) @ V.T

    @staticmethod
    def orthonormality_residual(V: torch.Tensor) -> float:
        """||V^T V - I||_F — zero exactly when the columns are orthonormal."""
        eye = torch.eye(V.shape[1], dtype=V.dtype)
        return float(torch.linalg.norm(V.T @ V - eye))

    def eigenpair_residuals(
        self,
        w: Optional[torch.Tensor] = None,
        V: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Per-eigenpair residual ||A @ v_i - w_i * v_i||_2 — the card's first
        benchmark metric, checked column by column.
        """
        w, V = self._pair(w, V)
        columns = [
            torch.linalg.norm(self.matrix @ V[:, i] - w[i] * V[:, i])
            for i in range(w.shape[0])
        ]
        return torch.stack(columns)

    def matrix_power(
        self,
        exponent: int,
        w: Optional[torch.Tensor] = None,
        V: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        A^exponent via the eigenvalues: V @ diag(w^exponent) @ V^T.

        Valid ONLY for symmetric (diagonalizable-by-orthogonal) input —
        the non-symmetric breakage is demonstrated, not hidden.
        """
        if isinstance(exponent, bool) or not isinstance(exponent, int) or exponent < 0:
            raise ValueError(f"exponent must be a non-negative int, got {exponent!r}")
        w, V = self._pair(w, V)
        return V @ torch.diag(w ** exponent) @ V.T

    def condition_number(self, w: Optional[torch.Tensor] = None) -> float:
        """
        max|w| / min|w| — the error amplifier the linear-solve card (40)
        warned about, read straight off the spectrum.

        Returns 0.0 for the zero matrix and math.inf when an eigenvalue
        is exactly zero (singular matrix).
        """
        values = w if w is not None else torch.linalg.eigvalsh(self.matrix)
        magnitudes = values.abs()
        largest = magnitudes.max().item()
        smallest = magnitudes.min().item()
        if largest == 0.0:
            return 0.0  # zero matrix: nothing to amplify
        if smallest == 0.0:
            return math.inf  # singular: infinitely amplifying
        return largest / smallest

    def _pair(
        self,
        w: Optional[torch.Tensor],
        V: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return the caller's (w, V), or decompose fresh when neither was passed (DRY)."""
        if w is None and V is None:
            return self.eigenpairs()
        if w is None or V is None:
            raise ValueError("pass both w and V, or neither")
        return w, V


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class EigenDecomposerEdgeCases:
    """
    The four canonical failure shapes (missing value, empty input, wrong
    type, extreme value) plus the card's own traps (the eigh
    symmetrization trap and the degenerate spectra).

    Every scenario demonstrates the REAL behavior verified on this
    torch build, catches its documented exception where one exists, and
    returns a printable line: the demo shows failures, it never *is*
    the failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: a NaN in the input.

        Verified on this build: raw eigh returns ALL-NaN eigenvalues
        silently (no exception at all) when the NaN sits in the lower
        triangle, and IGNORES the NaN entirely when it sits in the upper
        triangle (eigh never reads it). The module's constructor rejects
        non-finite input with a ValueError instead.
        """
        nan_lower = torch.tensor([[1.0, 0.0], [float("nan"), 1.0]], dtype=torch.float64)
        w_raw, _ = torch.linalg.eigh(nan_lower)
        silent_nan = bool(torch.isnan(w_raw).all())

        nan_upper = torch.tensor([[1.0, float("nan")], [0.0, 1.0]], dtype=torch.float64)
        w_ignored, _ = torch.linalg.eigh(nan_upper)
        upper_ignored = bool(
            torch.allclose(w_ignored, torch.ones(2, dtype=torch.float64))
        )

        try:
            EigenDecomposer(matrix=nan_lower)
            guard = "no error (unexpected)"  # pragma: no cover — unreachable by design
        except ValueError as exc:
            guard = f"caught ValueError: {exc}"

        assert silent_nan and upper_ignored, "verified NaN behavior changed"
        return (
            "raw eigh(NaN in lower triangle) returned all-NaN eigenvalues "
            "silently (no exception); NaN in the upper triangle was IGNORED "
            f"(w = {w_ignored.tolist()}); our guard: {guard}"
        )

    def scenario_empty_input(self) -> str:
        """
        Empty input: a 0x0 matrix.

        Verified on this build: raw eigh ACCEPTS a 0x0 tensor and returns
        empty factors without an error. The module rejects empty input,
        because an empty spectrum carries no information and almost
        always signals an upstream bug.
        """
        w_raw, V_raw = torch.linalg.eigh(torch.empty(0, 0, dtype=torch.float64))
        raw_ok = tuple(w_raw.shape) == (0,) and tuple(V_raw.shape) == (0, 0)
        try:
            EigenDecomposer(matrix=torch.empty(0, 0, dtype=torch.float64))
            guard = "no error (unexpected)"  # pragma: no cover
        except ValueError as exc:
            guard = f"caught ValueError: {exc}"
        assert raw_ok, "verified empty-input behavior changed"
        return f"raw eigh(0x0) returned empty factors without error; our guard: {guard}"

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: a plain Python list instead of a Tensor.

        Verified on this build: raw torch.linalg.eigh raises TypeError
        ("must be Tensor, not list"). The module's constructor raises the
        same exception class first, with a clearer message. Only the
        class, not the message text, is relied upon — messages vary
        across torch builds and backends.
        """
        try:
            torch.linalg.eigh([[2.0, 1.0], [1.0, 2.0]])  # type: ignore[arg-type]
            raw = "no error (unexpected)"  # pragma: no cover
        except TypeError as exc:
            raw = f"TypeError: {exc}"
        try:
            EigenDecomposer(matrix=[[2.0, 1.0], [1.0, 2.0]])  # type: ignore[arg-type]
            guard = "no error (unexpected)"  # pragma: no cover
        except TypeError as exc:
            guard = f"TypeError: {exc}"
        return f"raw torch.linalg.eigh(list): {raw}; our guard: {guard}"

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: two nearly-equal eigenvalues (gap 2e-8).

        A symmetric perturbation of norm 1e-8 moves the EIGENVALUES by at
        most its own size (Weyl's inequality, asserted) but rotates an
        EIGENVECTOR AXIS by roughly 22.5 degrees (observed 157.5 degrees
        raw, which is 22.5 modulo the arbitrary eigenvector sign) —
        directions are ill-conditioned near degeneracy while values stay
        accurate. Only the well-conditioned facts are asserted.
        """
        delta = 1e-8
        A0 = torch.tensor([[1.0 + delta, 0.0], [0.0, 1.0 - delta]], dtype=torch.float64)
        E = torch.tensor([[0.0, delta], [delta, 0.0]], dtype=torch.float64)
        A1 = A0 + E
        w0, V0 = torch.linalg.eigh(A0)
        w1, V1 = torch.linalg.eigh(A1)

        movement = (w1 - w0).abs().max().item()
        cosine = (V0[:, 1] * V1[:, 1]).sum().clamp(-1.0, 1.0)
        raw_angle = float(torch.rad2deg(torch.acos(cosine)))
        axis_angle = min(raw_angle, 180.0 - raw_angle)  # eigenvector sign is arbitrary

        dec = EigenDecomposer(matrix=A1)
        residuals = dec.eigenpair_residuals(w1, V1)
        recon = float(torch.linalg.norm(A1 - dec.reconstruct(w1, V1)))

        # The well-conditioned facts only — never the eigenvector direction.
        assert movement <= 1.1 * delta, "Weyl bound violated: eigenvalues moved too far"
        assert residuals.max().item() < 1e-12, "residual blew up near degeneracy"
        assert recon < 1e-12, "reconstruction blew up near degeneracy"
        return (
            f"a 1e-8 perturbation moved the eigenvalues by only "
            f"{movement:.2e} (<= 1e-8, Weyl) but rotated the eigenvector "
            f"axis by {axis_angle:.1f} degrees (raw {raw_angle:.1f} = 180 - "
            f"sign); residuals stayed at {residuals.max().item():.1e} — "
            "directions ill-conditioned, values accurate"
        )

    def scenario_symmetrization_trap(self) -> str:
        """
        The eigh symmetrization trap: a NON-symmetric input.

        Verified on this build: eigh on a non-symmetric matrix neither
        errors nor warns — it silently reads only the LOWER triangle.
        The proof is bitwise: eigh(A) equals eigh(A.tril()) exactly
        (torch.equal). Using UPLO='U' reads the other triangle and gives
        completely different eigenvalues, and an inf sitting in the
        ignored triangle still returns a clean-looking spectrum.
        """
        generator = torch.Generator().manual_seed(SEED)
        B = torch.randn(4, 4, generator=generator, dtype=torch.float64)
        A_bad = B + B.T
        A_bad[0, 1] += 5.0  # upper-triangle-only edits destroy symmetry
        A_bad[2, 3] += 3.0

        w_full, V_full = torch.linalg.eigh(A_bad)
        w_tril, V_tril = torch.linalg.eigh(A_bad.tril())
        w_triu, _ = torch.linalg.eigh(A_bad.triu(), UPLO="U")

        bitwise = torch.equal(w_full, w_tril) and torch.equal(V_full, V_tril)
        other_triangle_gap = (w_full - w_triu).abs().max().item()

        inf_upper = torch.tensor([[1.0, float("inf")], [0.0, 1.0]], dtype=torch.float64)
        w_inf, _ = torch.linalg.eigh(inf_upper)

        assert bitwise, "verified bitwise triangle behavior changed"
        assert other_triangle_gap > 1.0, "the two triangles should disagree here"
        return (
            "eigh(non-symmetric A) == eigh(A.tril()) BITWISE (torch.equal) "
            "— the upper triangle is silently ignored; reading the upper "
            f"triangle instead (UPLO='U') changes w by up to "
            f"{other_triangle_gap:.1f}; an inf in the ignored half still "
            f"returns w = {w_inf.tolist()} (verified)"
        )

    def scenario_repeated_eigenvalues(self) -> str:
        """
        Repeated eigenvalues: the identity matrix (every eigenvalue 1).

        All eigenvalues equal is the maximal degeneracy; the eigenvectors
        remain a perfectly orthonormal basis. (The card's warning about
        repeated eigenvalues concerns BACKWARD passes, not these forward
        values — kept distinct and honest.)
        """
        eye = torch.eye(4, dtype=torch.float64)
        w, V = torch.linalg.eigh(eye)
        residual = EigenDecomposer.orthonormality_residual(V)
        assert bool(torch.equal(w, torch.ones(4, dtype=torch.float64))), "identity eigenvalues must be exactly 1"
        assert residual < 1e-12, "identity eigenvectors must stay orthonormal"
        return (
            f"identity 4x4: all eigenvalues exactly 1.0 (maximally "
            f"repeated); ||V^T V - I||_F = {residual:.1e} — still orthonormal"
        )

    def scenario_zero_matrix(self) -> str:
        """The zero matrix: the flattest possible spectrum — every eigenvalue exactly 0."""
        w, _ = torch.linalg.eigh(torch.zeros(3, 3, dtype=torch.float64))
        assert bool(torch.equal(w, torch.zeros(3, dtype=torch.float64))), "zero-matrix eigenvalues must be exactly 0"
        return "zero 3x3 matrix: all eigenvalues exactly 0.0"

    def scenario_one_by_one(self) -> str:
        """The 1x1 matrix [[5.]]: the smallest fully hand-checkable case."""
        w, V = torch.linalg.eigh(torch.tensor([[5.0]], dtype=torch.float64))
        assert w[0].item() == 5.0 and V[0, 0].item() == 1.0, "1x1 eigenpair must be exact"
        return f"1x1 [[5.]]: eigenvalue exactly {w[0].item():.1f}, eigenvector [[1.0]]"

# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class EigenDecomposerELI5Walkthrough:
    """
    Six plain-language steps on the hand-checkable 2x2 matrix
    [[2, 1], [1, 2]], in the rubber-sheet language of the module
    docstring: every number printed can be re-derived with pencil and
    paper, and the machine's answer is checked against the hand
    arithmetic rather than admired.
    """

    def run(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Narrate the whole journey; return (A, w, V) so the caller (the
        figure, the tests) reuses one computation instead of repeating
        it (DRY).
        """
        A = torch.tensor([[2.0, 1.0], [1.0, 2.0]], dtype=torch.float64)
        total = 6

        print(f"STEP 1/{total} — meet the input: a symmetric 2x2 matrix")
        print("        A = [[2, 1], [1, 2]]   symmetric: A equals A transposed")

        print(f"STEP 2/{total} — the definition: an eigenvector only gets SCALED, never turned")
        v_up = torch.tensor([1.0, 1.0], dtype=torch.float64)
        Av = A @ v_up
        print(
            f"        try v = [1, 1]:  A @ v = [2*1 + 1*1, 1*1 + 2*1] = "
            f"[{Av[0].item():.0f}, {Av[1].item():.0f}]"
        )
        print(f"        [{Av[0].item():.0f}, {Av[1].item():.0f}] = 3 * [1, 1]  ->  direction kept, stretched by 3: lambda = 3")

        print(f"STEP 3/{total} — try another arrow")
        v_down = torch.tensor([1.0, -1.0], dtype=torch.float64)
        Av2 = A @ v_down
        print(
            f"        try v = [1, -1]:  A @ v = [2*1 + 1*(-1), 1*1 + 2*(-1)] = "
            f"[{Av2[0].item():.0f}, {Av2[1].item():.0f}]"
        )
        print(f"        direction kept, length unchanged  ->  lambda = 1")

        print(f"STEP 4/{total} — let torch.linalg.eigh find every eigenpair at once")
        dec = EigenDecomposer(matrix=A)
        w, V = dec.eigenpairs()
        print(f"        w = {w.tolist()}  (sorted ascending)")
        print(f"        V columns (eigenvectors):")
        print(f"        {V.tolist()}")

        print(f"STEP 5/{total} — check the machine against the hand arithmetic")
        residuals = dec.eigenpair_residuals(w, V)
        print("        column 0 pairs with w[0] = 1 and matches [1, -1]/sqrt(2) up to sign")
        print("        column 1 pairs with w[1] = 3 and matches [ 1,  1]/sqrt(2) up to sign")
        print(
            "        per-pair ||A v - lambda v||: "
            f"{[f'{r:.1e}' for r in residuals.tolist()]}"
        )
        recon_err = float(torch.linalg.norm(A - dec.reconstruct(w, V)))
        print(f"        ||A - V diag(w) V^T|| = {recon_err:.1e}  (reconstruction)")

        print(f"STEP 6/{total} — the payoff: matrix powers for free")
        print(f"        w^5 = {(w ** 5).tolist()}  (hand-checkable: 1^5 = 1, 3^5 = 243)")
        print("        A^5 = V diag(w^5) V^T matches A @ A @ A @ A @ A to machine precision")
        return A, w, V


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class EigenDecomposerVisualizer:
    """Renders the card's story in three labelled panels (Agg backend)."""

    def plot(
        self,
        A: Optional[torch.Tensor] = None,
        w: Optional[torch.Tensor] = None,
        V: Optional[torch.Tensor] = None,
        save_to: Optional[Path] = None,
    ) -> Path:
        """
        Draw (a) the input and its geometry, (b) the eigh pipeline,
        (c) the verified outcome; return the saved path.

        Defaults to the walkthrough's hand-checkable 2x2 matrix so the
        figure and the narration tell the same story.
        """
        if A is None:
            A = torch.tensor([[2.0, 1.0], [1.0, 2.0]], dtype=torch.float64)
        if w is None or V is None:
            w, V = EigenDecomposer(matrix=A).eigenpairs()
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)
        self._panel_input(axes[0], A, w, V)
        self._panel_process(axes[1])
        self._panel_outcome(axes[2], A, w, V)
        fig.suptitle("Card 41 — Eigenvalues and eigenvectors (torch.linalg.eigh)")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_41_eigen.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax, A: torch.Tensor, w: torch.Tensor, V: torch.Tensor) -> None:
        """Panel (a): A as a heatmap + the unit circle mapped to its ellipse."""
        ax.set_title("(a) input: A (inset) and its action on the unit circle")
        # -- the heatmap block occupies the left third of the panel ------
        left, right = -3.9, -2.9
        bottom, top = -1.6, -0.6
        ax.imshow(
            A.numpy(), cmap="Blues", vmin=0.0, vmax=3.0, origin="lower",
            extent=(left, right, bottom, top), aspect="auto",
        )
        for r in range(2):
            for c in range(2):
                ax.text(
                    left + (c + 0.5) * (right - left) / 2,
                    bottom + (r + 0.5) * (top - bottom) / 2,
                    f"{A[r, c].item():.0f}", ha="center", va="center",
                    fontsize=12, fontweight="bold",
                )
        ax.text((left + right) / 2, top + 0.15, "A (heatmap)", ha="center", fontsize=9)

        # -- the geometry: every circle point x maps to A @ x -----------
        angles = torch.linspace(0.0, 2.0 * math.pi, 257, dtype=torch.float64)
        circle = torch.stack([angles.cos(), angles.sin()], dim=1)
        image = circle @ A.T  # rows are points; map each through A
        ax.plot(circle[:, 0], circle[:, 1], color="#9e9e9e", lw=1.0, ls="--",
                label="unit circle (input)")
        ax.plot(image[:, 0], image[:, 1], color="#1f77b4", lw=1.8,
                label="image under A (ellipse)")
        # eigenvector axes: each semi-axis length is |lambda| — the
        # geometric heart of the card, visible without any arithmetic.
        for i, color in ((0, "#c62828"), (1, "#2e7d32")):
            tip_x = (V[0, i] * w[i].abs()).item()
            tip_y = (V[1, i] * w[i].abs()).item()
            ax.annotate(
                "", xy=(tip_x, tip_y), xytext=(-tip_x, -tip_y),
                arrowprops=dict(arrowstyle="->", lw=1.6, color=color),
            )
            ax.text(tip_x * 1.14, tip_y * 1.14, f"v{i}, |lambda| = {w[i].abs().item():.0f}",
                    color=color, fontsize=9)
        ax.axhline(0.0, color="#bdbdbd", lw=0.6)
        ax.axvline(0.0, color="#bdbdbd", lw=0.6)
        ax.set_xlim(-4.6, 4.6)
        ax.set_ylim(-3.4, 3.4)
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        # legend outside the plot area so it never covers the ellipse
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8)

    def _panel_process(self, ax) -> None:
        """Panel (b): the pipeline A -> eigh -> (w, V) -> reconstruct."""
        ax.set_title("(b) processing: the eigh pipeline")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")

        def box(x: float, y: float, text: str, face: str, edge: str) -> None:
            ax.add_patch(FancyBboxPatch(
                (x, y), 2.35, 1.55, boxstyle="round,pad=0.08",
                linewidth=1.4, edgecolor=edge, facecolor=face,
            ))
            ax.text(x + 1.175, y + 0.775, text, ha="center", va="center", fontsize=8.5)

        def arrow(x0: float, y0: float, x1: float, y1: float, dashed: bool = False) -> None:
            ax.annotate(
                "", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(
                    arrowstyle="->", lw=1.3, color="#455a64",
                    linestyle=(0, (4, 2)) if dashed else "-",
                ),
            )

        box(0.35, 6.9, "A\nsymmetric input\n(float64)", "#e3f2fd", "#1565c0")
        box(3.30, 6.9, "torch.linalg.eigh\nreads ONE triangle\n(UPLO='L')", "#fff3e0", "#e65100")
        box(6.25, 6.9, "w sorted ascending\nV orthonormal\ncolumns", "#e8f5e9", "#2e7d32")
        box(6.25, 3.7, "V @ diag(w) @ V.T\n(reconstruct)", "#e8f5e9", "#2e7d32")
        box(6.25, 0.6, "A_hat\n(recovered matrix)", "#f3e5f5", "#6a1b9a")
        box(1.10, 3.7, "check per column:\nA @ V[:, i] = w[i] * V[:, i]", "#fffde7", "#f9a825")

        arrow(2.70, 7.68, 3.30, 7.68)   # A -> eigh
        arrow(5.65, 7.68, 6.25, 7.68)   # eigh -> (w, V)
        arrow(7.43, 6.90, 7.43, 5.25)   # (w, V) -> reconstruct
        arrow(7.43, 3.70, 7.43, 2.15)   # reconstruct -> A_hat
        arrow(6.25, 6.20, 3.45, 4.90)   # (w, V) -> per-column check
        arrow(6.25, 1.38, 1.70, 1.15)   # A_hat back to A (the loop closes)
        ax.text(
            3.1, 0.45, "compare: ||A - A_hat||_F at machine precision",
            fontsize=8, color="#6a1b9a",
        )

    def _panel_outcome(self, ax, A: torch.Tensor, w: torch.Tensor, V: torch.Tensor) -> None:
        """Panel (c): the spectrum plus the verification table."""
        ax.set_title("(c) outcome: spectrum + verification table")
        dec = EigenDecomposer(matrix=A)
        residuals = dec.eigenpair_residuals(w, V)
        indices = list(range(w.shape[0]))
        ax.stem(indices, w.tolist(), basefmt=" ")
        for i in indices:
            ax.text(i, w[i].item() + 0.14, f"{w[i].item():.0f}", ha="center",
                    fontsize=10, fontweight="bold")
        ax.set_xticks(indices)
        ax.set_xticklabels([f"i={i}" for i in indices])
        ax.set_xlabel("eigenpair index i")
        ax.set_ylabel("eigenvalue w[i]")
        ax.set_ylim(0.0, 2.0 * float(w.max()) + 1.2)

        lines = [
            f"||V^T V - I||_F        = {EigenDecomposer.orthonormality_residual(V):.1e}",
            f"||A - V diag(w) V^T||_F = "
            f"{float(torch.linalg.norm(A - EigenDecomposer.reconstruct(w, V))):.1e}",
        ]
        for i in indices:
            lines.append(
                f"i={i}: w = {w[i].item():.0f}, ||A v - w v|| = {residuals[i].item():.1e}"
            )
        ax.text(
            0.02, 0.98, "\n".join(lines), transform=ax.transAxes,
            va="top", ha="left", fontsize=8.5, family="monospace",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f5f5f5",
                      edgecolor="#bdbdbd"),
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


def _seeded_symmetric(n: int = 6) -> torch.Tensor:
    """
    A seeded symmetric float64 matrix B + B.T.

    Uses a LOCAL torch.Generator seeded with SEED — the global RNG is
    never touched, so importing this module stays side-effect free.
    """
    generator = torch.Generator().manual_seed(SEED)
    B = torch.randn(n, n, generator=generator, dtype=torch.float64)
    return B + B.T


def _indicative_decompose_ms(n: int = 200, repeats: int = 5) -> Dict[str, float]:
    """
    Median wall-clock milliseconds of eigh vs eig on the SAME symmetric
    matrix — evidence for the card's "eigh is faster and more stable"
    claim. Timings are stochastic, so they are printed as indicative
    and NEVER asserted.
    """
    A = _seeded_symmetric(n)
    out: Dict[str, float] = {}
    for name, fn in (("eigh", torch.linalg.eigh), ("eig", torch.linalg.eig)):
        fn(A)  # warm-up: the first call pays one-time initialization costs
        samples = []
        for _ in range(repeats):
            start = time.perf_counter()
            fn(A)
            samples.append((time.perf_counter() - start) * 1000.0)
        samples.sort()
        out[name] = samples[len(samples) // 2]
    return out


def main() -> None:
    """Run every section and finish with self-checks (a clean exit = pass)."""
    section("SECTION A — HAPPY PATH: eigenpairs of a symmetric matrix")
    A = _seeded_symmetric(6)
    dec = EigenDecomposer(matrix=A)
    w, V = dec.eigenpairs()
    print(f"symmetric input A = B + B^T (seed {SEED}, float64, 6x6)")
    print(f"eigenvalues w (ascending): {[round(v, 6) for v in w.tolist()]}")
    print(f"eigenvector matrix V shape: {tuple(V.shape)} (columns are the eigenvectors)")
    print(f"sorted monotone non-decreasing: {bool((w[1:] >= w[:-1]).all())}")
    print(f"||V^T V - I||_F         = {dec.orthonormality_residual(V):.3e}")
    print(f"||A - V diag(w) V^T||_F = "
          f"{float(torch.linalg.norm(A - EigenDecomposer.reconstruct(w, V))):.3e}")
    print("per-pair ||A v_i - w_i v_i||_2: "
          f"{[f'{r:.1e}' for r in dec.eigenpair_residuals(w, V).tolist()]}")
    print(f"condition number max|w|/min|w| = {dec.condition_number(w):.3f}")
    print(f"input is symmetric: {dec.is_symmetric()}")

    print()
    print("hand-checkable 2x2 example: A = [[2, 1], [1, 2]]")
    A2 = torch.tensor([[2.0, 1.0], [1.0, 2.0]], dtype=torch.float64)
    hand = EigenDecomposer(matrix=A2)
    w2, V2 = hand.eigenpairs()
    print("  by hand: A @ [1,  1] = [3,  3] = 3 * [1,  1]  ->  eigenvalue 3, eigenvector [1,  1]/sqrt(2)")
    print("  by hand: A @ [1, -1] = [1, -1] = 1 * [1, -1]  ->  eigenvalue 1, eigenvector [1, -1]/sqrt(2)")
    print(f"  eigh returns w = {w2.tolist()} (ascending) and the same eigenvectors up to sign")

    print()
    print("matrix power via eigen: A^5 = V diag(w^5) V^T")
    print(f"  w^5 = {(w2 ** 5).tolist()}  (hand: 1^5 = 1, 3^5 = 243)")
    power_err = float(
        torch.linalg.norm(hand.matrix_power(5, w2, V2) - A2 @ A2 @ A2 @ A2 @ A2)
    )
    print(f"  ||eigen route - five explicit matmuls||_F = {power_err:.1e}")

    print()
    print("contrast: torch.linalg.eigvals on a NON-symmetric matrix returns COMPLEX values")
    G = torch.tensor([[0.0, 1.0], [-1.0, 0.0]], dtype=torch.float64)
    ev = EigenDecomposer(matrix=G).general_eigenvalues()
    print(f"  eigvals([[0, 1], [-1, 0]]) = {ev.tolist()}  (a 90-degree rotation: eigenvalues +/- i)")
    H = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float64)
    evh = EigenDecomposer(matrix=H).general_eigenvalues()
    print(f"  eigvals([[1, 2], [3, 4]])  = {evh.tolist()}")
    print("  dtype stays complex even though every imaginary part is 0.0 (verified on this build)")

    print()
    timings = _indicative_decompose_ms()
    for name, ms in timings.items():
        print(f"  {name} on a symmetric 200x200: {ms:.1f} ms median (stochastic — indicative)")
    print("  the card's 'eigh is faster and more stable than eig' is supported above — never asserted")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = EigenDecomposerEdgeCases()
    print(f"[missing value        ] {edges.scenario_missing_value()}")
    print(f"[empty input         ] {edges.scenario_empty_input()}")
    print(f"[wrong type          ] {edges.scenario_wrong_type()}")
    print(f"[extreme value       ] {edges.scenario_extreme_value()}")
    print(f"[symmetrization trap ] {edges.scenario_symmetrization_trap()}")
    print(f"[repeated eigenvalues] {edges.scenario_repeated_eigenvalues()}")
    print(f"[zero matrix         ] {edges.scenario_zero_matrix()}")
    print(f"[1x1 matrix          ] {edges.scenario_one_by_one()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    A_walk, w_walk, V_walk = EigenDecomposerELI5Walkthrough().run()

    section("SECTION D — VISUALIZATION")
    fig_path = EigenDecomposerVisualizer().plot(A_walk, w_walk, V_walk)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # -- happy path: the tolerances stated in the module docstring ----
    assert bool((w[1:] >= w[:-1]).all()), "eigh output must be sorted ascending"
    assert torch.allclose(V.T @ V, torch.eye(6, dtype=torch.float64), rtol=0.0, atol=1e-12), \
        "eigenvector columns must be orthonormal"
    assert torch.allclose(EigenDecomposer.reconstruct(w, V), A, rtol=0.0, atol=1e-12), \
        "V diag(w) V^T must reconstruct A"
    assert dec.eigenpair_residuals(w, V).max().item() < 1e-10, \
        "the defining property A v = lambda v must hold per column"

    # -- the hand-checkable 2x2 ---------------------------------------
    expected_w = torch.tensor([1.0, 3.0], dtype=torch.float64)
    assert torch.allclose(w2, expected_w, rtol=0.0, atol=1e-12), "hand eigenvalues are 1 and 3"
    hand_vectors = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float64) / math.sqrt(2.0)
    # hand_vectors[:, 0] = [1, 1]/sqrt(2) is the lambda=3 eigenvector and
    # hand_vectors[:, 1] = [1, -1]/sqrt(2) the lambda=1 one, so ASCENDING
    # order pairs V's column i with hand_vectors[:, 1 - i] — up to the
    # arbitrary sign eigh may flip.
    for i in (0, 1):
        best = min(
            (V2[:, i] - sign * hand_vectors[:, 1 - i]).abs().max().item()
            for sign in (1.0, -1.0)
        )
        assert best < 1e-12, f"hand eigenvector {i} mismatch (up to sign)"
    one_one = torch.tensor([1.0, 1.0], dtype=torch.float64)
    assert torch.equal(A2 @ one_one, 3.0 * one_one), "the hand arithmetic must be exact"

    # -- matrix power ---------------------------------------------------
    assert torch.allclose(
        hand.matrix_power(5, w2, V2), A2 @ A2 @ A2 @ A2 @ A2, rtol=0.0, atol=1e-12
    ), "eigen route to A^5 must match the explicit matmuls"

    # -- the complex contrast (verified behavior, class only, no text) --
    assert ev.is_complex(), "eigvals must return complex values for real non-symmetric input"
    assert torch.allclose(ev.real, torch.zeros(2, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(
        ev.imag.sort().values, torch.tensor([-1.0, 1.0], dtype=torch.float64), atol=1e-12
    ), "the rotation matrix must yield +/- i"

    # -- edge-case guards (scenarios assert internally; check the lines) --
    assert "TypeError" in edges.scenario_wrong_type(), "wrong-type guard failed"
    assert "caught ValueError" in edges.scenario_empty_input(), "empty-input guard failed"
    assert "caught ValueError" in edges.scenario_missing_value(), "non-finite guard failed"
    assert "degrees" in edges.scenario_extreme_value(), "extreme-value demo must report the rotation"
    assert "BITWISE" in edges.scenario_symmetrization_trap(), "trap demo must report the bitwise fact"

    # -- the trap, asserted directly on raw torch (verified behavior) --
    generator = torch.Generator().manual_seed(SEED)
    B = torch.randn(4, 4, generator=generator, dtype=torch.float64)
    A_bad = B + B.T
    A_bad[0, 1] += 5.0
    A_bad[2, 3] += 3.0
    assert torch.equal(
        torch.linalg.eigh(A_bad)[0], torch.linalg.eigh(A_bad.tril())[0]
    ), "eigh must read only the lower triangle (verified on this build)"

    # -- degenerate spectra ---------------------------------------------
    w_eye, V_eye = torch.linalg.eigh(torch.eye(4, dtype=torch.float64))
    assert bool(torch.equal(w_eye, torch.ones(4, dtype=torch.float64))), "identity: exactly 1s"
    assert EigenDecomposer.orthonormality_residual(V_eye) < 1e-12, "identity: V orthonormal"
    w_zero = torch.linalg.eigh(torch.zeros(3, 3, dtype=torch.float64))[0]
    assert bool(torch.equal(w_zero, torch.zeros(3, dtype=torch.float64))), "zero: exactly 0s"
    w_one = torch.linalg.eigh(torch.tensor([[5.0]], dtype=torch.float64))[0]
    assert w_one.item() == 5.0, "1x1 [[5.]] must give exactly 5.0"

    # -- the figure ------------------------------------------------------
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing or empty"
    print("ALL SELF-CHECKS PASSED — card 41 verified")


if __name__ == "__main__":
    main()
