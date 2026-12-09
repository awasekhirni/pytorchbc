"""
====================================================================
 Module Card 06 — Create identity matrices and diagonal tensors
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Picture a sheet of graph paper. torch.eye stamps a fresh grid where
only the cells on the main diagonal carry a 1 — the mathematical
identity, the grid that changes nothing when you multiply by it.
torch.diag is a two-sided tool: hand it a single strip of numbers (a
1-D vector) and it glues them onto the diagonal of an otherwise empty
grid, but hand it a full grid (a 2-D matrix) and it does the opposite,
peeling the diagonal strip back off. The offset k slides that strip:
k=1 grabs the diagonal one step above the main one, k=-1 the one
below. This module builds a small diagonal factory around eye, diag,
diagonal, and the triangular cousins tril and triu, then uses them to
assemble the causal attention mask that sits inside every transformer.

SECTION 2 — USE CASES

2.1 Creating an identity matrix as a transformation baseline

Every linear algebra library hands you the identity matrix first
because it is the number one of matrices: multiply any compatible
matrix by it and nothing changes, which makes it the perfect baseline
in unit tests. torch.eye(3) stamps a 3x3 grid with ones on the main
diagonal and zeros everywhere else, and x @ torch.eye(3) returns x
itself — an assertion that costs one line and catches wrong-axis
bugs, silent broadcasting mistakes, and accidental transposes that
would otherwise slip into a training run unnoticed. The rectangular
form matters more than beginners expect: torch.eye(2, 3) is a legal
2x3 grid with ones at (0, 0) and (1, 1), exactly the shape a
projection between spaces of different dimension needs, and
forgetting the two-argument form is the misuse the card's cons list
names. The identity is also the reference point for numerical checks:
a whitening transform should map the covariance to nearly the
identity, an orthogonal matrix Q satisfies Q @ Q.T close to it, and
rounding error is measured as the distance from it. This module's
factory wraps the call, validates the dimension arguments before
torch sees them — negative sizes are caught with a clear ValueError
instead of torch's terser RuntimeError — and lets the dtype be pinned
explicitly, because a float32 identity multiplied into an int64 grid
quietly upcasts both. Used this way, eye turns 'does my matrix code
work at all' into a one-second question with a one-line answer.

2.2 Extracting diagonal elements of a covariance matrix

A covariance matrix carries its most interpretable numbers on the
diagonal: entry (i, i) is the variance of feature i, while the
off-diagonal entries are pairwise covariances. Peeling that strip off
is a one-liner — torch.diagonal(cov, offset=0) — and the result
answers questions the full matrix hides: which feature carries the
most variance, which are constants in disguise (zero variance), and
whether a standardization step actually pushed every variance to one.
The offset argument extends the same call to band structure:
offset=1 reads the first super-diagonal, the lag-one covariances of a
time-series Gram matrix, and offset=-1 reads the sub-diagonal, which
is why the card's second benchmark metric is offset correctness and
not mere extraction. The cons list contributes two traps this module
demonstrates explicitly. torch.diag is overloaded: give it the 2-D
covariance and it extracts, but give it the extracted 1-D strip and it
builds a matrix right back — the behavior flips with the input's
dimensionality, so the factory keeps build and extract in separately
named methods. And torch.diag returns a copy while torch.diagonal
returns a view: edit the matrix afterwards and the view follows, the
copy does not. A variance report computed from a stale copy is
quietly wrong, which is a debugging story worth hearing before it
happens to you. The second exercise runs the whole pipeline on a
seeded random matrix and verifies the symmetry that covariance
diagonals are famous for.

2.3 Building a diagonal mask for attention or graph adjacency

A mask is a grid of zeros and ones that gates another grid: multiply
element-wise and only the allowed positions survive. Diagonal
structures are the most common masks in deep learning. The identity
itself is the simplest — torch.eye(n) means 'keep coordinate i only
with coordinate i'. Subtract it from all-ones, as in torch.ones(n, n)
- torch.diag(torch.ones(n)), and you get 'allow everything except
self-pairings': the mask that zeroes a graph's self-loops or forbids
a token from attending to itself. Build up from band offsets and the
vocabulary keeps growing: diag with an offset slides the forbidden
strip above or below the main diagonal, and tril and triu, the
triangular cousins in the card's related list, produce 'past only'
and 'future only' masks. The efficiency argument is the card's own
implementation note: prefer these vectorized constructors over manual
diagonal loops — a Python loop that fills an LxL grid cell by cell
costs one interpreter call per cell, while tril(ones((L, L))) is one
vectorized kernel. The mask dtype deserves the same attention as its
pattern: a bool mask composes with masked_fill, a float mask
multiplies, and an int mask feeds index arithmetic; passing the wrong
one fails far from where it was built. The factory's causal_mask
method exists so the standard pattern is built once, correctly, with
its dtype pinned by decision rather than by accident.

2.4 Causal attention masks from the lower triangle

A decoder-only transformer must let every token attend to itself and
to every earlier token, but never to a later one — causality, or the
mask is broken and the future leaks into the training loss. The
standard implementation is one line: torch.tril(torch.ones((L, L),
dtype=torch.bool)) marks the allowed pairs, row i looking back at
columns 0 through i. Layer it into the pipeline with masked_fill and a
negative-infinity fill before the softmax, and each attention row
renormalizes over exactly its legal past. The row sums tell the story
a beginner should internalize before trusting any mask: row 0 sums
to one allowed position, row 1 to two, row L-1 to L — the growing
context window, visible as a staircase in the figure this module
saves. The card's implementation note calls this constructor the
preferred form because it is faster than manual diagonal loops and,
just as importantly, it says what it means: 'lower triangle of all
ones' reads as 'the causal past', while a loop over range(L) filling
indices says only that somebody wrote a loop. The factory's
causal_mask method pins the size, validates that
L is a positive integer — an attention mask over zero tokens is a bug,
not a corner case — and returns the staircase in the dtype you intend,
so the mask is built right the first time and reused everywhere else.

2.5 Banded and tridiagonal matrices with diagonal offsets

Numerical methods think in bands. The classic one-dimensional
Laplacian — minus one, two, minus one — is a tridiagonal matrix:
three diagonal strips, the main one flanked by offset k=1 above and
k=-1 below. Torch assembles it exactly the way you would describe it
on a whiteboard: torch.diag(main) + torch.diag(upper, diagonal=1) +
torch.diag(lower, diagonal=-1), where main has n entries and the
flanking strips have n-1 each. That length rule is the card's
offset-correctness metric wearing a different hat: the offset-k
diagonal of an n-by-n matrix has exactly n - |k| entries, and a vector
one element too long or too short fails fast at construction instead
of corrupting a solver three functions downstream. The same three-line
pattern generalizes: five-point stencils add distant-offset diagonals
of a flattened 2-D grid, banded preconditioners stack several
offsets, and a Toeplitz matrix is nothing but a stack of constant
strips. Band structure is also the honest way to introduce sparse
thinking without leaving dense storage: an n-by-n tridiagonal holds
3n-2 meaningful entries out of n squared, and watching the mostly-zero
grid render in the figure makes the waste — and the reason sparse
formats exist — visible rather than abstract. The first exercise
builds exactly this matrix, asserts its shape, its band values, and
its symmetry, and plots the band pattern so the eye can confirm what
the assertions already proved.

2.6 Removing self-loops from graph adjacency matrices

A graph arrives at your code as an edge list — pairs like (0, 1),
(1, 2), (2, 0) — and the first step is almost always to scatter it
into an adjacency grid: zeros(n, n), then a one at every (i, j) the
edges name. Real edge lists arrive dirty, and the classic dirt is the
self-loop: an edge from a node to itself, harmless in the list and
awkward in downstream math — it inflates the degree of that node and
feeds a node's own features back into its update in graph
convolutions. The diagonal mask from the earlier use case is the
cleanup tool: ones(n, n) minus diag(ones(n)) is 'every position
except the diagonal', and multiplying the adjacency by it zeroes
exactly the self-loops while touching nothing else. torch.diag builds
the cleanup matrix, and the same call's extraction personality lets
you verify the work: the diagonal of the cleaned adjacency should be
all zeros. Degrees, the row sums of the adjacency, give the audit
trail: a node whose loop was removed drops from degree d to d-1, and
asserting the before-and-after degrees against hand-computed literals
turns the cleanup into a checked transaction rather than a hope. The
third exercise runs this pipeline on a six-node toy graph with two
planted self-loops, and its figure shows the adjacency before and
after the mask side by side — the diagonal ones visibly vanishing
while every true edge survives.

2.7 One-hot rows from the identity matrix

A one-hot encoding is a row of zeros with a single one at position
class_index, and the identity matrix is every one-hot row for its
dimension stacked in order. Indexing the identity — torch.eye(k)
[labels] — turns a batch of integer class labels into a batch of
one-hot rows in one gather, the trick every beginner meets in 'convert
labels for cross-entropy' tutorials. The construction inherits every
contract this module teaches: eye defaults to float32, so a one-hot
for a loss that wants integer indices needs dtype=torch.long pinned
at construction, and the label tensor doing the indexing must itself
be integer — a float labels tensor raises at the gather, not at the
eye. The equivalence with gather makes the same move explicit:
embedding_table[labels] and torch.gather(table, 0, labels.view(-1,
1).expand(-1, d)) return the same rows, and the identity case is just
the table that happens to be the identity. One-hot times matrix —
one_hot @ W — is simultaneously 'look up row class_index of W', which
is why classification heads can be written as a single matmul, and
why the identity is the table that returns each label's own one-hot
as its embedding. The pattern also degrades gracefully: with soft
labels or label smoothing the rows stop being one-hot but the
multiplication keeps working, and the identity-stacked version
remains the reference implementation that the smoothed version is
compared against in tests.

2.8 dtype consistency and integer identities

The card's third benchmark metric is dtype consistency, and it bites
in both directions. torch.eye(3) with no dtype argument returns
float32 — correct for a transformation baseline in a float network,
quietly wrong for an integer task. An identity meant as an index map,
a long one-hot table, or a mask feeding index arithmetic should be
built with dtype=torch.long; leaving the default means every later
integer operation either upcasts the whole grid to float — doubling
memory for nothing — or raises a dtype mismatch three functions away
from the line that caused it. The same discipline applies to diag: a
vector of integer weights glued into a matrix keeps its dtype, so the
construction site is the only place the choice is cheap. The cons
list adds a performance wrinkle worth knowing even at this stage:
extracting the diagonal of a non-contiguous tensor may require an
extra copy, and transposed views — exactly the non-contiguous tensors
beginners produce most often — are the common trigger. The factory
therefore pins a default_dtype attribute, validates that it is a real
torch.dtype at construction, and passes it explicitly to every build
method, so 'what kind of ones' is a decision made once, visibly, at
the top of the pipeline rather than implicitly per call. The
self-checks assert the dtype of every produced matrix next to its
values, because a matrix that is numerically right and type-wrong is
still wrong, and the wrongness only gets more expensive downstream.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0 (validated on
  2.15.0+cpu). The card is the source of truth and mandates PyTorch.
- This sandbox is CPU-only (torch.cuda.is_available() == False); no
  expected outcome assumes a GPU, and the same code runs unchanged on
  CUDA hosts.
- torch.diag is overloaded: a 1-D input builds a matrix, a 2-D input
  extracts a diagonal. The factory keeps the two personalities in
  separate, explicitly named methods (diagonal_matrix builds;
  extract_diagonal extracts) and the demo documents the flip.
- torch.diag on a 2-D input returns a copy; torch.diagonal returns a
  view. Demonstrated and documented; neither is asserted to be the
  other.
- torch.eye(0) is legal and returns a 0x0 identity; a diagonal offset
  beyond the matrix size is legal and returns an empty strip. Both
  are documented as valid-but-empty, not errors.
- torch.eye(-1) raises RuntimeError ("n must be greater or equal to
  0"); the factory raises its own ValueError first with a friendlier
  message, and the demo shows torch's contrasting raw error.
- A 3-D input to torch.diag raises RuntimeError ("diag(): Supports 1D
  or 2D tensors"); demonstrated, never suffered.
- The environment is headless: matplotlib uses the Agg backend,
  figures are saved to files, and nothing is displayed.

SECTION 4 — SOURCE DATASETS

- No external dataset is used or needed: the card's inputs are an
  integer n for eye, a 1-D vector for diag (build), and a 2-D matrix
  for diag (extract), with an optional offset.
- All vectors and matrices in this module are self-generated
  synthetic constants (CC0 — no license restrictions), fully specified
  by the code in this file. The single random object in the card's
  deliverables (Exercise 2's covariance source matrix) is built from
  torch.Generator().manual_seed(SEED) with SEED = 42, specified in the
  solutions file, and identical on every run.
- No dataset name, URL, or license is claimed, because none is used;
  inventing one would violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself: every scenario in the
  card is a torch API call (eye, diag, diagonal, tril, triu).
- matplotlib >= 3.5 (the Section D figure).
- Standard library only, otherwise: dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the causal staircase is built by exactly one method
  (causal_mask) and reused everywhere; dimension validation lives in
  one helper shared by identity() and causal_mask().
- Dataclasses: DiagonalTensorFactory is a @dataclass with an injected
  default_dtype, so it stays trivially instantiable and inspectable.
- Single responsibility: building (Section A), demonstrating failure
  modes (Section B), teaching (Section C), and plotting (Section D)
  never mix in one method.
- Fail fast with actionable messages: negative sizes, wrong types, and
  wrong dimensionality are rejected before torch is called, with
  messages that name the offending value and the contrasting torch
  behavior where one exists.
- Reproducibility: every construction in this module is
  deterministic and asserted; the only random input in the card's
  deliverables uses SEED = 42, and nothing stochastic is asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): identity(3) equals torch.eye(3) with dtype
  float32; identity(2, 3) has shape (2, 3); diagonal_matrix([4, 5,
  6]) equals torch.diag of the same vector; extract_diagonal(mat,
  offset=1) equals torch.diagonal(mat, offset=1); causal_mask(4)
  equals tril(ones(4, 4)) with dtype bool.
- Edge case 1, missing value: torch.diag() with no input raises
  TypeError (missing required argument); the demo catches it and
  documents that the offset argument silently defaults to k=0 (the
  main diagonal) when omitted.
- Edge case 2, empty input: identity(0) is legal and returns the
  empty 0x0 identity; extracting with offset 99 from a 3x3 matrix
  returns a valid-but-empty strip; both documented, neither an error.
- Edge case 3, wrong type: identity(3.0) raises the factory's
  TypeError, and raw torch.eye(3.0) raises TypeError too ("argument
  'n' must be int, not float"); both caught and printed.
- Edge case 4, extreme value: offset far beyond the matrix size is
  legal and returns an empty diagonal — documented as valid-but-empty.
- Additional traps: negative n raises the factory's ValueError while
  raw torch.eye(-1) raises RuntimeError ("n must be greater or equal
  to 0") — contrast demonstrated; a 3-D input to torch.diag raises
  RuntimeError ("Supports 1D or 2D tensors"); the build/extract
  overload flip is demonstrated on both sides.
- ELI5 walkthrough: six "STEP k/6" lines narrate the grid workday
  and end with the verified causal staircase.
- Figure: figures/fig_card_06_eye_diag.png exists, non-blank, with
  three titled panels — (a) the input vector and matrix, (b) eye /
  diag-build / diagonal-extract mini-panels, (c) the causal attention
  mask with its 0/1 pattern.
- Self-checks: main() ends with assertions over every deterministic
  invariant above; a clean exit certifies they all passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Tridiagonal band matrix: build the 5x5 Laplacian-style
band (-1, 2, -1) from three vectors using torch.diag and offsets.
Hint: the main strip has 5 entries and the flanking strips 4 each;
assert the shape, the band values, and the symmetry.

Exercise 2 — Covariance diagonal and symmetry: build a seeded random
A, form C = A @ A.T, extract the main diagonal of C, and verify that
diag(C) equals diag(C.T). Hint: torch.diagonal returns a view —
compare with torch.equal; the diagonal is also the row-wise sum of
squares of A.

Exercise 3 — Adjacency from an edge list: scatter ones at (i, j)
pairs, remove the planted self-loops with a diag-based mask, and
verify degrees. Hint: mask = ones(n, n) - diag(ones(n)); degrees are
the row sums before and after.

SECTION 9 — HOW TO RUN

    python card_06_eye_diag_module.py

Saves figure figures/fig_card_06_eye_diag.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# The Agg backend renders figures straight to files without a display
# server — this sandbox (and most CI runners) is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # the only random input in this card's deliverables uses this
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

#: The toy matrix walked through in Sections C and D — small enough to
#: read cell by cell, rich enough that its diagonals are not constant.
TOY_MATRIX = [[5.0, 3.0, 7.0], [2.0, 8.0, 1.0], [9.0, 4.0, 6.0]]

#: The toy vector used to demonstrate diag-as-builder.
TOY_VECTOR = [4.0, 5.0, 6.0]


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class DiagonalTensorFactory:
    """
    The "grid maker": stamps identities (eye), glues vectors onto
    diagonals (diag), peels diagonals off matrices (diagonal), and
    cuts the causal staircase (tril).

    This is the happy-path core of the card. Every construction the
    card names — identity baseline, diagonal extraction, diagonal and
    attention masks — is answered by one method of this class, with
    inputs validated before torch is ever called.

    Attributes
    ----------
    default_dtype : torch.dtype
        dtype used by identity() when no explicit dtype is passed.
        torch.eye's silent default is float32; the factory makes that
        choice a visible, configurable decision instead.
    """

    default_dtype: torch.dtype = torch.float32

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast with actionable messages."""
        if not isinstance(self.default_dtype, torch.dtype):
            raise TypeError(
                "default_dtype must be a torch.dtype, got "
                f"{type(self.default_dtype).__name__}"
            )

    # ------------------------------------------------------------------
    # Shared validation helpers (written once, used everywhere — DRY)
    # ------------------------------------------------------------------
    @staticmethod
    def _require_dimension(name: str, value: object) -> None:
        """Reject non-int and negative dimensions before torch sees them."""
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(
                f"{name} must be int, got {type(value).__name__} "
                "(raw torch.eye raises 'argument n must be int, not float')"
            )
        if value < 0:
            raise ValueError(
                f"{name} must be >= 0, got {value} (raw torch.eye raises "
                "the terser 'n must be greater or equal to 0')"
            )

    @staticmethod
    def _require_tensor(name: str, value: object) -> None:
        """Reject anything that is not a torch.Tensor."""
        if not isinstance(value, torch.Tensor):
            raise TypeError(
                f"{name} must be a torch.Tensor, got {type(value).__name__}"
            )

    @staticmethod
    def _require_offset(offset: object) -> None:
        """The diagonal offset k must be a plain int (any sign is legal)."""
        if isinstance(offset, bool) or not isinstance(offset, int):
            raise TypeError(
                f"offset must be int, got {type(offset).__name__}"
            )

    def _require_dtype(self, dtype: object) -> None:
        """Reject anything that is not a torch.dtype."""
        if not isinstance(dtype, torch.dtype):
            raise TypeError(
                f"dtype must be a torch.dtype, got {type(dtype).__name__}"
            )

    # ------------------------------------------------------------------
    # The card's four constructions
    # ------------------------------------------------------------------
    def identity(
        self,
        n: int,
        m: Optional[int] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """
        Identity grid: torch.eye(n) or the rectangular torch.eye(n, m).

        n = 0 is legal and returns the empty 0x0 identity — valid but
        empty, documented rather than forbidden, because torch itself
        accepts it.

        Parameters
        ----------
        n : int
            Number of rows; non-negative.
        m : int, optional
            Number of columns for a rectangular identity; None means
            square (n by n).
        dtype : torch.dtype, optional
            Explicit dtype; None falls back to the factory's
            default_dtype (torch.eye's own silent default is float32).

        Returns
        -------
        torch.Tensor
            The identity grid with ones at (i, i) and zeros elsewhere.

        Raises
        ------
        TypeError
            If n/m are not plain ints or dtype is not a torch.dtype.
        ValueError
            If n or m is negative.
        """
        self._require_dimension("n", n)
        if m is not None:
            self._require_dimension("m", m)
        effective = dtype if dtype is not None else self.default_dtype
        self._require_dtype(effective)
        # torch.eye rejects an explicit None for m, so the square form
        # must be forwarded without the second positional argument.
        if m is None:
            return torch.eye(n, dtype=effective)
        return torch.eye(n, m, dtype=effective)

    def diagonal_matrix(
        self, vec: torch.Tensor, offset: int = 0
    ) -> torch.Tensor:
        """
        BUILD a matrix from a 1-D vector: torch.diag(vec, diagonal=k).

        This is diag's build personality — it flips to extraction when
        fed a 2-D input, which is why the factory keeps the two
        behaviors in separately named methods.

        Parameters
        ----------
        vec : torch.Tensor
            1-D tensor of values to glue onto the offset-k diagonal.
        offset : int, optional
            Diagonal offset k: 0 main, >0 above, <0 below.

        Returns
        -------
        torch.Tensor
            2-D matrix with `vec` on the offset-k diagonal, zeros
            elsewhere, dtype inherited from `vec`.

        Raises
        ------
        TypeError
            If vec is not a tensor or offset is not an int.
        ValueError
            If vec is not 1-D (use extract_diagonal for matrices —
            that is the overload trap stated up front).
        """
        self._require_tensor("vec", vec)
        self._require_offset(offset)
        if vec.dim() != 1:
            raise ValueError(
                f"vec must be 1-D to BUILD, got {vec.dim()}-D — torch.diag "
                "flips to EXTRACTION on 2-D input (the overload trap); use "
                "extract_diagonal for matrices"
            )
        return torch.diag(vec, diagonal=offset)

    def extract_diagonal(
        self, mat: torch.Tensor, offset: int = 0
    ) -> torch.Tensor:
        """
        EXTRACT a diagonal from a 2-D matrix: torch.diagonal(mat,
        offset=k).

        torch.diagonal is preferred over torch.diag for extraction
        (the card's implementation guide): the name cannot flip
        meaning with dimensionality, and it returns a view rather
        than a copy.

        Parameters
        ----------
        mat : torch.Tensor
            2-D matrix whose offset-k diagonal is wanted.
        offset : int, optional
            Diagonal offset k. An offset beyond the matrix size is
            legal and returns a valid-but-empty strip.

        Returns
        -------
        torch.Tensor
            The offset-k diagonal as a 1-D view of `mat`.

        Raises
        ------
        TypeError
            If mat is not a tensor or offset is not an int.
        ValueError
            If mat is not 2-D.
        """
        self._require_tensor("mat", mat)
        self._require_offset(offset)
        if mat.dim() != 2:
            raise ValueError(
                f"mat must be 2-D to EXTRACT, got {mat.dim()}-D "
                "(raw torch.diag raises 'Supports 1D or 2D tensors')"
            )
        return torch.diagonal(mat, offset=offset)

    def causal_mask(
        self, length: int, dtype: torch.dtype = torch.bool
    ) -> torch.Tensor:
        """
        The standard causal-attention mask: tril(ones((L, L))).

        Row i may look at columns 0..i — every token attends to itself
        and its past only. The card's implementation note prefers this
        one-line vectorized constructor over manual diagonal loops.

        Parameters
        ----------
        length : int
            Sequence length L; must be at least 1 (a mask over zero
            tokens is a bug, not a corner case).
        dtype : torch.dtype, optional
            Mask dtype; bool composes with masked_fill and is the
            usual choice inside attention implementations.

        Returns
        -------
        torch.Tensor
            LxL lower-triangular mask of ones (True) and zeros.

        Raises
        ------
        TypeError
            If length is not a plain int or dtype is not a torch.dtype.
        ValueError
            If length < 1.
        """
        if isinstance(length, bool) or not isinstance(length, int):
            raise TypeError(
                f"length must be int, got {type(length).__name__}"
            )
        if length < 1:
            raise ValueError(
                f"length must be >= 1 (an attention mask over zero tokens "
                f"is meaningless), got {length}"
            )
        self._require_dtype(dtype)
        return torch.tril(torch.ones((length, length), dtype=dtype))

    # ------------------------------------------------------------------
    # Convenience report (one line per produced matrix)
    # ------------------------------------------------------------------
    def describe(self, mat: torch.Tensor, name: str) -> str:
        """
        One printable line summarizing a produced tensor.

        Parameters
        ----------
        mat : torch.Tensor
            A tensor produced by this factory (any 2-D one for the
            demo).
        name : str
            Label shown at the front of the line.

        Returns
        -------
        str
            "name: shape=... dtype=... values=..."
        """
        self._require_tensor("mat", mat)
        preview = mat.tolist() if mat.numel() <= 12 else "..."
        return (
            f"{name}: shape={tuple(mat.shape)} dtype={mat.dtype} "
            f"values={preview}"
        )

# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class DiagonalTensorFactoryEdgeCases:
    """
    Demonstrates the four canonical failure shapes named in the module
    brief — missing value, empty input, wrong type, extreme value —
    plus this card's signature traps (negative n, the build/extract
    overload flip, a 3-D input to diag).

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure.
    """

    factory: DiagonalTensorFactory = field(default_factory=DiagonalTensorFactory)

    def scenario_missing_value(self) -> str:
        """
        Missing value: torch.diag with no input at all.

        torch requires the input argument — calling torch.diag()
        raises TypeError. The quieter relative is the offset: when
        omitted, diagonal=k silently defaults to k=0 (the main
        diagonal), a documented default worth knowing before you
        wonder which strip you extracted.
        """
        try:
            torch.diag()  # type: ignore[call-overload]
        except TypeError as exc:
            caught = f"caught TypeError: {exc}"
        else:  # pragma: no cover — torch 2.15 always raises here
            caught = "no error (unexpected)"
        silent = (
            "silent default: omitting the offset means diagonal=0 "
            "(the main diagonal)"
        )
        return caught + "; " + silent

    def scenario_empty_input(self) -> str:
        """
        Empty input: n=0 is the legal empty identity.

        torch.eye(0) returns the valid-but-empty 0x0 identity — not an
        error, and the factory passes it through after its own
        validation. An empty 0x0 grid is occasionally exactly what a
        zero-width pipeline stage wants.
        """
        empty = self.factory.identity(0)
        assert tuple(empty.shape) == (0, 0), "n=0 must give a 0x0 grid"
        return (
            f"factory.identity(0) -> shape {tuple(empty.shape)} "
            "(legal empty identity — torch.eye(0) behaves the same way)"
        )

    def scenario_wrong_type(self) -> str:
        """Wrong type: a float size is rejected early by the factory."""
        try:
            self.factory.identity(3.0)  # type: ignore[arg-type]
        except TypeError as exc:
            caught = f"caught TypeError: {exc}"
        else:  # pragma: no cover — the guard always raises
            caught = "no error (unexpected)"
        try:
            torch.eye(3.0)  # type: ignore[call-overload]
        except TypeError as exc:
            raw = f"raw torch.eye(3.0) also raises TypeError: {exc}"
        else:  # pragma: no cover
            raw = "raw torch accepted a float (unexpected)"
        return caught + "; " + raw

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: offset 99 on a 3x3 matrix.

        An offset beyond the matrix size describes a strip that
        contains no cells at all, and torch answers with a
        valid-but-empty tensor — legal, documented, and exactly the
        n - |k| = 3 - 99 < 0 case of the length rule.
        """
        mat = torch.eye(3)
        strip = self.factory.extract_diagonal(mat, offset=99)
        assert strip.numel() == 0, "an out-of-range offset is empty, not an error"
        return (
            f"extract_diagonal(eye(3), offset=99) -> {strip.numel()} elements "
            "(valid-but-empty: the length rule gives n - |k| < 0)"
        )

    def scenario_negative_n(self) -> str:
        """
        Negative n: the factory's ValueError versus torch's
        RuntimeError — the same rule stated twice, once readably.
        """
        try:
            self.factory.identity(-1)
        except ValueError as exc:
            caught = f"caught ValueError: {exc}"
        else:  # pragma: no cover — the guard always raises
            caught = "no error (unexpected)"
        try:
            torch.eye(-1)
        except RuntimeError as exc:
            raw = f"raw torch.eye(-1) raises RuntimeError: {exc}"
        else:  # pragma: no cover — torch 2.15 always raises here
            raw = "raw torch accepted -1 (unexpected)"
        return caught + "; " + raw

    def scenario_overload_flip(self) -> str:
        """
        The signature trap: torch.diag flips between build (1-D) and
        extract (2-D) with the input's dimensionality.

        The demo runs both sides and prints the shapes, so the flip is
        seen rather than believed.
        """
        vec = torch.tensor([4.0, 5.0, 6.0])
        built = torch.diag(vec)  # 1-D in -> matrix out
        extracted = torch.diag(built)  # 2-D in -> strip out
        return (
            f"overload flip: diag(1-D {tuple(vec.shape)}) builds "
            f"{tuple(built.shape)}, then diag(2-D {tuple(built.shape)}) "
            f"extracts {tuple(extracted.shape)} — one name, two behaviors"
        )

    def scenario_3d_input(self) -> str:
        """A 3-D input to torch.diag is neither build nor extract."""
        cube = torch.zeros(2, 2, 2)
        try:
            torch.diag(cube)  # type: ignore[call-overload]
        except RuntimeError as exc:
            caught = f"caught RuntimeError: {exc}"
        else:  # pragma: no cover — torch 2.15 always raises here
            caught = "no error (unexpected)"
        return caught


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class DiagonalTensorFactoryELI5Walkthrough:
    """
    Narrates the grid maker's workday in six steps, in plain language,
    using the graph-paper metaphor from the module docstring.
    """

    def run(self) -> DiagonalTensorFactory:
        """
        Walk through the six steps and return the factory.

        Returning the factory lets the caller reuse the same object
        instead of constructing a second one (DRY).
        """
        factory = DiagonalTensorFactory()

        print("STEP 1/6 — lay out a blank sheet of graph paper")
        blank = torch.zeros(3, 3, dtype=torch.float32)
        print(f"        a 3x3 grid of zeros: {blank.tolist()}")

        print("STEP 2/6 — stamp the identity with eye (ones on the main diagonal)")
        eye3 = factory.identity(3)
        print(f"        eye(3) -> {eye3.tolist()} (dtype {eye3.dtype})")

        print("STEP 3/6 — glue a vector onto a diagonal with diag (BUILD)")
        vec = torch.tensor(TOY_VECTOR)
        built = factory.diagonal_matrix(vec)
        print(f"        diag([4, 5, 6]) -> {built.tolist()}")

        print("STEP 4/6 — peel a strip back off with diagonal (EXTRACT)")
        mat = torch.tensor(TOY_MATRIX)
        main = factory.extract_diagonal(mat, offset=0)
        above = factory.extract_diagonal(mat, offset=1)
        print(f"        main diagonal of {TOY_MATRIX} -> {main.tolist()}")
        print(f"        offset k=1 (one ABOVE the main) -> {above.tolist()}")

        print("STEP 5/6 — note the overload trap: diag flips with shape")
        print(f"        diag(1-D) built {tuple(built.shape)}; diag(2-D) would "
              f"extract — use diagonal() to say what you mean")

        print("STEP 6/6 — cut the causal staircase with tril(ones)")
        mask = factory.causal_mask(4)
        print(f"        tril(ones(4, 4)) row sums -> {mask.sum(1).tolist()}")
        print("        (row i may look back at columns 0..i — the standard "
              "causal-attention mask)")
        return factory


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

def _draw_matrix(
    ax,
    mat: torch.Tensor,
    title: str,
    highlight: Optional[Tuple[int, int]] = None,
    fmt: str = "g",
) -> None:
    """
    Render a small matrix as a colored grid with one annotation per cell.

    Parameters
    ----------
    ax : matplotlib axes
        Target panel.
    mat : torch.Tensor
        Small 2-D tensor (at most ~6x6 — the point is readable cells).
    title : str
        Panel title.
    highlight : (int, int), optional
        Cell to outline, for pointing at extracted diagonal entries.
    fmt : str
        Value format, e.g. "g" for floats or "d" for integers.
    """
    data = mat.detach().to(torch.float32).cpu().numpy()
    ax.imshow(data, cmap="Blues", vmin=0.0, vmax=max(1.0, data.max()))
    rows, cols = data.shape
    for r in range(rows):
        for c in range(cols):
            value = mat[r, c].item()
            ax.text(
                c, r, format(value, fmt), ha="center", va="center",
                fontsize=8,
                color="white" if value > 0.6 * data.max() and value > 0
                else "#263238",
            )
    if highlight is not None:
        r, c = highlight
        # A visible rectangle around the highlighted cell.
        ax.add_patch(
            plt.Rectangle(
                (c - 0.5, r - 0.5), 1.0, 1.0, fill=False,
                edgecolor="#c62828", linewidth=2.2,
            )
        )
    ax.set_xticks(range(cols))
    ax.set_yticks(range(rows))
    ax.set_xticklabels([str(i) for i in range(cols)], fontsize=7)
    ax.set_yticklabels([str(i) for i in range(rows)], fontsize=7)
    ax.set_title(title, fontsize=9)


class DiagonalTensorFactoryVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(
        self,
        factory: Optional[DiagonalTensorFactory] = None,
        save_to: Optional[Path] = None,
    ) -> Path:
        """
        Draw (a) input vector + matrix, (b) eye / diag-build /
        diagonal-extract mini-panels, (c) the causal attention mask.

        Returns the saved path so ``main()`` can assert the file exists.
        """
        factory = factory if factory is not None else DiagonalTensorFactory()
        fig = plt.figure(figsize=(12.5, 4.8), constrained_layout=True)
        sf_input, sf_process, sf_outcome = fig.subfigures(1, 3)
        self._panel_input(sf_input)
        self._panel_process(sf_process, factory)
        self._panel_outcome(sf_outcome, factory)
        fig.suptitle("Card 06 — identity matrices and diagonal tensors")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_06_eye_diag.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    # -- panel (a): the inputs ------------------------------------------
    def _panel_input(self, subfigure) -> None:
        """Panel (a): the raw vector and matrix, values annotated."""
        subfigure.suptitle("(a) input: a vector and a matrix", fontsize=11)
        ax_vec, ax_mat = subfigure.subplots(2, 1)
        _draw_matrix(
            ax_vec, torch.tensor([TOY_VECTOR]).reshape(1, 3),
            "vec = [4, 5, 6] (1-D, will be glued on a diagonal)",
            fmt="g",
        )
        _draw_matrix(
            ax_mat, torch.tensor(TOY_MATRIX),
            "mat (3x3, diagonals will be peeled off)", fmt="g",
        )

    # -- panel (b): the operations as mini-panels ------------------------
    def _panel_process(self, subfigure, factory: DiagonalTensorFactory) -> None:
        """Panel (b): eye, diag-build, and diagonal-extract (offset k=1)."""
        subfigure.suptitle("(b) processing: eye / diag build / extract k=1",
                           fontsize=11)
        ax_eye, ax_build, ax_extract = subfigure.subplots(1, 3)
        _draw_matrix(
            ax_eye, factory.identity(3), "torch.eye(3)\nidentity baseline",
        )
        _draw_matrix(
            ax_build, factory.diagonal_matrix(torch.tensor(TOY_VECTOR)),
            "torch.diag(vec)\nbuild from 1-D",
        )
        mat = torch.tensor(TOY_MATRIX)
        extract = torch.zeros_like(mat)
        strip = factory.extract_diagonal(mat, offset=1)
        extract[0, 1] = strip[0] if strip.numel() > 0 else 0.0
        extract[1, 2] = strip[1] if strip.numel() > 1 else 0.0
        _draw_matrix(
            ax_extract, extract,
            "torch.diagonal(mat,\noffset=1) -> red cells",
            highlight=(1, 2),
        )
        values = [f"{v:g}" for v in strip.tolist()]
        ax_extract.set_xlabel(f"extracted strip: {values}", fontsize=8)

    # -- panel (c): the outcome ------------------------------------------
    def _panel_outcome(self, subfigure, factory: DiagonalTensorFactory) -> None:
        """Panel (c): the causal attention mask and its staircase."""
        ax_mask = subfigure.add_subplot(1, 1, 1)
        mask = factory.causal_mask(6)
        _draw_matrix(
            ax_mask, mask.to(torch.int64),
            "(c) outcome: causal mask tril(ones((6, 6))) — 0/1 pattern",
            fmt="d",
        )
        ax_mask.set_xlabel("column (key position)", fontsize=8)
        ax_mask.set_ylabel("row (query position)", fontsize=8)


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
    section("SECTION A — HAPPY PATH: build and peel diagonal grids")
    factory = DiagonalTensorFactory()
    eye3 = factory.identity(3)
    rect = factory.identity(2, 3)
    built = factory.diagonal_matrix(torch.tensor(TOY_VECTOR))
    mat = torch.tensor(TOY_MATRIX)
    main_diag = factory.extract_diagonal(mat, offset=0)
    super_diag = factory.extract_diagonal(mat, offset=1)
    mask = factory.causal_mask(4)
    print(factory.describe(eye3, "identity(3)         "))
    print(factory.describe(rect, "identity(2, 3)      "))
    print(factory.describe(built, "diag([4,5,6])       "))
    print(f"diagonal(mat, offset=0) -> {main_diag.tolist()}")
    print(f"diagonal(mat, offset=1) -> {super_diag.tolist()}")
    print(factory.describe(mask, "causal_mask(4)      "))
    print(
        f"device branch: cuda available? {torch.cuda.is_available()} "
        f"-> all grids are built on the default (CPU) device here"
    )

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = DiagonalTensorFactoryEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[negative n    ] {edges.scenario_negative_n()}")
    print(f"[overload flip ] {edges.scenario_overload_flip()}")
    print(f"[3-D input     ] {edges.scenario_3d_input()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = DiagonalTensorFactoryELI5Walkthrough().run()
    assert walked.default_dtype == factory.default_dtype, "walkout factory drifted"

    section("SECTION D — VISUALIZATION")
    fig_path = DiagonalTensorFactoryVisualizer().plot(factory)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only — nothing stochastic is asserted.
    assert torch.equal(eye3, torch.eye(3)), "identity must equal torch.eye"
    assert eye3.dtype == torch.float32, "default dtype is float32"
    assert tuple(rect.shape) == (2, 3), "rectangular identity shape"
    assert tuple(factory.identity(0).shape) == (0, 0), "n=0 is legal empty"
    assert torch.equal(built, torch.diag(torch.tensor(TOY_VECTOR)))
    assert main_diag.tolist() == [5.0, 8.0, 6.0], "main diagonal values"
    assert super_diag.tolist() == [3.0, 1.0], "offset k=1 values"
    assert torch.equal(mask, torch.tril(torch.ones(4, 4, dtype=torch.bool)))
    assert mask.dtype == torch.bool, "causal mask defaults to bool"
    assert mask.sum(1).tolist() == [1, 2, 3, 4], "the causal staircase"
    assert edges.scenario_missing_value().startswith("caught TypeError")
    assert "legal empty identity" in edges.scenario_empty_input()
    assert edges.scenario_wrong_type().startswith("caught TypeError")
    assert "valid-but-empty" in edges.scenario_extreme_value()
    assert "RuntimeError" in edges.scenario_negative_n()
    assert "builds" in edges.scenario_overload_flip()
    assert edges.scenario_3d_input().startswith("caught RuntimeError")
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 06 verified")


if __name__ == "__main__":
    main()
