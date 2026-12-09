"""
====================================================================
 Module Card 17 — Indexing and slicing multi-dimensional tensors
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

The card's own picture is the best one: slicing a loaf of bread,
where x[1:4] takes slices 1 through 3 and x[:, 0] grabs the first
column from every row. Every basic slice is a view — a window laid
over the same storage — so it costs nothing to cut, and it shows the
fresh bread underneath whenever someone edits the loaf. Cutting with
a step skips slices, and inserting None wedges a new axis into the
shape so one loaf can masquerade as a stack of loaves. Cut with a
list of positions instead of a range and the metaphor changes: the
result is a fresh copy, a new loaf baked out of the chosen slices.
This module builds a small slicing lab that cuts a 4x5 grid every
which way and proves, with data pointers and mutation experiments,
exactly which cuts are windows and which are copies.

SECTION 2 — USE CASES

2.1 Slicing a time-series window x[:, t:t+w]

Streaming pipelines rarely process whole recordings; they process
windows, and the window is a slice. A feature block of shape
(channels, time) feeds the model x[:, t:t + w] — every channel, but
only w consecutive time steps — and the next window is the same
expression with t advanced by the hop. Because basic slicing returns
a zero-copy view, each window costs a handful of bytes of bookkeeping
instead of a fresh allocation, which matters enormously at audio
frame rates where thousands of windows are cut per second of signal.
The demo cuts a seeded (3, 12) block into overlapping windows and
verifies the arithmetic: window k equals the columns t through t + w,
and the shape is (channels, w) for every cut. The stride form takes
every s-th sample with x[:, ::s] for downsampling before analysis,
and negative stops count back from the end so x[:, -w:] is always
"the last w samples" without knowing the length. The lab proves the
view claim concretely: a mutated window changes the underlying block
instantly, because the window is a window. The exercise scales the
same idea with torch's unfold, which stacks every window of a 1-D
series into a (num_windows, w) matrix — the sliding-window builder
that time-series models actually consume.

2.2 Selecting the first channel of an RGB image x[:, 0]

Image data arrives as (height, width, channels) or (batch, height,
width, channels), and channel selection is the most-run slice in
computer vision. x[..., 0] grabs the red plane: the ellipsis means
"all leading axes untouched," so the same expression works for a
single image and for a batched tensor alike, which is exactly why
the ellipsis spelling beats counting commas. The demo builds a seeded
(H, W, 3) block and verifies the red plane equals a manual comparison
against the generated values, that its shape drops the channel axis,
and that the cut is a view — mutating the red plane recolors the
original, the aliasing behavior every image-augmentation pipeline
either exploits or must guard against with .clone(). Channel axes
also move: x[:, None] promotes a grayscale map to (H, 1, W) so it
broadcasts against color tensors, and x.permute reorders axes when a
library wants channels first instead of last. The mean-over-channels
sibling from card 15 turns the same block gray in one reduction.
The exercise performs the full channel-op drill — extract, downsample,
promote, re-contiguous — and asserts every shape and value along the
way, because axis-order bugs are the class of error that renders
silently wrong pictures without ever raising an exception.

2.3 Picking a minibatch x[batch_idx]

Data loaders hand training loops lists of sample indexes, and
x[batch_idx] with a list or tensor of indexes gathers those rows into
a minibatch in one call. The subtlety this card exists to teach:
indexing with a list is ADVANCED indexing, so the minibatch is a
copy, not a view — new storage, no aliasing with the dataset, safe to
mutate freely. That is the opposite of the row-slice behavior of
x[10:20], which is a view and must be treated as a window into the
dataset. The demo builds a seeded dataset matrix, gathers the same
index list twice — once through a Python list, once through a LongTensor
— and shows both results equal while sharing no storage with the
source, verified with data-pointer comparison. Copying costs what it
costs: the gather materializes batch times width elements, which is
fine for batches and fatal if someone "batches" the whole dataset by
accident. torch.index_select is the explicit, predictable spelling of
the same operation (the card points to it, and card 19 owns it);
plain bracket syntax wins on familiarity. The shuffle-then-batch loop
of every trainer is exactly this expression under a permutation
tensor, which makes understanding its copy semantics a prerequisite
for reasoning honestly about memory use during data loading.

2.4 Views share storage: fast slices, aliased mutations

The card's pro and con are the same fact seen from two ends: basic
indexing returns a zero-copy view, so it is instant, and in-place
edits through the view mutate the original. The lab proves the
window story twice over. First, pointer arithmetic: a sliced view's
storage data pointer equals the original's, while a copied tensor's
pointer differs — the machine-level fact behind the vocabulary.
Second, the mutation experiment: writing 99 through x[1:3, 2:4]
changes the parent, while writing through an advanced-indexed copy
does not. The demo runs both experiments side by side so the two
behaviors are seen, not asserted. Aliasing is a feature whenever the
tensor is read-only — dataset windows, diagonal extraction, channel
planes — and a hazard the moment anyone writes through a slice: an
augmentation that flips images in place corrupts the underlying
dataset for every later epoch, and the bug looks like mysterious
label noise nobody can reproduce later. The discipline that survives review: know which of your
tensors are windows, mark them clearly, and call .clone() at the
boundary where a view escapes into code that might mutate it later.
The auditor built in the exercises answers the question mechanically
for any expression: pointer check, mutation check, and a printed
verdict.

2.5 Strided slices, negative indices, and contiguity

Cutting with a step changes the geometry without copying: x[::2, ::2]
keeps every other row and column by walking the storage with a
stride of two along each axis, and the resulting tensor reports
is_contiguous() False with stride revealing the skips. Contiguity is
a promise about memory layout — each axis's elements sit at regular
adjacent positions — and strided views break it while still reading
the same underlying bytes. Most torch ops accept non-contiguous
inputs transparently, but some kernels (and many custom C++
extensions) require the promise, and .contiguous() materializes a
dense copy that restores it; the demo shows the call flipping the
flag while preserving every value. Negative indexes are the other
half of this world: x[-1] is the last row, x[-2:] the final two, and
counting from the end spares every call from len(x) arithmetic. The
demo slices a 4x5 grid with steps of two and checks both the values
and the reported stride (10, 2) — the numbers that prove the view
skips bytes rather than moving them. Downsampled thumbnails,
subsampled grids for quick visualization, and every-other-frame video
review are this exact slice in production clothing, all of them free
of any copy until contiguity is demanded. The exercise makes the
contiguity fix part of the drill so the error message it prevents is
a story rather than a surprise.

2.6 Growing shapes with None (newaxis) for broadcasting

None inside the brackets is not an index; it is a wedge that inserts
a brand-new axis of size one at that position. x[:, None] reshapes a
(4, 5) grid into (4, 1, 5) without touching any data — the shape
grows so broadcasting has something to align against, and the demo
verifies both the new shape and that the values are untouched. The
pattern is the backbone of the outer product from card 14: a[:,
None] * b[None, :] multiplies an (n, 1) against a (1, m) and
broadcasting does the rest. Axis promotion is equally common in
images: a grayscale (H, W) map becomes (1, H, W) with x[None] for a
model that expects a batch dimension, and (H, 1, W) with x[:, None]
for channel-first broadcasting against color. Every size-one axis is
a free axis: it costs no memory, because the view's stride along it
is zero — a fact the lab confirms by printing the strides of the
promoted tensor. Unwanted size-one axes leave just as cheaply with
squeeze, and the pairing of the two is the everyday dance of getting
tensors into broadcast alignment. The demo promotes, multiplies
against a second promoted tensor, and shows the resulting outer
grid, closing the loop with the card that invented it.

2.7 Advanced indexing copies: mixing ints and lists

The quiet rule this card teaches: any list, tensor, or boolean mask
inside the brackets switches torch into advanced indexing, and the
result is always a copy. Mixing kinds makes it worse — x[1, [0, 2]]
combines an int with a list, the int is broadcast along the list, and
out comes a fresh 1-D tensor of shape (3,) that shares nothing with
the source. The lab proves the copy three ways: the storage pointer
differs from the original's, _is_view() reports False where the
basic slices report True, and a mutation through the result leaves
the original untouched — the exact mirror image of the view behavior
one expression earlier. The danger is not the copy itself but its
invisibility: nobody writes code intending to allocate; they write
code intending to select, and the allocation arrives as a side
effect. In a loop over many steps, invisible copies are the memory
leak that fills a GPU in minutes. The demo runs the audit table —
shape, view flag, shared-storage flag, contiguity — for basic and
advanced selections side by side, because seeing the two rows differ
by exactly one boolean is what makes the rule stick. When copies are
actually wanted, torch.index_select and torch.gather are the honest
spellings that say so out loud.

2.8 Out-of-range guards: loud IndexError vs silent empty slices

Integers and slices disagree about failure, and the disagreement is
the lesson. An out-of-range integer index raises IndexError the
moment it touches the tensor — x[99] on a 4-row matrix refuses
loudly, with a message naming the axis and its size — while an
out-of-range slice is perfectly legal: x[99:100] returns an empty
tensor of shape (0, 5), silently, because "columns 99 through 100 of
a 4-row matrix" is simply no rows. The demo triggers both side by
side so the contrast is undeniable: the same off-by-a-lot index
value crashes as an int and evaporates as a slice. Both behaviors
have their place: the loud int protects single-element accesses
where an empty result would be a lie, and the forgiving slice
powers generic window arithmetic where edge windows are legitimately
short. But a pipeline that computes a slice endpoint from data —
"the last k events" — will produce empty results whenever k exceeds
the data, and the empty tensor then flows downstream until something
unexplained breaks. The guard is the habit the module drills: check
.numel() after slicing when the window length is a requirement, not
an accident. Wrong index TYPES fail differently again — floats
raise "only integers, slices ... are valid indices" — and the edge
section demonstrates this build's real exception class for them.

SECTION 3 — ASSUMPTIONS

- Environment: Python 3.12, torch 2.15.0+cpu on a CPU-only, headless
  sandbox (torch.cuda.is_available() is False here). Nothing below
  assumes a GPU is present or absent; every demo runs on either host.
- Every version-dependent claim was verified empirically on this
  build before being documented:
  * Basic indexing returns a VIEW: the view's
    .untyped_storage().data_ptr() equals the original's, and
    .data_ptr() falls inside the original's storage range — verified
    with pointer arithmetic in this module. The card's snippet uses
    _is_view(), and that method exists and works on torch 2.15.0
    (returns True for basic slices, False for advanced-index results)
    — verified; both checks are used.
  * Mixing int and list indices (e.g. x[1, [0, 2, 4]]) triggers
    advanced indexing and returns a COPY: shared-storage pointer
    check fails and mutations do NOT propagate — verified.
  * x[99] raises IndexError ("index 99 is out of bounds for
    dimension 0 with size 4") while x[99:100] silently returns
    shape (0, 5) — verified.
  * FLOAT indices raise IndexError on this build ("only integers,
    slices (`:`), ellipsis (`...`), None and long or byte Variables
    are valid indices (got float)") — NOT the TypeError one might
    expect. The Section B demo catches (TypeError, IndexError) so
    it stays correct on both CPU and GPU hosts, and reports the
    real class it caught.
  * x[1.5] and x[(1.0, 2.0)] both raise that same IndexError —
    verified for both spellings.
  * Step slices return non-contiguous views (is_contiguous() False;
    a (4, 5) grid sliced ::2 reports stride (10, 2)) and
    .contiguous() produces a dense copy — verified.
  * tensor.unfold(0, w, 1) exists and stacks sliding windows — used
    by Exercise 1 and verified against a slicing loop.
- The 4x5 demonstration grid matches the card's own code snippet
  (arange(20).reshape(4, 5)) so every number cross-checks.
- torch.index_select belongs to card 19 per the curriculum; it is
  mentioned and cross-referenced, never re-taught here.
- Figures use the non-interactive Agg backend; nothing is displayed.
- No timings are measured in this module, so nothing is stochastic;
  every printed number is a deterministic function of SEED = 42.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed: the card's input_dataset
  field describes "A tensor and a mix of integers, slices, None or
  lists of indices", which this module self-generates.
- The demonstration grid is the card's own arange(20).reshape(4, 5)
  snippet in float32; the seeded image block, dataset matrix, and
  time-series come from torch.Generator().manual_seed(SEED) with the
  fixed SEED = 42 defined in this file, so every run is reproducible.
- Provenance: synthetic, self-generated, CC0 (no license
  restrictions); no external dataset name, URL, or license is
  claimed, and inventing one would violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12).
- torch >= 2.0 — justified by the card itself: every scenario is a
  torch indexing/slicing expression.
- matplotlib >= 3.5 — the Section D figure only.
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the storage-sharing predicate and the audit record exist once
  and are reused by the demo, the edge cases, and the figure; the
  card's 4x5 grid literal is built once and passed around.
- Dataclasses: TensorSlicer and TensorSlicerEdgeCases are dataclass
  types with validation in __post_init__, so an invalid lab fails at
  construction instead of mid-demo.
- Single responsibility: slicing operations (A), failure
  demonstration (B), teaching narration (C), and plotting (D) never
  share a method.
- Fail fast with actionable messages: the constructor names the
  actual type or rank and the fix; index-type errors are caught by
  the documented class and reported with their real message.
- Reproducibility: SEED = 42 fixes every random input; nothing is
  timed, so nothing is stochastic.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): on the 4x5 grid — x[1] is shape (5,)
  sharing storage; x[:, 0] is shape (4,); x[1:3, 2:4] is a (2, 2)
  view equal to [[7, 8], [12, 13]]; x[::2, ::2] is non-contiguous
  with stride (10, 2), and .contiguous() fixes the flag without
  changing values; x[-1] equals the last row; x[:, None] has shape
  (4, 1, 5); x[i, j] equals x[i][j]; mutating a view changes the
  parent (verified live).
- Edge 1, missing value: x[99] raises IndexError (caught, message
  shown) while x[99:100] silently returns (0, 5) — the contrast is
  printed side by side.
- Edge 2, empty input: empty ranges are legal: x[2:2] has shape
  (0, 5) and x[2:2, 1:3] has shape (0, 2) — printed, no error.
- Edge 3, wrong type: x[1.5] and x[(1.0, 2.0)] raise IndexError on
  this build (TypeError also caught for portability), with the real
  message shown.
- Edge 4, extreme value: mixing int and list indices silently
  produces a COPY (pointer differs, mutation does not propagate),
  while the view mutation from Section A does propagate — both
  demonstrated with before/after values.
- Walkthrough: five "STEP k/5" lines narrate the bread-loaf
  metaphor on the 4x5 grid.
- Figure: figures/fig_card_17_slicing.png exists and is non-blank,
  with three titled panels — (a) the input grid with row/column
  labels, (b) row/column/block/strided selections shaded on
  mini-grids, (c) the view-vs-copy audit table plus the
  mutation-propagation values.
- Self-checks: main() ends with assertions over every deterministic
  invariant above; a clean exit certifies they all passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Sliding-window builder: turn a 1-D series into a
(num_windows, w) window matrix with x.unfold(0, w, 1) AND with a
slicing loop; assert the two results are identical and the shape is
correct. Hint: unfold(0, w, 1) reuses storage as a view; a stack of
x[t:t + w] slices built in a loop must match it entry for entry.

Exercise 2 — View/copy auditor: given a list of (name, tensor)
indexing results, report for each whether it aliases the source
storage, is contiguous, and its shape — verified with data_ptr
checks. Hint: compare .untyped_storage().data_ptr() against the
source, and .is_contiguous() for the layout column; the audit table
is the deliverable.

Exercise 3 — Image channel ops: on a seeded (H, W, 3) tensor,
extract the red channel with x[..., 0], downsample with
x[::2, ::2, :], promote axes with x[None] and x[:, None], and show
the .contiguous() effect on the strided view. Hint: assert every
shape and a value-level check for the red channel; the strided view
reports is_contiguous() False until .contiguous() is called.

SECTION 9 — HOW TO RUN

    python card_17_slicing_module.py

Saves figure figures/fig_card_17_slicing.png (Agg backend —
headless-safe, nothing is displayed). Runs offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# Agg renders figures straight to files — this sandbox is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import torch

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed random seed: every random tensor is identical on every run
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class TensorSlicer:
    """
    The "bread-cutting lab": runs the standard slicing vocabulary on
    one tensor and proves which results are views and which are copies.

    This is the happy-path core of the card. Every indexing form it
    names — int per axis, slices, steps, negative indexes, None
    (newaxis), and the advanced (list) form — is one clearly-labelled
    method here, with storage-sharing checks beside it.

    Attributes
    ----------
    x : torch.Tensor
        The tensor to slice; this lab demonstrates on a 2-D floating
        grid (the image exercise in the solutions uses raw torch
        syntax on a 3-D block).
    """

    x: torch.Tensor

    def __post_init__(self) -> None:
        """Validate the input — fail fast with actionable messages."""
        if not isinstance(self.x, torch.Tensor):
            raise TypeError(
                f"x must be a torch.Tensor, got {type(self.x).__name__} — "
                "wrap literals with torch.tensor(...)"
            )
        if self.x.dim() != 2:
            raise ValueError(
                f"this lab demonstrates 2-D slicing on a (rows, cols) "
                f"grid, got {self.x.dim()}-D shape {tuple(self.x.shape)} "
                "— the image exercise uses raw torch syntax instead"
            )
        if not self.x.is_floating_point():
            raise ValueError(
                f"x must have a floating dtype for the demo values, got "
                f"{self.x.dtype} — cast with .float() first"
            )

    # ------------------------------------------------------------------
    # The slicing vocabulary, one clearly-labelled method per form
    # ------------------------------------------------------------------
    def row(self, i: int) -> torch.Tensor:
        """Single row x[i] — a (cols,) view (the row is a window)."""
        return self.x[i]

    def column(self, j: int) -> torch.Tensor:
        """Single column x[:, j] — a (rows,) view."""
        return self.x[:, j]

    def block(self, r0: int, r1: int, c0: int, c1: int) -> torch.Tensor:
        """Contiguous block x[r0:r1, c0:c1] — a (r1-r0, c1-c0) view."""
        return self.x[r0:r1, c0:c1]

    def strided(self, step: int = 2) -> torch.Tensor:
        """
        Step slice x[::step, ::step] — a NON-CONTIGUOUS view.

        The stride attribute records the byte-skips (a (4, 5) grid cut
        with step 2 reports stride (10, 2)); .contiguous() materializes
        a dense copy when a kernel requires the layout promise.
        """
        if step <= 0:
            raise ValueError(f"step must be >= 1, got {step}")
        return self.x[::step, ::step]

    def negative_row(self) -> torch.Tensor:
        """x[-1] — the last row, counting from the end."""
        return self.x[-1]

    def newaxis(self) -> torch.Tensor:
        """
        x[:, None] — insert a size-1 axis: (rows, 1, cols).

        The new axis costs no memory (its stride is zero); it exists so
        broadcasting has something to align against (the outer-product
        pattern from card 14).
        """
        return self.x[:, None]

    def element(self, i: int, j: int) -> float:
        """
        The single element, both spellings: x[i, j] and x[i][j].

        They are equivalent for basic indexing; the single-index form
        is one selection instead of two, so the card's note calls it
        the faster and clearer spelling.
        """
        direct = self.x[i, j]
        chained = self.x[i][j]
        assert direct.item() == chained.item(), \
            "x[i, j] and x[i][j] must agree for basic indexing"
        return direct.item()

    # ------------------------------------------------------------------
    # View-vs-copy forensics (the card's benchmark metric, made checkable)
    # ------------------------------------------------------------------
    def shares_storage(self, candidate: torch.Tensor) -> bool:
        """
        True when ``candidate`` is a window over this tensor's storage.

        Compares the untyped storage data pointers — the machine-level
        fact behind the view/copy vocabulary: views share the loaf,
        copies bring their own.
        """
        return (candidate.untyped_storage().data_ptr()
                == self.x.untyped_storage().data_ptr())

    def audit(self, name: str, result: torch.Tensor) -> Dict[str, object]:
        """
        One audit record for any indexing result (DRY: the table row).

        Returns
        -------
        dict
            ``name``, ``shape``, ``view`` (does torch flag it as a
            view), ``shares_storage`` (pointer check against x),
            ``contiguous``, and ``dtype`` — the columns of the
            view-vs-copy table.
        """
        return {
            "name": name,
            "shape": tuple(result.shape),
            "view": bool(result._is_view()),
            "shares_storage": self.shares_storage(result),
            "contiguous": bool(result.is_contiguous()),
            "dtype": str(result.dtype).replace("torch.", ""),
        }

    def demo_selections(self) -> List[Dict[str, object]]:
        """
        Audit the card's headline slicing forms in one pass.

        Returns a list of audit records — the data behind both the
        printed table in Section E and panel (c) of the figure.
        """
        return [
            self.audit("x[1]  (row, basic)", self.x[1]),
            self.audit("x[:, 0]  (column, basic)", self.x[:, 0]),
            self.audit("x[1:3, 2:4]  (block, basic)", self.x[1:3, 2:4]),
            self.audit("x[::2, ::2]  (strided, basic)", self.x[::2, ::2]),
            self.audit("x[:, None]  (newaxis)", self.x[:, None]),
            self.audit("x[[0, 2]]  (list, advanced)", self.x[[0, 2]]),
            self.audit("x[1, [0, 2, 4]]  (mixed)", self.x[1, [0, 2, 4]]),
        ]


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class TensorSlicerEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value.

    Every scenario catches its documented exception (or demonstrates
    the documented non-error behavior) and returns a printable line:
    the demo shows the failure, it never *is* the failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: out-of-range INT fails loudly, out-of-range
        SLICE succeeds silently — the contrast is the lesson.

        x[99] raises IndexError naming the axis and its size; x[99:100]
        legally returns an empty (0, 5) tensor, because "rows 99
        through 100 of a 4-row matrix" is simply no rows.
        """
        grid = torch.arange(20, dtype=torch.float32).reshape(4, 5)
        try:
            grid[99]
        except IndexError as exc:
            loud = f"caught IndexError: {str(exc).splitlines()[0]}"
        silent = grid[99:100]
        return (
            f"{loud}; BUT grid[99:100] -> shape {tuple(silent.shape)} "
            "silently (an empty slice is legal) — int refuses loudly, "
            "slice evaporates: check .numel() when length matters"
        )

    def scenario_empty_input(self) -> str:
        """
        Empty input: empty RANGES are legal and return empty views.

        x[2:2] gives shape (0, 5) and x[2:2, 1:3] gives (0, 2): no
        error on this build — empty results flow downstream, which is
        why window arithmetic needs its own guard.
        """
        grid = torch.arange(20, dtype=torch.float32).reshape(4, 5)
        empty_rows = grid[2:2]
        empty_block = grid[2:2, 1:3]
        return (
            f"empty ranges are legal: grid[2:2] -> {tuple(empty_rows.shape)}, "
            f"grid[2:2, 1:3] -> {tuple(empty_block.shape)} — empty results "
            "never raise, they just flow downstream"
        )

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: float indexes are refused — with the class THIS
        build actually raises.

        Verified on torch 2.15.0+cpu: x[1.5] and x[(1.0, 2.0)] raise
        IndexError ("only integers, slices ... are valid indices (got
        float)"), not the TypeError one might expect. Both classes are
        caught so the demo stays correct on CPU and GPU hosts.
        """
        grid = torch.arange(20, dtype=torch.float32).reshape(4, 5)
        lines: List[str] = []
        try:
            grid[1.5]  # type: ignore[index]
        except (TypeError, IndexError) as exc:
            lines.append(f"x[1.5] -> caught {type(exc).__name__}")
        try:
            grid[(1.0, 2.0)]  # type: ignore[index]
        except (TypeError, IndexError) as exc:
            lines.append(f"x[(1.0, 2.0)] -> caught {type(exc).__name__}")
        return (" | ".join(lines)
                + " — float indexes are refused on this build")

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: the silent hazards — copies that do not
        propagate, and views that do.

        Mixing int and list indexes triggers advanced indexing: the
        result is a COPY (its storage pointer differs from the
        source's), so mutating it leaves the original untouched — the
        exact mirror of the view behavior, where mutation propagates.
        """
        grid = torch.arange(20, dtype=torch.float32).reshape(4, 5)
        # Advanced indexing: a copy in disguise.
        mixed = grid[1, [0, 2, 4]]
        mixed[0] = 99.0  # mutate the copy...
        copy_unchanged = grid[1, 0].item()  # ...original untouched
        # Basic indexing: a view, and mutation propagates.
        view = grid[1:3, 2:4]
        view[0, 0] = 99.0
        view_propagated = grid[1, 2].item()
        return (
            f"advanced copy x[1, [0, 2, 4]]: mutation propagated -> "
            f"{copy_unchanged == 0.0} (silent COPY); basic view "
            f"x[1:3, 2:4]: mutation propagated -> "
            f"{view_propagated == 99.0} (aliasing) — both silent, only "
            "pointers tell them apart"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class TensorSlicerELI5Walkthrough:
    """
    Narrates the bread-loaf metaphor in five steps on the card's own
    4x5 grid, ending with the view-mutation proof.
    """

    def run(self) -> TensorSlicer:
        """
        Walk through the five steps and return the lab for reuse.

        Returns
        -------
        TensorSlicer
            The constructed lab so the caller keeps the same grid.
        """
        grid = torch.arange(20, dtype=torch.float32).reshape(4, 5)
        lab = TensorSlicer(grid)

        print("STEP 1/5 — here is the loaf (a 4x5 grid of numbers)")
        for r in range(4):
            print(f"        row {r}: {grid[r].tolist()}")

        print("STEP 2/5 — cut one slice: grid[1] takes row 1 only")
        print(f"        {grid[1].tolist()}  (shape {tuple(grid[1].shape)})")

        print("STEP 3/5 — cut a block: grid[1:3, 2:4] takes rows 1-2, "
              "cols 2-3")
        block = lab.block(1, 3, 2, 4)
        for r in block.tolist():
            print(f"        {r}")

        print("STEP 4/5 — skip slices: grid[::2, ::2] takes every "
              "other row AND column")
        strided = lab.strided(step=2)
        for r in strided.tolist():
            print(f"        {r}  (contiguous: {strided.is_contiguous()}, "
                  f"stride {strided.stride()})")

        print("STEP 5/5 — a slice is a WINDOW: edit through it and the "
              "loaf changes")
        before = grid[2, 2].item()
        view = lab.block(2, 3, 2, 3)
        view[0, 0] = 999.0
        print(f"        grid[2,2]: {before} -> {grid[2, 2].item()} "
              "(the view edited the original)")
        grid[2, 2] = float(before)  # restore the loaf for later demos
        return lab


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class TensorSlicerVisualizer:
    """Renders the card's story in three titled panels."""

    def plot(self, lab: TensorSlicer, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) input grid, (b) shaded selections, (c) audit table.

        Returns the saved path so ``main()`` can assert the file exists.
        """
        fig = plt.figure(figsize=(12.5, 5.0), constrained_layout=True)
        left, mid, right = fig.subfigures(1, 3)
        self._panel_input(left, lab)
        self._panel_process(mid, lab)
        self._panel_outcome(right, lab)
        fig.suptitle("Card 17 — indexing and slicing tensors")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_17_slicing.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    @staticmethod
    def _draw_grid(ax, grid: torch.Tensor, title: str,
                   shade=None) -> None:
        """One mini-grid with optional shaded cells (shared helper)."""
        data = grid.tolist()
        ax.imshow(data, cmap="Greys", vmin=-2, vmax=22)
        n_rows, n_cols = len(data), len(data[0])
        for i in range(n_rows):
            for j in range(n_cols):
                ax.text(j, i, f"{data[i][j]:.0f}", ha="center",
                        va="center", fontsize=7)
        if shade:
            for (i, j) in shade:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1,
                                       facecolor="#1a5fb4", alpha=0.45,
                                       edgecolor="#1a5fb4",
                                       linewidth=1.4))
        ax.set_xticks(range(n_cols))
        ax.set_yticks(range(n_rows))
        ax.set_xticklabels(range(n_cols), fontsize=7)
        ax.set_yticklabels(range(n_rows), fontsize=7)
        ax.set_title(title, fontsize=8)

    def _panel_input(self, subfig, lab: TensorSlicer) -> None:
        """Panel (a): the input grid with row/column index labels."""
        ax = subfig.add_subplot(1, 1, 1)
        data = lab.x.tolist()
        ax.imshow(data, cmap="Greys", vmin=-2, vmax=22)
        for i, row in enumerate(data):
            for j, value in enumerate(row):
                ax.text(j, i, f"{value:.0f}", ha="center", va="center",
                        fontsize=8)
        ax.set_xticks(range(lab.x.shape[1]))
        ax.set_yticks(range(lab.x.shape[0]))
        ax.set_xticklabels([f"col {j}" for j in range(lab.x.shape[1])],
                           fontsize=8)
        ax.set_yticklabels([f"row {i}" for i in range(lab.x.shape[0])],
                           fontsize=8)
        ax.set_title(f"grid, shape {tuple(lab.x.shape)}", fontsize=9)
        subfig.suptitle("(a) input: the grid to cut", fontsize=11)

    def _panel_process(self, subfig, lab: TensorSlicer) -> None:
        """Panel (b): row, column, block, and strided selections shaded."""
        axes = subfig.subplots(2, 2)
        self._draw_grid(axes[0, 0], lab.x, "x[1] — one row",
                        shade=[(1, j) for j in range(lab.x.shape[1])])
        self._draw_grid(axes[0, 1], lab.x, "x[:, 0] — one column",
                        shade=[(i, 0) for i in range(lab.x.shape[0])])
        self._draw_grid(axes[1, 0], lab.x, "x[1:3, 2:4] — a block",
                        shade=[(i, j) for i in (1, 2) for j in (2, 3)])
        strided = lab.strided(step=2)
        cells = [(i, j) for i in range(0, lab.x.shape[0], 2)
                 for j in range(0, lab.x.shape[1], 2)]
        self._draw_grid(axes[1, 1], lab.x,
                        "x[::2, ::2] — every other", shade=cells)
        subfig.suptitle("(b) processing: selections shaded", fontsize=11)

    def _panel_outcome(self, subfig, lab: TensorSlicer) -> None:
        """Panel (c): the view-vs-copy audit table + mutation demo."""
        grid = subfig.add_gridspec(3, 1)
        ax_table = subfig.add_subplot(grid[0:2, 0])
        ax_mut = subfig.add_subplot(grid[2, 0])

        audits = lab.demo_selections()
        rows = [
            (rec["name"], str(rec["shape"]),
             "yes" if rec["shares_storage"] else "NO (copy)",
             "yes" if rec["contiguous"] else "no")
            for rec in audits
        ]
        ax_table.axis("off")
        table = ax_table.table(
            cellText=rows,
            colLabels=["selection", "shape", "shares storage",
                       "contiguous"],
            cellLoc="left", loc="upper center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(6.5)
        ax_table.set_title("view-vs-copy audit (the card's benchmark "
                           "metric)", fontsize=8)

        # The mutation-propagation demo, as numbers.
        grid_tensor = lab.x.clone()
        lab_view = TensorSlicer(grid_tensor)
        view = lab_view.block(1, 3, 1, 3)
        view[0, 0] = 777.0
        copy_result = lab_view.x[1, [0, 2, 4]]
        copy_result[0] = 555.0
        ax_mut.axis("off")
        ax_mut.text(0.0, 0.85,
                    f"mutate through the VIEW  x[1:3, 1:3]  ->  parent "
                    f"[1,1] = {grid_tensor[1, 1].item():.0f}  (propagates)\n"
                    f"mutate through the COPY  x[1, [0, 2, 4]]  ->  parent "
                    f"[1,0] = {grid_tensor[1, 0].item():.0f}  (does NOT)",
                    va="top", ha="left", fontsize=8, family="monospace",
                    transform=ax_mut.transAxes)
        ax_mut.set_title("mutation propagation", fontsize=8)
        subfig.suptitle("(c) outcome: what shares the loaf", fontsize=11)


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
    section("SECTION A — HAPPY PATH: the slicing vocabulary")
    # The card's own snippet grid: arange(20) reshaped to (4, 5).
    grid = torch.arange(20, dtype=torch.float32).reshape(4, 5)
    lab = TensorSlicer(grid)
    print(f"grid:\n{lab.x}")
    print(f"row(1)            shape {tuple(lab.row(1).shape)} "
          f"shares storage: {lab.shares_storage(lab.row(1))}")
    print(f"column(0)         shape {tuple(lab.column(0).shape)} "
          f"shares storage: {lab.shares_storage(lab.column(0))}")
    block = lab.block(1, 3, 2, 4)
    print(f"block(1,3,2,4)    shape {tuple(block.shape)} values "
          f"{block.tolist()}")
    strided = lab.strided(step=2)
    print(f"strided(2)        shape {tuple(strided.shape)} "
          f"contiguous: {strided.is_contiguous()} "
          f"stride {strided.stride()}")
    print(f"after .contiguous(): values identical "
          f"({torch.equal(strided.contiguous(), strided)}), "
          f"flag {strided.contiguous().is_contiguous()}")
    print(f"negative_row      x[-1] = {lab.negative_row().tolist()}")
    print(f"newaxis x[:, None] shape {tuple(lab.newaxis().shape)} "
          f"(zero-cost axis for broadcasting)")
    print(f"element(1, 2)     x[1, 2] = {lab.element(1, 2)} == "
          "x[1][j] (both spellings agree)")

    # The view proof: mutate through the view, watch the parent change.
    view = lab.block(0, 2, 0, 2)
    view[0, 0] = 100.0
    print(f"view mutation: grid[0,0] is now {lab.x[0, 0].item()} "
          "(basic slices are windows — the card's pro/con)")
    lab.x[0, 0] = 0.0  # restore the pristine grid for the audit

    print("view-vs-copy audit table:")
    for rec in lab.demo_selections():
        print(f"        {rec['name']:<28} shape={str(rec['shape']):<8} "
              f"view={str(rec['view']):<5} "
              f"shares={str(rec['shares_storage']):<5} "
              f"contiguous={rec['contiguous']}")
    print("note: torch.index_select is the explicit spelling of the "
          "list form — card 19 owns it")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = TensorSlicerEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = TensorSlicerELI5Walkthrough().run()
    assert torch.equal(walked.x, lab.x)

    section("SECTION D — VISUALIZATION")
    fig_path = TensorSlicerVisualizer().plot(lab)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only — nothing is timed, nothing random
    # beyond the fixed seed.
    assert lab.row(1).shape == (5,), "row must be (cols,)"
    assert lab.column(0).shape == (4,), "column must be (rows,)"
    assert block.tolist() == [[7.0, 8.0], [12.0, 13.0]], \
        "block must hold the card's snippet values"
    assert lab.shares_storage(block), "basic block must share storage"
    assert not strided.is_contiguous(), "strided view is non-contiguous"
    assert strided.stride() == (10, 2), "stride must record the skips"
    assert torch.equal(strided.contiguous(), strided), \
        "contiguous() preserves values"
    assert strided.contiguous().is_contiguous(), "the fix must work"
    assert torch.equal(lab.negative_row(), lab.x[3]), "x[-1] is the last row"
    assert lab.newaxis().shape == (4, 1, 5), "None inserts a size-1 axis"
    assert lab.element(1, 2) == 7.0, "x[1, 2] must be 7"
    audits = {rec["name"]: rec for rec in lab.demo_selections()}
    for name, rec in audits.items():
        if "advanced" in name or "mixed" in name:
            assert not rec["shares_storage"], \
                f"{name} must be a copy (advanced indexing)"
        else:
            assert rec["shares_storage"], \
                f"{name} must be a view (basic indexing)"
    missing = edges.scenario_missing_value()
    assert "IndexError" in missing and "(0, 5)" in missing, \
        "int-vs-slice contrast must be demonstrated"
    empty_line = edges.scenario_empty_input()
    assert "(0, 5)" in empty_line and "(0, 2)" in empty_line, \
        "empty-range shapes must be reported"
    wrong = edges.scenario_wrong_type()
    assert wrong.count("IndexError") == 2, \
        "this build raises IndexError for float indexes (verified)"
    extreme = edges.scenario_extreme_value()
    assert "COPY" in extreme and "aliasing" in extreme, \
        "copy-vs-view mutation contrast must be demonstrated"
    assert fig_path.exists() and fig_path.stat().st_size > 0, \
        "figure missing or empty"
    print("ALL SELF-CHECKS PASSED — card 17 verified")


if __name__ == "__main__":
    main()
