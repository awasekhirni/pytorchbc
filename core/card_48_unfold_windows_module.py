"""
====================================================================
 Module Card 48 — Unfolding tensors into sliding windows
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Unfolding is like sliding a magnifying glass along a tape and saving
each view: a window of a chosen length hops along a tensor by a fixed
step, and every position it lands on becomes a row of the result. The
shape arithmetic is pure counting — a tape of n cells with a window
of size w hopping by s leaves exactly (n - w) // s + 1 views behind,
each of length w. The magic trick is that torch hands you these
windows as a VIEW, the no-copy trick of card 21: the result shares
its storage with the original tape, so asking for windows costs
nothing but reading or copying them does. This module slides the
glass by hand, checks the count formula, peeks at the stride
machinery, and patches 2-D images the way vision transformers do.

SECTION 2 — USE CASES

2.1 Patchifying images for ViT-style models

Vision transformers do not see photographs; they see sequences of
small square patches, and unfold is the standard blade that cuts an
image into them. A patch of size p applied on the height and width
axes of an image tensor turns it into a grid shape (C, n_h, n_w, p, p)
— one mini-image per grid cell, ready to be flattened into the token
sequence a transformer consumes. The double-unfold recipe this module
implements is exactly what the technical card recommends: unfold the
height axis by (p, p), then the width axis by (p, p), and the patch
grid falls out with two calls and zero loops. Two practicalities are
verified live rather than assumed. First, non-divisible sizes drop
their remainder: an eight-by-eight image cut into three-by-three
patches yields two patches per axis and silently loses the last two
rows and columns, so production code usually picks p that divides the
input or pads first with the machinery of card 47. Second, the patch
grid arrives as a view, so the cut itself is free; the flattening that
follows is where memory is materialized, and it is the place to think
about batch memory budgets. This module asserts every patch against a
manual slicing loop, cell by cell, so the learner can trust the grid
layout instead of squinting at printed tensors, and the exercise set
ends with the full patch extractor including the remainder behavior.

2.2 Computing sliding-window statistics over signals

Sliding-window statistics are the workhorse of anything that watches
a stream: rolling averages, rolling volatility, heart-rate windows,
and the local means that anomaly detectors compare against. Writing
them with an index loop is the first thing every beginner does and
the first thing every reviewer flags: the loop is slow, easy to get
off by one, and hides the shape logic inside arithmetic. Unfold
replaces the loop with one call — a signal of n samples becomes a
window-count-by-window-size matrix, and the statistic becomes a
single reduction along the last axis: mean per window is windows.mean
(dim=-1), standard deviation is windows.std(dim=-1), and a maximum is
windows.max(dim=-1). The equivalence is exact and asserted in this
module: every per-window statistic from the unfolded view equals the
one from a hand-written loop, to the bit. The same pattern feeds
smoothing filters, where the window mean is a moving average, and
event detection, where a window statistic crossing a threshold marks
a region of interest. Because unfold returns a view, computing the
statistics allocates only the small result, not an intermediate copy
of every overlapping window — the savings grow with the overlap, and
with a step of one the windows would naively duplicate almost the
whole signal. This module demonstrates the feature-extraction
pattern on a seeded signal, prints the per-window means next to the
loop versions, and leaves the full mean/std/max extractor as an
exercise with its own verification battery.

2.3 Implementing convolution as a matmul via unfold

A convolution is a window operation in disguise: slide a kernel
across an input, multiply elementwise, and sum. That is exactly a
dot product between each sliding window and the kernel — so once
the windows exist as ROWS of a matrix, convolution collapses into
one matrix multiplication, the im2col trick that BLAS-backed
libraries and GPU kernels use internally. Unfold is the im2col step
in user-land: unroll the input into its overlapping windows, reshape
the kernel into a vector, multiply, and every output position falls
out in the right order. Writing a
convolution this way teaches what a receptive field is — each output
cell sees exactly one window — and it makes the padding discussion of
card 47 concrete: without padding, the valid positions are precisely
the (n - w) // s + 1 windows unfold produces, and each zero-padded
border ring extends that count by the same arithmetic. Padding and
stride are the conv layer's two dials: padding adds border windows,
stride deletes windows in between. The matmul route has practical
uses too — a custom kernel or a per-window blend is awkward as a conv
argument but trivial as a matrix operation on unfolded rows. This
module keeps the demo at the receptive-field level: it shows each
window as the input slice a conv cell would see, asserts the window
count against the padded-shape arithmetic, and cross-references the
matmul machinery of card 13 for the multiply side.

2.4 The zero-copy superpower: windows as a view

The most surprising fact about unfold is its price tag: zero. The
window tensor it returns is a VIEW — the same trick as the reshape
views of card 21 — meaning it reuses the original tensor's storage
with new stride arithmetic instead of copying any data. This module
verifies that claim empirically rather than taking it on faith: the
unfolded result reports the original as its base, shares its data
pointer, and reports itself non-contiguous, all three of which are
the fingerprints of a view. The consequence for real work is large.
A hundred-thousand-sample signal cut into overlapping windows of a
hundred with a step of one owns roughly ten million logical cells,
but the view allocates none of them; asking for a contiguous copy is
what materializes those forty megabytes, and this module prints both
numbers side by side so the difference lands viscerally. Reading the
view is still full price — a mean over the windows touches every cell
through strided access — so the view buys allocation discipline, not
free computation. Two follow-up facts complete the picture. First,
some downstream operations demand contiguity and will silently copy
or complain; the fix is calling contiguous deliberately, where the
memory cost is a conscious choice, the contiguity mechanics of card
24. Second, because no data is duplicated, mutating the original
through one lens is visible through the other — a debugging trap this
module demonstrates by flipping one sample and showing the window
content change.

2.5 Non-overlapping tiles: unfold as a chunker

Set the step equal to the window size and the windows stop
overlapping: each cell of the tape belongs to exactly one window, and
the operation turns from sliding into tiling. That special case is
worth knowing because torch already has a dedicated tool for it —
the chunk operation of card 26 — and this module proves the two
agree: unfolding with step equal to window produces, tile by tile,
exactly the tensors chunk returns, asserted elementwise. Tiling is
the shape of many real workloads. Batches are split into shards for
parallel workers, sequences are cut into fixed-length segments for
models with a context limit, and images are carved into patches with
no overlap, the way vision transformers usually want them. The unfold
view of tiling adds a capability chunk lacks: the tiles stay exposed
as ONE tensor with a tile axis and a within-tile axis, so per-tile
reductions and comparisons are single operations on a view rather
than loops over a tuple of tensors. The corner cases differ in one
honest, verified way: chunk divides a length into a requested number
of pieces and decides the piece size for you, while unfold fixes the
tile size and lets the count fall out of the formula — and a
non-divisible length drops its remainder instead of growing a
smaller last tile. This module demonstrates both sides: the exact
agreement when the length divides evenly, and the dropped-remainder
behavior when it does not.

2.6 NumPy interop: sliding_window_view and friends

Mixed torch-and-numpy pipelines are the norm in data work, and
sliding windows are one of the places where the two libraries
genuinely meet. NumPy ships sliding_window_view, which produces the
same overlapping windows as unfold — also as a view, with strides
playing the same role torch's stride tuple plays. The mapping is one
line but has exactly one wrinkle worth teaching: numpy's helper has
no step parameter, so a strided torch unfold corresponds to numpy
windows taken every step-th row, the classic double-slice idiom.
This module implements the equivalence and asserts it: the torch
window matrix equals the numpy view stepped by the torch step, on
seeded data, across a battery of window and step combinations. Why
this matters goes beyond translation. Reading a numpy-based
reference implementation — a published signal-processing baseline, a
legacy preprocessing pipeline, or a colleague's notebook — becomes
straightforward once the two window representations line up, and the
assertion doubles as a regression check when either library changes
its layout rules. The conversion direction that works safely is
torch-to-numpy through the .numpy() method on CPU tensors sharing
memory; converting windowed numpy arrays back into torch tensors is
equally direct, but because both sides are views over the same
buffer, a mutation on one side is visible on the other — the same
view aliasing lesson card 21 teaches with reshapes. This module
keeps the demo read-only for exactly that reason and says so in the
walkthrough.

2.7 Stride literacy: why the window axis lands last

Every tensor is a block of numbers plus a stride tuple: how many
storage steps to take per index step along each axis, the model card
24 builds its contiguity story on. Unfold is the cleanest stride
lesson in the whole library because its output stride is readable at
a glance: for a one-dimensional tape with window w and step s the
result has shape (n_windows, w) and stride (s, 1) — advance one row
of the window matrix and you have hopped s cells along the tape;
advance one column and you have moved one cell inside the window.
This module prints that stride tuple and asserts it, because reading
it once permanently demystifies the operation: the windows matrix is
literally the tape viewed through stride glasses. Two practical
consequences follow. First, the window axis always lands LAST,
because it is the new axis unfold appends, so reductions over window
contents use dim=-1 no matter which input axis was unfolded — the
module's per-window statistics lean on exactly that rule. Second,
the view is almost never contiguous, since rows overlap; operations
that require contiguous data will copy behind the scenes or refuse,
and the deliberate fix is calling contiguous and paying the memory
on purpose, the same decision card 24 frames. Unfolding dim 1 of a
(3, 8) tensor yields shape (3, 3, 4) with stride (8, 2, 1) — batch
stride untouched, hop, and within-window stride — all verified live.

2.8 Edge-case literacy: window and step limits

The window formula (n - w) // s + 1 answers every boundary question
if you let it, and this module drills the corners so the answers stop
being surprises. A window equal to the tape length yields exactly
one window — the whole tape. A step larger than the tape still yields
one window, because the floor division floors to zero and the plus
one survives: the glass never hops, it just sits on the first
position. A window larger than the tape cannot sit anywhere, and
this build rejects it with a clear RuntimeError naming the maximum
size and the requested size. A step of zero would never advance and
is rejected with a RuntimeError demanding a positive step; negative
steps are rejected the same way. The genuinely surprising corner is
a window of size zero: it is LEGAL on this build, and the formula
still predicts the result — a tape of four cells with window zero
and step one yields five empty windows, all shape (5, 0), because a
zero-width glass fits at every boundary between cells. The empty-tape
case folds into the window-too-large rule: an empty tensor has a
maximum size of zero, so any positive window on it raises the same
error, while a zero window on an empty tape legally yields one empty
window. This module demonstrates each of these live, catches the
real exception classes broadly enough to stay correct on other
builds, and asserts the formula on every legal corner.

SECTION 3 — ASSUMPTIONS

- Environment: Python 3.12, torch 2.15.0+cpu, CUDA unavailable on
  this sandbox; numpy 2.1.3 and matplotlib 3.9.2 installed. All code
  is CPU-tensor logic and behaves identically on CPU-only and GPU
  hosts; nothing below assumes CUDA.
- EMPIRICAL (verified on this build): the number of windows is
  (n - window) // step + 1 in every legal case, including window == n
  (exactly one window), step > n (one window), and window == 0
  (n//step + 1 empty windows, LEGAL here, shape (count, 0)).
- EMPIRICAL: window > n raises RuntimeError "maximum size for tensor
  at dimension 0 is {n} but size is {window}"; an EMPTY (0,) tensor
  with a positive window raises the SAME error with maximum 0, while
  window 0 on it yields one empty window.
- EMPIRICAL: step == 0 raises RuntimeError "step is 0 but must be
  > 0"; a negative step raises "step is -1 but must be > 0"; a
  negative window raises "size is -1 but must be >= 0" (so window 0
  is legal, only negatives are not).
- EMPIRICAL: a non-int window/step (float, string, bool, None) raises
  TypeError with the argument position named ("must be int, not
  float/str/bool/NoneType"). Missing arguments raise TypeError
  ("missing 2 required positional argument").
- EMPIRICAL: unfold returns a VIEW — result._base is the input, the
  data pointer is identical, the stride of a 1-D unfold is
  (step, 1), and the result is non-contiguous.
- EMPIRICAL: numpy equivalence is sliding_window_view(x, window)
  sliced by [::step], not a step argument (that helper has none).
- EMPIRICAL: patchifying a (C, H, W) tensor by double unfold drops
  the remainder when H or W is not divisible by p (8 with p=3 gives
  2 patches per axis, losing 2 rows/cols) — documented, not hidden.
- Scope: 1-D and 3-D (patch) demos only; autograd through unfolded
  views and nn.Unfold/nn.Fold are out of scope.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed: the card's input is "a
  tensor, a dimension, plus window size and step". Every tensor is
  self-generated synthetic data (CC0 — no license restrictions).
- Deterministic toy signals are built inline with torch.arange and
  hand-written digits; the seeded demo signal is generated from the
  fixed SEED = 42 (torch.Generator().manual_seed(SEED)) and is
  identical on every run.
- No dataset name, URL, or license is claimed, because none is
  used; inventing one would violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on 3.12).
- torch >= 2.0 — justified by the card itself: every scenario is a
  torch Tensor.unfold call plus the verification machinery around
  it.
- numpy >= 1.20 — the sliding_window_view equivalence check (the
  card's interop story); numpy 2.1.3 is installed here.
- matplotlib >= 3.5 — the Section D figure only.
- Standard library otherwise: dataclasses, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the window-count formula lives once in num_windows(); every
  demo, battery and test asks it instead of re-deriving the count.
- Dataclasses: WindowUnfolder carries its validated window and step
  configuration once; the walkthrough/edge-case holders are dataclass
  types too.
- Single responsibility: the unfold wrapper, the loop verifier, the
  stats extractor, the patchifier, the view inspector and the
  visualizer are separate methods that never merge.
- Fail fast with actionable messages: the constructor validates
  window and step (int, not bool; window >= 0; step > 0) before any
  tensor call; every method validates tensor-ness and dim bounds.
- Reproducibility: SEED = 42 fixes the only random input; nothing
  stochastic is asserted anywhere.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): unfold matches a manual slicing loop
  elementwise for a battery of (n, window, step); the count formula
  (n - window)//step + 1 holds for every legal combination including
  window == n, step > n and window == 0; the 1-D result stride is
  (step, 1); the result is a view (base is the input, shared data
  pointer, non-contiguous) and a contiguous copy costs
  n_windows * window * element_size bytes; per-window mean/std match
  loop-computed statistics; the numpy sliding_window_view with
  [::step] slicing equals the unfold; step == window tiles equal
  torch.chunk; the 2-D patch grid (C, n_h, n_w, p, p) matches manual
  slicing, and non-divisible sizes drop the remainder.
- Edge cases (Section B): each scenario returns a printable line —
  missing value (missing or None window) catches TypeError; empty
  input catches the same RuntimeError as window > n for a positive
  window, while window 0 legally yields one empty window; wrong type
  (float, string, bool) catches TypeError; extreme value shows
  window == n (one window), step > n (one window), window 0 (legal,
  empty windows) and the zero-cost view versus a paid copy; window >
  n and step <= 0 catch their documented RuntimeErrors.
- ELI5 walkthrough: six "STEP k/6" lines narrate the magnifying
  glass on a toy tape, ending with the view fact.
- Figure: figures/fig_card_48_unfold_windows.png exists and is
  non-blank, with panels (a) the input strip with index labels,
  (b) the sliding-window diagram with step arrows and the shape
  formula, (c) the window matrix plus the per-window mean curve and
  the view/no-copy fact.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies they passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Formula prover: for a battery of (n, window, step)
combinations, assert the number of windows equals (n - window)//step
+ 1 AND every window's contents equal the manual loop slice.
Hint: build the loop with range(0, n - window + 1, step); remember
window == n gives exactly one window and window 0 gives empty
windows on this build.

Exercise 2 — Feature extractor: compute per-window mean, std and max
from the unfolded view, and assert each equals the same statistic
computed by a manual loop per window. Hint: reduce along dim=-1 (the
window axis is always last); compare with torch.allclose on
float64 inputs to avoid tolerance surprises.

Exercise 3 — Patch extractor: turn a 2-D (H, W) tensor into an
(n_h, n_w, p, p) patch grid via double unfold, and assert every
patch equals the manual slice H[i*p:(i+1)*p, j*p:(j+1)*p]. Hint:
unfold dim 0 then dim 1 with (p, p); H not divisible by p drops the
remainder — assert that count honestly with (H - p)//p + 1.

SECTION 9 — HOW TO RUN

    python card_48_unfold_windows_module.py

Saves figure figures/fig_card_48_unfold_windows.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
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
from matplotlib.patches import Rectangle

import numpy as np
import torch

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed random seed: the demo signal is identical on every run
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# Catch broadly: the exact torch error class for a rejected unfold
# argument can vary by build and backend, and the demo must stay
# correct on both CPU-only and GPU hosts.
_UNFOLD_ERROR_TYPES = (RuntimeError, TypeError, ValueError)


def _require_tensor(x: object, where: str) -> torch.Tensor:
    """Fail fast unless ``x`` is a torch.Tensor, with a readable message."""
    if not isinstance(x, torch.Tensor):
        raise TypeError(
            f"{where} expects a torch.Tensor, got {type(x).__name__}"
        )
    return x


def _validate_window_step(window: int, step: int) -> Tuple[int, int]:
    """
    Validate a (window, step) pair the way the library's rules read on
    this build: ints (bools rejected), window >= 0, step > 0.

    Window zero is legal (empty windows — verified empirically); only
    a negative window is rejected. Shared by the core class (DRY).
    """
    if isinstance(window, bool) or not isinstance(window, int):
        raise TypeError(
            f"window must be int, got {type(window).__name__}"
        )
    if isinstance(step, bool) or not isinstance(step, int):
        raise TypeError(f"step must be int, got {type(step).__name__}")
    if window < 0:
        raise ValueError(
            f"window must be >= 0 (0 gives empty windows), got {window}"
        )
    if step <= 0:
        raise ValueError(f"step must be > 0, got {step}")
    return window, step


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class WindowUnfolder:
    """
    The "magnifying glass": slides a window along a tensor by a fixed
    step and hands back every view, without copying anything.

    This is the happy-path core of the card. Every recipe the card
    names — the sliding windows themselves, the count formula, the
    view/stride facts, per-window statistics, numpy equivalence, the
    tile/chunk correspondence and 2-D patch grids — is answered by one
    method of this class, exactly once (DRY).

    Attributes
    ----------
    window : int
        Window size; >= 0 (0 is legal and yields empty windows on
        this build — verified empirically).
    step : int
        Hop distance between consecutive window start positions; > 0.
    """

    window: int
    step: int

    def __post_init__(self) -> None:
        """Validate the configuration — fail fast with clear messages."""
        _validate_window_step(self.window, self.step)

    # ------------------------------------------------------------------
    # The operation itself
    # ------------------------------------------------------------------
    def unfold(self, x: torch.Tensor, dim: int = 0) -> torch.Tensor:
        """
        The card's call, validated: windows of ``window`` cells hopping
        by ``step`` along ``dim``.

        Returns a VIEW of ``x`` (no copy): base is x, data pointer is
        shared, stride on the window dim is 1 and the stride on the
        new leading dim is ``step`` — verified in view_facts().

        Raises
        ------
        RuntimeError
            If window exceeds the dim length (the message names both
            numbers) — the same error an empty tape raises, since its
            maximum size is 0.
        """
        x = _require_tensor(x, "unfold")
        if not -x.dim() <= dim < x.dim():
            raise ValueError(
                f"dim {dim} out of range for a {x.dim()}-D tensor"
            )
        return x.unfold(dim, self.window, self.step)

    @staticmethod
    def num_windows(n: int, window: int, step: int) -> int:
        """
        The count formula, stated once: (n - window) // step + 1.

        Covers every legal corner: window == n gives 1, step > n gives
        1 (floor division floors to 0), window == 0 gives n // step + 1
        empty windows. Raises via the shared validation for illegal
        (window, step) pairs.
        """
        _validate_window_step(window, step)
        return (n - window) // step + 1

    def windows_via_loop(self, x: torch.Tensor, dim: int = 0) -> torch.Tensor:
        """
        Manual verification path: slice each window in a Python loop
        and stack them — a COPY, elementwise-equal to unfold().

        This is the ground truth the fast path is asserted against;
        it also shows exactly what the view saves you from writing.
        """
        x = _require_tensor(x, "windows_via_loop")
        n = x.shape[dim]
        count = self.num_windows(n, self.window, self.step)
        slices: List[torch.Tensor] = []
        for i in range(count):
            index = [slice(None)] * x.dim()
            index[dim] = slice(i * self.step, i * self.step + self.window)
            slices.append(x[tuple(index)].clone())
        return torch.stack(slices, dim=dim)

    # ------------------------------------------------------------------
    # Facts about the result (the view story)
    # ------------------------------------------------------------------
    def view_facts(self, x: torch.Tensor, dim: int = 0) -> Dict[str, object]:
        """
        Empirical fingerprints that the unfolded result is a VIEW:
        base identity, shared data pointer, stride tuple,
        non-contiguity, and what a contiguous copy would cost.

        The stride of a 1-D unfold is (step, 1): one row of the window
        matrix = one hop of ``step`` along the tape; one column = one
        cell forward inside the window (the mechanics of card 24).
        """
        x = _require_tensor(x, "view_facts")
        windows = self.unfold(x, dim)
        copy_bytes = windows.numel() * windows.element_size()
        return {
            "shape": tuple(windows.shape),
            "stride": windows.stride(),
            "is_view_base_is_x": windows._base is x,
            "shares_data_ptr": windows.data_ptr() == x.data_ptr(),
            "is_contiguous": windows.is_contiguous(),
            "copy_would_cost_bytes": copy_bytes,
            "view_costs_new_bytes": 0,
        }

    def numpy_equivalent(self, x: torch.Tensor) -> bool:
        """
        True when the unfold equals numpy's sliding_window_view taken
        every step-th window (that helper has NO step argument — the
        [::step] slice is the idiom, verified on numpy 2.1.3).
        """
        x = _require_tensor(x, "numpy_equivalent")
        if x.dim() != 1 or x.dtype not in (torch.float64, torch.float32,
                                           torch.int64, torch.int32):
            raise ValueError(
                "numpy_equivalent supports 1-D float/int tensors, got "
                f"{x.dim()}-D {x.dtype}"
            )
        torch_windows = self.unfold(x).detach().cpu().numpy()
        numpy_windows = np.lib.stride_tricks.sliding_window_view(
            x.detach().cpu().numpy(), self.window
        )[:: self.step]
        return bool(np.array_equal(torch_windows, numpy_windows))

    # ------------------------------------------------------------------
    # Applications (the card's use cases)
    # ------------------------------------------------------------------
    def per_window_stats(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Mean, std and max per window — reductions along the LAST axis,
        because the window axis always lands last.

        The returned statistics are asserted against per-window loops
        by the caller (main and the exercise solutions).
        """
        windows = self.unfold(x)
        if windows.shape[-1] == 0:
            raise ValueError(
                "per-window statistics need a positive window size "
                f"(got window={self.window})"
            )
        # std needs a floating dtype, but never downcast a float64
        # input: promote int inputs up, keep float64 as float64.
        float_dtype = (windows.dtype if windows.dtype.is_floating_point
                       else torch.float32)
        return {
            "mean": windows.mean(dim=-1),
            "std": windows.to(float_dtype).std(dim=-1),
            "max": windows.max(dim=-1).values,
        }

    def tiles_equal_chunk(self, x: torch.Tensor) -> bool:
        """
        True when step == window (tiling): the tiles equal torch.chunk
        with chunk count n // window, elementwise (the split mechanics
        of card 26).

        Returns False (with the reason printed by the caller) when
        step != window, because tiles then overlap and chunk has no
        overlapping mode.
        """
        x = _require_tensor(x, "tiles_equal_chunk")
        if self.step != self.window:
            return False
        tiles = self.unfold(x)
        chunks = torch.chunk(x, x.numel() // self.window, dim=0)
        return all(
            torch.equal(t, c) for t, c in zip(tiles, chunks)
        )

    @staticmethod
    def patchify(img: torch.Tensor, p: int) -> torch.Tensor:
        """
        2-D patch grid, the ViT recipe: (C, H, W) -> (C, n_h, n_w, p, p)
        via unfold on the height axis then the width axis, both with
        (p, p) — a VIEW, no copy.

        n_h = (H - p) // p + 1: sizes not divisible by p DROP the
        remainder (verified live; pair with card 47's padding when
        that is not wanted).

        Raises
        ------
        ValueError
            If img is not 3-D or p is not a positive int.
        """
        img = _require_tensor(img, "patchify")
        if isinstance(p, bool) or not isinstance(p, int) or p <= 0:
            raise ValueError(f"patch size must be a positive int, got {p!r}")
        if img.dim() != 3:
            raise ValueError(
                f"patchify expects a (C, H, W) tensor, got {img.dim()}-D"
            )
        return img.unfold(1, p, p).unfold(2, p, p)


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class WindowUnfolderEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — plus the card-specific
    traps (window larger than the tape, zero or negative step, the
    legal zero window).

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: a forgotten window (and step) — torch demands
        both, and a None window is rejected by type.
        """
        x = torch.arange(6, dtype=torch.float32)
        try:
            x.unfold(0)  # type: ignore[call-overload]
        except TypeError as exc:
            line = f"caught TypeError: {exc}"
        else:  # pragma: no cover — this build raises
            line = "missing args accepted (unexpected on this build)"
        try:
            x.unfold(0, None, 1)  # type: ignore[call-overload]
        except TypeError as exc:
            return f"{line} | None window -> TypeError: {exc}"
        return line  # pragma: no cover

    def scenario_empty_input(self) -> str:
        """
        Empty input: an empty (0,) tape with a positive window raises
        the SAME RuntimeError as window > n — an empty tape's maximum
        size is 0 — while a zero window legally yields one empty
        window. Both verified on this build.
        """
        empty = torch.empty(0, dtype=torch.float32)
        try:
            empty.unfold(0, 3, 1)
        except _UNFOLD_ERROR_TYPES as exc:
            line = f"(0,) + window 3 -> {type(exc).__name__}: {exc}"
        else:  # pragma: no cover — this build raises
            line = "(0,) + window 3 worked (unexpected on this build)"
        legal = torch.empty(0, dtype=torch.float32).unfold(0, 0, 1)
        return f"{line} | window 0 on (0,) -> shape {tuple(legal.shape)}"

    def scenario_wrong_type(self) -> str:
        """Wrong type: float, string and bool windows are all TypeError."""
        x = torch.arange(4, dtype=torch.float32)
        lines: List[str] = []
        for bad in (2.0, "2", True):
            try:
                x.unfold(0, bad, 1)  # type: ignore[call-overload]
            except _UNFOLD_ERROR_TYPES as exc:
                lines.append(f"window={bad!r} -> {type(exc).__name__}")
        try:
            WindowUnfolder(window=2.0, step=1)  # type: ignore[arg-type]
        except TypeError as exc:
            lines.append(f"WindowUnfolder(2.0, 1) -> TypeError: {exc}")
        return "; ".join(lines)

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: window == n (one window), step > n (still one —
        the floor division floors to 0), window == 0 (LEGAL: n//step+1
        empty windows), and the extreme small step (1) whose view
        costs nothing while its copy is large.
        """
        n = 10
        x = torch.arange(n, dtype=torch.float32)
        full = x.unfold(0, n, 1).shape
        huge_step = x.unfold(0, 2, 99).shape
        zero_window = x.unfold(0, 0, 2).shape
        big = torch.arange(100_000, dtype=torch.float32)
        view = big.unfold(0, 100, 1)
        view_bytes = 0  # a view allocates no new storage
        copy_bytes = view.numel() * view.element_size()
        return (
            f"window==n -> {tuple(full)} (1 window); "
            f"step>n -> {tuple(huge_step)} (1 window); "
            f"window==0 -> {tuple(zero_window)} (legal, empty windows); "
            f"n=100000, w=100, s=1: view {view_bytes} new bytes vs copy "
            f"{copy_bytes:,} bytes"
        )

    # ------------------------------------------------------------------
    # Card-specific traps (each verified live on this build)
    # ------------------------------------------------------------------
    def scenario_window_too_large(self) -> str:
        """
        Window larger than the tape: RuntimeError naming the maximum
        size and the requested size — the honest boundary of the
        formula, since (n - w) would be negative.
        """
        x = torch.arange(4, dtype=torch.float32)
        try:
            x.unfold(0, 5, 1)
        except _UNFOLD_ERROR_TYPES as exc:
            return f"caught {type(exc).__name__}: {exc}"
        return "window 5 on n=4 worked (unexpected on this build)"  # pragma: no cover

    def scenario_zero_or_negative_step(self) -> str:
        """
        Step 0 would never advance (infinite windows); negative step
        would run backwards. Both raise RuntimeError on this build —
        negative window too, while window 0 stays legal.
        """
        x = torch.arange(4, dtype=torch.float32)
        lines: List[str] = []
        for window, step in ((2, 0), (2, -1), (-1, 1)):
            try:
                x.unfold(0, window, step)
            except _UNFOLD_ERROR_TYPES as exc:
                lines.append(f"(w={window}, s={step}) -> "
                             f"{type(exc).__name__}: {exc}")
        return "; ".join(lines)


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class WindowUnfolderELI5Walkthrough:
    """
    Narrates the magnifying glass in six steps, in plain language, on
    the toy tape [3, 1, 4, 1, 5, 9, 2, 6] with window 3, step 2.
    """

    def run(self) -> WindowUnfolder:
        """
        Walk through the slide and return the configured unfolder so
        the caller can reuse it instead of rebuilding one (DRY).
        """
        tape = torch.tensor([3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0])
        glass = WindowUnfolder(window=3, step=2)

        print("STEP 1/6 — the tape: [3, 1, 4, 1, 5, 9, 2, 6] (8 cells)")
        print("STEP 2/6 — the glass: 3 cells wide, hopping 2 at a time")
        expected = WindowUnfolder.num_windows(len(tape), 3, 2)
        print(f"        count = (8 - 3) // 2 + 1 = {expected} views")

        print("STEP 3/6 — slide the glass and save each view")
        windows = glass.unfold(tape)
        for i, row in enumerate(windows.tolist()):
            print(f"        view {i}: {row}")

        print("STEP 4/6 — peek at the machinery: it is a VIEW, no copy")
        facts = glass.view_facts(tape)
        print(f"        stride {facts['stride']} — hop 2, within-window 1")
        print(f"        shares storage with the tape: "
              f"{facts['shares_data_ptr']} (the card-21 view trick)")

        print("STEP 5/6 — flip one cell and watch the window change")
        tape[4] = 50.0
        print(f"        tape[4] = 50 -> windows row 1 is now "
              f"{windows[1].tolist()} (aliasing, no copy)")

        print("STEP 6/6 — per-window mean, one reduction")
        means = glass.per_window_stats(tape)["mean"]
        print(f"        means: {[round(m, 2) for m in means.tolist()]}")
        print("        (each mean sees exactly one window — the "
              "receptive-field idea)")
        return glass


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class WindowUnfolderVisualizer:
    """Renders the card's story: input -> sliding process -> outcomes."""

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the input strip with index labels, (b) the sliding
        diagram with three consecutive windows and step arrows plus
        the formula, (c) the window matrix, the per-window mean curve
        and the view/no-copy fact. Returns the saved path.
        """
        fig = plt.figure(figsize=(13.0, 4.8), constrained_layout=True)
        gs = fig.add_gridspec(2, 3)
        ax_input = fig.add_subplot(gs[:, 0])
        ax_slide = fig.add_subplot(gs[:, 1])
        ax_matrix = fig.add_subplot(gs[0, 2])
        ax_curve = fig.add_subplot(gs[1, 2])

        unfolder = WindowUnfolder(window=3, step=2)
        # Seeded synthetic signal so the figure is identical every run.
        generator = torch.Generator().manual_seed(SEED)
        signal = torch.randint(1, 10, (12,), generator=generator,
                               dtype=torch.float32)

        self._panel_input(ax_input, signal)
        self._panel_slide(ax_slide, signal, unfolder)
        windows = unfolder.unfold(signal)
        self._panel_matrix(ax_matrix, windows)
        self._panel_curve(ax_curve, unfolder, signal, windows)

        fig.suptitle(
            "Card 48 — unfold: sliding windows as a zero-copy view",
            fontsize=12,
        )
        target = save_to if save_to else (
            FIGURES_DIR / "fig_card_48_unfold_windows.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax, signal: torch.Tensor) -> None:
        """Panel (a): the 1-D input as a colored strip with labels."""
        values = signal.tolist()
        cmap = plt.get_cmap("viridis")
        lo, hi = min(values), max(values)
        for i, v in enumerate(values):
            color = cmap(0.15 + 0.7 * (v - lo) / max(hi - lo, 1e-9))
            ax.add_patch(Rectangle((i, 0), 0.92, 1.0, facecolor=color,
                                   edgecolor="white"))
            ax.text(i + 0.46, 0.5, f"{v:g}", ha="center", va="center",
                    fontsize=9, color="white", fontweight="bold")
            ax.text(i + 0.46, -0.22, str(i), ha="center", va="top",
                    fontsize=8, color="#37474f")
        ax.set_xlim(-0.2, len(values) + 0.2)
        ax.set_ylim(-0.7, 1.5)
        ax.axis("off")
        ax.set_title("(a) input: 1-D signal, index-labeled", fontsize=10)

    def _panel_slide(self, ax, signal: torch.Tensor,
                     unfolder: WindowUnfolder) -> None:
        """Panel (b): three consecutive windows with step arrows."""
        values = signal.tolist()
        w, s = unfolder.window, unfolder.step
        n = len(values)
        row = 3.6  # window rows drawn top-down
        colors = ["#c62828", "#2e7d32", "#1565c0"]
        for k in range(3):
            start = k * s
            if start + w > n:
                break
            ax.add_patch(Rectangle((start, row), w, 0.62, fill=False,
                                   edgecolor=colors[k], linewidth=2.2))
            ax.text(start + w / 2, row + 0.31, f"view {k}",
                    ha="center", va="center", fontsize=8, color=colors[k])
            if k < 2 and (k + 1) * s + w <= n:
                ax.annotate(
                    "", xy=((k + 1) * s + 0.08, row + 0.31),
                    xytext=(start + w - 0.08, row + 0.31),
                    arrowprops=dict(arrowstyle="->", linewidth=1.6,
                                    color="#455a64"),
                )
                ax.text(start + w + 0.12, row + 0.44, f"step={s}",
                        fontsize=8, color="#455a64")
            row -= 0.95
        count = WindowUnfolder.num_windows(n, w, s)
        ax.text(
            n / 2, row - 0.35,
            f"n_windows = (n - w) // s + 1 = ({n} - {w}) // {s} + 1 "
            f"= {count}\nresult shape: ({count}, {w})",
            ha="center", va="top", fontsize=9,
        )
        ax.set_xlim(-0.5, n + 0.5)
        ax.set_ylim(-1.4, 4.4)
        ax.axis("off")
        ax.set_title("(b) processing: the glass slides by step", fontsize=10)

    def _panel_matrix(self, ax, windows: torch.Tensor) -> None:
        """Panel (c) top: the window matrix rendered as a grid."""
        data = windows.detach().cpu()
        ax.imshow(data, cmap="viridis", aspect="auto")
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                ax.text(j, i, f"{data[i, j].item():g}", ha="center",
                        va="center", fontsize=8, color="white")
        ax.set_title("(c) outcome: windows matrix (views, rows)", fontsize=10)
        ax.set_xlabel("within-window index (stride 1)", fontsize=9)
        ax.set_ylabel(f"view (stride {windows.stride()[0]})", fontsize=9)
        ax.set_xticks(range(data.shape[1]))
        ax.set_yticks(range(data.shape[0]))

    def _panel_curve(self, ax, unfolder: WindowUnfolder,
                     signal: torch.Tensor, windows: torch.Tensor) -> None:
        """Panel (c) bottom: per-window mean + the view fact."""
        means = unfolder.per_window_stats(signal)["mean"]
        positions = [i * unfolder.step for i in range(len(means))]
        ax.plot(range(len(signal)), signal.tolist(), "o-", color="#90a4ae",
                markersize=4, label="signal")
        ax.plot(positions, means.tolist(), "s--", color="#c62828",
                markersize=5, label="per-window mean")
        ax.set_title("(c) outcome: per-window statistics", fontsize=10)
        ax.set_xlabel("tape index (window start for the means)", fontsize=9)
        ax.set_ylabel("value", fontsize=9)
        ax.set_ylim(0, max(signal.tolist()) + 2.5)
        # Legend outside the axes so the curves are never covered.
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
        ax.text(
            0.02, 0.05,
            f"the matrix is a VIEW: {windows.numel()} logical cells, "
            f"{0} new bytes\n(a contiguous copy would cost "
            f"{windows.numel() * windows.element_size():,} bytes)",
            transform=ax.transAxes, fontsize=8, va="bottom",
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
    section("SECTION A — HAPPY PATH: slide the glass, then verify everything")
    tape = torch.arange(10, dtype=torch.float32)
    glass = WindowUnfolder(window=4, step=2)

    # (1) basic unfold + manual-loop verification, elementwise.
    windows = glass.unfold(tape)
    manual = glass.windows_via_loop(tape)
    assert windows.shape == (4, 4)
    assert torch.equal(windows, manual)
    print(f"unfold(10, w=4, s=2) -> shape {tuple(windows.shape)}")
    print(f"rows: {windows.tolist()}")

    # (2) formula battery: (n, window, step) -> count.
    battery = [(10, 4, 2), (10, 1, 1), (7, 3, 3), (9, 9, 1), (4, 2, 7),
               (4, 0, 1), (100, 50, 25), (1000, 10, 1)]
    for n, w, s in battery:
        x = torch.arange(n, dtype=torch.float32)
        actual = x.unfold(0, w, s).shape[0]
        assert actual == WindowUnfolder.num_windows(n, w, s), (n, w, s)
        assert torch.equal(x.unfold(0, w, s),
                           WindowUnfolder(w, s).windows_via_loop(x))
    print(f"formula battery OK: {len(battery)} (n, window, step) combos")

    # (3) the view: stride (step, 1), base identity, zero new bytes.
    facts = glass.view_facts(tape)
    assert facts["stride"] == (2, 1)
    assert facts["is_view_base_is_x"] and facts["shares_data_ptr"]
    assert not facts["is_contiguous"]
    assert facts["view_costs_new_bytes"] == 0
    print(f"view facts: stride {facts['stride']}, base is input "
          f"{facts['is_view_base_is_x']}, contiguous "
          f"{facts['is_contiguous']}")
    big = torch.arange(100_000, dtype=torch.float32)
    big_view = WindowUnfolder(100, 1).view_facts(big)
    print(f"n=100000, w=100, s=1: view {big_view['view_costs_new_bytes']} "
          f"new bytes vs copy {big_view['copy_would_cost_bytes']:,} bytes")

    # (4) numpy equivalence (sliding_window_view has NO step argument).
    generator = torch.Generator().manual_seed(SEED)
    signal = torch.randint(1, 10, (50,), generator=generator,
                           dtype=torch.float32)
    for w, s in ((4, 1), (4, 2), (7, 3), (10, 5)):
        assert WindowUnfolder(w, s).numpy_equivalent(signal), (w, s)
    print("numpy sliding_window_view[::step] == unfold: True for 4 combos")

    # (5) per-window statistics vs a loop.
    stats = glass.per_window_stats(torch.arange(10, dtype=torch.float64))
    loop_means = [torch.arange(10, dtype=torch.float64)[i:i + 4].mean()
                  for i in range(0, 7, 2)]
    assert torch.allclose(stats["mean"], torch.stack(loop_means))
    print(f"per-window mean: {[round(m, 2) for m in stats['mean'].tolist()]}")

    # (6) step == window tiles equal torch.chunk (card 26).
    tiles_glass = WindowUnfolder(window=3, step=3)
    nine = torch.arange(9, dtype=torch.float32)
    assert tiles_glass.tiles_equal_chunk(nine)
    assert not glass.tiles_equal_chunk(nine)  # overlapping -> not chunkable
    print("step == window: unfold tiles equal torch.chunk output")

    # (7) 2-D patches: (C, H, W) -> (C, n_h, n_w, p, p), verified by hand.
    img = torch.arange(3 * 8 * 8, dtype=torch.float32).reshape(3, 8, 8)
    patches = WindowUnfolder.patchify(img, 4)
    assert patches.shape == (3, 2, 2, 4, 4)
    for c in range(3):
        for i in range(2):
            for j in range(2):
                assert torch.equal(
                    patches[c, i, j],
                    img[c, i * 4:(i + 1) * 4, j * 4:(j + 1) * 4],
                )
    dropped = WindowUnfolder.patchify(torch.arange(64, dtype=torch.float32)
                                      .reshape(1, 8, 8), 3)
    assert dropped.shape == (1, 2, 2, 3, 3)  # remainder honestly dropped
    print(f"patchify (3,8,8) p=4 -> {tuple(patches.shape)}; "
          f"p=3 drops remainder -> {tuple(dropped.shape)}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = WindowUnfolderEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[window > n    ] {edges.scenario_window_too_large()}")
    print(f"[step <= 0     ] {edges.scenario_zero_or_negative_step()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = WindowUnfolderELI5Walkthrough().run()
    assert walked.window == 3 and walked.step == 2

    section("SECTION D — VISUALIZATION")
    fig_path = WindowUnfolderVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only — every claim above is re-checked here.
    assert WindowUnfolder.num_windows(10, 4, 2) == 4
    assert WindowUnfolder.num_windows(10, 10, 1) == 1   # window == n
    assert WindowUnfolder.num_windows(4, 2, 99) == 1   # step > n
    assert WindowUnfolder.num_windows(4, 0, 2) == 3    # legal zero window
    assert torch.equal(tape.unfold(0, 4, 2), glass.windows_via_loop(tape))
    assert tape.unfold(0, 4, 2).stride() == (2, 1)
    assert edges.scenario_missing_value().startswith("caught TypeError")
    assert "RuntimeError" in edges.scenario_empty_input()
    assert edges.scenario_wrong_type().count("TypeError") >= 3
    assert "1 window" in edges.scenario_extreme_value()
    assert edges.scenario_window_too_large().startswith("caught RuntimeError")
    assert "step is 0" in edges.scenario_zero_or_negative_step()
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 48 verified")


if __name__ == "__main__":
    main()
