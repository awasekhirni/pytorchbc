"""
====================================================================
 Module Card 03 — Initialize zero, ones, and empty tensors
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Opening a fresh notebook explains the whole family: zeros hands you
blank pages, ones hands you pages pre-stamped with a 1, and empty
hands you whatever scribble-covered paper the binder had lying
around, which is fast but unpredictable. The stamping is the price:
blank and pre-stamped pages take time to prepare — work that grows
with the page count — while scribbled pages are handed over
instantly because nobody prepared them first. This module builds a
factory that orders all three kinds of paper, always states the
paper type explicitly, and proves why scribbled pages must be
written over before they are read. It also shows the order desk
refusing impossible requests: ask for forty gigabytes of paper and
the binder declines instantly instead of freezing the whole store.
The rule it teaches fits in one sentence: pay for clean pages when
values matter, and take scribbled pages only when every page is
about to be rewritten.

SECTION 2 — USE CASES

2.1 Pre-allocating gradient or accumulator buffers before a loop

Training loops accumulate: gradient buffers, running loss sums,
momentum terms, and attention statistics all grow one step at a
time, and allocating storage inside the loop is the classic
mistake. Every allocation inside a hot loop costs allocator work,
fragments memory, and — worse on accelerators — forces the
framework to synchronize while a new block is found. Pre-allocating
with zeros before the loop starts fixes all three: the buffer
exists once, its contents are guaranteed to start at exactly zero,
and the loop body only ever reads and writes memory that is already
owned. Guaranteed matters and separates zeros from empty: an
accumulator that starts from garbage silently corrupts the first
step, because the first addition mixes real values with whatever
bytes the allocator handed back. The card's benchmark metric names
the check directly — correctness of the initial fill — and a
zeros-allocated buffer passes it by construction. Shape comes from
the model's own architecture: a gradient buffer matches the
parameter shape, and a loss accumulator is usually a scalar or a
per-class vector, so the shape tuple is written once beside the
model definition instead of being re-derived every step. This
module's factory wraps the pattern with validation, so a typo such
as a negative dimension fails at setup time, before the expensive
training run begins, not three hours into it. Explicit dtypes keep
every buffer aligned with the parameters it will hold.

2.2 Creating masks initialized to ones (all-True) for attention

Attention and masking layers lean on tensors whose starting value
is one: additive attention masks, dilated-convolution feature masks,
loss weighting over padded tokens, and keep-everything defaults
before a rule carves exceptions out of them. ones is the allocator
for that job — every element is written with the same known value
before the caller sees the tensor, so the first read is
trustworthy. The explicit dtype argument is where beginners get
bitten, and the card's cons list names the trap: the default dtype
is float32, not an integer type, so a plain ones(4) is a float
tensor even though every value looks like the integer 1. A mask that
will be combined with integer indices or used as a multiplication
weight needs the dtype chosen on purpose — bool for a logical
all-true mask, or float32 when the mask multiplies probabilities.
The module demonstrates the surprise directly: bare ones come back
float32, while the factory's always-explicit dtype discipline makes
every allocation state its type in the constructor. Mask shapes
follow the tensor being masked, which is where the like-siblings
shine: ones_like(features) clones shape, dtype, and device from an
existing tensor, so a mask can never drift out of sync with the
features it protects when a model's hidden dimension changes
mid-refactor. The walkthrough shows a small all-true mask, then how
slicing carves the exceptions into it.

2.3 Allocating scratch tensors with torch.empty for later in-place fill

empty is the fastest allocator in the family because it skips the
only expensive part of allocation: initialization. zeros and ones
must write every element before returning — O(N) work over the
whole tensor — while empty only obtains the memory block and hands
it back immediately, leaving whatever bytes were already there.
That speed is exactly why the card's cons list carries a warning in
bold letters: the values in an empty tensor are garbage, they
differ run to run and machine to machine, and reading them before
writing is undefined behaviour that quietly breaks reproducibility.
The correct pattern, which the walkthrough demonstrates step by
step, is allocate-then-immediately-overwrite: reserve the block with
empty, then fill every element in place — through fill_, normal_,
uniform_, a slicing assignment, or by passing the block as an output
buffer to a kernel that writes all of it — before the first read.
In-place fills into a pre-allocated block are the intended use:
output buffers for custom kernels, scratch space for intermediate
results inside a step, and large staging tensors that are about to
receive a memcpy. The module's timing panel puts numbers on the
trade: allocating ten million float32 values costs single-digit
milliseconds for zeros and ones but is essentially free for empty.
The safety exercise at the end turns the discipline into code — an
allocator that refuses to return an unread empty tensor.

2.4 Image canvases and channel planes via zeros((H, W, 3))

Image-shaped work — synthetic test images, backgrounds for
augmentation pipelines, segmentation maps, denoising targets — needs
a three-dimensional canvas: height, width, and colour channels. A
zeros canvas of shape (H, W, 3) with an explicit float32 dtype is the
natural starting point: black by construction, zero-initialized so
every later difference is attributable to the code that painted it,
and cheap to allocate at any resolution. The painting itself is the
lesson in slicing: writing a horizontal gradient into the red
channel is one line, canvas[:, :, 0] = torch.linspace(0, 1, W),
because broadcasting stretches a row vector across every row; the
green channel takes a column vector; the blue channel can hold a
constant with a plain scalar assignment. Every pixel touched by
those slices is deterministic — the four canvas corners have exactly
computable values, which makes the canvas assertable in tests
rather than eyeball-only, and the exercise at the end of this module
builds exactly such a factory. The same zeros discipline extends
beyond colour images: feature maps with batch and channel axes,
voxel grids, and spectrogram frames all start life as zero-filled
boxes whose coordinates the developer controls completely. The
validation story matters here too: a shape tuple like (H, W, 3) with
a typo — a negative, a float, a boolean — should fail at allocation
time with a message naming the bad dimension, not hours later
inside a vision pipeline.

2.5 Custom constant fills with torch.full and the *_like siblings

Between everything-is-zero and everything-is-one lives a whole
family of legitimate starting points: a bias vector initialized to a
small constant, a padding value of minus one for ignored labels, a
temperature-scaled mask, or a smoothing kernel full of one-ninth.
full is the allocator for all of them: it writes the same
caller-chosen value into every element before returning, with the
same guarantee zeros and ones give. The dtype rules deserve
attention: full infers the dtype from the fill value when none is
given — an integer 3 gives int64, a decimal 3.5 gives the default
float32, a True gives bool — so the factory's discipline of always
passing dtype explicitly removes a silent surprise. The like
siblings complete the family by copying an existing tensor's
metadata: zeros_like, ones_like, empty_like and full_like reproduce
shape, dtype and device from a template, which is how buffers stay
in sync with the tensors they shadow — a gradient buffer clones its
parameter, an all-ones mask clones its features. The module
demonstrates each sibling against the same template so the
inheritance is visible, and validates the fill value's type: a
string where a number belongs fails fast with a TypeError naming the
expected types, instead of a cryptic message from deep inside the
constructor. Together, full and the like-family cover every
constant-initialization need a model has.

2.6 Planning memory footprints with numel times dtype bytes

The card's benchmark list includes memory footprint alongside
allocation time, and the arithmetic is simple enough to carry in
your head: a tensor costs numel times itemsize bytes, where numel is
the product of the shape tuple and itemsize follows the dtype. A
(32, 224, 224, 3) float32 batch is 32 x 224 x 224 x 3 x 4 — about
nineteen megabytes; the same tensor in float64 doubles to
thirty-eight, and in uint8 it shrinks below five. That
multiplication is the difference between a pipeline that fits
comfortably and one that dies with an out-of-memory error at the
third epoch, because footprints multiply across the batch dimension
faster than intuition tracks. The explicit dtype discipline this
module enforces is therefore a memory decision, not just a
type-safety habit: choosing uint8 for masks, float32 for
activations, and int64 only where indices genuinely need 64 bits
keeps a model's working set within budget. The module prints the
footprint of every allocation it makes, so the numbers appear next
to the shapes that produced them, and the impossible-allocation demo
shows the far end of the same arithmetic — requesting ten billion
float32 elements means forty gigabytes, and the allocator refuses
instantly instead of grinding the machine to death. Planning shapes
with the multiplication in mind converts a mystery into a budget
you can audit in one line.

2.7 Allocation-time budgets — zeros and ones pay O(N), empty does not

Allocation time is the card's first benchmark metric, and the
family splits cleanly along one line: zeros and ones must touch
every element, so their cost grows linearly with the element count,
while empty returns as soon as the allocator hands over a block, in
effectively constant time. The measured difference is dramatic: for
ten million float32 values, zeros and ones cost single-digit
milliseconds while empty is essentially free — the module's outcome
panel shows the three bars side by side on a logarithmic axis with
the honest label that wall-clock numbers are stochastic and
indicative. The engineering rule that follows: when a buffer will be
fully overwritten before its first read, allocate it with empty and
skip paying for an initialization the very next line throws away;
when even a single element might be read before being written, pay
the initialization cost and use zeros or ones. The determinism note
is the companion rule: zeros and ones are deterministic — two calls
with the same arguments produce identical tensors, whatever the
surrounding random state — while empty is not, so a program whose
output depends on an empty tensor's initial contents is a program
with a nondeterministic bug that reproduces differently on every
run and every machine. The scaling exercise at the end measures the
growth across three decades of sizes and plots it, so the linear
trend is something seen on your own machine rather than taken on
faith.

2.8 Failing fast on impossible allocations

Every allocator eventually meets a request it cannot satisfy, and
how it fails decides whether the failure is a five-minute fix or a
five-hour forensic session. Requesting a tensor of ten billion
float32 elements — forty gigabytes — makes the CPU allocator refuse
instantly with a runtime error that names the requested byte count;
the module demonstrates the exact failure and catches it, and the
timing is the teaching point: the refusal is immediate and cheap,
not a freeze followed by a crash. That behaviour is what fail fast
means in practice, and it is the pattern the factory generalizes to
every input it can check locally: a negative dimension is rejected
with a clear ValueError before torch is even called, a float or a
boolean in the shape tuple is rejected with a TypeError naming the
offender, and only genuinely unanswerable questions — how much
memory is free right now — are left to the allocator's own error.
The contrast demonstration matters for beginners because torch's own
messages are terse: zeros with a negative size reports a dimension
error, and the module shows both torch's message and the factory's
friendlier one side by side. Budget arithmetic from the previous
section is the preventive half of the story — impossible allocations
are usually a shape bug, a missing batch dimension, or a duplicated
axis — and validation plus fail-fast refusal is the half that keeps
the bug cheap when prevention fails.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0 (validated
  on 2.15.0+cpu); matplotlib 3.9.x. numpy is deliberately absent:
  this card's input is a shape tuple plus dtype, never an array.
- The demonstration must behave identically on CPU-only hosts (this
  sandbox reports torch.cuda.is_available() == False) and on CUDA
  hosts; the factory branches on torch.cuda.is_available() and every
  assertion is device-independent.
- The factory requires the tuple form for shapes — zeros((2, 3))
  rather than zeros(2, 3) — following the card's implementation
  guide, and every allocation passes dtype explicitly (default
  float32 in the constructor, never silently).
- empty returns uninitialized memory: its values are non-
  reproducible, are displayed for teaching but are never asserted,
  and the safe pattern (overwrite before first read) is enforced in
  Exercise 3.
- The impossible-allocation demo requests 10**10 float32 elements
  (40 GB): on this 4 GiB sandbox the allocator refuses instantly
  with a RuntimeError; on a host with more than 40 GiB free the
  allocation may succeed, in which case it is freed immediately —
  both branches are handled and neither is asserted.
- Wall-clock timings are stochastic, labelled "stochastic —
  indicative" and never asserted.
- The headless sandbox forces the matplotlib Agg backend; figures go
  to files and nothing is displayed. No network, no external data.

SECTION 4 — SOURCE DATASETS

- No dataset exists or is needed: the card's input is "a shape tuple
  plus optional dtype and device; no source data required".
- The shapes, dtypes and fill constants in this module are
  self-generated teaching values (CC0 — no license restrictions),
  and the only non-deterministic values anywhere are the raw bytes
  torch.empty happens to return, which are displayed under an
  explicit "values not guaranteed" label and never asserted.
- SEED = 42 is exported for the solutions file and used here for
  one determinism proof: zeros content does not depend on the global
  RNG state.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself (every scenario is a
  torch factory call).
- matplotlib >= 3.5 (the Section D figure).
- Standard library only, otherwise: time, dataclasses, pathlib,
  typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: shape validation exists exactly once (_validate_shape) and
  every allocator calls it; footprint arithmetic lives in one helper.
- Dataclasses: ConstantTensorFactory and ConstantTensorFactoryEdgeCases
  are dataclass types, trivially instantiable and inspectable.
- Single responsibility: Section A allocates, Section B demonstrates
  failures, Section C teaches, Section D plots — never merged.
- Fail fast with actionable messages: negative dimensions are
  rejected with our own ValueError before torch raises its terser
  RuntimeError; non-int and boolean dimensions are rejected with
  TypeError; torch's own messages are shown alongside for contrast.
- Reproducibility: zeros/ones determinism is asserted (including
  independence from the global RNG state); empty values are never
  asserted; wall-clock timings are printed as indicative only.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): zeros((2, 3)) is float32 with every element
  exactly 0; ones((2, 3)) every element exactly 1; full((2, 2), 2.5)
  every element exactly 2.5; empty((2, 3)) has the right shape and
  dtype but values-not-guaranteed contents (printed with a warning);
  the like-siblings copy shape, dtype and device from a template
  tensor; each allocation's memory footprint is printed.
- Edge cases (Section B): missing shape (None) -> caught TypeError;
  empty shape () -> legal zero-dimensional tensor, and (2, 0) ->
  legal zero-size tensor with numel 0; wrong-type shape ((2.0, 3))
  -> our TypeError plus torch's own for contrast; extreme value
  (10**10 elements) -> caught RuntimeError on this sandbox
  (allocation refused instantly), success branch handled elsewhere;
  negative dimension -> our ValueError early, then torch's own
  RuntimeError for contrast; boolean dimension -> our TypeError
  (bool is an int subclass, but a dimension is a size, not a flag);
  the ones default-dtype surprise -> torch.ones(3) is float32, not
  an integer type.
- Walkthrough (Section C): six "STEP k/6" lines narrate ordering,
  painting and overwriting pages in plain language.
- Figure (Section D): figures/fig_card_03_zeros_ones_empty.png
  exists, non-blank, three titled panels — (a) the requested
  allocations, (b) fill semantics as annotated matrices (empty
  labelled "values not guaranteed"), (c) indicative allocation
  timing bars plus the determinism note.
- Self-checks: main() ends with assertions over every deterministic
  invariant above; a clean exit certifies they all passed. Timing
  values and empty contents are never asserted.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Allocation-time scaling benchmark: measure median
allocation times for zeros, ones and empty across sizes 10^5, 10^6
and 10^7 and plot the scaling. Hint: medians over several repeats;
timings are stochastic — label them indicative and never assert
them, but the element counts you verify are deterministic.

Exercise 2 — Image-canvas factory: build a zeros((H, W, 3)) float32
canvas and paint a two-channel gradient plus a constant channel
using slicing. Hint: broadcast torch.linspace rows and columns into
canvas[:, :, 0] and canvas[:, :, 1]; the four corner pixels are
exactly computable and assertable.

Exercise 3 — Safe allocator with an acknowledgement flag: implement
alloc(shape, fill) that refuses to return an unread empty tensor
unless acknowledge_uninitialized=True is passed. Hint: raise
ValueError naming the flag; delegate the happy paths to the
factory's public zeros / ones / full methods so validation is not
duplicated.

SECTION 9 — HOW TO RUN

    python card_03_zeros_ones_empty_module.py

Saves figure figures/fig_card_03_zeros_ones_empty.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# Agg renders figures straight to files — this sandbox is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed curriculum seed; used for the zeros-vs-RNG determinism proof
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class ConstantTensorFactory:
    """
    The "order desk" for constant tensors: zeros, ones, empty, full
    and their like-siblings, with shapes validated and dtypes always
    explicit.

    Attributes
    ----------
    dtype : torch.dtype
        The dtype every allocation uses unless overridden — the
        always-explicit discipline the card's implementation guide
        demands (never rely on a silent default).
    device : str or None
        Placement for new tensors; None means "pick cuda when
        torch.cuda.is_available() else cpu".
    """

    dtype: torch.dtype = torch.float32
    device: Optional[str] = None

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast with actionable messages."""
        if not isinstance(self.dtype, torch.dtype):
            raise TypeError(
                f"dtype must be a torch.dtype, got {type(self.dtype).__name__}"
            )
        if self.device is not None and not isinstance(self.device, str):
            raise TypeError(
                f"device must be None or str, got {type(self.device).__name__}"
            )

    def effective_device(self) -> str:
        """
        Resolve the placement: an explicit device wins, otherwise the
        first accelerator wins, otherwise the CPU.

        This branch keeps the module correct on CPU-only hosts (this
        sandbox) and on GPU hosts without any hard-coded assumption.
        """
        if self.device is not None:
            return self.device
        return "cuda" if torch.cuda.is_available() else "cpu"

    # ------------------------------------------------------------------
    # Validation (single source of truth for every allocator below)
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_shape(shape: Sequence[int]) -> Tuple[int, ...]:
        """
        Validate a shape specification and return it as a tuple.

        Raises
        ------
        TypeError
            If shape is not a tuple/list (the card's guide prefers the
            explicit tuple form), an element is not an int, or an
            element is a bool — bool is an int subclass, but a
            dimension is a size, not a flag.
        ValueError
            If any dimension is negative — rejected here, before
            torch raises its own terser RuntimeError.
        """
        if not isinstance(shape, (tuple, list)):
            raise TypeError(
                f"shape must be a tuple or list of ints, got "
                f"{type(shape).__name__} (prefer the tuple form, e.g. (2, 3))"
            )
        for dim in shape:
            if isinstance(dim, bool):
                raise TypeError(
                    "bool is not a valid dimension: True would look like 1 "
                    "to isinstance, but a dimension is a size, not a flag"
                )
            if not isinstance(dim, int):
                raise TypeError(
                    f"dimensions must be int, got {type(dim).__name__}"
                )
            if dim < 0:
                raise ValueError(
                    f"dimensions must be non-negative, got {dim}"
                )
        return tuple(shape)

    # ------------------------------------------------------------------
    # The four constant allocators
    # ------------------------------------------------------------------
    def zeros(self, shape: Sequence[int]) -> torch.Tensor:
        """Blank pages: every element written to exactly 0. Deterministic."""
        return torch.zeros(self._validate_shape(shape), dtype=self.dtype,
                           device=self.effective_device())

    def ones(self, shape: Sequence[int]) -> torch.Tensor:
        """Pre-stamped pages: every element written to exactly 1. Deterministic."""
        return torch.ones(self._validate_shape(shape), dtype=self.dtype,
                          device=self.effective_device())

    def empty(self, shape: Sequence[int]) -> torch.Tensor:
        """
        Scribbled pages: memory obtained but never initialized.

        The returned tensor has the requested shape and dtype, but
        its values are whatever bytes the allocator handed back —
        they are NOT guaranteed to be zeros, they differ run to run,
        and reading them before overwriting is undefined behaviour.
        Overwrite every element (fill_, copy_, slicing, a kernel that
        writes the whole block) before the first read.
        """
        return torch.empty(self._validate_shape(shape), dtype=self.dtype,
                           device=self.effective_device())

    def full(self, shape: Sequence[int],
             fill_value: Union[int, float, bool]) -> torch.Tensor:
        """
        Custom stamp: every element written to fill_value.

        Raises
        ------
        TypeError
            If fill_value is not an int, float or bool.
        """
        if isinstance(fill_value, bool):
            pass  # bool is fine here: it IS the value being stamped
        elif not isinstance(fill_value, (int, float)):
            raise TypeError(
                "fill_value must be int, float or bool, got "
                f"{type(fill_value).__name__}"
            )
        return torch.full(self._validate_shape(shape), fill_value,
                          dtype=self.dtype, device=self.effective_device())

    # ------------------------------------------------------------------
    # The like-siblings: metadata inherited from a template tensor
    # ------------------------------------------------------------------
    @staticmethod
    def _require_tensor(tensor: torch.Tensor) -> None:
        """Reject non-tensors with a clear message before torch can."""
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                f"template must be a torch.Tensor, got {type(tensor).__name__}"
            )

    def zeros_like(self, tensor: torch.Tensor) -> torch.Tensor:
        """Zeros with the template's shape, dtype and device (metadata inheritance)."""
        self._require_tensor(tensor)
        return torch.zeros_like(tensor)

    def ones_like(self, tensor: torch.Tensor) -> torch.Tensor:
        """Ones with the template's shape, dtype and device."""
        self._require_tensor(tensor)
        return torch.ones_like(tensor)

    def empty_like(self, tensor: torch.Tensor) -> torch.Tensor:
        """Uninitialized block with the template's shape, dtype and device."""
        self._require_tensor(tensor)
        return torch.empty_like(tensor)

    def full_like(self, tensor: torch.Tensor,
                  fill_value: Union[int, float, bool]) -> torch.Tensor:
        """fill_value everywhere with the template's shape, dtype and device."""
        self._require_tensor(tensor)
        if isinstance(fill_value, bool):
            pass
        elif not isinstance(fill_value, (int, float)):
            raise TypeError(
                "fill_value must be int, float or bool, got "
                f"{type(fill_value).__name__}"
            )
        return torch.full_like(tensor, fill_value)

    # ------------------------------------------------------------------
    # Reporting helper (footprint = numel * itemsize, the card's metric)
    # ------------------------------------------------------------------
    @staticmethod
    def describe(tensor: torch.Tensor) -> Dict[str, object]:
        """One printable snapshot including the memory footprint."""
        ConstantTensorFactory._require_tensor(tensor)
        return {
            "shape": tuple(tensor.shape),
            "dtype": str(tensor.dtype),
            "device": str(tensor.device),
            "numel": tensor.numel(),
            "footprint_kb": tensor.numel() * tensor.element_size() / 1024.0,
        }


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class ConstantTensorFactoryEdgeCases:
    """
    Demonstrates the canonical failure shapes — missing value, empty
    input, wrong type, extreme value — plus three card-specific
    traps: negative dimensions, boolean dimensions, and the ones
    default-dtype surprise.

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure.
    """

    def scenario_missing_value(self) -> str:
        """Missing value: the shape itself is missing (None)."""
        try:
            ConstantTensorFactory().zeros(None)  # type: ignore[arg-type]
        except TypeError as exc:
            return f"caught TypeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover — unreachable by design

    def scenario_empty_input(self) -> str:
        """
        Empty input: an empty shape () and a zero-size axis are LEGAL.

        () yields a zero-dimensional (scalar-shaped) tensor with one
        element; (2, 0) yields a legal zero-size tensor with numel 0
        — documented, not an error.
        """
        factory = ConstantTensorFactory()
        scalar_shaped = factory.zeros(())
        zero_size = factory.zeros((2, 0))
        return (
            f"empty input is legal: shape () -> dim {scalar_shaped.dim()}, "
            f"numel {scalar_shaped.numel()}; shape (2, 0) -> numel "
            f"{zero_size.numel()}"
        )

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: a float in the shape tuple.

        Our validator rejects it before torch is called; torch's own
        message for the same mistake is shown for contrast.
        """
        try:
            ConstantTensorFactory().zeros((2.0, 3))  # type: ignore[arg-type]
        except TypeError as exc:
            ours = f"our validator raised TypeError: {exc}"
        try:
            torch.zeros((2.0, 3))  # type: ignore[arg-type]
        except (TypeError, RuntimeError) as exc:
            theirs = f"torch itself raised {type(exc).__name__}: {exc}"
        return f"{ours} | {theirs}"

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: 10**10 float32 elements = 40 GB.

        On this 4 GiB sandbox the allocator refuses instantly — the
        fail-fast teaching point. On hosts with more than 40 GiB free
        the allocation may succeed; that branch frees the tensor
        immediately and reports honestly. Neither branch is asserted.
        """
        start = time.perf_counter()
        try:
            huge = torch.zeros(10**10, dtype=torch.float32)
            elapsed = time.perf_counter() - start
            del huge  # free immediately: the demo never holds 40 GB
            return (f"host had room: 10**10 elements allocated in "
                    f"{elapsed:.2f} s (stochastic — indicative), freed again")
        except RuntimeError as exc:
            message = str(exc).splitlines()[0]
            return f"caught RuntimeError: {message}"
        except MemoryError as exc:  # some allocators report this instead
            return f"caught MemoryError: {exc}"

    def scenario_negative_dimension(self) -> str:
        """
        Negative dimension: our ValueError early, torch's RuntimeError late.

        The contrast is the lesson: failing fast with our own message
        beats a terse library error three layers deep.
        """
        try:
            ConstantTensorFactory().zeros((-1, 3))
        except ValueError as exc:
            ours = f"our validator raised ValueError: {exc}"
        try:
            torch.zeros((-1, 3))
        except RuntimeError as exc:
            theirs = f"torch itself raised {type(exc).__name__}: {exc}"
        return f"{ours} | {theirs}"

    def scenario_bool_dimension(self) -> str:
        """
        The bool-is-an-int trap: isinstance(True, int) is True, but a
        dimension is a size, not a flag.

        Our validator rejects it explicitly; torch's own rejection is
        shown for contrast so both messages are recognizable.
        """
        try:
            ConstantTensorFactory().zeros((True, 2))  # type: ignore[arg-type]
        except TypeError as exc:
            ours = f"our validator raised TypeError: {exc}"
        try:
            torch.zeros((True, 2))  # type: ignore[arg-type]
        except (TypeError, RuntimeError) as exc:
            theirs = f"torch itself raised {type(exc).__name__}: {exc}"
        return f"{ours} | {theirs}"

    def scenario_default_dtype_surprise(self) -> str:
        """
        The ones default-dtype surprise: torch.ones(3) is float32,
        not an integer type, because float32 is torch's default.

        The card's cons list names this explicitly; the fix is the
        always-explicit dtype discipline.
        """
        bare = torch.ones(3)
        explicit = ConstantTensorFactory(dtype=torch.int64).ones((3,))
        return (
            f"torch.ones(3).dtype is {bare.dtype} (default, not int!); "
            f"explicit dtype gives {explicit.dtype}"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class ConstantTensorFactoryELI5Walkthrough:
    """
    Narrates the order desk in six steps, in plain language, using
    the fresh-notebook metaphor from the module docstring.
    """

    def run(self) -> ConstantTensorFactory:
        """
        Walk through the six ordering steps and return the factory.

        Returning the factory lets the caller reuse it instead of
        constructing a second one (DRY).
        """
        factory = ConstantTensorFactory(dtype=torch.float32)

        print("STEP 1/6 — order blank pages (zeros)")
        blank = factory.zeros((2, 3))
        print(f"        got {tuple(blank.shape)} {blank.dtype}, all "
              f"{blank.unique().tolist()} — deterministic")

        print("STEP 2/6 — order pre-stamped pages (ones)")
        stamped = factory.ones((2, 3))
        print(f"        got {tuple(stamped.shape)} {stamped.dtype}, all "
              f"{stamped.unique().tolist()}")

        print("STEP 3/6 — order scribbled pages (empty) and paint over them")
        scribbled = factory.empty((2, 3))
        print(f"        raw contents (NOT guaranteed): {scribbled.tolist()}")
        scribbled.fill_(7.0)  # overwrite every element BEFORE the first read
        print(f"        after fill_(7.0): {scribbled.tolist()} — now safe to read")

        print("STEP 4/6 — order a custom stamp (full)")
        custom = factory.full((2, 2), 2.5)
        print(f"        every page stamped with {custom[0, 0].item()}")

        print("STEP 5/6 — order pages like an existing notebook (*_like)")
        like = factory.zeros_like(stamped)
        print(f"        copied shape {tuple(like.shape)}, dtype {like.dtype}, "
              f"device {like.device} from the template")

        print("STEP 6/6 — check determinism against the random state")
        torch.manual_seed(SEED)
        first = factory.zeros((2, 2))
        torch.manual_seed(SEED + 1)  # a different global random state
        second = factory.zeros((2, 2))
        print(f"        zeros ignores the RNG state: "
              f"torch.equal -> {bool(torch.equal(first, second))}")
        scratch_a = factory.empty((2, 2))
        scratch_b = factory.empty((2, 2))
        print(f"        two empty blocks equal? {bool(torch.equal(scratch_a, scratch_b))} "
              "(not guaranteed — never asserted)")
        return factory


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

def _median_ms(fn, repeats: int = 7) -> float:
    """
    Median wall-clock duration of fn() in milliseconds.

    Why the median: a single run is dominated by first-call overhead
    and scheduler noise. Timings are stochastic -> displayed, never
    asserted.
    """
    samples: List[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000.0)
    samples.sort()
    return samples[len(samples) // 2]


class ConstantTensorFactoryVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, factory: Optional[ConstantTensorFactory] = None,
             save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the requested allocations, (b) fill semantics as
        annotated matrices, (c) indicative allocation timings.

        Returns the saved path so main() can assert the file exists.
        """
        factory = factory if factory is not None else ConstantTensorFactory()
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2),
                                 constrained_layout=True)
        self._panel_input(axes[0], factory)
        self._panel_process(axes[1], factory)
        self._panel_outcome(axes[2], factory)
        fig.suptitle("Card 03 — Initialize zero, ones, and empty tensors")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_03_zeros_ones_empty.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax, factory: ConstantTensorFactory) -> None:
        """Panel (a): the allocation requests placed with the order desk."""
        cell_text = [
            ["shape", "(2, 3)", "(2, 3)", "(2, 2)", "(2, 3)"],
            ["dtype", str(factory.dtype), str(factory.dtype),
             str(factory.dtype), str(factory.dtype)],
            ["fill", "0 (blank)", "1 (stamped)", "2.5 (custom)", "uninitialized"],
            ["route", "zeros", "ones", "full", "empty (overwrite first)"],
        ]
        table = ax.table(cellText=cell_text,
                         colLabels=["request", "zeros", "ones", "full", "empty"],
                         cellLoc="left", loc="center")
        table.auto_set_font_size(False)
        table.scale(1.0, 1.9)
        ax.axis("off")
        ax.set_title("(a) input: requested shapes & fills")

    def _panel_process(self, ax, factory: ConstantTensorFactory) -> None:
        """Panel (b): fill semantics as annotated matrices."""
        # Seed the allocator with a stale pattern so empty plausibly
        # shows leftover bytes — but nothing here is guaranteed, and
        # the annotation says so.
        stale = torch.full((256,), 7.0)
        del stale
        matrices = [
            (factory.zeros((3, 3)), "zeros\n(all 0)"),
            (factory.ones((3, 3)), "ones\n(all 1)"),
            (factory.full((3, 3), 2.5), "full\n(all 2.5)"),
            (factory.empty((3, 3)), "empty\n(values not guaranteed)"),
        ]
        ax.set_xlim(-0.6, 13.6)
        ax.set_ylim(-2.6, 3.1)
        ax.set_xticks([])
        ax.set_yticks([])
        for i, (matrix, label) in enumerate(matrices):
            x0 = i * 3.6
            ax.imshow(matrix.numpy(), cmap="coolwarm", vmin=-1.0, vmax=3.0,
                      extent=[x0, x0 + 3, 0, 3], origin="upper",
                      aspect="equal")
            for row in range(matrix.shape[0]):
                for col in range(matrix.shape[1]):
                    ax.text(x0 + col + 0.5, row + 0.5,
                            f"{matrix[row, col].item():g}",
                            ha="center", va="center", fontsize=7)
            ax.text(x0 + 1.5, -0.9, label, ha="center", va="top",
                    fontsize=8,
                    color="#b71c1c" if "empty" in label else "#212121")
        ax.set_title("(b) processing: fill semantics")

    def _panel_outcome(self, ax, factory: ConstantTensorFactory) -> None:
        """Panel (c): indicative allocation timings + the determinism note."""
        n_elements = 10**7
        timings = {
            "zeros": _median_ms(lambda: factory.zeros((n_elements,))),
            "ones": _median_ms(lambda: factory.ones((n_elements,))),
            "empty": _median_ms(lambda: factory.empty((n_elements,))),
        }
        bars = ax.bar(list(timings), [timings[k] for k in timings],
                      color=["#1f77b4", "#2e7d32", "#ef6c00"], width=0.5)
        ax.set_yscale("log")  # ms vs a fraction of a ms needs a log axis
        for bar, key in zip(bars, timings):
            ax.text(bar.get_x() + bar.get_width() / 2, timings[key],
                    f"{timings[key]:.3f} ms", ha="center", va="bottom",
                    fontsize=8)
        ax.set_ylabel(f"median allocation time (ms, {n_elements:,} float32)")
        ax.set_title("(c) outcome: indicative allocation timing")
        ax.text(0.03, 0.96,
                "zeros/ones: deterministic fill\nempty: uninitialized — "
                "values not guaranteed",
                transform=ax.transAxes, va="top", fontsize=9,
                fontweight="bold",
                bbox=dict(facecolor="#fff3e0", edgecolor="#ef6c00"))
        # Legend kept outside the plot area so bars are never covered.
        ax.legend([bars[0]], ["timings are stochastic — indicative only"],
                  loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8)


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
    section("SECTION A — HAPPY PATH: order the whole family of constants")
    factory = ConstantTensorFactory(dtype=torch.float32)
    blank = factory.zeros((2, 3))
    stamped = factory.ones((2, 3))
    scribbled = factory.empty((2, 3))
    custom = factory.full((2, 2), 2.5)
    print(f"zeros((2, 3))  -> {ConstantTensorFactory.describe(blank)}")
    print(f"ones((2, 3))   -> {ConstantTensorFactory.describe(stamped)}")
    print(f"empty((2, 3))  -> shape ok, but contents {scribbled.tolist()}")
    print("                  (uninitialized — must be overwritten before reading)")
    scribbled.fill_(7.0)  # the safe pattern, applied immediately
    print(f"full((2, 2), 2.5) -> {custom.tolist()}")
    like = factory.zeros_like(stamped)
    print(f"zeros_like(ones) -> shape {tuple(like.shape)}, dtype {like.dtype}, "
          f"device {like.device} (metadata inherited)")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = ConstantTensorFactoryEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[negative dim  ] {edges.scenario_negative_dimension()}")
    print(f"[bool dim trap ] {edges.scenario_bool_dimension()}")
    print(f"[dtype surprise] {edges.scenario_default_dtype_surprise()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = ConstantTensorFactoryELI5Walkthrough().run()
    assert walked is factory or walked.dtype == factory.dtype

    section("SECTION D — VISUALIZATION")
    fig_path = ConstantTensorFactoryVisualizer().plot(factory)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only — timings and empty contents are not.
    assert blank.shape == (2, 3) and blank.dtype == torch.float32, "zeros shape"
    assert bool((blank == 0).all()), "zeros must be all 0"
    assert bool((stamped == 1).all()), "ones must be all 1"
    assert bool((custom == 2.5).all()), "full must be all fill_value"
    assert like.shape == stamped.shape and like.dtype == stamped.dtype, "like"
    assert bool((like == 0).all()), "zeros_like must be zeros"
    zero_size = factory.zeros((2, 0))
    scalar_shaped = factory.zeros(())
    assert zero_size.numel() == 0 and zero_size.shape == (2, 0), "zero-size"
    assert scalar_shaped.dim() == 0 and scalar_shaped.numel() == 1, "0-dim"
    torch.manual_seed(SEED)
    left = factory.zeros((3, 3))
    torch.manual_seed(SEED + 7)
    right = factory.zeros((3, 3))
    assert torch.equal(left, right), "zeros must ignore the RNG state"
    assert bool((factory.empty((2, 2)).fill_(9) == 9).all()), "fill then read"
    assert edges.scenario_missing_value().startswith("caught TypeError")
    assert "legal" in edges.scenario_empty_input(), "empty shape documented"
    assert "numel 0" in edges.scenario_empty_input(), "zero-size documented"
    assert edges.scenario_wrong_type().startswith(
        "our validator raised TypeError"), "float dim guard"
    extreme = edges.scenario_extreme_value()
    assert extreme.startswith("caught RuntimeError") or "freed again" in extreme
    negative = edges.scenario_negative_dimension()
    assert negative.startswith("our validator raised ValueError"), "neg dim"
    assert "torch itself raised" in negative, "torch contrast shown"
    bool_dim = edges.scenario_bool_dimension()
    assert bool_dim.startswith("our validator raised TypeError"), "bool trap"
    surprise = edges.scenario_default_dtype_surprise()
    assert "float32" in surprise and "not int" in surprise, "dtype surprise"
    assert torch.ones(3).dtype == torch.float32, "torch's documented default"
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 03 verified")


if __name__ == "__main__":
    main()
