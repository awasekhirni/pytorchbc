"""
====================================================================
 Module Card 08 — Cast tensor data types
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Changing a tensor's dtype is like changing the resolution of a photo.
A high-resolution float32 picture keeps every detail but fills the
album quickly, while a half-resolution float16 reprint takes half the
shelf space and loses a little sharpness. Some frames only accept a
particular resolution: an embedding layer wants integer labels, a
matmul wants floating pixels, and a boolean mask wants pure black and
white. The .to() method is the photo lab that reprints a picture at
any requested resolution, .half() and .long() are one-word shortcuts
for the most common reprints, and the original always stays untouched
because a reprint is a new print, not an edit of the old one. This card
tours the whole lab: the exact casts, the ink they save, the smudges
they add, and the frames they refuse.

SECTION 2 — USE CASES

2.1 Casting model weights to float16 for mixed-precision training

Training a modern network entirely in float32 wastes the hardware's
appetite for 16-bit math. Tensor cores and recent CPU kernels chew
through half-precision operands roughly twice as fast, and every
activation stored in float16 costs two bytes instead of four, which
halves the memory traffic that usually bottlenecks large models. The
standard recipe keeps a float32 master copy of the weights and
produces a float16 working copy for the forward pass: weights_f16 =
weights.to(torch.float16), or simply weights.half() inside the
training loop where the shorter form reads better. The cast itself is
linear in the parameter count, and PyTorch caches the cast kernels,
so the per-step overhead stays in the microsecond range for typical
models. The savings arrive on three fronts at once: each matmul moves
half the bytes, activation memory between layers shrinks by the same
ratio, and a larger batch fits inside the same accelerator memory
budget. The trap is range rather than precision, because float16 tops
out at 65504, and any weight or activation beyond that overflows to
inf mid-training, turning the loss into NaN a few steps later. Serious
mixed-precision pipelines therefore run a GradScaler that scales the
loss upward before backpropagation so tiny half-precision gradients
stay representable, then unscales them before the optimizer step. The
tools in this card measure both sides of the trade: memory_bytes
counts the saved bytes, and downcast_error reports the worst absolute
deviation the cast introduced, typically near one part in a thousand
for unit-scale weights.

2.2 Converting integer labels to float for one-hot multiplication

Deep-learning code disagrees with itself about the dtype of a class
label. Loss functions such as torch.nn.functional.cross_entropy want
integer labels saying which class won, while metric code, label
smoothing, and soft-target mixes want floating rows of probabilities.
The bridge is a cast: labels.long() turns a vector of integer ids into
the contract the loss demands, and the resulting one-hot matrix must
become .float() before it can multiply against log-probabilities,
because torch refuses to matmul an integer matrix with a float one.
The classic idiom builds eye = torch.eye(num_classes) once, then
targets = eye[labels].float(), and the multiplication target_probs *
predictions runs without a dtype protest. The trap hides in the
reverse direction, and it is the one
the card's notes call out. Beginners who stored labels as floats
(0.0, 1.0, 2.0) sometimes pass them straight into an embedding or
a loss that expects integers, and the error text names scalar types
instead of saying "your labels are floats", which is exactly why the
label contract belongs at the data-loading boundary. Casting is also
asymmetric and worth stating precisely: float to long truncates
toward zero, so a label of 1.9 becomes 1 without a warning, and a
label of -1.9 becomes -1 rather than -2. If labels are ever stored as
rounded floats, call .round().long() so the conversion states its
rounding rule out loud instead of hiding it. The third exercise of
this card rehearses this label contract against a real embedding
layer, error message included.

2.3 Downcasting activations to bfloat16 to halve memory bandwidth

Bfloat16 is the compromise the industry converged on: it keeps the
eight exponent bits of float32 and spends only seven mantissa bits,
so it loses precision but keeps the enormous dynamic range of its
32-bit parent. A float16 has ten mantissa bits but only five exponent
bits, which is why a value like 100000 becomes inf in half precision
yet survives happily in bfloat16 as roughly 99840. Downcasting
activations to bfloat16 therefore halves the bandwidth of every
activation read and write without the overflow headaches that make
float16 risky, because activations from an untrained or exploding
network routinely exceed 65504. The trade shows up on the
precision side instead: bfloat16's seven mantissa bits leave a
relative rounding error near one part in 256, roughly eight times
coarser than float16's, so sums of many small values accumulate error
faster. Ampere and newer GPUs run bfloat16 matmuls at the same tensor
core speed as float16, and recent CPUs implement both formats in
their matrix extensions, which is why autocast on capable hardware
prefers it for the risky intermediate values. The audit tools in this
module make the trade visible on real numbers: the casting ladder
prints the storage bytes, the maximum absolute round-trip error, and
an overflow flag for every rung, so choosing between the two 16-bit
formats becomes a measured decision instead of folklore. When the
ladder shows inf in the float16 column, that is the hint to reach for
bfloat16 or clamp first.

2.4 Sizing storage budgets with numel times element size

Every dtype question is secretly a memory question, and the memory
arithmetic is one multiplication: a tensor occupies numel() times
element_size() bytes, where numel counts elements and element_size is
four for float32, two for either 16-bit float format, and one for
bool. A single convolutional feature map of batch 32, channels 64,
and a 56 by 56 grid is 6.4 million elements, which floats at 25.7
megabytes in float32 but only 12.8 megabytes in float16 or bfloat16;
multiply that by the dozens of layers a network keeps alive and the
dtype choice decides whether the accelerator budget holds. Checkpoint
writers do this arithmetic in reverse: given a disk quota, the bytes
per element decide how many parameters a saved model may carry, and
an 8-bit export of a billion-parameter network shrinks from four
gigabytes toward one. Inference servers reason the same way about
KV caches, whose element count equals batch times heads times
sequence length squared, a quantity that grows fast enough that the
per-element byte count is the only lever left. The memory_bytes
method of this module centralizes the formula precisely so nobody
re-derives it wrongly under deadline pressure, and it deliberately
reports zero for an empty tensor, since an empty album page costs no
ink. The companion dtype_ladder method reports the per-rung storage
next to the numerical error, because a byte count without an error
count is only half an engineering decision.

2.5 Auditing lossy downcasts with a max-abs-error budget

A downcast that nobody measured is a bug scheduled for the worst
possible moment. Casting float32 to
float16 keeps about three decimal digits, so a value like 3.14159
lands on 3.140625 and a value like 1e5 lands on inf, and the honest
audit is one number per cast: the maximum absolute difference
between the original values and the values that survive a round trip
through the smaller dtype. This module's downcast_error method
computes exactly that, casting to the target dtype, back to
float64, and taking the maximum absolute difference, with inf
returned whenever a finite value overflows.
The number earns its keep at decision time. For logging, monitoring
dashboards, and coarse nearest-neighbor search, an error of one part
in a thousand is invisible and the halved memory is pure profit. For
gradient accumulators, covariance estimates, and long reductions, the
same error compounds, so the audit says keep the wide dtype.
The compression ladder the second exercise builds pairs storage
bytes with max-abs-error per dtype, turning the choice into a
table a reviewer can check: float64 buys insurance, float32 is the
default, the 16-bit formats halve the bill for a measured rounding
cost, and integer dtypes trade fractions for exact counting. The
rule the card adds is that the tolerance must be stated before the
cast, not argued after the accuracy drop, and the module prints the
measured error so the stated tolerance meets a number instead of a
feeling.

2.6 Avoiding silent truncation when floats meet integer dtypes

Casting a float to an integer never rounds; it truncates toward zero,
and every torch user meets this rule the day a coordinate, a
timestamp, or a metric comes out one off. The value 1.9 becomes 1
and the value -1.9 becomes -1, so the operation is not a floor, not
a ceiling, and not rounding, but a chop at the decimal point that
moves positive values down and negative values up. This module's
walkthrough casts [1.9, -1.9, 2.5, 3.7] to int64 and lands on
[1, -1, 2, 3], worth staring at because it explains a family of
quiet bugs. A bounding-box offset of 2.5 pixels
becomes 2, a Unix timestamp of 1700000000.9 loses its fractional
evidence, a normalized score multiplied by 999 truncates down, and a
negative index computed from -1.9 becomes -1, slicing one element
more than the floor would. The card's implementation guide is blunt
about the label case: never let .long() silently choose your
rounding rule; call .round().long() when nearest-neighbor is what
you mean, so the code states its intent. When reading foreign data,
the same rule protects you in reverse: a Parquet or CSV column that
looks numeric may load as floats with a trailing .0, and the
truncation audit above is the difference between class 2 and class
3 downstream. The fix is always the same: an explicit cast at the
boundary with the rounding rule in the method name, and this
module's cast method exists so that one line is the boundary.

2.7 Surviving big magnitudes: float16 overflow and the bfloat16 escape

The half-precision ceiling is a hard number every practitioner
should know: float16 represents finite values only up to 65504, and
one step above the ceiling the answer is inf. The demonstration in
this module is deliberate and small: torch.tensor([1e5]).half()
prints inf, while the same value passed to bfloat16 prints about
99840, because bfloat16 keeps float32's eight exponent bits and
therefore its astronomical dynamic range, up to about 3.4 times 10
to the 38th power. Overflow is not a polite failure. inf poisons
every arithmetic that touches it, inf minus inf produces NaN, and
max-pooling over a poisoned activation spreads the corruption
through the network, so a loss that goes quiet and then reports NaN
two hundred steps later was usually overflowed twenty steps before
that. The three defenses appear in every mature codebase. First,
normalize the data so activations live in a known band, which is
why whitening and batchnorm exist. Second, clamp large magnitudes
before a float16 cast, for instance with torch.clamp(x, -60000,
60000), trading the tail for safety. Third, prefer bfloat16 or keep
a float32 master copy whenever the data range is untrusted, which
is the autocast default on capable hardware. This module's ladder
prints an explicit overflow flag per dtype, and the walkthrough
narrates the 1e5 case aloud, because the cheapest time to learn
about 65504 is in a toy example rather than a midnight incident.

2.8 Building boolean masks with .bool() from thresholds

The boolean dtype is a first-class citizen of the casting ladder:
.bool() reprints any numeric tensor as pure logic, where zero
becomes False and every nonzero value, including negative fractions
and NaN, becomes True. The everyday idiom is a threshold, mask =
(losses > threshold).bool(), and the explicit cast earns its keep
when a numeric column arrives from foreign code and must join a
logical expression. Masks then plug into the whole vocabulary of
selection: masked_select to read the survivors, masked_fill to
neutralize the rest, boolean indexing to gather
rows, and torch.where to route values between branches. The
memory story is the friendliest on the ladder, one byte per element,
so a mask over a 100-million-element activation costs 100 megabytes
while the float32 original costs 400, and a cache that stores masks
instead of values quarters its bill. The subtle facts are what this
card is for. First, NaN casts to True, because NaN is nonzero, so a
mask built from corrupted floats keeps the corrupted rows unless
NaNs are handled explicitly with torch.isnan. Second, 0.5 casts to
True and exactly 0 casts to False: the rule is nonzero, not at least
a half. Third, a boolean mask cannot be the target of a numeric
downcast without first becoming numeric again, mask.long() being the
canonical route to 0 and 1 for counting with .sum(). bool is the
printing press for decisions, and decisions are cheap to store.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); PyTorch >= 2.0
  (validated on a CPU-only wheel, 2.15.0+cpu). The technical card is
  the source of truth and mandates PyTorch.
- The module must behave identically on CPU-only hosts (this sandbox
  reports torch.cuda.is_available() == False) and on CUDA hosts; no
  expected outcome assumes a GPU is present, and the .to(device,
  dtype=...) combined form is demonstrated with the tensor's own
  device so it is portable either way.
- Casting semantics follow torch exactly: same-dtype .to() is a
  documented no-op that returns the same object; float-to-integer
  casts truncate toward zero; float16 saturates to inf above 65504;
  NaN survives float casts and is never silently dropped, while
  NaN-to-integer behavior is undefined across builds and is never
  relied upon here.
- Wall-clock timing is the only stochastic output in this card's
  orbit and it appears only in the solutions file, labelled
  "stochastic — indicative" and never asserted.
- The environment is headless: matplotlib uses the non-interactive
  Agg backend, so figures are saved to files and never displayed.
- No network access and no external datasets; the module runs fully
  offline on self-generated synthetic values.
- Scope is limited to dtype casting as defined by the card; the
  non_blocking and device-transfer hyperparameters are deferred to
  the device-transfer card that shares this curriculum.

SECTION 4 — SOURCE DATASETS

- No external dataset is used or claimed. The card's input_dataset
  field is "A tensor of any dtype; a target dtype (or combined
  dtype+device) to cast to", so the module's data is the tensor
  itself.
- All inputs are self-generated synthetic values (CC0 — no license
  restrictions): the fixed demonstration vector [3.14159, 1e5, -1.9,
  2.5] chosen to exercise rounding, overflow, truncation, and an
  exactly representable value, plus the fixed SEED = 42 generator
  used by the solutions file's seeded weight and activation tensors.
- Every synthetic input is fully specified by the code in this file
  and is byte-identical on every run; no dataset name, URL, or
  license is invented.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself: every scenario in the
  card is a torch casting API call.
- matplotlib >= 3.5 (the Section D figure).
- Standard library only, otherwise: math, dataclasses, pathlib,
  typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the numel-times-element-size formula, the tensor/dtype type
  guards, and the ladder walk each exist exactly once, and every
  printed fact routes through the same methods the self-checks use.
- Dataclasses: DtypeCaster, DtypeRecord, and the edge-case class are
  dataclass types, trivially instantiable, inspectable, and
  comparable.
- Single responsibility: casting (Section A), demonstrating failures
  (Section B), teaching (Section C), and plotting (Section D) never
  share a method.
- Fail fast with actionable messages: cast() rejects non-tensors and
  dtype-name strings with a TypeError that names the fix, before
  torch can misread the string as a device name and produce its
  cryptic "Invalid device string" error.
- Reproducibility: the only random input lives in the solutions file
  behind the fixed SEED = 42; this module's own data is a fixed
  literal vector, identical on every run.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): the sample [3.14159, 1e5, -1.9, 2.5] casts
  to float16 as [3.140625, inf, -1.900390625, 2.5]; every shorthand
  (.half(), .bfloat16(), .float(), .double(), .long(), .int(),
  .bool()) equals its .to(dtype) twin; the combined
  .to(device, dtype=...) form works; a same-dtype cast returns the
  very same object while copy=True returns a new one; [1.9, -1.9,
  2.5, 3.7] long-casts to [1, -1, 2, 3]; the ladder prints 16/8/8/16
  bytes with float16 flagged as overflow.
- Edge case 1, missing value: NaN survives a float32 -> float16 ->
  float32 round trip and the report says so; integer targets for NaN
  are called out as undefined.
- Edge case 2, empty input: an empty float32 tensor casts legally to
  float16 with shape preserved and zero bytes.
- Edge case 3, wrong type: cast(None, ...) and cast(tensor,
  "float128") raise this module's TypeError naming the fix; the raw
  tensor.to("float128") call raises torch's own RuntimeError
  ("Invalid device string") and is caught, not trusted.
- Edge case 4, extreme value: 1e5 in float16 prints inf with the
  65504 limit explained, while bfloat16 keeps about 99840.
- ELI5 walkthrough: six "STEP k/6" lines narrate the photo-lab tour
  over the toy vector and end with the measured ladder.
- Figure: figures/fig_card_08_dtype_casting.png exists, non-blank,
  with three titled panels — (a) the four input values as bars, (b)
  each value's representation per dtype as an annotated text matrix
  with the inf cell highlighted, (c) storage bytes and max absolute
  error per dtype with the overflow rung highlighted.
- Self-checks: main() ends with assertions over every deterministic
  invariant above; a clean exit certifies they all passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Mixed-precision rehearsal: build seeded weight and
activation tensors, run the same matmul in float32 and float16, and
measure the relative error with a stated tolerance. Hint: seed a
torch.Generator with SEED, compare against a tolerance like 1e-2
relative, and print the relative error, never assert a wall clock.

Exercise 2 — Compression ladder: for one fixed seeded tensor, tabulate
storage bytes and relative error per dtype and plot them together.
Hint: reuse memory_bytes and a relative-error formula from the
module, and floor tiny errors before plotting on a log axis.

Exercise 3 — Label-contract fixer: given float class labels, build
the int64 tensor an embedding layer requires, and demonstrate the
cryptic error torch raises when you forget. Hint: an embedding wants
Long or Int indices; cast with .long() at the boundary and catch the
raw RuntimeError to read it aloud.

SECTION 9 — HOW TO RUN

    python card_08_dtype_casting_module.py

Saves figure figures/fig_card_08_dtype_casting.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, Dict, List, Optional, Sequence, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# The Agg backend renders figures straight to files without a display
# server — this sandbox (and most CI runners) is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import torch

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed random seed for every stochastic companion demo
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# The demonstration ladder: the four dtypes whose trade-offs the card
# narrates. Every figure, walk, and self-check reads this one tuple.
_LADDER_DTYPES: Tuple[torch.dtype, ...] = (
    torch.float32,
    torch.float16,
    torch.bfloat16,
    torch.int32,
)

# The toy vector that drives the whole module: a transcendental (pure
# rounding error), a magnitude above the float16 ceiling (overflow), a
# negative fraction (truncation toward zero), and a dyadic value that
# every rung represents exactly.
TOY_VALUES: Tuple[float, ...] = (3.14159, 1e5, -1.9, 2.5)


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

def _require_tensor(obj: object, param: str = "tensor") -> torch.Tensor:
    """
    Shared type guard: raise TypeError unless ``obj`` is a torch.Tensor.

    One guard for every public method keeps the failure message
    identical everywhere (DRY), and failing *before* any torch call
    means the user sees our fix-it hint instead of a stack trace from
    deep inside a kernel.
    """
    if not isinstance(obj, torch.Tensor):
        raise TypeError(
            f"{param} must be a torch.Tensor, "
            f"got {type(obj).__name__}: {obj!r}"
        )
    return obj  # type: ignore[return-value]  # narrow for the caller


def _require_dtype(obj: object, param: str = "target") -> torch.dtype:
    """
    Shared dtype guard: raise TypeError unless ``obj`` is a torch.dtype.

    Passing the *name* of a dtype as a string ("float128") is the
    classic slip, and torch's own error is unhelpful — a string argument
    to .to() is read as a device string, so the user gets "Invalid
    device string: 'float128'". This guard names the fix instead.
    """
    if not isinstance(obj, torch.dtype):
        raise TypeError(
            f"{param} must be a torch.dtype object such as "
            f"torch.float32, got {type(obj).__name__}: {obj!r} — "
            "pass the dtype object, not its name"
        )
    return obj  # type: ignore[return-value]


@dataclass(frozen=True)
class DtypeRecord:
    """
    One rung of the casting ladder: the card's three benchmark metrics
    (dtype after cast, memory footprint, numerical error) for one dtype.

    Attributes
    ----------
    dtype : torch.dtype
        The rung's dtype (for example torch.float16).
    bytes_per_element : int
        element_size() of that dtype — the ink one value costs.
    total_bytes : int
        numel times bytes_per_element — the ink the whole tensor costs.
    max_abs_error : float
        Worst absolute round-trip error versus a float64 reference;
        math.inf when the cast overflows a finite value to inf.
    overflow : bool
        True when the cast produced inf from a finite input — the red
        flag that makes float16 risky on large magnitudes.
    """

    dtype: torch.dtype
    bytes_per_element: int
    total_bytes: int
    max_abs_error: float
    overflow: bool

    @property
    def name(self) -> str:
        """Short dtype label ("float32") for prints and figures."""
        return str(self.dtype).replace("torch.", "")


@dataclass
class DtypeCaster:
    """
    The photo lab of the card: it reprints tensors at any dtype,
    counts the ink each reprint needs, and measures the smudges.

    Every public method validates its inputs and raises TypeError /
    ValueError with a message that names the fix, so beginners never
    meet torch's cryptic corners (a dtype name passed as a string is
    read by torch as a *device* string). This is the happy-path core
    that the edge cases, walkthrough, and figure all reuse (DRY).

    Attributes
    ----------
    ladder : tuple of torch.dtype
        The dtypes walked by dtype_ladder(); validated non-empty.
    """

    ladder: Tuple[torch.dtype, ...] = _LADDER_DTYPES

    # Each convenience shorthand beside the dtype it selects; the
    # self-checks assert every pair equals what .to(dtype) returns.
    SHORTHAND_DTYPES: ClassVar[Dict[str, torch.dtype]] = {
        ".half()": torch.float16,
        ".bfloat16()": torch.bfloat16,
        ".float()": torch.float32,
        ".double()": torch.float64,
        ".long()": torch.int64,
        ".int()": torch.int32,
        ".bool()": torch.bool,
    }

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast, no torch calls yet."""
        if not isinstance(self.ladder, (list, tuple)):
            raise TypeError(
                f"ladder must be a list or tuple of torch.dtype, "
                f"got {type(self.ladder).__name__}"
            )
        # Normalize to a tuple so the ladder is immutable after build.
        self.ladder = tuple(self.ladder)
        if not self.ladder:
            raise ValueError("at least one ladder dtype is required, got an empty ladder")
        for entry in self.ladder:
            _require_dtype(entry, param="ladder entry")

    # ------------------------------------------------------------------
    # The card's core operation
    # ------------------------------------------------------------------
    def cast(self, tensor: torch.Tensor, target: torch.dtype) -> torch.Tensor:
        """
        Reprint ``tensor`` at dtype ``target`` (the card's happy path).

        Semantics are torch's own, stated up front: a dtype that already
        matches is a documented no-op that returns the SAME object (a
        view, exactly as the card's outcome field promises), while a
        differing dtype produces a new tensor and the original is never
        mutated. To force a copy even on a no-op, call tensor.to(target,
        copy=True) directly — demonstrated in main().

        Parameters
        ----------
        tensor : torch.Tensor
            The tensor to reprints; validated with a clear TypeError.
        target : torch.dtype
            The requested dtype OBJECT (torch.float32); a string like
            "float128" is rejected here because torch would misread it
            as a device string and answer with a baffling error.

        Returns
        -------
        torch.Tensor
            The cast tensor (or the same object on a no-op cast).
        """
        _require_tensor(tensor)
        _require_dtype(target)
        return tensor.to(target)

    # ------------------------------------------------------------------
    # The card's memory metric
    # ------------------------------------------------------------------
    def memory_bytes(self, tensor: torch.Tensor) -> int:
        """
        The card's memory-footprint metric: numel() * element_size().

        This one multiplication answers every storage-budget question
        (activations, checkpoints, masks); an empty tensor correctly
        reports 0 because an empty album page costs no ink.
        """
        _require_tensor(tensor)
        return tensor.numel() * tensor.element_size()

    # ------------------------------------------------------------------
    # The card's accuracy metric
    # ------------------------------------------------------------------
    def downcast_error(self, tensor: torch.Tensor, dtype: torch.dtype) -> float:
        """
        Maximum absolute round-trip error of casting to ``dtype``.

        The tensor is cast to ``dtype``, cast back to float64 for a
        fair comparison, and the max absolute difference is taken over
        entries where the comparison is finite. NaN inputs are excluded
        (NaN minus NaN is NaN) because NaN *preservation*, not NaN
        arithmetic, is the documented behavior. Returns math.inf when
        a finite value overflows to inf — the card's float16 hazard.
        """
        _require_tensor(tensor)
        _require_dtype(dtype, param="dtype")
        reference = tensor.to(torch.float64)
        casted = self.cast(tensor, dtype).to(torch.float64)
        diff = (casted - reference).abs()
        finite = torch.isfinite(diff)
        error = float(diff[finite].max()) if bool(finite.any()) else 0.0
        # Overflow = a FINITE input that came back as inf: the honest
        # error is +inf, reported explicitly rather than hidden.
        overflow = bool((torch.isinf(casted) & torch.isfinite(reference)).any())
        return math.inf if overflow else error

    # ------------------------------------------------------------------
    # The combined view of every metric
    # ------------------------------------------------------------------
    def dtype_ladder(self, tensor: torch.Tensor) -> List[DtypeRecord]:
        """
        One DtypeRecord per ladder dtype: bytes, error, overflow flag.

        This is the card's three benchmark metrics side by side — the
        dtype after the cast, the memory footprint, and the numerical
        error versus the original — so a dtype choice becomes a
        measured decision instead of folklore.
        """
        _require_tensor(tensor)
        records: List[DtypeRecord] = []
        for rung in self.ladder:
            casted = self.cast(tensor, rung)
            records.append(
                DtypeRecord(
                    dtype=rung,
                    bytes_per_element=casted.element_size(),
                    total_bytes=self.memory_bytes(casted),
                    max_abs_error=self.downcast_error(tensor, rung),
                    overflow=bool(torch.isinf(casted).any()),
                )
            )
        return records

    # ------------------------------------------------------------------
    # The shorthand tour
    # ------------------------------------------------------------------
    def shorthand_equivalents(self, tensor: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Every convenience shorthand (.half(), .bool(), ...) as a result.

        The returned mapping pairs each shorthand name with its tensor,
        and SHORTHAND_DTYPES names the dtype each shorthand must select;
        main()'s self-checks assert the two always agree, which is the
        card's pro claim ("concise and readable") made checkable.
        """
        _require_tensor(tensor)
        calls = {
            ".half()": tensor.half,
            ".bfloat16()": tensor.bfloat16,
            ".float()": tensor.float,
            ".double()": tensor.double,
            ".long()": tensor.long,
            ".int()": tensor.int,
            ".bool()": tensor.bool,
        }
        return {name: method() for name, method in calls.items()}


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class DtypeCasterEdgeCases:
    """
    Demonstrates the four canonical failure shapes of the card —
    missing value, empty input, wrong type, extreme value — by
    catching every documented exception and returning a printable
    line: the demo shows failures, it never *is* the failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: NaN survives float casts — documented, never
        silently dropped.

        NaN is the tensor's way of saying "a value is missing here",
        and a float-to-float cast is required to preserve it, so the
        report confirms preservation instead of letting a silent drop
        corrupt a downstream mean. Integer targets for NaN are
        undefined across builds and are deliberately not exercised.
        """
        caster = DtypeCaster()
        value = torch.tensor([float("nan"), 1.5])
        roundtrip = caster.cast(caster.cast(value, torch.float16), torch.float32)
        kept = bool(torch.isnan(roundtrip[0]))
        return (
            f"NaN preserved through float32 -> float16 -> float32: {kept} "
            f"(values {roundtrip.tolist()}); integer targets for NaN are "
            "undefined across builds — never rely on them"
        )

    def scenario_empty_input(self) -> str:
        """Empty input: an empty tensor casts legally, shape preserved."""
        caster = DtypeCaster()
        empty = torch.tensor([], dtype=torch.float32)
        casted = caster.cast(empty, torch.float16)
        return (
            f"empty float32 -> float16: legal, shape {tuple(casted.shape)} "
            f"preserved, dtype {casted.dtype}, {caster.memory_bytes(casted)} "
            "bytes — an empty album page costs no ink"
        )

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: non-tensors and dtype names passed as strings are
        rejected early with a fix-it message — and the raw torch call
        is shown so the beginner sees what we are protecting them from.
        """
        caster = DtypeCaster()
        tensor = torch.tensor([1.0])
        lines: List[str] = []
        try:
            caster.cast(None, torch.float32)  # type: ignore[arg-type]
        except TypeError as exc:
            lines.append(f"caught TypeError (tensor=None): {exc}")
        try:
            caster.cast(tensor, "float128")  # type: ignore[arg-type]
        except TypeError as exc:
            lines.append(f"caught TypeError (target='float128'): {exc}")
        try:
            # Raw torch: a string argument is read as a DEVICE string,
            # so the dtype-name slip produces this baffling message.
            tensor.to("float128")  # type: ignore[arg-type]
        except (RuntimeError, TypeError) as exc:
            lines.append(
                f"raw tensor.to('float128') raises {type(exc).__name__} "
                f"(the cryptic corner): {exc}"
            )
        return " | ".join(lines)

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: 1e5 sits above the float16 ceiling of 65504 and
        overflows to inf, while bfloat16's float32-grade exponent keeps
        it finite — the card's headline hazard, printed and explained.
        """
        caster = DtypeCaster()
        big = torch.tensor([1e5])
        f16 = caster.cast(big, torch.float16)
        bf16 = caster.cast(big, torch.bfloat16)
        return (
            f"float16 of 1e5 = {f16.item()} (overflow above 65504); "
            f"bfloat16 of 1e5 = {bf16.item()} "
            "(same 8-bit exponent as float32, survives)"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class DtypeCasterELI5Walkthrough:
    """
    The photo-lab tour in six numbered steps, narrated in plain
    language over the toy vector, with every number computed live so
    the narration can never drift from the truth.
    """

    def run(self) -> Tuple[torch.Tensor, List[DtypeRecord]]:
        """
        Walk the six steps and return the toy tensor plus its ladder.

        Returning both lets the caller reuse the exact data the
        narration used instead of rebuilding it (DRY).
        """
        caster = DtypeCaster()
        photo = torch.tensor(list(TOY_VALUES), dtype=torch.float32)

        print("STEP 1/6 — meet the four pictures as float32")
        print(
            f"        values {photo.tolist()}, dtype {photo.dtype}, "
            f"{caster.memory_bytes(photo)} bytes "
            f"({photo.numel()} values x {photo.element_size()} bytes)"
        )

        print("STEP 2/6 — reprint at half resolution: .to(torch.float16)")
        f16 = caster.cast(photo, torch.float16)
        print(
            f"        values {f16.tolist()}; 1e5 became inf "
            "(half precision tops out at 65504)"
        )

        print("STEP 3/6 — try the wide-exponent reprint: .to(torch.bfloat16)")
        bf16 = caster.cast(photo, torch.bfloat16)
        print(
            f"        values {bf16.tolist()}; 1e5 survived as "
            f"{bf16[1].item()}"
        )

        print("STEP 4/6 — ask for an integer frame: .to(torch.int32)")
        i32 = caster.cast(photo, torch.int32)
        print(
            f"        values {i32.tolist()}; note -1.9 truncated toward "
            "zero to -1 (a chop at the decimal point, not rounding)"
        )

        print("STEP 5/6 — count the ink: memory_bytes = numel x element size")
        print(
            f"        float32 {caster.memory_bytes(photo)} B vs float16 "
            f"{caster.memory_bytes(f16)} B — a "
            f"{caster.memory_bytes(photo) / caster.memory_bytes(f16):.1f}x "
            "reduction"
        )

        print("STEP 6/6 — measure the smudges: max abs error per reprint")
        records = caster.dtype_ladder(photo)
        for record in records:
            error = (
                "inf (overflow!)"
                if math.isinf(record.max_abs_error)
                else f"{record.max_abs_error:.6g}"
            )
            print(
                f"        {record.name}: {record.total_bytes} B, "
                f"max |err| {error}"
            )
        return photo, records


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class DtypeCasterVisualizer:
    """Renders the casting story in three labelled panels."""

    def plot(
        self,
        tensor: Optional[torch.Tensor] = None,
        save_to: Optional[Path] = None,
    ) -> Path:
        """
        Draw (a) the input values, (b) the casting ladder, (c) the
        bytes-versus-error outcome; returns the saved path so main()
        can assert the file exists.
        """
        caster = DtypeCaster()
        photo = (
            tensor
            if tensor is not None
            else torch.tensor(list(TOY_VALUES), dtype=torch.float32)
        )
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)
        self._panel_input(axes[0], photo)
        self._panel_ladder(axes[1], caster, photo)
        self._panel_outcome(axes[2], caster, photo)
        fig.suptitle("Card 08 — casting tensor dtypes (the photo-lab tour)")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_08_dtype_casting.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    # ------------------------------------------------------------------
    def _panel_input(self, ax, photo: torch.Tensor) -> None:
        """Panel (a): the four input values as bars, overflow one flagged."""
        values = photo.tolist()
        bars = ax.bar(range(len(values)), values, color="#4c72b0")
        ax.axhline(0.0, color="#616161", linewidth=0.8)
        for index, value in enumerate(values):
            ax.text(
                index,
                value,
                f"{value:g}",
                ha="center",
                va="bottom" if value >= 0 else "top",
                fontsize=8.5,
            )
        ax.set_xticks(range(len(values)))
        ax.set_xticklabels([f"x[{i}]" for i in range(len(values))])
        ax.set_ylabel("value")
        ax.set_title("(a) input: four float32 samples")
        # The story's antagonist gets a callout before the cast happens.
        ax.annotate(
            "1e5: above the float16 ceiling",
            xy=(1, values[1]),
            xytext=(0.02, 0.72),
            textcoords="axes fraction",
            fontsize=8,
            color="#c62828",
            arrowprops=dict(arrowstyle="->", color="#c62828", lw=1.0),
        )

    # ------------------------------------------------------------------
    def _panel_ladder(self, ax, caster: DtypeCaster, photo: torch.Tensor) -> None:
        """Panel (b): every value's representation per dtype (text matrix)."""
        rungs = caster.ladder
        names = [str(rung).replace("torch.", "") for rung in rungs]
        n_rows = len(TOY_VALUES)
        ax.set_xlim(0.0, len(rungs) + 1.1)
        ax.set_ylim(0.0, n_rows + 1.0)
        ax.axis("off")
        # Column headers: one per ladder rung.
        for col, name in enumerate(names):
            ax.text(
                col + 1.5,
                n_rows + 0.5,
                name,
                ha="center",
                va="center",
                fontsize=9,
                fontweight="bold",
            )
        # Rows: the original value, then its representation per rung.
        for row, value in enumerate(TOY_VALUES):
            y = n_rows - row - 0.5
            ax.text(0.45, y, f"{value:g}", ha="left", va="center", fontsize=9)
            for col, rung in enumerate(rungs):
                cell = float(caster.cast(photo, rung)[row])
                is_inf = math.isinf(cell)
                text = "inf" if is_inf else f"{cell:.4g}"
                ax.add_patch(
                    Rectangle(
                        (col + 1.0, y - 0.38), 1.0, 0.76,
                        fill=False, edgecolor="#c9c9c9", linewidth=0.6,
                    )
                )
                ax.text(
                    col + 1.5, y, text,
                    ha="center", va="center",
                    fontsize=8.5,
                    color="#c62828" if is_inf else "#212121",
                    fontweight="bold" if is_inf else "normal",
                )
        ax.set_title("(b) processing: each value per dtype")

    # ------------------------------------------------------------------
    def _panel_outcome(self, ax, caster: DtypeCaster, photo: torch.Tensor) -> None:
        """Panel (c): storage bytes plus max abs error per rung (log)."""
        records = caster.dtype_ladder(photo)
        names = [record.name for record in records]
        storage = [record.total_bytes for record in records]
        bar_colors = ["#c62828" if record.overflow else "#4c72b0" for record in records]
        bars = ax.bar(names, storage, color=bar_colors, width=0.55)
        for bar, record in zip(bars, records):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{record.total_bytes} B",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
        ax.set_ylabel(f"storage bytes ({photo.numel()} values)")
        ax.set_ylim(0.0, max(storage) * 1.45)

        # Right axis: the accuracy metric, log scale. inf cannot be
        # plotted, so the overflow rung gets a sentinel height plus an
        # unmistakable annotation.
        err_ax = ax.twinx()
        err_ax.set_yscale("log")
        err_ax.set_ylim(1e-9, 1e4)
        for x, record in enumerate(records):
            if math.isinf(record.max_abs_error):
                err_ax.scatter([x], [1e3], color="#c62828", marker="D", s=45, zorder=5)
                err_ax.annotate(
                    "inf (overflow!)",
                    (x, 1e3),
                    textcoords="offset points",
                    xytext=(0, 7),
                    ha="center",
                    fontsize=8,
                    color="#c62828",
                    fontweight="bold",
                )
            else:
                err_ax.scatter(
                    [x], [max(record.max_abs_error, 1e-8)],
                    color="#dd8452", marker="D", s=45, zorder=5,
                )
        err_ax.set_ylabel("max |round-trip error| (log scale)")
        # Legend outside the plot area so no bar is ever covered.
        handles = [
            plt.Rectangle((0, 0), 1, 1, color="#4c72b0"),
            plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#dd8452"),
        ]
        ax.legend(
            handles,
            ["storage bytes", "max |error| after the cast (log scale)"],
            loc="upper center",
            bbox_to_anchor=(0.5, -0.10),
            fontsize=8,
            ncol=2,
        )
        ax.set_title("(c) outcome: bytes saved vs error paid")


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
    """Run every section and finish with self-checks (clean exit = pass)."""
    section("SECTION A — HAPPY PATH: cast, shorthands, combine, truncate, ladder")
    caster = DtypeCaster()
    photo = torch.tensor(list(TOY_VALUES), dtype=torch.float32)
    print(f"sample tensor: {photo.tolist()} (dtype {photo.dtype})")

    f16 = caster.cast(photo, torch.float16)
    print(f"explicit .to(torch.float16): {f16.tolist()}")

    print("shorthands (each equals its .to(dtype) twin):")
    for name, tensor in caster.shorthand_equivalents(photo).items():
        print(f"  {name:<14} -> dtype {tensor.dtype}")

    combined = photo.to(photo.device, dtype=torch.float16)  # one call, two changes
    print(f"combined .to(device, dtype=...): dtype {combined.dtype} on {combined.device}")

    same = caster.cast(photo, torch.float32)  # documented no-op cast
    forced = photo.to(torch.float32, copy=True)  # copy=True defeats the no-op
    print(
        f"no-op cast returns the same object: {same is photo}; "
        f"copy=True returns a new object: {forced is not photo}"
    )

    print(f"legacy .type() spelling: {photo.type()} -> .type(torch.half) "
          f"gives {photo.type(torch.half).dtype}")

    frac = torch.tensor([1.9, -1.9, 2.5, 3.7])
    trunc = caster.cast(frac, torch.int64)
    print(f"float -> int64 truncates toward zero: {frac.tolist()} -> {trunc.tolist()}")

    print("casting ladder (bytes, max |error|, overflow):")
    for record in caster.dtype_ladder(photo):
        error = (
            "inf (overflow!)"
            if math.isinf(record.max_abs_error)
            else f"{record.max_abs_error:.6g}"
        )
        print(
            f"  {record.name:<10} {record.bytes_per_element} B/elem, "
            f"{record.total_bytes} B total, max |err| {error}, "
            f"overflow={record.overflow}"
        )

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = DtypeCasterEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked_photo, walked_records = DtypeCasterELI5Walkthrough().run()
    assert torch.equal(walked_photo, photo)  # the walk reused the same data

    section("SECTION D — VISUALIZATION")
    fig_path = DtypeCasterVisualizer().plot(photo)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Happy-path invariants, all computed from the data (never restated
    # as environment literals).
    assert f16.dtype is torch.float16
    assert torch.equal(f16, photo.half())
    assert f16[1].item() == float("inf")  # 1e5 > 65504 overflows half precision
    assert combined.dtype is torch.float16 and combined.device == photo.device
    assert same is photo and forced is not photo
    assert trunc.tolist() == [1, -1, 2, 3]  # truncation toward zero, both signs
    for name, expected in DtypeCaster.SHORTHAND_DTYPES.items():
        got = caster.shorthand_equivalents(photo)[name]
        assert got.dtype is expected, name
        assert torch.equal(got, photo.to(expected)), name
    ladder = caster.dtype_ladder(photo)
    by_name = {record.name: record for record in ladder}
    assert [record.name for record in ladder] == [
        str(d).replace("torch.", "") for d in caster.ladder
    ]
    assert by_name["float32"].total_bytes == 4 * photo.numel()
    assert by_name["float16"].total_bytes == 2 * photo.numel()
    assert by_name["float16"].overflow and math.isinf(by_name["float16"].max_abs_error)
    assert not by_name["bfloat16"].overflow and by_name["bfloat16"].total_bytes == 2 * photo.numel()
    int32_error = by_name["int32"].max_abs_error  # -1.9 -> -1 loses ~0.9
    # (float32 stores -1.9 as -1.89999997..., so the loss is a hair under 0.9)
    assert abs(int32_error - 0.9) < 0.01
    # Edge-case guards fired exactly as documented.
    assert edges.scenario_missing_value().startswith("NaN preserved through")
    assert "shape (0,)" in edges.scenario_empty_input()
    wrong_type = edges.scenario_wrong_type()
    assert wrong_type.count("caught TypeError") == 2
    assert "Invalid device string" in wrong_type  # the raw trap we translate
    extreme = edges.scenario_extreme_value()
    assert "inf" in extreme and "bfloat16" in extreme
    # Walkthrough and figure delivered their artifacts.
    assert [r.name for r in walked_records] == [r.name for r in ladder]
    assert fig_path.exists() and fig_path.stat().st_size > 0
    print("ALL SELF-CHECKS PASSED — card 08 verified")


if __name__ == "__main__":
    main()
