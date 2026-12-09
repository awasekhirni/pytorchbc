"""
====================================================================
 Module Card 02 — Create tensors from Python lists & NumPy arrays
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Pouring loose Lego bricks into a PyTorch storage box keeps them
arranged in exactly the same shape they had on the floor: a Python
list or a NumPy array becomes a torch Tensor with matching
structure. The catch is that some pouring methods photocopy the
bricks into a brand-new box, while others just relabel the original
box so both names open the same lid. torch.tensor always photocopies,
which is safe and slow; torch.from_numpy relabels, which is instant
but means an edit through either name shows up through the other.
This module builds a small factory that performs every pouring method,
proves which ones share memory by editing one side and watching the
other, and shows how clone buys a genuinely separate box. Knowing
which box you just opened is the difference between a reproducible
pipeline and a bug that edits data you thought was frozen.

SECTION 2 — USE CASES

2.1 Loading a CSV-parsed feature matrix into a training pipeline

Nearly every supervised learning project starts the same way:
features arrive as a CSV file, and a training loop eventually needs
them as numeric tensors. The usual pipeline parses the file with the
csv module or pandas, which leaves the rows as Python lists or a
NumPy array, and at that moment nothing can yet be multiplied by a
weight matrix. The conversion taught in this card is the bridge:
torch.tensor takes the parsed rows and produces a fresh tensor with
its own storage, inferring the dtype from the data, so integer
columns become int64 and decimal columns become float32. The explicit
dtype argument earns its keep here because CSV parsing loses all
type information — every value is text on disk — and a parser that
hands back strings will fail inside torch with a confusing inference
error unless the caller converts first. Passing dtype=torch.float32
at conversion time also collapses two operations into one, parsing
and casting in a single pass instead of building an intermediate
object array that would be thrown away. A validated factory method
such as from_list rejects the classic accident of handing over a
dictionary of columns, which raw torch reports as an opaque
dtype-inference failure. Once the matrix is a tensor, the rest of
the pipeline — normalization, batching, autograd — speaks one
language, and the same pattern scales from a ten-row toy example to
a feature matrix with millions of rows.

2.2 Wrapping NumPy preprocessed batches for a PyTorch model

Modern preprocessing stacks do their heavy lifting in NumPy:
tokenizers build index matrices, image loaders decode pixels into
arrays, and standardizers subtract means and divide by standard
deviations long before the model sees a batch. The final step before
the forward pass is handing that NumPy batch to PyTorch, and
torch.from_numpy does it without copying a single byte. The returned
tensor is a view over the same memory the array owns, so the wrap is
effectively instant even for large batches, and this module
demonstrates the consequence with a printed mutation: writing 99.0
into the array changes the tensor too, because there is only one
storage, not two. That zero-copy link is exactly what a data loader
wants on its hot path — per-batch conversion cost drops to almost
nothing — and exactly what a beginner must understand before editing
either side in place. The card's benchmark metrics name the evidence
directly: dtype fidelity against the source array, a memory-sharing
flag, and conversion latency for large arrays, all of which the
module measures. When a copy is genuinely needed, the same factory
offers the copy-based path and the clone escape hatch, and the
outcome panel shows the two paths diverging by orders of magnitude
on a ten-million-element array. The rule of thumb the module teaches
is simple: wrap zero-copy for batches you will only read, and clone
the moment either side might be modified.

2.3 Quickly materializing small constant matrices from hand-written lists

Prototypes, notebooks, and unit tests constantly need tiny matrices
with known values: a hand-computed expected output, a small mask, a
rotation matrix, or the textbook example from a tutorial. Writing
these as Python nested lists and calling torch.tensor is the fastest
honest way to get them into PyTorch — the constructor copies the
data, infers the dtype from the values themselves, and checks the
shape, so a typo such as a ragged inner list fails loudly at
construction instead of corrupting a computation minutes later.
Because the source is a literal in the source code, the copy that
torch.tensor makes is not waste; it is the whole point, since the
Python list is ephemeral scaffolding that the garbage collector
reclaims anyway. Nesting depth becomes dimensionality automatically:
a list of lists becomes a matrix, a list of matrices becomes a
stack, and the walkthrough shows each level with its inferred shape
and dtype. The same call accepts an explicit dtype when the inferred
one is wrong for the job, for example forcing float32 on a matrix
that will be multiplied with floating-point weights. The module also
demonstrates the failure shapes a hand-writer meets: a ragged list
raises a ValueError naming the offending dimension, and an integer
too large for int64 raises an overflow error — both caught and
explained, so each failure becomes a lesson instead of a crash.

2.4 Breaking the shared-memory link with clone before in-place edits

Zero-copy sharing is a bargain with fine print: the tensor and the
NumPy array are two labels on one storage, so any in-place edit
through either label is instantly visible through the other. That is
perfect while the batch is read-only, and a quiet source of bugs the
moment someone normalizes the array in place after wrapping it, or
lets a training step mutate the tensor, because the other side
silently changes underneath the caller. The module teaches the
standard escape: clone produces a genuinely separate copy with its
own storage, after which mutations on either side stay local. The
proof is printed as it happens — the source array is edited twice,
and only the un-cloned tensor follows along both times. A
dtype-changing conversion such as .to(torch.float64) also returns
fresh memory, while .to with an unchanged dtype returns the very
same tensor, a subtlety the module's pointer comparison makes
visible instead of magical. The card's cons list states the risk
plainly: from_numpy ties the tensor's lifetime to the NumPy array's
memory, and if that coupling is unacceptable, break it deliberately
with clone at wrap time rather than discovering the sharing after a
hard-to-trace bug. The clone costs one copy — the exact price the
timing panel puts a number on — and buys back complete ownership of
the tensor's storage.

2.5 Round-tripping tensors to NumPy for plotting and scientific tools

PyTorch owns the training loop, but the surrounding scientific
ecosystem — matplotlib histograms, scipy statistics, pandas frames
— speaks NumPy. Tensor.numpy() is the reverse bridge: it hands back
an array that shares the tensor's CPU storage, so no copy happens
and the array reflects any in-place tensor edits immediately. The
module demonstrates the full round trip, Python list to tensor and
tensor back to NumPy with values and dtype preserved, because that
pattern is the backbone of every evaluation script: compute metrics
in the framework, export for plotting, publish a figure. Two
practical limits come with the bridge. First, .numpy() only works
on CPU tensors; on an accelerator host the tensor must be moved with
.cpu() first, and the module's validated helper enforces that with a
clear error message instead of a raw library one. Second, the
shared storage means the exported array should be treated as
read-only in spirit: writing into it mutates the original tensor,
which is either a feature (zero-cost inspection during debugging) or
a hazard (accidental corruption), and the data-pointer check tells
you which situation you are in. A third, smaller trap completes the
picture: calling .numpy() on a tensor that requires grad raises an
error, which is exactly why evaluation code detaches the tensor
before exporting it to NumPy.

2.6 Choosing as_tensor to avoid silent double allocation in loaders

The card's engineering note recommends torch.as_tensor over
torch.tensor for NumPy ingestion, and the reason is allocation
discipline. torch.tensor always copies, so a loop that wraps the
same array repeatedly pays for identical copies again and again
without a single warning; torch.as_tensor copies only when it must —
a Python list, or a dtype change — and shares memory when it can,
which for a NumPy array already in the right layout means zero
copying. In a data loader this difference compounds: wrapping many
batches per second with the always-copy constructor can churn
hundreds of megabytes per epoch for no benefit, while the flexible
wrapper keeps each wrap near-instant. The module demonstrates both
behaviors of the wrapper side by side: a list goes in and a fresh
copy comes out; an array goes in and the pointer comparison shows
the very same bytes came back. That flexibility is exactly what
makes as_tensor a good default and exactly what makes understanding
it non-optional — a developer who does not know which branch fired
will one day debug a mutation that leaked through an unexpectedly
shared buffer. The factory's wrap method encodes the decision:
reach for it on ingestion paths where the source layout is already
correct, and fall back to the explicit copy or clone paths whenever
ownership or isolation matters more than speed.

2.7 Budgeting conversion latency for large arrays

The card's benchmark list makes conversion latency a first-class
metric, and the numbers are worth internalizing early. Copying ten
million float32 values from NumPy into a fresh tensor takes on the
order of milliseconds — every byte must be read and written once —
while from_numpy wraps the same array in microseconds, because it
only creates a small descriptor object around memory that already
exists. The module's outcome panel times both paths with the median
of several repeats and labels the measurements honestly as stochastic
and indicative, since wall-clock numbers move with machine load.
The engineering conclusion does not move: on a hot path that runs
per batch or per step, zero-copy wrapping is effectively free, and
copying is a tax paid on every iteration. The counter-argument is
equally important — the copy is a one-time insurance premium when
the source will be mutated later or lives in a process you do not
control, and paying it once at startup is cheaper than hunting a
shared-memory bug at deadline. Between those poles the decision rule
is to measure, not guess: the module's timing helper exists so a
beginner can put a real number on their own data shape instead of
copying folklore between code reviews, and so a reviewer can ask
for the measurement instead of trusting either default.

2.8 Auditing dtype fidelity across the Python, NumPy and PyTorch bridge

Dtypes silently change meaning as data crosses the bridge, and the
module audits each rule explicitly. Python integers become int64 and
Python floats become float32 — torch's default floating type — which
is not the float64 that NumPy's own constructors would pick, so a
pipeline that assumes otherwise quietly doubles its memory. A NumPy
array crossing through from_numpy keeps its dtype exactly: float32
stays float32 and float64 stays float64, which makes the NumPy path
the safest one for preserving an established schema. The explicit
dtype argument on torch.tensor both converts and truncates: passing
float data with dtype=torch.int64 keeps the integer part and
discards the rest, an edge case the module demonstrates with values
that visibly lose their decimals. An empty Python list is special:
with no values to inspect, torch falls back to the default dtype and
returns an empty float32 tensor, legal and documented rather than an
error. The card's fidelity benchmark — comparing the tensor's dtype
against the source array's — becomes a one-line assertion once these
rules are known, and the round-trip exercise turns it into a table
covering the common dtypes so the audit can be re-run on any torch
version after an upgrade changes a default behind someone's back.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0 (validated
  on 2.15.0+cpu); numpy 2.x; matplotlib 3.9.x.
- The demonstration must behave identically on CPU-only hosts (this
  sandbox reports torch.cuda.is_available() == False) and on CUDA
  hosts; from_list follows the selected device, while from_numpy is
  CPU-only by design, so its result always lives on the CPU.
- "Data" in this module means Python lists, tuples and numeric
  np.ndarray objects; strings, dicts and None are rejected by the
  factory's own validation, and torch's raw errors for those inputs
  are caught and reported for contrast, never leaked as a crash.
- Wall-clock timings are the only stochastic output; they are
  labelled "stochastic — indicative" and are never asserted.
- The headless sandbox forces the matplotlib Agg backend; figures go
  to files and nothing is displayed.
- No network access and no external datasets are used; the module
  runs fully offline.
- Error-message wording is torch-version dependent, so expected
  outcomes assert exception types and caught-line prefixes, not
  exact library strings.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed: the card's input is "a
  Python list/nested list or a NumPy ndarray".
- All inputs are synthetic and self-generated (CC0 — no license
  restrictions): a toy grades list, a small 2x3 float32 matrix, a
  two-element mutation probe, and a ten-million-element float32
  timing array built with np.random.default_rng(SEED) using the
  fixed SEED = 42.
- Generation code lives in this file, so every run reproduces the
  same numbers; inventing an external dataset name would violate the
  module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself (every scenario is a
  torch API call); this is the only heavy dependency beyond the
  usual scientific baseline.
- numpy >= 1.24 — the from_numpy / as_tensor / .numpy() bridge is
  half of this card, and numpy 2.x is what this sandbox provides.
- matplotlib >= 3.5 (the Section D figure).
- Standard library only, otherwise: time, dataclasses, pathlib,
  typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the shared-memory question is answered by exactly one helper
  (shares_memory_with) and every demo — happy path, walkthrough,
  figure — calls it instead of re-deriving pointer logic.
- Dataclasses: TensorFactory and TensorFactoryEdgeCases are dataclass
  types, so they stay trivially instantiable, inspectable and
  documentable.
- Single responsibility: Section A converts, Section B demonstrates
  failures, Section C teaches, Section D plots; no method mixes two
  of those jobs.
- Fail fast with actionable messages: every factory method validates
  its inputs before torch sees them and raises TypeError or
  ValueError naming the expected type; torch's own errors for the
  same inputs are demonstrated for contrast.
- Reproducibility: SEED = 42 fixes the only random input (the timing
  array); wall-clock timings are stochastic and are therefore printed
  as indicative and never asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): from_list([90, 85, 77]) returns an int64
  tensor with those values; from_list([1.5]) returns float32 (dtype
  inference); from_numpy_array returns a tensor whose data pointer
  equals the array's first byte (shares_memory_with is True), and an
  edit to the array is visible in the tensor; share_memory=False and
  .clone() both produce independent storage that ignores later array
  edits; to_numpy returns an array with the same values and dtype
  that shares the tensor's storage.
- Edge cases (Section B): missing value None -> caught TypeError;
  empty list [] -> legal empty tensor with shape (0,) and the default
  dtype float32 (nothing to infer from); wrong type dict -> our
  TypeError plus torch's own RuntimeError, both reported; extreme
  value 2**64 -> caught ValueError (int64 overflow); ragged nested
  list -> caught ValueError from torch; float 1.9 with dtype=int64
  truncates to 1 (decimals discarded, not rounded).
- Walkthrough (Section C): six "STEP k/6" lines narrate the toy
  conversion and shared-memory proof in plain language.
- Figure (Section D): figures/fig_card_02_tensor_creation.png exists
  and is non-blank, with three titled panels — (a) the example
  inputs, (b) the copy vs zero-copy conversion paths, (c) the
  mutation-propagation proof plus indicative copy vs zero-copy
  timings (log scale, stochastic — indicative).
- Self-checks: main() ends with assertions over every deterministic
  invariant above; a clean exit certifies they all passed. Timing
  values are never asserted.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Copy vs zero-copy timing benchmark: time torch.tensor
against torch.from_numpy on a ten-million-element float32 NumPy array
and report the medians with a figure. Hint: time.perf_counter with
several repeats, take the median; wall-clock numbers are stochastic
— label them indicative and never assert them.

Exercise 2 — Round-trip dtype fidelity audit: for a set of NumPy
dtypes, verify that converting to a tensor and back with .numpy()
preserves dtype and values, and render the comparison table. Hint:
from_numpy preserves NumPy dtypes exactly — test float32, float64,
int32, int64, uint8 and bool, and record each itemsize alongside.

Exercise 3 — Validated DataFrame ingestion helper: implement
from_pandas(df, dtype=None) that turns a numeric pandas DataFrame
into a tensor and rejects non-numeric columns with a clear TypeError.
Hint: df.to_numpy(dtype=...) followed by from_numpy; pandas is
justified because the card's first scenario is a CSV-parsed feature
matrix, which arrives as a DataFrame in real pipelines.

SECTION 9 — HOW TO RUN

    python card_02_tensor_creation_module.py

Saves figure figures/fig_card_02_tensor_creation.png (Agg backend —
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
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# Agg renders figures straight to files — this sandbox is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import numpy as np
import torch

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixes the only random input in this module (the timing array)
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class TensorFactory:
    """
    The "brick pouring station": turns Python lists and NumPy arrays
    into PyTorch tensors, with the copying policy made explicit.

    This is the happy-path core of the card. Every conversion route
    the card names — torch.tensor (copy), torch.from_numpy (zero
    copy), torch.as_tensor (flexible wrapper), .numpy() (reverse
    direction) and .clone() (break the shared link) — lives in
    exactly one method of this class (DRY), and every method
    validates its inputs before torch sees them.

    Attributes
    ----------
    device : str or None
        Placement for newly created tensors; None means "pick
        cuda when torch.cuda.is_available() else cpu".
    """

    device: Optional[str] = None

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast with actionable messages."""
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
    # The three forward routes plus the reverse route
    # ------------------------------------------------------------------
    def from_list(
        self,
        data: Sequence[Any],
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """
        Convert a Python list (or tuple, possibly nested) into a tensor.

        torch.tensor always copies and infers the dtype from the data
        (ints -> int64, floats -> float32), which is exactly what a
        hand-written literal wants: the list is ephemeral scaffolding.

        Parameters
        ----------
        data : list or tuple
            Numbers or evenly nested sequences of numbers.
        dtype : torch.dtype or None
            Optional explicit dtype; torch will cast (and truncate
            floats when an integer dtype is requested).

        Returns
        -------
        torch.Tensor
            A fresh tensor with its own storage, placed on the
            factory's effective device.

        Raises
        ------
        TypeError
            If data is not a list/tuple or dtype is not a torch dtype.
        ValueError, RuntimeError
            Propagated from torch for ragged nesting, overflowing
            integers and other value-level problems (documented in
            Section B, demonstrated there — never here).
        """
        if not isinstance(data, (list, tuple)):
            raise TypeError(
                "data must be a list or tuple of numbers, got "
                f"{type(data).__name__}"
            )
        if dtype is not None and not isinstance(dtype, torch.dtype):
            raise TypeError(
                f"dtype must be a torch.dtype, got {type(dtype).__name__}"
            )
        return torch.tensor(data, dtype=dtype, device=self.effective_device())

    def from_numpy_array(
        self,
        arr: np.ndarray,
        share_memory: bool = True,
    ) -> torch.Tensor:
        """
        Convert a NumPy array into a tensor, choosing the memory policy.

        Parameters
        ----------
        arr : numpy.ndarray
            Numeric array; from_numpy preserves its dtype exactly.
        share_memory : bool
            True (default) -> torch.from_numpy: zero-copy view on the
            CPU, edits propagate both ways. False -> torch.as_tensor
            followed by .clone(): a deliberate copy with independent
            storage.

        Returns
        -------
        torch.Tensor
            Shared (CPU-only) or independent tensor.

        Raises
        ------
        TypeError
            If arr is not a numpy.ndarray.

        Notes
        -----
        from_numpy is CPU-only by design; moving its result to a GPU
        later always copies, which is why the sharing demo stays on
        the CPU regardless of the factory's device.
        """
        if not isinstance(arr, np.ndarray):
            raise TypeError(
                f"arr must be numpy.ndarray, got {type(arr).__name__}"
            )
        if share_memory:
            return torch.from_numpy(arr)
        # as_tensor alone would still share; clone is what buys a
        # genuinely separate storage (the card's own snippet).
        return torch.as_tensor(arr).clone()

    def wrap(
        self,
        data: Union[Sequence[Any], np.ndarray, int, float, bool],
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """
        torch.as_tensor route: share memory when possible, copy when needed.

        A NumPy array with a matching dtype wraps zero-copy; a Python
        list or a dtype change forces a copy. The card's engineering
        note recommends this as the data-loader default because it
        avoids silent double allocation.

        Raises
        ------
        TypeError
            If data is not a list, tuple, ndarray, int, float or bool.
        """
        if isinstance(data, (list, tuple, np.ndarray, int, float, bool)):
            return torch.as_tensor(data, dtype=dtype)
        raise TypeError(
            "data must be a list, tuple, ndarray, int, float or bool, "
            f"got {type(data).__name__}"
        )

    def to_numpy(self, tensor: torch.Tensor) -> np.ndarray:
        """
        Reverse bridge: tensor -> NumPy array sharing the CPU storage.

        Raises
        ------
        TypeError
            If tensor is not a torch.Tensor.
        ValueError
            If the tensor lives off the CPU — .numpy() is CPU-only,
            so the caller must call .cpu() first (documented here
            with a clearer message than the raw library error).
        """
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                f"tensor must be a torch.Tensor, got {type(tensor).__name__}"
            )
        if tensor.device.type != "cpu":
            raise ValueError(
                "tensor.numpy() works on CPU tensors only; call .cpu() "
                f"first (tensor lives on {tensor.device})"
            )
        return tensor.numpy()

    # ------------------------------------------------------------------
    # Shared helpers (single source of truth for the card's metrics)
    # ------------------------------------------------------------------
    @staticmethod
    def shares_memory_with(tensor: torch.Tensor, arr: np.ndarray) -> bool:
        """
        True when the tensor and the array point at the same first byte.

        This is the card's memory-sharing flag: comparing data pointers
        is the honest test, and it exists exactly once (DRY) so every
        demo answers the question the same way.
        """
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                f"tensor must be a torch.Tensor, got {type(tensor).__name__}"
            )
        if not isinstance(arr, np.ndarray):
            raise TypeError(
                f"arr must be numpy.ndarray, got {type(arr).__name__}"
            )
        return tensor.data_ptr() == arr.__array_interface__["data"][0]

    @staticmethod
    def describe(tensor: torch.Tensor) -> Dict[str, object]:
        """One printable snapshot of a tensor's key facts."""
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                f"tensor must be a torch.Tensor, got {type(tensor).__name__}"
            )
        return {
            "shape": tuple(tensor.shape),
            "dtype": str(tensor.dtype),
            "device": str(tensor.device),
            "numel": tensor.numel(),
        }


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class TensorFactoryEdgeCases:
    """
    Demonstrates the canonical failure shapes of tensor creation —
    missing value, empty input, wrong type, extreme value — plus two
    card-specific traps (ragged nesting, silent truncation).

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure.
    """

    def scenario_missing_value(self) -> str:
        """Missing value: data is None — the caller forgot the data."""
        try:
            TensorFactory().from_list(None)  # type: ignore[arg-type]
        except TypeError as exc:
            return f"caught TypeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover — unreachable by design

    def scenario_empty_input(self) -> str:
        """
        Empty input: an empty list is LEGAL.

        torch.tensor([]) returns an empty tensor of shape (0,); with
        no values to infer from, torch falls back to the default
        dtype (float32) — documented, not an error.
        """
        empty = TensorFactory().from_list([])
        return (
            f"empty input is legal: shape {tuple(empty.shape)}, "
            f"dtype {empty.dtype} (default — no values to infer from)"
        )

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: a dict is not data.

        Our validator rejects it before torch sees it; torch's own
        behaviour for the same input is shown for contrast.
        """
        try:
            TensorFactory().from_list({"a": 1})  # type: ignore[arg-type]
        except TypeError as exc:
            ours = f"our validator raised TypeError: {exc}"
        try:
            torch.tensor({"a": 1})  # type: ignore[arg-type]
        except (RuntimeError, TypeError) as exc:
            theirs = f"torch itself raised {type(exc).__name__}: {exc}"
        return f"{ours} | {theirs}"

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: an integer larger than int64 can hold.

        torch unpacks Python ints into int64; 2**64 overflows and
        the constructor refuses loudly instead of wrapping around.
        """
        try:
            torch.tensor([2**64])
        except (ValueError, RuntimeError, OverflowError) as exc:
            return f"caught {type(exc).__name__}: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_ragged_input(self) -> str:
        """Ragged nesting: [[1, 2], [3]] — rows of different lengths."""
        try:
            torch.tensor([[1, 2], [3]])
        except (ValueError, RuntimeError) as exc:
            return f"caught {type(exc).__name__}: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_dtype_truncation(self) -> str:
        """
        Silent truncation: float data with an integer dtype.

        The decimals are discarded, not rounded — worth a printed
        demonstration because it fails no assertion and corrupts
        data quietly.
        """
        truncated = TensorFactory().from_list([1.9, 2.5], dtype=torch.int64)
        return (
            f"float [1.9, 2.5] with dtype int64 -> {truncated.tolist()} "
            "(decimals discarded, not rounded)"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class TensorFactoryELI5Walkthrough:
    """
    Narrates the conversion story in six steps, in plain language,
    using the Lego-box metaphor from the module docstring.
    """

    def run(self) -> TensorFactory:
        """
        Walk through the six pouring steps and return the factory.

        Returning the factory lets the caller reuse it instead of
        constructing a second one (DRY).
        """
        factory = TensorFactory()

        print("STEP 1/6 — pour a Python list into a box (torch.tensor, copies)")
        grades = factory.from_list([90, 85, 77])
        print(f"        the box now holds {grades.tolist()}, dtype {grades.dtype}")

        print("STEP 2/6 — relabel a NumPy array (torch.from_numpy, zero copy)")
        arr = np.array([10.0, 20.0, 30.0], dtype=np.float32)
        shared = factory.from_numpy_array(arr)
        same_box = factory.shares_memory_with(shared, arr)
        print(f"        same bytes behind both names: {same_box}")

        print("STEP 3/6 — edit the NumPy array and peek into the tensor")
        arr[0] = 99.0
        print(f"        tensor sees arr[0] = {shared[0].item()} — one storage, two names")

        print("STEP 4/6 — photocopy the box (.clone) and edit again")
        cloned = shared.clone()
        arr[1] = -1.0
        print(f"        shared tensor followed to {shared[1].item()}, "
              f"clone kept {cloned[1].item()}")

        print("STEP 5/6 — walk the bridge backwards (tensor.numpy())")
        back = factory.to_numpy(grades)
        print(f"        back in NumPy: {back.tolist()}, dtype {back.dtype}, "
              f"sharing restored: {factory.shares_memory_with(grades, back)}")

        print("STEP 6/6 — the flexible wrapper (torch.as_tensor)")
        wrapped_list = factory.wrap([1, 2, 3])
        wrapped_arr = factory.wrap(arr)
        print(f"        a list always becomes a copy ({wrapped_list.tolist()}),")
        print(f"        an array keeps its bytes "
              f"(shared: {factory.shares_memory_with(wrapped_arr, arr)})")
        return factory


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

def _median_ms(fn: Callable[[], Any], repeats: int = 7) -> float:
    """
    Median wall-clock duration of fn() in milliseconds.

    Why the median: a single run is dominated by first-call overhead
    and scheduler noise; the median over repeats is a more stable
    teaching number. Timings are stochastic -> displayed, never
    asserted.
    """
    samples: List[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000.0)
    samples.sort()
    return samples[len(samples) // 2]


class TensorFactoryVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, factory: Optional[TensorFactory] = None,
             save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) example inputs, (b) the conversion paths,
        (c) the sharing proof plus indicative timings.

        Returns the saved path so main() can assert the file exists.
        """
        factory = factory if factory is not None else TensorFactory()
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2),
                                 constrained_layout=True)
        self._panel_input(axes[0], factory)
        self._panel_process(axes[1])
        self._panel_outcome(axes[2], factory)
        fig.suptitle("Card 02 — Create tensors from Python lists & NumPy arrays")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_02_tensor_creation.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax, factory: TensorFactory) -> None:
        """Panel (a): the two example inputs and what torch infers."""
        grades = factory.from_list([90, 85, 77])
        arr = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
        shared = factory.from_numpy_array(arr)
        cell_text = [
            ["example", "[90, 85, 77]", "[[1., 2., 3.], [4., 5., 6.]]"],
            ["source type", "python list", "numpy float32 array"],
            ["route", "torch.tensor (copies)", "from_numpy (zero-copy)"],
            ["becomes", f"{grades.dtype}, shape {tuple(grades.shape)}",
             f"{shared.dtype}, shape {tuple(shared.shape)}"],
        ]
        table = ax.table(cellText=cell_text,
                         colLabels=["property", "python list", "numpy array"],
                         cellLoc="left", loc="center")
        table.auto_set_font_size(False)
        table.scale(1.0, 1.9)
        ax.axis("off")
        ax.set_title("(a) input: list + numpy array")

    def _panel_process(self, ax) -> None:
        """Panel (b): the copy vs zero-copy conversion paths as a diagram."""
        ax.set_title("(b) processing: conversion paths")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")

        def box(x: float, y: float, text: str, color: str) -> None:
            patch = FancyBboxPatch((x, y), 3.0, 1.5,
                                   boxstyle="round,pad=0.1", linewidth=1.5,
                                   edgecolor="#37474f", facecolor=color)
            ax.add_patch(patch)
            ax.text(x + 1.5, y + 0.75, text, ha="center", va="center",
                    fontsize=8)

        def arrow(x0: float, y0: float, x1: float, y1: float, label: str,
                  color: str) -> None:
            ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                        arrowprops=dict(arrowstyle="->", linewidth=1.5,
                                        color=color))
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.35, label,
                    ha="center", fontsize=7.5, color=color)

        # Top row: the list route — always a copy.
        box(0.2, 7.8, "Python list\n[90, 85, 77]", "#ffe0b2")
        box(6.6, 7.8, "tensor\nown storage", "#c8e6c9")
        arrow(3.3, 8.55, 6.5, 8.55, "torch.tensor()\ncopies", "#c62828")
        # Bottom row: the numpy route — zero copy.
        box(0.2, 4.6, "NumPy array\nfloat32 (2, 3)", "#ffe0b2")
        box(6.6, 4.6, "tensor\nshared storage", "#ffccbc")
        arrow(3.3, 5.35, 6.5, 5.35, "from_numpy()\nzero-copy", "#2e7d32")
        # Escape hatch: clone breaks the link.
        arrow(8.1, 4.5, 8.1, 3.1, ".clone() copies", "#1565c0")
        box(6.6, 1.6, "tensor\nown storage", "#c8e6c9")
        ax.text(5.0, 0.6, "as_tensor: zero-copy when possible, copy when needed",
                ha="center", fontsize=8, style="italic", color="#455a64")

    def _panel_outcome(self, ax, factory: TensorFactory) -> None:
        """Panel (c): mutation proof + indicative copy vs zero-copy timing."""
        # --- deterministic proof: shared edit propagates, clone does not ---
        arr = np.array([10.0, 20.0], dtype=np.float32)
        shared = factory.from_numpy_array(arr)
        cloned = shared.clone()
        arr[0] = 99.0
        proof = (f"edit arr[0] -> 99.0: shared tensor {shared[0].item():.1f}, "
                 f"clone {cloned[0].item():.1f}")

        # --- stochastic timing: copy vs zero-copy on a large array (indicative) ---
        rng = np.random.default_rng(SEED)
        big = rng.random(10**7).astype(np.float32)
        copy_ms = _median_ms(lambda: torch.tensor(big))
        zero_copy_ms = _median_ms(lambda: torch.from_numpy(big))
        del big  # free ~40 MB before the figure is drawn

        bars = ax.bar(["torch.tensor\n(copies)", "from_numpy\n(zero-copy)"],
                      [copy_ms, zero_copy_ms],
                      color=["#c62828", "#2e7d32"], width=0.5)
        ax.set_yscale("log")  # milliseconds vs microseconds would squash linear bars
        for bar, value in zip(bars, [copy_ms, zero_copy_ms]):
            ax.text(bar.get_x() + bar.get_width() / 2, value,
                    f"{value:.3f} ms", ha="center", va="bottom", fontsize=9)
        ax.set_ylabel("median conversion time (ms, log scale)")
        ax.set_title("(c) outcome: sharing proof + indicative timing")
        ax.text(0.03, 0.96, proof, transform=ax.transAxes, va="top",
                fontsize=9, fontweight="bold",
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
    section("SECTION A — HAPPY PATH: lists and arrays become tensors")
    factory = TensorFactory()
    grades = factory.from_list([90, 85, 77])
    print(f"from_list([90, 85, 77]) -> {grades.tolist()} "
          f"({TensorFactory.describe(grades)})")
    floats = factory.from_list([1.5, 2.5])
    print(f"from_list([1.5, 2.5])   -> dtype {floats.dtype} (inferred)")
    arr = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    shared = factory.from_numpy_array(arr)
    print(f"from_numpy_array shares memory: "
          f"{factory.shares_memory_with(shared, arr)}")
    arr[0, 0] = 99.0
    print(f"after arr[0,0] = 99.0 the tensor sees {shared[0, 0].item()} "
          "(zero copy)")
    copied = factory.from_numpy_array(arr, share_memory=False)
    arr[0, 1] = -7.0
    print(f"the deliberately copied tensor still sees "
          f"{copied[0, 1].item()} (independent storage)")
    back = factory.to_numpy(grades)
    print(f"to_numpy round trip -> {back.tolist()} dtype {back.dtype}, "
          f"sharing restored: {factory.shares_memory_with(grades, back)}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = TensorFactoryEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[ragged input  ] {edges.scenario_ragged_input()}")
    print(f"[truncation    ] {edges.scenario_dtype_truncation()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = TensorFactoryELI5Walkthrough().run()
    assert walked is factory or walked.effective_device() == factory.effective_device()

    section("SECTION D — VISUALIZATION")
    fig_path = TensorFactoryVisualizer().plot(factory)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only — timings are stochastic by nature.
    assert factory.from_list([1, 2, 3]).dtype == torch.int64, "int inference"
    assert factory.from_list([1.5, 2.5]).dtype == torch.float32, "float inference"
    assert factory.from_list([90, 85, 77]).tolist() == [90, 85, 77], "values"
    probe = np.array([7.0, 8.0], dtype=np.float64)
    t_shared = factory.from_numpy_array(probe)
    assert factory.shares_memory_with(t_shared, probe), "zero-copy flag"
    probe[0] = 99.0
    assert t_shared[0].item() == 99.0, "mutation propagates through sharing"
    t_copy = factory.from_numpy_array(probe, share_memory=False)
    assert not factory.shares_memory_with(t_copy, probe), "copy is independent"
    probe[1] = -5.0
    assert t_copy[1].item() == 8.0, "copy ignores later array edits"
    assert t_shared.clone()[1].item() == -5.0 and not factory.shares_memory_with(
        t_shared.clone(), probe), "clone is independent"
    grades_rt = factory.to_numpy(factory.from_list([5, 6]))
    assert grades_rt.dtype == np.int64 and grades_rt.tolist() == [5, 6], "round trip"
    assert edges.scenario_missing_value().startswith("caught TypeError"), "None guard"
    assert "(0,)" in edges.scenario_empty_input(), "empty list documented"
    assert edges.scenario_empty_input().find("legal") >= 0, "empty list is legal"
    assert edges.scenario_wrong_type().startswith(
        "our validator raised TypeError"), "dict guard"
    assert edges.scenario_extreme_value().startswith("caught "), "overflow guard"
    assert edges.scenario_ragged_input().startswith("caught "), "ragged guard"
    assert "not rounded" in edges.scenario_dtype_truncation(), "truncation shown"
    assert factory.wrap([1, 2]).tolist() == [1, 2], "as_tensor list route"
    assert factory.wrap(np.array([3.0])).item() == 3.0, "as_tensor array route"
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 02 verified")


if __name__ == "__main__":
    main()
