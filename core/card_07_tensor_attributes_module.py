"""
====================================================================
 Module Card 07 — Inspect tensor attributes (shape, dtype, device)
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Every tensor ships with a label, like a box in a warehouse. The shape
is the box's dimensions — how many compartments it has along each
axis; the dtype is the material inside — float32, int64, bool — and it
prices the box, because byte width times compartment count is the
memory bill; the device is the warehouse it sits in — the CPU
warehouse or a GPU one — and two boxes in different warehouses cannot
be packed together. The layout, strides, and contiguity are the aisle
map: how the compartments are actually arranged on the shelf, which
is why two tensors with the same shape can still behave differently.
This module builds an inspector that reads the whole label in one
call, checks it against what your code promised, and prints a report
your debugging self will thank you for.

SECTION 2 — USE CASES

2.1 Asserting expected input shapes inside forward()

A forward() method is a contract: give me a float32 batch of shape
(B, C, L) and I will give you predictions. The cheapest insurance in
deep learning is to check the contract at the door, because a shape
violation that slips through broadcasts silently — a (B, L) input
against an (L, 1) weight — and produces confidently wrong numbers
instead of an error. Reading the label is O(1): t.shape returns a
torch.Size, which is a subclass of tuple, so it compares equal to a
plain Python tuple and supports len(), indexing, and unpacking
everywhere a tuple does; t.size(1) reads a single axis when that is
all you need. The assert is one line — assert x.shape == (B, C, L),
f'got {x.shape}' — and the message you attach is the difference
between a thirty-second fix and a thirty-minute archaeology session
through someone else's dataloader. The inspector in this module wraps
the pattern in assert_shape(tensor, expected), which raises a
ValueError naming both sides of the disagreement, and checks the
expected spec itself, so a malformed contract fails at setup rather
than at every call. Checked at the boundary, shapes stop being a
global debugging problem and become a local, actionable error
message. The first exercise turns the same idea into a full
precondition helper that also compares dtypes and devices — because a
tensor with the right shape can still be wrong in two other ways.

2.2 Branching on device to choose CPU versus CUDA kernels

Attribute inspection is also how code adapts to hardware instead of
assuming it. t.device.type reads 'cpu' or 'cuda' without touching the
GPU, and a training loop that branches on it picks the right tool
everywhere: pinned memory for the dataloader when the host work
happens on a GPU, mixed-precision autocast on tensor cores, or the
plain CPU path on a laptop. This sandbox is the CPU branch of that
duality — torch.cuda.is_available() is False here — and the module
refuses to hard-code either world: the inspector reports whatever
device a tensor actually lives on, and code that follows the report
behaves identically on both. The card's cons list warns about the
classic mistake anyway: comparing t.device == 'cpu' as strings. That
comparison is False — a torch.device never equals a plain string —
so the CPU-only branch you wrote quietly never runs, and the bug is
invisible until someone profiles it. The correct comparison is
t.device == torch.device('cpu'), or better, t.device ==
other_tensor.device, which handles indexed devices like cuda:1 and
backends like mps that a string check cannot. The second use of the
same inspection is defensive branching: a kernel written for
contiguous CUDA tensors can check strides and fall back to a copy on
the CPU path, and a save routine can route by device so a checkpoint
never contains a surprise meta-device tensor. Reading before
branching costs nanoseconds; guessing costs a 3 a.m. page.

2.3 Logging tensor stats during debugging

When a training run goes wrong, the fastest diagnostic is a printing
habit, not a debugger: log the label of every tensor as it crosses a
suspicious boundary. The inspector's report — shape, dtype, device,
layout, strides, contiguity, byte count — fits on one line per
tensor, and reading three of those lines usually answers the
questions a broken run forces you to guess at. Why did the loss
explode after epoch two? The log line shows the labels jumped from
float32 to float64 when a preprocessing step quietly changed,
doubling memory traffic and changing reduction order. The same report
doubles as a memory detective:
the byte count comes from numel times element size, so a 'why is
this batch two gigabytes' investigation is one printed line instead
of arithmetic on a napkin. Shape drift is the third story the logs
tell: an off-by-one in a slicing step shows up as a dim of 511
instead of 512, invisible in a float, obvious in a report. The
discipline matters because tensor bugs are distant: the line that
created the wrong tensor and the line that crashes are often a
thousand calls apart, and the first label printed after the boundary
is the last honest witness you have. The describe() method formats
exactly this report for humans, and Exercise 3 turns it into a batch
summarizer for a whole dictionary of tensors.

2.4 Strides and contiguity: what shape alone hides

Two tensors can have the same shape and the same values and still be
different objects to a compute kernel, because shape is only the
label's front panel. The strides are the rest of the story: how many
storage steps to take along each axis. t = torch.arange(12).reshape
(3, 4) has strides (4, 1) — contiguous, walking rows back to back —
while its transpose t.t() has strides (1, 4) over the same underlying
shelf of numbers: same shape family, same values, different aisle
map. The consequences are exactly the card's first con: shape alone
does not reveal contiguity or strides. A .view() on the transposed
tensor fails with a view-size complaint even though the shape looks
viewable, while .reshape() silently copies; a kernel that expected
row-major memory now reads columns with a stride of one element and
pays for every cache line; and two 'identical' tensors benchmark
differently because one is contiguous and one is not. The inspector's
stride_report() exists to make this visible: it prints the strides,
the contiguity flag, and a one-line interpretation, so 'is this
tensor safe to view' becomes a lookup instead of folklore. The rule
of thumb the report teaches: transposes, slices with a step, and
permutes produce non-contiguous views — legal, correct, and worth
knowing about before the performance cliff or the view error finds
you first. Exercise 2 makes the arithmetic hands-on by computing a
flat storage offset from the strides and verifying it against the
storage itself.

2.5 Device comparison done right

The card's own note is blunt: always compare devices with t.device
== other.device rather than string equality, so MPS and cuda:1
indices are handled correctly. The reasons are worth internalizing
because each one bites in a different place. First, torch.device never
equals a plain string: t.device == 'cpu' is False even when the
tensor lives on the CPU, so a string-comparison branch is dead code
that looks like working code. Second, str(t.device) works for 'cpu' —
there is no index to lose — but for an indexed device it produces
'cuda:0', and comparing that against 'cuda' fails in the exact
situation where you finally got the GPU working. Third, equality
between devices compares type and index, so cuda:0 == cuda:1 is
False, which is the semantics multi-GPU code actually needs: rank
two's tensors must not be treated as rank one's. The inspector's
report therefore carries the device as a structured object and its
describe() renders both the str() form and the type, so a log line
never forces the next reader to guess what was compared. The
practical habit that survives all the traps: compare tensor against
tensor — x.device == w.device — because both sides then go through
the same structured equality, and a mismatch message can name both
warehouses. On this CPU-only sandbox the demonstration is honest
about the branch it can show: cpu against cpu compares True, cpu
against a meta-device tensor compares False, and the string
comparison is shown failing exactly as documented.

2.6 Memory budgeting from dtype byte widths

Memory planning is arithmetic on the label: bytes = numel times
element_size(). The byte width is fixed by the dtype — one byte for
bool and uint8, two for float16 and int16, four for float32 and
int32, eight for float64 and int64 — and the inspector's report
carries the product, so the arithmetic is never done from memory.
The estimates it enables are the difference between a configuration
that trains and one that thrashes. An activation tensor of shape
(32, 12, 4096) in float32 is 32*12*4096*4 bytes, about 6.3
gigabytes — the kind of number you want as a printed line before
the run starts, not as an out-of-memory traceback after twenty
minutes of loading. Doubling the batch doubles it; casting to mixed
precision halves it; both facts fall out of the same one-line
report. The dtype audit finds quieter leaks too: a pipeline that
grew from int64 labels to float64 metrics via an accidental cast
pays double storage for every element it did not need to, and a 0-dim
scalar tensor still costs its element size, so a million of them in
a Python list is not free. The report also prices the degenerate
cases correctly: a zero-size tensor has numel 0 and costs zero
bytes, which is why an empty batch should be skipped rather than
feared.

2.7 Batch validation of heterogeneous tensor collections

Real pipelines do not handle one tensor; they handle dictionaries of
them — an input batch, a feature bank, a padding mask, a length
vector — and every one of those tensors is a chance for a different
mistake. The batch-level habit this card enables is to validate the
whole collection at the boundary instead of discovering its
inconsistencies one crash at a time. The inspector's report was
designed for exactly this: a dict of name-to-tensor pairs turns into
a table of shapes, dtypes, devices, contiguity flags, and byte
counts, and the eye finds the wrong row instantly — the mask that is
float32 while the loss wants bool, the lengths tensor on the wrong
device, the feature bank that is non-contiguous because someone
transposed it upstream for plotting and shipped that. The third
exercise builds this summarizer end to end: it renders the table,
flags the non-contiguous and otherwise odd rows, and returns the
same data as a dict so tests can assert on it. The flagging rules
matter as much as the table: non-contiguous is legal but worth a
note; a zero-size or 0-dim tensor in a batch is usually a bug in the
sampler; a device that differs from the majority is a cross-device
crash waiting at the first matmul. A summarizer run at the top of
training turns the whole zoo into one glance.

2.8 Zero-dim scalars and degenerate shapes, handled deliberately

Degenerate shapes are where inspection habits pay rent. The 0-dim
tensor — torch.tensor(3.14) — has shape (), dim 0, and numel 1: a
scalar that is still a full tensor, with a dtype, a device, and an
empty strides tuple. It is the shape of every loss value before
.item(), and the difference matters: a 0-dim tensor carries a graph
and lives on a device, while .item() returns a Python float and
breaks both. Treating one as the other is a classic silent bug — a
loss that stays a tensor gets accumulated into a metric that then
owns a piece of the autograd graph, and memory grows until somebody
finds the why-is-my-RAM-climbing bug. The zero-size tensor is the
other extreme: shape (0, 3) with numel 0 and a byte count of zero. It
is legal, it is often correct — an empty batch after filtering, a
no-match search result — and code that inspects before branching
handles it without special cases: the report shows what it is, the
byte count shows it costs nothing, and downstream code that asserts
the shape it was promised fails loudly rather than broadcasting
garbage. Strides still exist for empty and scalar tensors, and the
inspector prints them rather than crashing, because a report
generator that fails on the edge cases is worse than no report.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0 (validated on
  2.15.0+cpu). The card is the source of truth and mandates PyTorch.
- This sandbox is CPU-only (torch.cuda.is_available() == False); no
  expected outcome assumes a GPU. The same code runs unchanged on CUDA
  hosts; nothing here branches on the GPU flag except reporting.
- torch.Size is a tuple subclass: comparisons with plain tuples,
  len(), and indexing are documented torch behavior, asserted here.
- torch.device never equals a plain string (t.device == 'cpu' is
  False); device-to-device equality compares type and index.
  Demonstrated and documented; never relied on for string matching.
- torch.arange(...).t() and .transpose(1, 0) produce non-contiguous
  VIEWS — legal tensors, not errors; documented via stride_report().
- 0-dim tensors (shape ()) and zero-size tensors (numel 0) are legal;
  documented and reported, never crashed on.
- The meta device (torch.device("meta")) is used in the exercise set
  to demonstrate a device mismatch without requiring CUDA; meta
  tensors carry metadata only, which is exactly the point of this
  card.
- The environment is headless: matplotlib uses the Agg backend,
  figures are saved to files, and nothing is displayed.

SECTION 4 — SOURCE DATASETS

- No external dataset is used or needed: the card's input is "any
  existing torch.Tensor whose metadata you want to inspect".
- All inspected objects are self-generated synthetic tensors (CC0 —
  no license restrictions) fully specified by the code in this file:
  a deterministic 3x4 arange grid and its transpose, 0-dim scalars,
  zero-size tensors, a meta-device tensor, and (in the exercise set)
  a small dictionary of mixed tensors built from
  torch.Generator().manual_seed(SEED) with SEED = 42.
- No dataset name, URL, or license is claimed, because none is used;
  inventing one would violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself: every scenario in the
  card is a torch attribute read (shape, dtype, device, layout,
  strides).
- matplotlib >= 3.5 (the Section D figure).
- Standard library only, otherwise: dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the metadata dict is built once in inspect(); describe(),
  assert_shape(), stride_report(), and the visualizer all consume it
  instead of re-reading attributes in five places.
- Dataclasses: TensorInspector is a @dataclass with an injected
  preview cap, so it stays trivially instantiable and inspectable.
- Single responsibility: reporting (Section A), demonstrating
  failures (Section B), teaching (Section C), and plotting (Section
  D) never mix in one method.
- Fail fast with actionable messages: non-tensors are rejected with a
  TypeError naming the received type; assert_shape validates its own
  expected spec before comparing, so a malformed contract fails at
  setup rather than at every call.
- Reproducibility: every report is computed over deterministic
  tensors and asserted; the only random input in the card's
  deliverables uses SEED = 42, and nothing stochastic is asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): inspect() on the 3x4 float32 CPU demo
  tensor returns shape (3, 4), dim 2, numel 12, dtype torch.float32,
  device cpu, layout torch.strided, strides (4, 1), contiguous True,
  element_bytes 4, total_bytes 48; describe() renders a multi-line
  label containing the same facts; assert_shape(toy, (3, 4)) returns
  the tensor; stride_report(toy) documents the contiguous layout.
- Edge case 1, missing value: inspect(None) raises TypeError
  ("must be a torch.Tensor, got NoneType"); caught and printed.
- Edge case 2, empty input: a zero-size (0, 3) tensor is legal and
  reports numel 0, bytes 0, dim 2 — documented, not an error.
- Edge case 3, wrong type: inspecting a plain int (42) raises
  TypeError; caught and printed.
- Edge case 4, extreme value: the 0-dim scalar tensor reports shape
  (), dim 0, numel 1 — the surprising-but-legal end of the shape
  spectrum, documented.
- Additional documented behaviour: the transposed view is NOT an
  error — stride_report shows flipped strides (1, 4) with
  contiguous False while values are preserved; device equality:
  cpu-device == torch.device('cpu') is True, cpu-device == 'cpu' is
  False (structured comparison only), str(device) == 'cpu' is True
  here.
- ELI5 walkthrough: six "STEP k/6" lines narrate the label reading
  and end with the printed manifest.
- Figure: figures/fig_card_07_tensor_attributes.png exists,
  non-blank, with three titled panels — (a) the annotated tensor,
  (b) the metadata table, (c) the memory layout with per-axis
  strides and bytes per dtype.
- Self-checks: main() ends with assertions over every deterministic
  invariant above; a clean exit certifies they all passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — A forward() precondition helper: write
assert_compatible(a, b, same_dtype=True, same_device=True) that
raises a TypeError naming the first mismatch, and demonstrate it
catching a device mismatch. Hint: compare a.device == b.device
(structured equality, never strings); a tensor on the meta device
gives a second warehouse without needing CUDA.

Exercise 2 — Stride arithmetic by hand: compute the flat storage
offset of element (i, j) from the strides of a tensor and its
transpose, and verify both against the tensors themselves. Hint:
offset = i * stride(0) + j * stride(1); a transposed view shares
storage with the base tensor, so the same offset reads the base
tensor's flat index.

Exercise 3 — Batch summarizer: given a dict of named tensors of
mixed shapes and dtypes, render a metadata table, flag the
non-contiguous and degenerate rows, and return the report. Hint:
one row per name from inspect(); flag contiguous False, numel 0, and
dim 0.

SECTION 9 — HOW TO RUN

    python card_07_tensor_attributes_module.py

Saves figure figures/fig_card_07_tensor_attributes.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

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

#: dtype -> bytes per element, the card's second benchmark metric.
#: Built at import from torch itself (not hard-coded) so the table can
#: never disagree with the installed version.
DTYPE_BYTES: Dict[str, int] = {
    str(dtype): torch.tensor(0, dtype=dtype).element_size()
    for dtype in (
        torch.bool, torch.uint8, torch.int16, torch.int32, torch.int64,
        torch.float16, torch.bfloat16, torch.float32, torch.float64,
    )
}


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class TensorInspector:
    """
    The "warehouse clerk": reads a tensor's whole label — shape, dtype,
    device, layout, strides, contiguity, memory cost — in one call.

    This is the happy-path core of the card. Every attribute the card
    names is answered by one method of this class, and the metadata
    dictionary is built exactly once (DRY) for every consumer.

    Attributes
    ----------
    preview_values : int
        Largest number of element values describe() will preview; the
        demo grid stays small, but the cap keeps the printer honest for
        any tensor it is handed.
    """

    preview_values: int = 12

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast with actionable messages."""
        if isinstance(self.preview_values, bool) or not isinstance(
            self.preview_values, int
        ):
            raise TypeError(
                "preview_values must be int, got "
                f"{type(self.preview_values).__name__}"
            )
        if self.preview_values < 1:
            raise ValueError(
                f"preview_values must be >= 1, got {self.preview_values}"
            )

    # ------------------------------------------------------------------
    # Shared validation helper
    # ------------------------------------------------------------------
    @staticmethod
    def _require_tensor(name: str, value: object) -> torch.Tensor:
        """
        Reject anything that is not a torch.Tensor with a TypeError
        naming the received type — None and plain ints included.
        """
        if not isinstance(value, torch.Tensor):
            raise TypeError(
                f"{name} must be a torch.Tensor, got "
                f"{type(value).__name__} — the label reader only reads "
                "real boxes"
            )
        return value

    # ------------------------------------------------------------------
    # The card's core reads
    # ------------------------------------------------------------------
    def inspect(self, tensor: torch.Tensor) -> Dict[str, object]:
        """
        One dictionary snapshot of every attribute the card names.

        All O(1) attribute lookups — the card's own complexity claim —
        so calling this on every tensor that crosses a boundary costs
        nothing measurable.

        Parameters
        ----------
        tensor : torch.Tensor
            Any tensor, including 0-dim and zero-size ones.

        Returns
        -------
        dict
            Keys: shape, dim, numel, dtype, device, device_type,
            layout, strides, storage_offset, contiguous, element_bytes,
            total_bytes.

        Raises
        ------
        TypeError
            If `tensor` is not a torch.Tensor.
        """
        t = self._require_tensor("tensor", tensor)
        return {
            "shape": tuple(t.shape),  # torch.Size IS a tuple subclass
            "dim": t.dim(),
            "numel": t.numel(),
            "dtype": str(t.dtype),
            "device": str(t.device),
            "device_type": t.device.type,  # 'cpu' / 'cuda' / 'meta' ...
            "layout": str(t.layout),
            "strides": tuple(t.stride()),
            "storage_offset": t.storage_offset(),
            "contiguous": t.is_contiguous(),
            "element_bytes": t.element_size(),
            "total_bytes": t.numel() * t.element_size(),
        }

    def describe(self, tensor: torch.Tensor) -> str:
        """
        The same report as a pretty multi-line label for humans.

        Parameters
        ----------
        tensor : torch.Tensor
            Any tensor.

        Returns
        -------
        str
            Newline-separated label lines covering every inspect() key.
        """
        report = self.inspect(tensor)
        return "\n".join([
            "tensor label:",
            f"  shape          : {report['shape']}  (rank {report['dim']})",
            f"  numel          : {report['numel']}",
            f"  dtype          : {report['dtype']}  "
            f"({report['element_bytes']} bytes/element)",
            f"  device         : {report['device']}  "
            f"(type '{report['device_type']}')",
            f"  layout         : {report['layout']}",
            f"  strides        : {report['strides']}",
            f"  storage offset : {report['storage_offset']}",
            f"  contiguous     : {report['contiguous']}",
            f"  memory         : {report['total_bytes']} bytes total",
        ])

    def assert_shape(
        self,
        tensor: torch.Tensor,
        expected: Union[int, Sequence[int]],
    ) -> torch.Tensor:
        """
        A runtime shape contract: return the tensor if it matches,
        raise a ValueError naming both sides if it does not.

        Parameters
        ----------
        tensor : torch.Tensor
            The tensor under contract.
        expected : int or sequence of int
            The promised shape: a single int means a 1-D tensor of
            that length; a tuple/list gives every axis. Negative or
            non-int entries are rejected as a malformed contract.

        Returns
        -------
        torch.Tensor
            The input tensor, so calls can be chained.

        Raises
        ------
        TypeError
            If the tensor is not a tensor, or `expected` is not an int
            or a sequence of non-negative ints.
        ValueError
            If the shape does not match the contract.
        """
        t = self._require_tensor("tensor", tensor)
        if isinstance(expected, bool):
            raise TypeError("expected must not be bool")
        if isinstance(expected, int):
            expected_shape: Tuple[int, ...] = (expected,)
        elif isinstance(expected, (tuple, list)) and all(
            isinstance(d, int) and not isinstance(d, bool) and d >= 0
            for d in expected
        ):
            expected_shape = tuple(expected)
        else:
            raise TypeError(
                "expected must be an int or a tuple/list of non-negative "
                f"ints, got {expected!r}"
            )
        actual = tuple(t.shape)
        if actual != expected_shape:
            raise ValueError(
                f"shape mismatch: expected {expected_shape}, got {actual}"
            )
        return t

    def stride_report(self, tensor: torch.Tensor) -> Dict[str, object]:
        """
        The aisle map: strides, storage offset, and contiguity, with a
        one-line interpretation of what they mean.

        Non-contiguous tensors are NOT an error — this method exists
        precisely to document them: a transposed view is legal,
        correct, and worth knowing about before a .view() call fails
        or a kernel benchmark surprises you.

        Parameters
        ----------
        tensor : torch.Tensor
            Any tensor.

        Returns
        -------
        dict
            Keys: shape, strides, storage_offset, contiguous, note.

        Raises
        ------
        TypeError
            If `tensor` is not a torch.Tensor.
        """
        t = self._require_tensor("tensor", tensor)
        if t.is_contiguous():
            note = (
                "contiguous — elements sit back to back in storage; "
                ".view() is safe and row-major kernels are happy"
            )
        else:
            note = (
                f"NON-contiguous view — stride order {tuple(t.stride())} "
                "differs from a row-major walk; .view() may fail and "
                ".reshape() may silently copy, but the VALUES are correct"
            )
        return {
            "shape": tuple(t.shape),
            "strides": tuple(t.stride()),
            "storage_offset": t.storage_offset(),
            "contiguous": t.is_contiguous(),
            "note": note,
        }

# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class TensorInspectorEdgeCases:
    """
    Demonstrates the four canonical failure shapes named in the module
    brief — missing value, empty input, wrong type, extreme value —
    plus this card's signature surprises (the non-contiguous view that
    is NOT an error, and device-comparison semantics).

    Every scenario catches its documented exception (or documents the
    legal behaviour) and returns a printable line: the demo shows the
    failure, it never *is* the failure.
    """

    inspector: TensorInspector = field(default_factory=TensorInspector)

    def scenario_missing_value(self) -> str:
        """Missing value: None is not a tensor, and never was."""
        try:
            self.inspector.inspect(None)  # type: ignore[arg-type]
        except TypeError as exc:
            return f"caught TypeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover — guard always raises

    def scenario_empty_input(self) -> str:
        """
        Empty input: the zero-size tensor, a legal degenerate.

        shape (0, 3) with numel 0, dim 2, and a byte cost of zero —
        often the correct representation of "empty batch after
        filtering", documented instead of feared.
        """
        empty = torch.zeros(0, 3)
        report = self.inspector.inspect(empty)
        assert report["numel"] == 0 and report["total_bytes"] == 0
        return (
            f"zero-size tensor: shape {report['shape']}, dim {report['dim']}, "
            f"numel {report['numel']}, bytes {report['total_bytes']} — legal, "
            "reported, not an error"
        )

    def scenario_wrong_type(self) -> str:
        """Wrong type: a plain Python int is not a tensor either."""
        try:
            self.inspector.inspect(42)  # type: ignore[arg-type]
        except TypeError as exc:
            return f"caught TypeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: the 0-dim scalar — the other end of the shape
        spectrum, surprising but perfectly legal.

        shape (), dim 0, numel 1: the shape of every loss value before
        .item(), with a full dtype and device despite having no axes.
        """
        scalar = torch.tensor(3.14)
        report = self.inspector.inspect(scalar)
        assert report["shape"] == () and report["numel"] == 1
        return (
            f"0-dim scalar tensor: shape {report['shape']}, dim "
            f"{report['dim']}, numel {report['numel']} — legal and "
            "reported (this is what a loss looks like before .item())"
        )

    def scenario_non_contiguous_view(self) -> str:
        """
        The surprising VALID case: .t() produces a non-contiguous view.

        Not an error — the stride report documents the flipped aisle
        map while the values stay untouched. This is the card's first
        con made visible: shape alone hides strides and contiguity.
        """
        base = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        view = base.t()
        report = self.stride_report_of(view)
        # view[i, j] reads base[j, i]: one asymmetric element proves the
        # view preserves every value even though the aisle map changed.
        values_ok = view[2, 1].item() == base[1, 2].item()
        return (
            f"transposed view is VALID: strides {report['strides']} "
            f"(base had (3, 1)), contiguous={report['contiguous']}, "
            f"values preserved={values_ok} — a view, not a copy, and "
            "never an error"
        )

    def scenario_device_string_compare(self) -> str:
        """
        Device comparison semantics, demonstrated on this host.

        Structured equality (device vs device) is True for a match;
        a device NEVER equals a plain string; str(device) matching
        works for 'cpu' but breaks for indexed devices like 'cuda:0'.
        """
        t = torch.zeros(1)
        structured = t.device == torch.device("cpu")
        against_string = t.device == "cpu"
        string_match = str(t.device) == "cpu"
        return (
            f"t.device == torch.device('cpu') -> {structured} (correct); "
            f"t.device == 'cpu' -> {against_string} (devices never equal "
            "strings); str(t.device) == 'cpu' -> "
            f"{string_match} (works here, but breaks for indexed devices "
            "like cuda:0)"
        )

    def stride_report_of(self, tensor: torch.Tensor) -> Dict[str, object]:
        """Thin wrapper so scenarios read cleanly (single source: A)."""
        return self.inspector.stride_report(tensor)


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class TensorInspectorELI5Walkthrough:
    """
    Narrates the label reading in six steps, in plain language, using
    the shipping-box metaphor from the module docstring.
    """

    def run(self) -> torch.Tensor:
        """
        Walk through the six steps and return the demo tensor.

        Returning the tensor lets the caller reuse the same object
        instead of building a second one (DRY).
        """
        toy = torch.arange(12, dtype=torch.float32).reshape(3, 4)

        print("STEP 1/6 — read the front panel (shape)")
        print(f"        t.shape = {tuple(toy.shape)} — a torch.Size, which "
              f"is a tuple subclass: t.shape == (3, 4) is {toy.shape == (3, 4)}")
        print(f"        single axis via t.size(1) = {toy.size(1)}")

        print("STEP 2/6 — count the axes (dim)")
        print(f"        t.dim() = {toy.dim()} (two axes: rows and columns)")

        print("STEP 3/6 — count the compartments (numel)")
        print(f"        t.numel() = {toy.numel()} (3 rows x 4 columns)")

        print("STEP 4/6 — read material and warehouse (dtype, device)")
        print(f"        t.dtype = {toy.dtype}, t.device = {toy.device} "
              f"(cuda available? {torch.cuda.is_available()})")

        print("STEP 5/6 — read the aisle map (strides, layout)")
        print(f"        t.stride() = {toy.stride()} — 4 steps per row, "
              "1 per column; layout torch.strided")
        transposed = toy.t()
        print(f"        after .t(): strides {transposed.stride()}, "
              f"contiguous={transposed.is_contiguous()} — still valid, "
              "just a different aisle map")

        print("STEP 6/6 — stamp the manifest (inspect)")
        manifest = TensorInspector().inspect(toy)
        print(f"        shape={manifest['shape']} dtype={manifest['dtype']} "
              f"device={manifest['device']}")
        print(f"        bytes: {manifest['numel']} elements x "
              f"{manifest['element_bytes']} bytes = "
              f"{manifest['total_bytes']} total")
        return toy


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class TensorInspectorVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the annotated tensor, (b) the metadata table,
        (c) the memory layout with strides and dtype byte widths.

        Returns the saved path so ``main()`` can assert the file exists.
        """
        toy = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        fig = plt.figure(figsize=(12.5, 4.8), constrained_layout=True)
        sf_input, sf_table, sf_memory = fig.subfigures(1, 3)
        self._panel_input(sf_input, toy)
        self._panel_table(sf_table, toy)
        self._panel_memory(sf_memory, toy)
        fig.suptitle("Card 07 — tensor attributes: shape, dtype, device, strides")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_07_tensor_attributes.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    # -- panel (a): the annotated tensor ---------------------------------
    def _panel_input(self, subfigure, toy: torch.Tensor) -> None:
        """Panel (a): the demo tensor with values and index annotations."""
        ax = subfigure.add_subplot(1, 1, 1)
        ax.set_title("(a) input: t = arange(12).reshape(3, 4)")
        data = toy.numpy()
        ax.imshow(data, cmap="Blues", vmin=0.0, vmax=data.max())
        for r in range(data.shape[0]):
            for c in range(data.shape[1]):
                ax.text(
                    c, r, f"{data[r, c]:g}", ha="center", va="center",
                    fontsize=9, fontweight="bold", color="#263238",
                )
        ax.set_xticks(range(data.shape[1]))
        ax.set_yticks(range(data.shape[0]))
        ax.set_xticklabels([f"col {i}" for i in range(data.shape[1])],
                           fontsize=8)
        ax.set_yticklabels([f"row {i}" for i in range(data.shape[0])],
                           fontsize=8)
        ax.set_xlabel("t.size(1) = 4", fontsize=8)
        ax.set_ylabel("t.size(0) = 3", fontsize=8)
        # Point at one element so the stride panel can refer back to it.
        ax.add_patch(
            plt.Rectangle((1.5, 0.5), 1.0, 1.0, fill=False,
                          edgecolor="#c62828", linewidth=2.2)
        )
        ax.text(
            2.05, 1.02, "t[1, 2] = 6", transform=ax.transData,
            ha="left", va="center", fontsize=8, color="#c62828",
        )

    # -- panel (b): the metadata table -----------------------------------
    def _panel_table(self, subfigure, toy: torch.Tensor) -> None:
        """Panel (b): the label rendered as a table, straight from inspect()."""
        ax = subfigure.add_subplot(1, 1, 1)
        ax.set_title("(b) processing: the metadata table (inspect)")
        report = TensorInspector().inspect(toy)
        rows = [
            ("shape", str(report["shape"])),
            ("dim", str(report["dim"])),
            ("numel", str(report["numel"])),
            ("dtype", str(report["dtype"])),
            ("device", str(report["device"])),
            ("layout", str(report["layout"])),
            ("strides", str(report["strides"])),
            ("contiguous", str(report["contiguous"])),
            ("bytes/element", str(report["element_bytes"])),
            ("total bytes", str(report["total_bytes"])),
        ]
        table = ax.table(
            cellText=[[k, v] for k, v in rows],
            colLabels=["attribute", "value"],
            colWidths=[0.42, 0.58],
            cellLoc="left",
            loc="upper center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.scale(1.0, 1.35)
        ax.axis("off")

    # -- panel (c): memory layout -----------------------------------------
    def _panel_memory(self, subfigure, toy: torch.Tensor) -> None:
        """Panel (c): flat storage of t and of its transposed view."""
        subfigure.suptitle("(c) outcome: memory layout + strides",
                           fontsize=11)
        ax = subfigure.add_subplot(1, 1, 1)
        base = toy.flatten().tolist()
        n = len(base)
        rows = (
            # (row_y, name, stride_text, marked storage slot)
            (1.55, "t   strides (4, 1)", "t[i, j] offset = i*4 + j*1", 1 * 4 + 2),
            (0.0, "t.t() strides (1, 4)", "t.t()[i, j] offset = i*1 + j*4", 1 * 1 + 2 * 4),
        )
        for row_y, name, stride_text, mark_index in rows:
            for slot in range(n):
                color = "#90caf9" if slot != mark_index else "#c62828"
                ax.add_patch(
                    plt.Rectangle((slot * 1.05, row_y), 1.0, 0.9,
                                  facecolor=color, edgecolor="#455a64",
                                  linewidth=0.8)
                )
                ax.text(
                    slot * 1.05 + 0.5, row_y + 0.45, str(base[slot]),
                    ha="center", va="center", fontsize=8,
                )
            ax.text(0.0, row_y + 1.05, name, fontsize=8.5,
                    fontweight="bold")
            ax.text(0.0, row_y - 0.28, stride_text, fontsize=8,
                    color="#c62828" if "t.t()" in name else "#1f77b4")
        ax.text(
            0.0, -0.85,
            "both views share ONE flat shelf of 12 floats; element [1, 2] "
            "sits at slot 6 for t (red, top)\nand slot 9 for t.t() (red, "
            "bottom) — same values, different aisle maps",
            fontsize=7.5,
        )
        ax.text(
            0.0, -1.85,
            "bytes/element: bool 1 | int16/float16 2 | float32/int32 4 | "
            "int64/float64 8",
            fontsize=7.5, fontweight="bold",
        )
        ax.set_xlim(-0.2, n * 1.05 + 0.2)
        ax.set_ylim(-2.1, 2.9)
        ax.axis("off")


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
    section("SECTION A — HAPPY PATH: read the whole label")
    inspector = TensorInspector()
    toy = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    print(inspector.describe(toy))
    print()
    print("assert_shape(toy, (3, 4)) returns the tensor — chaining works")
    assert inspector.assert_shape(toy, (3, 4)) is toy
    report = inspector.stride_report(toy)
    print(f"stride note: {report['note']}")
    print(
        f"cuda available? {torch.cuda.is_available()} — this sandbox is "
        "CPU-only, and nothing in this card assumes otherwise"
    )

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = TensorInspectorEdgeCases()
    print(f"[missing value     ] {edges.scenario_missing_value()}")
    print(f"[empty input       ] {edges.scenario_empty_input()}")
    print(f"[wrong type        ] {edges.scenario_wrong_type()}")
    print(f"[extreme value     ] {edges.scenario_extreme_value()}")
    print(f"[non-contiguous    ] {edges.scenario_non_contiguous_view()}")
    print(f"[device comparison ] {edges.scenario_device_string_compare()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = TensorInspectorELI5Walkthrough().run()
    assert torch.equal(walked, toy), "walkthrough tensor drifted"

    section("SECTION D — VISUALIZATION")
    fig_path = TensorInspectorVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only — attribute reads are exact.
    manifest = inspector.inspect(toy)
    assert manifest["shape"] == (3, 4) and isinstance(toy.shape, torch.Size)
    assert toy.shape == (3, 4), "torch.Size compares equal to a tuple"
    assert manifest["dim"] == 2 and manifest["numel"] == 12
    assert manifest["dtype"] == "torch.float32"
    assert manifest["strides"] == (4, 1) and manifest["contiguous"] is True
    assert manifest["element_bytes"] == 4 and manifest["total_bytes"] == 48
    assert manifest["device_type"] == toy.device.type  # 'cpu' on this host
    # Shape contract: success returns the tensor, failure names both sides.
    assert inspector.assert_shape(toy, (3, 4)) is toy
    assert tuple(inspector.assert_shape(torch.arange(7), 7).shape) == (7,)
    try:
        inspector.assert_shape(toy, (4, 3))
        raise AssertionError("shape mismatch must raise")  # pragma: no cover
    except ValueError as exc:
        assert "expected (4, 3), got (3, 4)" in str(exc)
    # The transposed view: same values, different aisle map, never an error.
    view = toy.t()
    view_report = inspector.stride_report(view)
    assert view_report["strides"] == (1, 4) and view_report["contiguous"] is False
    assert view[1, 2].item() == toy[2, 1].item() == 9.0
    # Device semantics: structured equality only.
    assert (toy.device == torch.device("cpu")) is True
    assert (toy.device == "cpu") is False, "devices never equal plain strings"
    assert str(toy.device) == "cpu"  # true for index-less devices
    meta = torch.zeros(2, 2, device="meta")
    assert (toy.device == meta.device) is False, "different warehouses"
    # Degenerate shapes are legal and reported.
    assert inspector.inspect(torch.tensor(3.14))["shape"] == ()
    zero_report = inspector.inspect(torch.zeros(0, 3))
    assert zero_report["numel"] == 0 and zero_report["total_bytes"] == 0
    assert edges.scenario_missing_value().startswith("caught TypeError")
    assert edges.scenario_wrong_type().startswith("caught TypeError")
    assert "legal, reported, not an error" in edges.scenario_empty_input()
    assert "0-dim scalar tensor" in edges.scenario_extreme_value()
    assert "VALID" in edges.scenario_non_contiguous_view()
    assert "-> True (correct)" in edges.scenario_device_string_compare()
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 07 verified")


if __name__ == "__main__":
    main()
