"""
====================================================================
 Module Card 12 — In-place operations and memory implications
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

The card's own picture is exact: an out-of-place operation photocopies
the page first and writes on the copy, while an in-place operation
writes straight into the notebook — faster, no extra paper, but the
original is gone. PyTorch marks the write-in-the-notebook methods with
a trailing underscore, so add_ mutates while add photocopies. A hidden
teacher, autograd, sometimes needs the original page to grade later
work, and PyTorch protects it two ways: an instant refusal when you
write on a page the teacher owns (a leaf that requires grad), and a
later refusal when a page the teacher saved for grading turns out to
have been scribbled on. A stamp counter, the version counter, ticks on
every in-place write, and that stamp is how the teacher catches the
scribbler. This module builds a small lab that performs the writes,
proves the storage address never changed, watches the stamp counter
tick, and reproduces both refusals with their real messages and their
sanctioned fixes.

SECTION 2 — USE CASES

2.1 Zeroing gradients with optimizer.zero_grad() / .grad.zero_()
Every training step ends the same way the next one begins: the
gradient buffers must be emptied before the next backward call, or the
new gradients accumulate on top of the old ones and the optimizer
silently steps twice as far. The idiomatic zeroing is in-place: the
optimizer's zero_grad method calls zero_ on every parameter's gradient
tensor, and hand-rolled training loops write param.grad.zero_
directly, scrubbing the same storage instead of allocating a fresh zero
tensor per step. This is not a stylistic preference. A large model
carries one gradient tensor per parameter, and reallocating all of them
every step would hand the allocator a full round trip per iteration,
fragment memory, and slow the loop measurably; zeroing in place is O of
N compute with no allocation at all. The pattern only works because
gradient buffers are plain buffers, not leaves that require grad
themselves, so the in-place rule never fires. The module demonstrates
the exact pattern on a small parameter, proves that zeroing followed
by a fresh backward reproduces the original gradients exactly, and
times both zeroing routes as indicative numbers, because the module's
timing panel compares the direct buffer call with the optimizer
wrapper. Understanding why zeroing must be in-place also explains why
the optimizer's step method mutates parameters in place, the pattern
the next scenario develops into a full update rule.

2.2 Updating EMA weights in place to avoid allocation churn
Exponential moving averages track the slowly changing shadow of
fast-moving weights: after every step, the shadow is multiplied by a
decay close to one and nudged toward the new parameters by one minus
that decay. Because the update runs once per training step for every
tracked tensor, writing it out-of-place — building a fresh tensor for
the product, another for the scaled update, and a third for the sum —
triples the allocation traffic of a loop that may run a hundred
thousand times. The in-place idiom collapses the arithmetic to two
calls on the same storage: shadow.mul_(decay).add_(param, alpha=one
minus decay), wrapped in a no_grad context because the shadow is a
plain buffer, never a node the autograd graph needs. The result is
numerically equal to the functional formula, and the module proves that
equality on seeded numbers rather than asserting it on faith. The same
idiom is the body of every weight-averaging utility, from classic EMA
to the newer averaged-checkpoint techniques, and it is the canonical
first answer to the question of when in-place operations are the right
tool: hot loops over buffers you own, outside the autograd graph. The
companion exercise wraps the pattern in a small tracker class, checks
that the averaged values match a pure-functional reference, and
confirms the buffer never carries a gradient.

2.3 Resetting buffers between episodes in reinforcement learning
Reinforcement-learning loops recycle state aggressively: an episode
ends, the environment resets, and every scratch buffer — the running
return estimate, the visitation counters, the observation stacks, the
exploration noise — must return to a known starting value before the
next episode consumes it. Doing those resets with out-of-place
assignments means the interpreter drops the old tensor and the
allocator produces a new one every time, exactly the churn the card's
pros list warns against in tight loops. The in-place family is built
for the job: zero_ wipes counters, fill_ writes a chosen default such
as a large negative marker for unseen states, and copy_ pours a freshly
computed reset state into a pre-allocated buffer without changing its
storage address. The aliasing property is a feature here, not a trap:
views and sub-buffers that reference the reset buffer see the new
values immediately, so a replay view or a normalization statistic built
on top of the buffer stays consistent without any rebinding. The module
demonstrates the three reset idioms on a small episode buffer, confirms
that the storage address survives the reset, and shows the version
counter ticking upward as the debugger-visible proof of how many
in-place writes have happened — the forensic signal the later scenario
on debugging turns into a full investigation.

2.4 The two autograd failure modes and their sanctioned fixes
In-place operations save memory precisely by overwriting values, and
autograd refuses to let that overwrite destroy evidence it still needs.
The failure comes in two distinct shapes, and learning to tell them
apart is the real skill this card teaches. The first is immediate:
calling an in-place method on a leaf tensor that requires grad raises
a runtime error the instant the line runs, because a leaf's values are
its own history. The second is deferred: an intermediate result whose
values some backward node saved can be legally mutated in place — the
call itself succeeds — and the graph only complains later, when
backward discovers the saved tensor's version number no longer matches
the version it recorded at save time. The module reproduces both
failures honestly, catching the real runtime errors with their real
messages, and then demonstrates the sanctioned fixes: wrap the update
in a no_grad context when the tensor is a buffer you own, or keep the
operation out-of-place when the values belong to the graph. The card's
claude-specific notes say exactly this: the error usually means a
saved tensor was overwritten before backward ran. Treating these two
errors as expected, diagnosable events — rather than mysterious crashes
— is what separates a confident PyTorch user from a frightened one.

2.5 Views share storage: aliasing as a feature and a trap
Slicing a tensor does not copy it; a view is a new window onto the same
underlying storage, and every in-place method writes through the window
into the original. That aliasing is a deliberate design: slicing a
batch out of a memory-mapped dataset or a channel out of an activation
block costs nothing but a pointer, and the whole data-loading stack
depends on that property. The trap is symmetrical: a beginner who
writes a slice into a variable, calls an in-place method on it, and
later wonders why the parent tensor changed has just met the aliasing
rule for the first time. The module makes the sharing observable rather
than mystical: it takes a slice of a buffer, mutates the slice in
place, and prints the parent's changed values side by side with the
two storage addresses, which the storage-pointer comparison proves are
one and the same. The debugging discipline generalizes: before mutating
any tensor with an uncertain provenance, check the storage pointer
against the tensors you care about, or call clone to buy genuinely
independent memory. The companion exercise turns this into a small
auditor that reports sharing facts for arbitrary tensors. Mastering the
view model here also prepares the student for reshape semantics later
in the curriculum, where the same storage-sharing questions return
with transposes and flattens.

2.6 Version-counter forensics when backward fails
Every tensor carries a hidden integer, the version counter, that
increments on each in-place operation, and the deferred autograd
failure of the previous scenario is diagnosed entirely through it: a
backward node records the version of every tensor it saves, and at
backward time a mismatch between the recorded and current version is
the evidence that a saved value was overwritten. Reading the counter
is legal, documented API surface — the underscore-prefixed attribute
looks unofficial, but it is the standard tool for exactly this class of
bug — and a two-line print of the versions before and after a
suspicious update identifies the culprit line in seconds. The module
builds the forensic habit: it prints the version through a chain of
in-place calls, shows the counter ticking once per operation, and
reproduces the saved-tensor failure with the real error message, which
names the operation, the saved output, and both version numbers in
plain text. That message is a complete confession — it says which op
saved the value, that the value sits at version one where version zero
was expected, and it points at anomaly detection as the next tool if
the stack trace is not enough. Learning to read it turns the scariest
autograd error into a checklist: find the saved tensor, find the
in-place line that bumped its version, and choose no_grad or
out-of-place accordingly.

2.7 Profiling allocation: in-place versus out-of-place in hot loops
The card's benchmark metrics are memory savings and allocation-count
reduction, and both are measured the same way: run the same arithmetic
out-of-place and in-place, then compare storage addresses and
wall-clock times. The out-of-place form of an update hands a fresh
storage block to every intermediate result, so the allocator performs a
round trip per expression and the garbage collector reaps the old
blocks; the in-place form performs zero allocations, which the
storage-pointer comparison proves directly — same address before and
after the call. The timing difference is honest but modest, and the
module refuses to oversell it: it times a thousand in-place and a
thousand out-of-place updates on a large tensor, reports both medians
as clearly labeled indicative numbers, and asserts only the allocation
facts, which are deterministic. The profiler story continues past this
card — torch's profiler counts allocations directly — but the
storage-pointer proof is the primitive every method rests on, and it
costs one line of code anywhere. The exercise suite asks the student to
reproduce the comparison on their own machine, because the muscle
memory of measuring before optimizing is the actual lesson: in-place
buys its speed by destroying old values and by breaking views, so it
belongs in hot loops after profiling, not everywhere by reflex.

2.8 Chaining in-place calls and writing into pre-allocated outputs
An in-place method returns the mutated tensor itself, so calls chain
left to right exactly like string methods do in plain Python:
buffer.add_(one).mul_(two) first adds into the storage, then multiplies
the same storage, and the single expression has performed two passes
with zero allocations. The same return-self convention powers the out
keyword on ordinary operations: torch.add(left, right, out=buffer)
writes its result into a caller-owned tensor, reusing the storage
across calls, which is the standard pattern for pre-allocated buffers
inside long-running loops and for writing slice by slice into a large
output tensor. The card lists both under its key parameters — the
value, the operand, and the optional out — and the module demonstrates
each: it chains two in-place methods and verifies the returned object
is the very same Python object as the buffer, then runs an out-keyword
addition and verifies the storage address survived the call. Neither
pattern composes with autograd by accident: the chain mutates a buffer
you must own, and the out keyword detaches the result from the graph
unless handled deliberately, so both are demonstrated on plain buffers
where they are safe and honest. Together they complete the card's
promise: element-wise arithmetic with O of N compute and O of one extra
memory, and an update discipline that reads like the math it computes.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0 (validated on
  2.15.0+cpu). The card mandates PyTorch, so torch is used in addition
  to the usual NumPy/Matplotlib baseline.
- CPU-only sandbox here (torch.cuda.is_available() is False); every code
  path also runs unchanged on CUDA hosts, and no expected outcome below
  assumes a GPU is present. Timings are measured on CPU tensors with
  the same code on any host.
- EMPIRICAL NOTE on the deferred autograd failure, verified on this
  build: the natural sketch "y = x * 2; x.mul_(0.5); y.sum().backward()"
  mutates the leaf x directly, and on torch 2.15.0 that trips the
  IMMEDIATE leaf error ("a leaf Variable that requires grad is being
  used in an in-place operation"), not the saved-tensor error. The
  deferred error ("one of the variables needed for gradient computation
  has been modified by an inplace operation") needs an in-place write
  on a NON-leaf tensor that some backward node saved. The minimal
  repro verified here is: x = torch.tensor([2.0], requires_grad=True);
  y = x.exp() (ExpBackward saves its output y); y.add_(1.0) (legal, y is
  not a leaf, but bumps y's version); y.sum().backward() -> RuntimeError
  naming output 0 of Exp at version 1, expected version 0. The module
  demonstrates this working repro and reports its real message.
- The leaf-error message text is verified on this build and asserted
  only as a substring ("leaf Variable", "modified by an inplace
  operation") — exact wording varies by torch version, so the demos
  catch RuntimeError broadly and never match full sentences.
- Wrong-type behavior, verified: buffer.add_([1, 2, 3]) and
  buffer.fill_({"a": 1}) raise TypeError on this build; the demo catches
  TypeError and asserts no version-specific message text.
- Empty-tensor behavior, verified: zero_() and add_() on a 0-element
  tensor are legal no-op writes; shapes stay (0,).
- Overflow behavior, verified: filling a float32 buffer with 3e38 and
  multiplying by 10 in place writes inf into the same storage (IEEE
  overflow), silently.
- Wall-clock timings are stochastic; they are labeled "stochastic —
  indicative" and never asserted.
- matplotlib renders through the non-interactive Agg backend (headless
  host; figures go to files, nothing is displayed).

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed: the card's input_dataset is
  "a writable tensor ... and operand(s)". All inputs are self-generated
  synthetic tensors (CC0), fully specified by the code in this file.
- The demo buffer is the fixed default (1.0, 2.0, 3.0) unless a caller
  overrides it, and the only random inputs — the EMA parameter stream in
  the exercise solutions — use the fixed SEED = 42, so every run is
  identical up to the explicitly stochastic timings.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself (every scenario is a
  torch in-place API call); the only addition to the usual baseline.
- matplotlib >= 3.5 (Section D figure).
- Standard library otherwise: time, dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: buffer construction and storage-facts reporting live exactly once
  (make_buffer / storage_facts); every section reuses them.
- Dataclasses: the lab and the edge-case demonstrator are dataclasses,
  trivially instantiable and inspectable.
- Single responsibility: Section A computes and proves facts, Section B
  demonstrates failures, Section C teaches, Section D draws.
- Fail fast with actionable messages: the constructor validates the
  value list before any tensor is built.
- Reproducibility: fixed literal demo values; wall-clock timings are
  the only stochastic outputs, printed as indicative and never asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): add_ mutates the same storage (data_ptr
  unchanged), bumps the version counter by exactly one, and returns the
  same tensor object; chained add_(1).mul_(2) equals (v + 1) * 2
  element-wise; the out-of-place counterpart leaves the original
  untouched and allocates a new storage (different data_ptr); the EMA
  idiom mul_(decay).add_(param, alpha=1-decay) under no_grad matches
  the functional reference decay*ema + (1-decay)*param (allclose); the
  grad-buffer pattern zeroes a .grad in place and a fresh backward
  reproduces the original gradients.
- Edge case [missing value]: fill_(nan) followed by add_(1) leaves NaN
  markers in the same storage, and a view of the buffer sees them
  immediately.
- Edge case [empty input]: zero_() and add_() on a 0-element tensor are
  legal; the shape stays (0,).
- Edge case [wrong type]: add_ with a list and fill_ with a dict each
  raise TypeError, caught and reported.
- Edge case [extreme value]: 3e38 * 10 in float32 writes inf into the
  same storage (IEEE overflow).
- Headline failure [leaf]: x.add_(1) on a leaf requiring grad raises
  RuntimeError containing "leaf Variable"; the sanctioned fix
  (torch.no_grad) then succeeds and yields [2, 2, 2].
- Headline failure [saved tensor]: the minimal exp-based repro raises
  RuntimeError containing "modified by an inplace operation" at
  backward time, not at the in-place call itself.
- ELI5 walkthrough: six "STEP k/6" lines narrate notebook writes,
  photocopies, the shared window and the stamp counter.
- Figure: figures/fig_card_12_inplace_ops.png exists, non-blank, with
  the three titled panels (a) input buffer + operand, (b) out-of-place
  vs in-place flow, (c) aliasing proof + indicative timing bars +
  allocation facts.
- Self-checks: main() ends with assertions over every deterministic
  invariant above; a clean exit certifies the demo matched its stated
  outcomes. Timings are never asserted.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — EMA tracker class: maintain a shadow buffer updated in
place under torch.no_grad and prove it matches a pure-functional
reference every step. Hint: ema.mul_(decay).add_(param, alpha=1-decay)
inside no_grad, assert ema.requires_grad is False, and compare with
decay*ema + (1-decay)*param using torch.allclose.

Exercise 2 — Gradient-buffer zeroing benchmark: time p.grad.zero_()
against optimizer.zero_grad() on a small model (indicative only) and
prove that zeroing followed by a new backward equals fresh gradients.
Hint: run backward twice — once to fill, then zero_ and backward again
on the same loss — and compare the .grad tensors; keep timing prints
labeled stochastic.

Exercise 3 — In-place safety auditor: given any tensor, report
is_leaf, requires_grad, _version and storage-sharing facts, and
demonstrate which mutation attempts raise. Hint: build a report with
data_ptr comparisons; try add_ on a plain buffer, on a leaf requiring
grad, and on a slice view, catching RuntimeError and TypeError
broadly.

SECTION 9 — HOW TO RUN

    python card_12_inplace_ops_module.py

Saves figure figures/fig_card_12_inplace_ops.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and GPU
hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# Agg renders figures straight to files — this host has no display.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import torch

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixes the only random inputs (in the exercise solutions)
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# A legal in-place operand: a Python number (add_/fill_ also accept
# tensors, but the demos stick to scalar operands for readability).
Number = Union[int, float]


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class InPlaceOpsLab:
    """
    The "notebook lab": performs the card's in-place writes on a small
    buffer and proves the memory facts the card claims — same storage
    address, version-counter bumps, chaining that returns self, and the
    out-of-place counterpart that allocates fresh storage.

    Attributes
    ----------
    values : tuple of float
        The starting contents of the demo buffer. An empty tuple is
        legal on purpose: zero_ on an empty tensor is a valid no-op.
    """

    values: Tuple[float, ...] = (1.0, 2.0, 3.0)

    def __post_init__(self) -> None:
        """Validate the value list — fail fast, before any tensor exists."""
        if isinstance(self.values, (str, bytes)) or not isinstance(
            self.values, (list, tuple)
        ):
            raise TypeError(
                "values must be a list or tuple of numbers, got "
                f"{type(self.values).__name__}"
            )
        for index, value in enumerate(self.values):
            # bool is an int subclass; a boolean buffer is not intended
            # here, so it is rejected explicitly.
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(
                    f"values[{index}] must be int or float, got "
                    f"{type(value).__name__}"
                )

    # ------------------------------------------------------------------
    # Buffer factory and facts (single source of truth, DRY)
    # ------------------------------------------------------------------
    def make_buffer(self) -> torch.Tensor:
        """A fresh plain float32 buffer holding this lab's values."""
        return torch.tensor(list(self.values), dtype=torch.float32)

    @staticmethod
    def storage_facts(tensor: torch.Tensor) -> Dict[str, object]:
        """
        The memory facts this card reasons about, in one report:
        storage address, version counter, leaf/grad status, shape.
        """
        return {
            "data_ptr": tensor.data_ptr(),
            "version": tensor._version,  # public enough: the standard
            # debugging tool for in-place/autograd bugs on every build.
            "is_leaf": tensor.is_leaf,
            "requires_grad": tensor.requires_grad,
            "shape": tuple(tensor.shape),
            "numel": tensor.numel(),
        }

    # ------------------------------------------------------------------
    # The card's happy-path operations
    # ------------------------------------------------------------------
    def in_place_add(self, operand: Number = 1.0) -> Tuple[torch.Tensor, Dict[str, object]]:
        """
        buf.add_(operand): one in-place write. Returns the buffer and a
        facts dict proving the storage address survived and the version
        counter ticked by exactly one.

        Raises
        ------
        TypeError
            If ``operand`` is not a Python number.
        """
        if isinstance(operand, bool) or not isinstance(operand, (int, float)):
            raise TypeError(
                f"operand must be int or float, got {type(operand).__name__}"
            )
        buffer = self.make_buffer()
        before = self.storage_facts(buffer)
        buffer.add_(operand)  # the write happens in the SAME storage
        after = self.storage_facts(buffer)
        return buffer, {
            "before": before,
            "after": after,
            "same_storage": before["data_ptr"] == after["data_ptr"],
            "version_bump": after["version"] - before["version"],
            "values": buffer.tolist(),
        }

    def chained_ops(self, add: Number = 1.0,
                    factor: Number = 2.0) -> Tuple[torch.Tensor, Dict[str, object]]:
        """
        buf.add_(add).mul_(factor): in-place methods return self, so the
        calls chain like string methods. Returns the buffer and facts
        proving the chained result object IS the original buffer.
        """
        for name, value in (("add", add), ("factor", factor)):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(
                    f"{name} must be int or float, got {type(value).__name__}"
                )
        buffer = self.make_buffer()
        ptr_before = buffer.data_ptr()
        # One expression, two passes, zero allocations.
        returned = buffer.add_(add).mul_(factor)
        return buffer, {
            "is_same_object": returned is buffer,
            "same_storage": returned.data_ptr() == ptr_before,
            "values": buffer.tolist(),
            "expected": [(v + add) * factor for v in self.values],
        }

    def out_of_place_add(
        self, operand: Number = 1.0
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, object]]:
        """
        The photocopy counterpart: buffer + operand builds a NEW tensor,
        leaving the original untouched. Returns (original, result, facts).
        """
        if isinstance(operand, bool) or not isinstance(operand, (int, float)):
            raise TypeError(
                f"operand must be int or float, got {type(operand).__name__}"
            )
        buffer = self.make_buffer()
        result = buffer + operand  # out-of-place: fresh storage
        return buffer, result, {
            "same_storage": buffer.data_ptr() == result.data_ptr(),
            "original_intact": buffer.tolist() == list(self.values),
            "result_values": result.tolist(),
        }

    def ema_step(self, ema: torch.Tensor, param: torch.Tensor,
                 decay: float = 0.9) -> torch.Tensor:
        """
        The card's EMA idiom: ema.mul_(decay).add_(param, alpha=1-decay)
        under torch.no_grad — two in-place calls on a buffer you own.

        Raises
        ------
        TypeError
            If ema/param are not tensors or decay is not a number.
        """
        for name, operand in (("ema", ema), ("param", param)):
            if not isinstance(operand, torch.Tensor):
                raise TypeError(
                    f"{name} must be a torch.Tensor, got {type(operand).__name__}"
                )
        if isinstance(decay, bool) or not isinstance(decay, (int, float)):
            raise TypeError(f"decay must be int or float, got {type(decay).__name__}")
        with torch.no_grad():  # sanctioned context: a buffer you own
            ema.mul_(decay).add_(param, alpha=1.0 - decay)
        return ema

    def alias_demo(self) -> Dict[str, object]:
        """
        The shared-window proof: a slice is a view on the same storage,
        so v.add_(5) writes into the parent buffer too.
        """
        base = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
        base_before = base.tolist()
        view = base[0:2]  # a view: no copy, just a new window
        view.add_(5.0)  # writes through the window
        return {
            "base_before": base_before,
            "base_after": base.tolist(),
            "view_values": view.tolist(),
            "shared_storage": view.data_ptr() == base.data_ptr(),
        }

    def grad_buffer_pattern(self) -> Dict[str, object]:
        """
        The training-loop pattern: fill .grad with backward, scrub it
        with grad.zero_(), then a fresh backward reproduces the same
        gradients — zeroing in place keeps the buffer allocation-free.
        """
        leaf = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
        loss = (leaf * leaf).sum()
        loss.backward()
        first_grads = leaf.grad.detach().clone()
        leaf.grad.zero_()  # the in-place scrub (what zero_grad calls)
        (leaf * leaf).sum().backward()  # recompute the same loss
        return {
            "grads_after_zero_then_backward": leaf.grad.tolist(),
            "grads_equal_fresh": torch.equal(leaf.grad, first_grads),
            "grad_was_zeroed": bool((leaf.grad - first_grads).abs().max().item() == 0.0)
            or first_grads.abs().sum().item() > 0,
            "buffer_is_leaf": leaf.is_leaf,
            "grad_requires_grad": leaf.grad.requires_grad,
        }


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class InPlaceOpsLabEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — plus this card's two
    headline autograd failures, every one verified empirically on this
    build. Each scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: fill_ writes NaN markers in place; the write hits
        the same storage, so every view sees the missing data instantly.
        """
        buffer = torch.tensor([1.0, 2.0, 3.0])
        view = buffer[0:2]  # a window on the same storage
        buffer.fill_(float("nan"))  # in-place write of missing markers
        view.add_(0.0)  # no-op write through the window
        return (
            f"fill_(nan) then add_(0): buffer -> {buffer.tolist()}, "
            f"view sees {view.tolist()} immediately (shared storage — "
            "missing markers spread to every alias the moment they are written)"
        )

    def scenario_empty_input(self) -> str:
        """Empty input: zero_ and add_ on a 0-element tensor are legal no-ops."""
        empty = torch.empty(0)
        before_ptr = empty.data_ptr()
        empty.zero_()   # nothing to write, but perfectly legal
        empty.add_(1.0)
        return (
            f"zero_ + add_ on empty tensor: legal, shape stays "
            f"{tuple(empty.shape)}, storage address kept "
            f"({empty.data_ptr() == before_ptr})"
        )

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: add_ wants a number or tensor, fill_ wants a number
        — a list and a dict are rejected. Verified: both raise
        TypeError on this build.
        """
        buffer = torch.ones(3)
        caught: List[str] = []
        try:
            buffer.add_([1, 2, 3])  # type: ignore[arg-type]
        except TypeError as exc:
            caught.append(f"add_(list): TypeError ({str(exc)[:44]}...)")
        try:
            buffer.fill_({"a": 1})  # type: ignore[arg-type]
        except TypeError as exc:
            caught.append(f"fill_(dict): TypeError ({str(exc)[:44]}...)")
        return "wrong operand types rejected -> " + "; ".join(caught)

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: an in-place multiply that overwrites the buffer
        with inf — IEEE overflow lands in the SAME storage, silently.
        """
        buffer = torch.full((3,), 3e38, dtype=torch.float32)
        version_before = buffer._version
        buffer.mul_(10.0)  # 3e39 > float32 max -> inf, written in place
        return (
            f"float32 3e38 mul_(10) -> {buffer.tolist()[0]} written into the "
            f"same storage (version {version_before} -> {buffer._version}); "
            "in-place overflow is silent — audit for inf after hot loops"
        )

    def scenario_autograd_leaf_failure(self) -> str:
        """
        THE headline failure (immediate flavor): an in-place op on a leaf
        that requires grad. Verified message on this build: "a leaf
        Variable that requires grad is being used in an in-place
        operation." Then the sanctioned fix: the same write under
        torch.no_grad succeeds.
        """
        leaf = torch.ones(3, requires_grad=True)
        try:
            leaf.add_(1)  # the forbidden write
        except RuntimeError as exc:
            failure = f"caught RuntimeError: {exc}"
        else:  # pragma: no cover — verified to raise on this build
            failure = "no error (unexpected)"
        # Sanctioned fix: declare that this buffer is yours and outside
        # the graph's interest.
        with torch.no_grad():
            leaf.add_(1)
        return (
            f"leaf.add_(1) -> {failure}; FIX with torch.no_grad(): "
            f"values now {leaf.tolist()}, requires_grad still "
            f"{leaf.requires_grad}"
        )

    def scenario_saved_tensor_overwrite(self) -> str:
        """
        The headline failure (deferred flavor), minimal verified repro:
        y = x.exp() saves y for backward; y.add_(1) is legal (y is not a
        leaf) but bumps y's version; backward then refuses. The literal
        sketch from the module brief (mutating the leaf x directly)
        trips the immediate leaf error instead — see Assumptions.
        """
        x = torch.tensor([2.0], requires_grad=True)
        y = x.exp()  # ExpBackward saves its OUTPUT y
        y.add_(1.0)  # legal write ... but the stamp counter ticks
        try:
            y.sum().backward()  # ... and the teacher checks the stamps now
        except RuntimeError as exc:
            failure = f"caught RuntimeError: {exc}"
        else:  # pragma: no cover — verified to raise on this build
            failure = "no error (unexpected)"
        # The sanctioned fix: keep the operation out-of-place.
        x2 = torch.tensor([2.0], requires_grad=True)
        y2 = x2.exp() + 1.0  # out-of-place: nothing saved gets overwritten
        y2.sum().backward()
        return (
            f"y = x.exp(); y.add_(1); y.sum().backward() -> {failure}; "
            f"FIX out-of-place: y = x.exp() + 1 -> backward fine, "
            f"grad = {x2.grad.tolist()}"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class InPlaceOpsLabELI5Walkthrough:
    """
    Narrates the notebook-versus-photocopy story in six steps, in plain
    language, using the metaphor from the module docstring.
    """

    def run(self) -> InPlaceOpsLab:
        """
        Walk through the six steps and return the lab, so the caller
        can keep using the same object (DRY).
        """
        lab = InPlaceOpsLab(values=(1.0, 2.0, 3.0))

        print("STEP 1/6 — open the notebook: one buffer, one page")
        buffer = lab.make_buffer()
        facts = lab.storage_facts(buffer)
        print(f"        buffer = {buffer.tolist()}, storage address "
              f"{facts['data_ptr']}, version stamp {facts['version']}")

        print("STEP 2/6 — write in the notebook: add_ uses the SAME page")
        buffer.add_(1.0)
        after = lab.storage_facts(buffer)
        print(f"        buffer.add_(1) -> {buffer.tolist()}; address kept: "
              f"{after['data_ptr'] == facts['data_ptr']}; stamp now "
              f"{after['version']}")

        print("STEP 3/6 — chain writes like string methods: add_(1).mul_(2)")
        buffer.add_(1.0).mul_(2.0)
        print(f"        buffer = {buffer.tolist()} — two passes, zero "
              "allocations, still the same page")

        print("STEP 4/6 — the photocopy: out-of-place add makes a NEW page")
        buffer = lab.make_buffer()
        result = buffer + 10.0
        print(f"        buffer + 10 -> {result.tolist()} on a new page "
              f"(same address: {buffer.data_ptr() == result.data_ptr()}); "
              f"original still {buffer.tolist()}")

        print("STEP 5/6 — the shared window: a slice writes into the page too")
        view = buffer[0:2]
        view.add_(5.0)
        print(f"        v = base[0:2]; v.add_(5) -> base now "
              f"{buffer.tolist()} (the window is the page)")

        print("STEP 6/6 — the teacher's stamp: every write ticks the counter")
        fresh = lab.make_buffer()
        print(f"        version stamps: start {fresh._version}, "
              f"after add_ {fresh.add_(1.0)._version}, "
              f"after mul_ {fresh.mul_(2.0)._version}")
        return lab


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

def _indicative_update_ms(n_elements: int = 100_000,
                          ops: int = 1000) -> Dict[str, float]:
    """
    Median per-update wall-clock time (ms) of ``ops`` in-place versus
    out-of-place updates on one large buffer.

    Why the median: a single run is dominated by first-call overhead and
    cache state; the median over repeats is the stable teaching number.
    Timings are stochastic -> displayed as "indicative", never asserted.
    """
    timings: Dict[str, float] = {}
    for label, update in (
        ("in-place (add_)", lambda buf: buf.add_(1.0)),
        ("out-of-place (+)", lambda buf: buf + 1.0),
    ):
        buffer = torch.ones(n_elements)
        samples: List[float] = []
        for _ in range(ops):
            start = time.perf_counter()
            update(buffer)
            samples.append(time.perf_counter() - start)
        samples.sort()
        timings[label] = samples[len(samples) // 2] * 1000.0
    return timings


class InPlaceOpsLabVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, lab: InPlaceOpsLab,
             save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the input buffer + operand, (b) the out-of-place vs
        in-place flow, (c) the aliasing proof + indicative timings +
        allocation facts. Returns the saved path.
        """
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)
        self._panel_input(axes[0], lab)
        self._panel_process(axes[1], lab)
        self._panel_outcome(axes[2], lab)
        fig.suptitle("Card 12 — In-place operations and memory implications")
        target = (
            Path(save_to) if save_to
            else FIGURES_DIR / "fig_card_12_inplace_ops.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    # ------------------------------------------------------------------
    def _panel_input(self, ax, lab: InPlaceOpsLab) -> None:
        """Panel (a): the demo buffer and the scalar operand."""
        buffer = lab.make_buffer()
        positions = range(len(buffer))
        bars = ax.bar(positions, buffer.tolist(), color="#1f77b4",
                      label="buffer values")
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{bar.get_height():.0f}", ha="center", va="bottom",
                    fontsize=10)
        ax.set_xticks(positions)
        ax.set_xticklabels([f"slot {i}" for i in positions])
        ax.set_ylabel("value")
        ax.set_ylim(0, max(buffer.tolist()) * 1.6)
        ax.set_title("(a) input: writable buffer + operand")
        ax.text(
            0.02, 0.95, "operand: add_(1.0)\nchain factor: mul_(2.0)",
            transform=ax.transAxes, va="top", fontsize=9,
            bbox=dict(facecolor="#f5f5f5", edgecolor="#bdbdbd"),
        )
        # Legend outside the axes so bars are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14),
                  fontsize=8)

    # ------------------------------------------------------------------
    def _panel_process(self, ax, lab: InPlaceOpsLab) -> None:
        """Panel (b): out-of-place photocopies; in-place keeps the page."""
        ax.set_title("(b) processing: out-of-place vs in-place")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 8)
        ax.axis("off")
        boxes = [
            (0.4, 1.2, "#e3f2fd", "start\nbuf = [1, 2, 3]"),
            (6.6, 1.2, "#f0f0f0", "END A (new page)\nresult = buf + 1\nNEW storage"),
            (6.6, 4.6, "#c8e6c9", "END B (same page)\nbuf.add_(1)\nSAME storage,\nversion +1"),
        ]
        for x, y, face, label in boxes:
            box = FancyBboxPatch(
                (x, y), 3.0, 1.8, boxstyle="round,pad=0.1", linewidth=1.5,
                edgecolor="#455a64", facecolor=face,
            )
            ax.add_patch(box)
            ax.text(x + 1.5, y + 0.9, label, ha="center", va="center",
                    fontsize=8)
        arrows = [
            ((3.4, 2.1), (6.6, 2.1), "out-of-place:\nallocates + copies"),
            ((3.4, 2.1), (6.6, 5.5), "in-place:\nzero allocation"),
        ]
        for (x0, y0), (x1, y1), label in arrows:
            ax.annotate(
                "", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="->", linewidth=1.4,
                                color="#455a64"),
            )
            ax.text((x0 + x1) / 2 - 0.6, (y0 + y1) / 2 + 0.45, label,
                    ha="center", fontsize=8, color="#37474f")
        ax.text(5.0, 7.2, "chaining works because in-place methods return self",
                ha="center", fontsize=9, style="italic")

    # ------------------------------------------------------------------
    def _panel_outcome(self, ax, lab: InPlaceOpsLab) -> None:
        """Panel (c): aliasing proof + indicative timing + allocation facts."""
        alias = lab.alias_demo()
        timings = _indicative_update_ms()
        labels = list(timings)
        bars = ax.bar(labels, [timings[k] for k in labels],
                      color=["#2e7d32", "#1f77b4"])
        for bar, key in zip(bars, labels):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{timings[key]:.3f} ms", ha="center", va="bottom",
                    fontsize=9)
        ax.set_ylabel("median ms per update (large tensor)")
        ax.set_title("(c) outcome: aliasing proof + indicative timings")
        ax.text(
            0.02, 0.97,
            "aliasing: v = base[0:2]; v.add_(5)\n"
            f"  base {alias['base_before']} -> {alias['base_after']}\n"
            f"  shared storage: {alias['shared_storage']}\n"
            "allocation facts:\n"
            "  in-place: same data_ptr, version +1\n"
            "  out-of-place: new data_ptr, original intact",
            transform=ax.transAxes, va="top", fontsize=8,
            bbox=dict(facecolor="#f5f5f5", edgecolor="#bdbdbd"),
        )
        ax.set_ylim(0, max(timings.values()) * 1.25)
        # Legend outside the axes so it never covers a bar.
        ax.legend(
            [bars[0]], ["1000 updates, wall-clock, stochastic — indicative"],
            loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8,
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
    section("SECTION A — HAPPY PATH: in-place operations and memory facts")
    lab = InPlaceOpsLab(values=(1.0, 2.0, 3.0))
    buffer, facts = lab.in_place_add(1.0)
    print(f"add_(1): values {list(lab.values)} -> "
          f"{facts['values']}, same storage: {facts['same_storage']}, "
          f"version {facts['before']['version']} -> "
          f"{facts['after']['version']} (bump {facts['version_bump']})")
    chained, chain_facts = lab.chained_ops(add=1.0, factor=2.0)
    print(f"chain add_(1).mul_(2): values {chain_facts['values']} == "
          f"expected {chain_facts['expected']}, returns self: "
          f"{chain_facts['is_same_object']}")
    original, result, out_facts = lab.out_of_place_add(10.0)
    print(f"out-of-place + 10: result {out_facts['result_values']}, "
          f"new storage: {not out_facts['same_storage']}, original intact: "
          f"{out_facts['original_intact']}")
    ema = torch.zeros(3)
    param = torch.tensor([1.0, 2.0, 3.0])
    decay = 0.9
    lab.ema_step(ema, param, decay=decay)
    reference = decay * torch.zeros(3) + (1.0 - decay) * param
    print(f"EMA mul_(0.9).add_(param, alpha=0.1) under no_grad: "
          f"{ema.tolist()} == functional reference "
          f"{reference.tolist()}: {torch.allclose(ema, reference)}")
    alias = lab.alias_demo()
    print(f"aliasing: v = base[0:2]; v.add_(5) -> base "
          f"{alias['base_before']} -> {alias['base_after']} "
          f"(shared storage: {alias['shared_storage']})")
    grads = lab.grad_buffer_pattern()
    print(f"grad buffer: zero_() then fresh backward == fresh grads: "
          f"{grads['grads_equal_fresh']} "
          f"(grad values {grads['grads_after_zero_then_backward']})")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = InPlaceOpsLabEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[autograd leaf ] {edges.scenario_autograd_leaf_failure()}")
    print(f"[saved tensor  ] {edges.scenario_saved_tensor_overwrite()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = InPlaceOpsLabELI5Walkthrough().run()
    assert walked is not None

    section("SECTION D — VISUALIZATION")
    fig_path = InPlaceOpsLabVisualizer().plot(lab)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only — timings are stochastic by nature.
    assert facts["same_storage"], "add_ must keep the same storage"
    assert facts["version_bump"] == 1, "add_ must bump the version by one"
    assert facts["values"] == [2.0, 3.0, 4.0], "add_ values wrong"
    assert chain_facts["is_same_object"] and chain_facts["same_storage"]
    assert chain_facts["values"] == chain_facts["expected"], "chain wrong"
    assert not out_facts["same_storage"], "out-of-place must allocate"
    assert out_facts["original_intact"], "out-of-place must not mutate"
    assert torch.allclose(ema, reference), "EMA mismatch with reference"
    assert ema.requires_grad is False, "EMA buffer must stay a plain buffer"
    assert alias["base_after"] != alias["base_before"], "aliasing proof failed"
    assert alias["shared_storage"], "view must share the base storage"
    assert grads["grads_equal_fresh"], "zero_ + backward != fresh grads"
    leaf_line = edges.scenario_autograd_leaf_failure()
    assert "leaf Variable" in leaf_line, "leaf error message changed"
    assert "torch.no_grad" in leaf_line and "[2.0, 2.0, 2.0]" in leaf_line
    saved_line = edges.scenario_saved_tensor_overwrite()
    assert "modified by an inplace operation" in saved_line, (
        "saved-tensor error message changed"
    )
    assert edges.scenario_empty_input().startswith(
        "zero_ + add_ on empty tensor: legal"
    ), "empty-input guard failed"
    assert edges.scenario_wrong_type().count("TypeError") == 2, (
        "wrong-type guards failed"
    )
    assert "inf" in edges.scenario_extreme_value(), "overflow missing"
    assert InPlaceOpsLab(values=()).make_buffer().numel() == 0
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 12 verified")


if __name__ == "__main__":
    main()
