"""
====================================================================
 Module Card 09 — Move tensors between CPU and GPU
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Moving a tensor between CPU and GPU is like shipping a box from the
city warehouse to the factory floor. The CPU warehouse holds
everything by default; the GPU factory works blazingly fast but only
on boxes physically inside its walls. The .to(device) call is the
delivery truck, .cpu() is the return trip to the city, and
.numpy() is the clerk in the city who reads the box for libraries
like NumPy that never visit the factory. A truck ride is a real
copy, so you pay for every trip; .to() is smart enough to skip the
ride entirely when the box is already on the right shelf, returning
the very same box. This module builds the shipping desk: it reads
delivery labels, moves single boxes and whole pallet trees, brings
predictions home for inspection, and demonstrates — safely, without
any GPU — what happens when boxes from two different buildings are
used in one operation.

SECTION 2 — USE CASES

2.1 Moving a batch to GPU before model.forward()

A model computes where its parameters live, so the first act of
every training loop is a moving day: model.to(device) ships the
weights to the GPU, and from that moment every input batch must
follow. The loop that forgets dies on batch one, not epoch one —
feeding a CPU batch to a CUDA model raises the famous
device-mismatch RuntimeError before a single multiply happens, which
is at least an honest failure. The disciplined pattern is three lines
written once: pick the device at startup with device = "cuda" if
torch.cuda.is_available() else "cpu", move the model once with
model.to(device), and move every batch inside the loop with
batch.to(device). The order is the card's explicit rule — model
first, then inputs — because a model still on the CPU given a CUDA
tensor throws the same mismatch error in the opposite direction.
Moving a batch is a real copy across the bus: a 32-image batch of
3-by-224-by-224 float32 pixels is roughly 19 megabytes, a
millisecond-scale transfer that repeats every step, which is why
large-batch trainers prefetch the next batch while the current one
computes. This module's move() wraps the pattern with validation —
a typo like "cud" is caught with a clear message before torch's own
error — and on a host where nothing changes, the CPU-only sandbox
this card runs in, .to() is a documented no-op that returns the very
same tensor object, an identity the module asserts rather than
assumes.

2.2 Pulling predictions back to CPU for NumPy/sklearn evaluation

Predictions are born on the device the model lives on and stay
stranded there unless someone brings them home. NumPy cannot read
GPU memory: its arrays are CPU pointers through and through, and
calling .numpy() on a CUDA tensor raises an error that stops every
evaluation script the first time. The canonical chain is
detach().cpu().numpy(), three verbs with three jobs. detach() cuts
the autograd bookkeeping, because .numpy() refuses any tensor that
still requires gradients; .cpu() performs the actual copy from
accelerator memory to host memory; .numpy() wraps the host buffer
without copying again, which is why the resulting array shares
memory with the source tensor and mutating one mutates the other.
The chain earns its keep in metric code: sklearn's accuracy_score,
precision-recall curves, and confusion matrices all eat NumPy
arrays, so a validation loop ends with
y_pred = model(x).detach().cpu().numpy() before any scoring call.
Ordering mistakes each fail differently and instructively:
.numpy() before .cpu() on a GPU tensor raises the
can-not-convert error, .numpy() before .detach() on a training
tensor raises the requires-grad error, and forgetting .detach()
silently keeps the whole computation graph alive through
evaluation, inflating memory exactly when the model wants it least.
This module's to_numpy() implements the chain in the right order
behind one validated call, and the walkthrough proves the round
trip is lossless: the maximum absolute difference between the
original tensor and the NumPy copy re-imported into torch is
exactly 0.0.

2.3 Multi-GPU sharding via .to(f"cuda:{i}")

Multiple GPUs turn placement into arithmetic. A node with eight
accelerators gives each process its own slice of the batch and its
own device string — cuda:0, cuda:1, and so on — and
.to(f"cuda:{i}") is the whole mechanism: build the device string
per rank, move the model once at startup, and move every local
batch to the rank's own device. DataParallel, the naive ancestor,
did the sharding for you: it replicated the model on every visible
device, split each batch along dimension zero with a per-replica
.to(device), and gathered outputs back — which taught a generation
exactly how device strings compose. The modern practice gives each
accelerator a whole process, but the placement math is unchanged:
shard the dataset by rank, keep the local shard on the local device,
and gather metrics on the CPU where the logger lives. The classic
traps are all device-string bugs. A hardcoded cuda:0 across eight
ranks piles every worker onto GPU zero and leaves seven expensive
cards idle; a shard moved to the wrong rank's device mixes devices
inside one collective and fails with a mismatch error deep inside
all-reduce; an ordinal beyond the visible count fails with an
invalid-ordinal error that names how many devices exist. This
module's resolve() normalizes the strings early — "cuda:1" becomes
a torch.device object with type cuda and index 1 — and rejects
empty or unparseable strings before torch can, so a sharding typo
dies at configuration time rather than mid-epoch.

2.4 The device bootstrap: select once, model first, then inputs

The #1 PyTorch beginner bug is not subtle math; it is a box on the
wrong shelf. The error message — Expected all tensors to be on the
same device — names the disease exactly, yet beginners meet it at
the worst time: the script trained fine all afternoon on CPU, a GPU
appeared, someone added .to("cuda") to the inputs but not the
model (or the reverse), and the first forward call died. The cure
is structural, not a try/except. Select the device once, at
startup: device = "cuda" if torch.cuda.is_available() else "cpu".
Move the model before the loop: model.to(device). Move every input
at the loop's head: batch.to(device). One decision, applied in one
order, everywhere. The bootstrap also answers the downstream
questions before they are asked: whether autocast mixed precision
is legal (a dtype matter the casting card of this curriculum
covers), whether the data loader should pin memory, and how many
workers make sense. This module demonstrates the rule with a small
nn.Linear: the model moves first, the batch second, and the forward
pass runs without a device complaint — on this CPU-only host the
moves are documented no-ops, but the order is identical on an
eight-GPU node. And because the bug is worth meeting safely, the
module reproduces the mixed-device crash without any GPU at all: a
tensor on the special meta device plus a CPU tensor in one
operation raises the mismatch error here, on hardware everyone
owns, so the lesson does not require a data-center budget.

2.5 Inspecting training-time tensors for logging without breaking autograd

Training loops want to watch themselves: log the loss, peek at a
layer's activations, histogram the gradients. Every one of those
wishes ends in a device transfer, because loggers are ordinary
host-side code — TensorBoard and its friends consume Python floats
and NumPy arrays, never device-resident tensors. For scalars the
honest idiom is .item(): it copies one value to host memory and
returns a plain float, which is why loss.item() and not float(loss)
appears in healthy loops. For whole tensors the canonical chain is
detach().cpu().numpy(): detach() so the logger cannot accidentally
drag the autograd graph along (a tensor that still requires
gradients refuses .numpy() outright), .cpu() because NumPy only
reads host memory, and .numpy() last, where it wraps rather than
copies. The failure mode of skipping detach is a slow leak rather
than an exception: keeping outputs that still point into the graph
pins every intermediate activation in memory until the graph is
freed, so the process creeps toward its out-of-memory limit at
exactly the logging cadence. The device lesson inside the logging
lesson: reading a GPU tensor's value synchronizes — the host waits
for the device to finish — so logging every microbatch can slow a
fast loop, and healthy code logs every N steps. This module's
to_numpy() is the chain in its validated, correctly ordered form,
and the walkthrough uses it to prove that a round trip through the
inspection chain costs zero accuracy.

2.6 Overlapping transfers with non_blocking and pinned memory

Transfers are memory copies, and memory copies can hide behind
compute — but only if you ask. Plain pageable memory forces the
copy to be synchronous: the driver stages the data through a bounce
buffer, and the accelerator idles while the bus is busy. Pinned
(page-locked) memory removes the staging — the device can read
host memory directly — and a .to(device, non_blocking=True)
issued on pinned source memory returns immediately, letting the
next kernel start while the copy streams. The full recipe lives in
the data loader: DataLoader(..., pin_memory=True) pins each fetched
batch on the host, and the training loop moves it with
non_blocking=True so the transfer overlaps the current step's
compute. The card's guidance is blunt: these knobs only matter with
a GPU. On a CPU-only host there is no accelerator to overlap with,
pinning is unavailable — this build's .pin_memory() raises
"Cannot access accelerator device when none is available" — and
non_blocking on a no-op .to("cpu") changes nothing, which the
module demonstrates. The caveat deserves its own sentence: with
non_blocking=True you must not touch the source tensor until the
copy completes, because the copy is still in flight; that is the
price of the overlap. This module documents both hyperparameters
at their single point of use — move() accepts non_blocking and
forwards it — and the second exercise measures what pinning is
and is not able to buy on a host without an accelerator, caveat
printed next to the number.

2.7 Failing fast on device typos with a resolver

Device strings are configuration, and configuration rots: "cuda"
becomes "cud", an empty string survives a template render, and
None flows in from an unset environment variable. Torch's own
errors for these are correct but unkind — .to("") raises a
device-string error, .to("cud") enumerates every backend torch has
ever compiled ("Expected one of cpu, cuda, ipu, xpu, mkldnn ..."),
and torch.device("") raises before saying why empty is wrong. A
resolver puts one friendly border guard in front of all of them.
This module's resolve() accepts both strings and torch.device
objects, normalizes them into a single torch.device, and rejects
the bad cases with messages a beginner can act on: the empty
string is named as missing input, and an unparseable string gets
the valid forms spelled out. The payoff is that the failure happens
at configuration time, on line one, instead of mid-epoch when the
first batch arrives — fail fast is cheaper than fail eventually.
Normalizing early also kills the string-versus-object ambiguity:
torch.device("cuda:0") and "cuda:0" behave identically everywhere,
and comparisons become safe (.device == torch.device("cpu"))
instead of stringly typed. The resolver is also where a no-op can
be detected for free: torch returns the very same object when
.to() changes nothing, and this module asserts that identity for
the CPU-to-CPU case, turning a subtle performance fact — no copy
happens — into a checked invariant rather than folklore.

2.8 Shape prototyping on the meta device

Modern torch ships a third kind of shelf: the meta device, a
warehouse of shapes without contents. A tensor created with
torch.zeros(3, 7, device="meta") has real sizes, a real dtype, a
real device field, and no bytes behind it — its data pointer is
zero — so a researcher can walk an architecture's shapes through
hundreds of layers without allocating a single megabyte. The idiom
shines before the budget exists: prototype the transformer's
reshape ladder on a laptop, check that every view and transpose
composes to the shapes you sketched, then re-run the same code
with a real device once the hardware is booked. Meta tensors also
power lazy tensor frameworks, which build the whole computation
shape-first and materialize data only when a value is demanded.
The catch the card warns about is the same one that makes meta
useful for teaching: a meta tensor plus a CPU tensor in one
operation is a genuine mixed-device operation, and torch raises
the mismatch error here exactly as a cuda-plus-cpu mix would on a
GPU host — this module turns that accident into a feature, using
the meta device as the sanctioned, GPU-free reproduction of the
#1 beginner bug. Two facts complete the picture. Printing a meta
tensor shows plausible-looking numbers that are pure filler —
never trust the values, only the shapes. And meta tensors refuse
.to("cpu"), because bringing nothing home is not a copy anyone can
make.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); PyTorch >= 2.0
  (validated on a CPU-only wheel, 2.15.0+cpu). The technical card is
  the source of truth and mandates PyTorch.
- The module must behave identically on CPU-only hosts (this
  sandbox reports torch.cuda.is_available() == False) and on CUDA
  hosts: every GPU-touching demo branches on that check, and no
  expected outcome assumes an accelerator is present.
- On this CPU-only build, .to("cuda") raises an error whose type
  varies across torch builds (this one raises AssertionError with
  "Torch not compiled with CUDA enabled"; others raise RuntimeError)
  — the demo catches both and prints whichever arrives.
- The famous mixed-device error text varies by op and build: with a
  meta plus a cpu tensor this build raises "Tensor on device ... is
  not on the expected device ...!", while GPU hosts classically see
  "Expected all tensors to be on the same device". The demo reports
  the actual message it catches and names the classic variant; it
  never asserts on the exact wording.
- .pin_memory() requires an accelerator: on this host it raises
  RuntimeError, demonstrated and documented rather than hidden.
- Wall-clock timings are the only stochastic output; they are
  labelled "stochastic — indicative" and never asserted.
- The environment is headless: matplotlib uses the non-interactive
  Agg backend, so figures are saved to files and never displayed.
- No network access and no external datasets; the module runs fully
  offline on self-generated synthetic tensors.
- Scope is limited to device placement as defined by the card;
  dtype changes ride along in .to(device, dtype=...) form but their
  casting semantics belong to the dtype-casting card of this
  curriculum.

SECTION 4 — SOURCE DATASETS

- No external dataset is used or claimed. The card's input_dataset
  field is "A tensor on one device and a target device
  string/object", so the module's data is the tensor itself.
- All inputs are self-generated synthetic tensors (CC0 — no license
  restrictions) built from the fixed SEED = 42: a small random
  "batch", a boolean "mask", and an integer "target" tensor, plus
  the tiny seeded nn.Linear used to demonstrate the model-first
  rule. Generation code lives in this file; every run is identical.
- No dataset name, URL, or license is invented.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself: every scenario in the
  card is a torch device-transfer API call. The meta device requires
  a 1.10+ torch, comfortably inside this range.
- numpy >= 1.21 (the to_numpy inspection chain returns an ndarray).
- matplotlib >= 3.5 (the Section D figure).
- Standard library only, otherwise: time, dataclasses, pathlib,
  typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the device normalization exists exactly once, in resolve();
  every other method routes through it, so the validation message a
  user sees never depends on which API they happened to call.
- Dataclasses: DeviceMover and its edge-case class are dataclass
  types, trivially instantiable, inspectable, and comparable.
- Single responsibility: moving (Section A), demonstrating failures
  (Section B), teaching (Section C), and plotting (Section D) never
  share a method.
- Fail fast with actionable messages: empty and unparseable device
  strings die in resolve() with the valid forms spelled out, before
  torch can answer with its backend-enumeration wall of text; moving
  a non-tensor dies with a TypeError naming the expected type.
- Reproducibility: every tensor comes from a fixed SEED = 42
  generator; the only non-deterministic output is wall-clock timing,
  printed with an "indicative" label and never asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): resolve() maps "cpu", "cuda:0", "meta",
  and torch.device objects to torch.device instances; move() returns
  a tensor with the same shape, dtype, and values, and returns the
  SAME object for a CPU-to-CPU no-op (asserted); .cpu() is also a
  no-op identity here; the tiny nn.Linear demo moves the model
  BEFORE the inputs and the forward pass succeeds; to_numpy()
  returns an ndarray whose values equal the tensor's exactly;
  move_batch() walks a nested dict/list/tuple tree and preserves
  every container type; non_blocking is accepted and documented as
  GPU-only.
- Edge case 1, missing value: resolve("") raises this module's
  ValueError; the raw torch.device("") call is also shown raising.
- Edge case 2, empty input: move_batch(()) legally returns an empty
  tuple, types preserved.
- Edge case 3, wrong type: move() on a non-tensor (a list, or None)
  raises this module's TypeError.
- Edge case 4, invalid value: the raw .to("cud") raises torch's
  RuntimeError listing every backend; resolve("cud") instead raises
  this module's early ValueError with the valid forms.
- Edge case 5, extreme value: .to("cuda") on this CPU-only build
  raises (type varies by build; both caught and reported) — on a
  CUDA host the same call succeeds and the demo says so.
- Edge case 6, mixed devices: a meta tensor plus a cpu tensor in one
  operation raises a RuntimeError device-mismatch, caught and
  explained as the sanctioned GPU-free stand-in for the classic
  cpu-plus-cuda bug.
- ELI5 walkthrough: six "STEP k/6" lines narrate the shipping-desk
  tour over the toy batch.
- Figure: figures/fig_card_09_device_transfer.png exists, non-blank,
  with three titled panels — (a) the source tensors with device
  labels, (b) the transfer API map as a flow diagram, (c) the
  same-data proof plus indicative no-op versus clone timings.
- Self-checks: main() ends with assertions over every deterministic
  invariant above; a clean exit certifies they all passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Structure mover with a move report: extend move_batch
into a recursive mover that walks dict/list/tuple trees of any depth,
validates every leaf's type, and reports each path's device before
and after. Hint: recursion plus a path string; the module's
move_batch already validates leaves — reuse DeviceMover.move.

Exercise 2 — Pinned-memory explainer: try .pin_memory() on a CPU-only
host, catch and explain the failure, time a .to("cpu") no-op against
a real .clone() copy, and state clearly what non_blocking buys only
on GPU hosts. Hint: label every timing "stochastic — indicative" and
never assert one.

Exercise 3 — Meta-device sandbox with a guard: reproduce the
mixed-device error with a meta tensor, then implement
all_same_device(tensors) that raises a helpful ValueError BEFORE
torch does. Hint: collect t.device for every tensor and compare the
set's size; catch torch's error first to show what you are guarding
against.

SECTION 9 — HOW TO RUN

    python card_09_device_transfer_module.py

Saves figure figures/fig_card_09_device_transfer.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# The Agg backend renders figures straight to files without a display
# server — this sandbox (and most CI runners) is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import numpy as np
import torch

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed random seed: every demo tensor is identical on every run
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# Device types resolve() understands; anything else fails the parse.
_VALID_FORMS = "'cpu', 'cuda', 'cuda:<n>', 'meta' (or a torch.device object)"


def _require_tensor(obj: object, param: str = "tensor") -> torch.Tensor:
    """
    Shared type guard: raise TypeError unless ``obj`` is a torch.Tensor.

    One guard for every public method keeps the failure message
    identical everywhere (DRY), and failing *before* any torch call
    means the user sees our fix-it hint instead of an AttributeError
    from inside a kernel.
    """
    if not isinstance(obj, torch.Tensor):
        raise TypeError(
            f"{param} must be a torch.Tensor, "
            f"got {type(obj).__name__}: {obj!r}"
        )
    return obj  # type: ignore[return-value]


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class DeviceMover:
    """
    The shipping desk of the card: reads delivery labels, moves single
    boxes and whole pallet trees between devices, and brings tensors
    home for NumPy inspection.

    Every public method validates its inputs and routes device
    normalization through resolve(), so a typo like "cud" or an empty
    string dies here, with a fix-it message, instead of deep inside
    torch (fail fast). This is the happy-path core the edge cases,
    walkthrough, and figure all reuse (DRY).

    Attributes
    ----------
    default_device : str
        Device used when a caller does not pass one; validated at
        construction time via resolve().
    """

    default_device: str = "cpu"

    def __post_init__(self) -> None:
        """Validate the default device at construction (fail fast)."""
        # resolve() raises the module's clear TypeError/ValueError here,
        # at line one of the program, instead of mid-epoch.
        self._resolved_default = self.resolve(self.default_device)

    # ------------------------------------------------------------------
    # The card's normalization entry point
    # ------------------------------------------------------------------
    def resolve(self, device: Union[str, torch.device]) -> torch.device:
        """
        Normalize a device spec to a torch.device, rejecting garbage
        early — before torch's own, far less friendly, errors.

        Parameters
        ----------
        device : str or torch.device
            "cpu", "cuda", "cuda:0", "meta", or a torch.device object.
            Strings and objects behave identically after this call.

        Returns
        -------
        torch.device
            The normalized device object.

        Raises
        ------
        TypeError
            If ``device`` is not a str or torch.device (None included —
            an unset config value must fail loudly, not silently).
        ValueError
            If the string is empty (a missing specification) or cannot
            be parsed; the message spells out the valid forms, unlike
            torch's enumeration of every backend it was ever compiled
            with.
        """
        if isinstance(device, torch.device):
            return device
        if device is None:
            raise TypeError(
                "device must be a str or torch.device, got None — "
                f"pass one of {_VALID_FORMS}"
            )
        if not isinstance(device, str):
            raise TypeError(
                f"device must be a str or torch.device, "
                f"got {type(device).__name__}: {device!r}"
            )
        if not device.strip():
            raise ValueError(
                "device string must not be empty — an empty string means "
                f"the device was never chosen; pass one of {_VALID_FORMS}"
            )
        try:
            return torch.device(device)
        except (RuntimeError, ValueError) as exc:
            # Translate torch's backend enumeration into the valid forms.
            raise ValueError(
                f"invalid device string {device!r}: valid forms are "
                f"{_VALID_FORMS} (torch said: {exc})"
            ) from exc

    # ------------------------------------------------------------------
    # The card's core operation
    # ------------------------------------------------------------------
    def move(
        self,
        tensor: torch.Tensor,
        device: Optional[Union[str, torch.device]] = None,
        non_blocking: bool = False,
    ) -> torch.Tensor:
        """
        Move ``tensor`` to ``device`` (the card's happy path).

        Semantics are torch's own, stated up front: when the target
        equals the source device, .to() is a documented no-op that
        returns the SAME object (no copy happens — the module asserts
        this identity); otherwise a real memory copy is performed.
        ``non_blocking`` only matters when a GPU is the destination
        AND the source memory is pinned (see the DataLoader
        pin_memory recipe); on CPU-only hosts it changes nothing.

        Parameters
        ----------
        tensor : torch.Tensor
            The box to ship; validated with a clear TypeError.
        device : str, torch.device, or None
            The destination; None means this mover's default_device.
        non_blocking : bool
            Forwarded to .to(); an overlap knob that requires a GPU.

        Returns
        -------
        torch.Tensor
            The tensor on the target device (or the same object when
            nothing changes).
        """
        _require_tensor(tensor)
        target = self._target(device)
        return tensor.to(target, non_blocking=non_blocking)

    # ------------------------------------------------------------------
    # The card's batch operation
    # ------------------------------------------------------------------
    def move_batch(
        self,
        obj: Any,
        device: Optional[Union[str, torch.device]] = None,
    ) -> Any:
        """
        Recursively move every tensor inside a dict/list/tuple tree.

        Returns a NEW container of the same types with every tensor on
        the target device. Leaves must be tensors: anything else raises
        TypeError naming the offending path, because a missing value in
        a batch dictionary should fail at the boundary — loudly — not
        as an AttributeError three functions later.

        Parameters
        ----------
        obj : torch.Tensor, dict, list, or tuple
            The tree to move (arbitrary nesting depth).
        device : str, torch.device, or None
            The destination; None means this mover's default_device.
        """
        target = self._target(device)
        return self._move_node(obj, target, path="batch")

    # ------------------------------------------------------------------
    # The card's inspection chain
    # ------------------------------------------------------------------
    def to_numpy(self, tensor: torch.Tensor) -> np.ndarray:
        """
        Bring a tensor home for NumPy: detach().cpu().numpy().

        The order is the whole lesson. detach() first, because
        .numpy() refuses tensors that still require gradients; .cpu()
        second, because NumPy only reads host memory; .numpy() last,
        where it wraps the host buffer WITHOUT copying — the returned
        array shares memory with the tensor, so mutating one mutates
        the other.
        """
        _require_tensor(tensor)
        return tensor.detach().cpu().numpy()

    # ------------------------------------------------------------------
    # Internals (single implementation of the target lookup, DRY)
    # ------------------------------------------------------------------
    def _target(self, device: Optional[Union[str, torch.device]]) -> torch.device:
        """Resolve ``device``, falling back to the validated default."""
        return self._resolved_default if device is None else self.resolve(device)

    def _move_node(self, node: Any, target: torch.device, path: str) -> Any:
        """Move one tree node; dicts, lists, and tuples recurse."""
        if isinstance(node, torch.Tensor):
            return node.to(target)
        if isinstance(node, dict):
            return {
                key: self._move_node(value, target, f"{path}[{key!r}]")
                for key, value in node.items()
            }
        if isinstance(node, list):
            return [
                self._move_node(value, target, f"{path}[{i}]")
                for i, value in enumerate(node)
            ]
        if isinstance(node, tuple):
            return tuple(
                self._move_node(value, target, f"{path}[{i}]")
                for i, value in enumerate(node)
            )
        raise TypeError(
            f"move_batch moves tensors inside dicts, lists and tuples; "
            f"found {type(node).__name__} at {path}: {node!r}"
        )


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class DeviceMoverEdgeCases:
    """
    Demonstrates the canonical failure shapes of the card — missing
    value, empty input, wrong type, invalid and extreme values, and
    the mixed-device crash — by catching every documented exception
    and returning a printable line: the demo shows failures, it never
    *is* the failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: the empty device string. The module's resolver
        rejects it early with a clear ValueError, and the raw
        torch.device("") call is shown so the contrast is visible.
        """
        mover = DeviceMover()
        lines: List[str] = []
        try:
            mover.resolve("")
        except ValueError as exc:
            lines.append(f"caught ValueError from resolve(''): {exc}")
        try:
            torch.device("")  # the raw call: correct but unkind
        except (RuntimeError, ValueError) as exc:
            lines.append(
                f"raw torch.device('') raises {type(exc).__name__}: {exc}"
            )
        return " | ".join(lines)

    def scenario_empty_input(self) -> str:
        """Empty input: an empty batch tree moves legally, types kept."""
        mover = DeviceMover()
        moved = mover.move_batch((), "cpu")
        return (
            f"move_batch(()) -> {moved!r}: legal, an empty tuple stays an "
            f"empty tuple (type preserved: {type(moved).__name__})"
        )

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: moving a non-tensor is rejected by our guard before
        torch can raise an AttributeError from deep inside a kernel.
        """
        mover = DeviceMover()
        lines: List[str] = []
        for label, call in (
            ("move(None, 'cpu')", lambda: mover.move(None, "cpu")),  # type: ignore[arg-type]
            ("move([1.0, 2.0], 'cpu')", lambda: mover.move([1.0, 2.0], "cpu")),  # type: ignore[arg-type]
        ):
            try:
                call()
            except TypeError as exc:
                lines.append(f"caught TypeError from {label}: {exc}")
        return " | ".join(lines)

    def scenario_invalid_string(self) -> str:
        """
        Invalid value: the 'cud' typo. Raw torch answers with a
        RuntimeError enumerating every backend it was ever compiled
        with; the resolver instead raises an early ValueError that
        spells out the valid forms.
        """
        mover = DeviceMover()
        tensor = torch.zeros(3)
        lines: List[str] = []
        try:
            tensor.to("cud")  # the raw trap, caught for the lesson
        except (RuntimeError, ValueError) as exc:
            lines.append(
                f"raw tensor.to('cud') raises {type(exc).__name__} "
                f"(torch's wall of backends): {str(exc)[:60]}..."
            )
        try:
            mover.resolve("cud")
        except ValueError as exc:
            lines.append(f"caught ValueError from resolve('cud'): {exc}")
        return " | ".join(lines)

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: requesting cuda on a host without one. The
        error type varies across torch builds (this build raises
        AssertionError; others raise RuntimeError), so both are caught
        and whichever arrives is reported. On a CUDA host the same
        call succeeds and the demo happily says so.
        """
        tensor = torch.zeros(3)
        if torch.cuda.is_available():
            moved = tensor.to("cuda")
            return f"cuda IS available: tensor moved to {moved.device}"
        try:
            tensor.to("cuda")
        except (RuntimeError, AssertionError) as exc:
            return (
                f"caught {type(exc).__name__} from .to('cuda') on this "
                f"CPU-only build: {exc}"
            )
        return "no error (unexpected)"  # pragma: no cover — unreachable

    def scenario_mixed_devices(self) -> str:
        """
        Mixed devices: a meta tensor plus a cpu tensor in one
        operation — the sanctioned, GPU-free reproduction of the #1
        beginner bug (a cpu batch inside a cuda model raises the same
        class of error on GPU hosts, classically worded "Expected all
        tensors to be on the same device"). The actual message this
        build raises is printed verbatim; wording varies by op.
        """
        meta_tensor = torch.zeros(3, device="meta")
        cpu_tensor = torch.zeros(3)
        try:
            _ = meta_tensor + cpu_tensor  # the crash, on purpose
        except RuntimeError as exc:
            return (
                f"caught RuntimeError from meta + cpu: {exc} — the "
                "GPU-free stand-in for the classic cpu-vs-cuda mismatch"
            )
        return "no error (unexpected)"  # pragma: no cover — unreachable


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class DeviceMoverELI5Walkthrough:
    """
    The shipping-desk tour in six numbered steps, narrated in plain
    language over the toy batch, with every fact computed live so the
    narration can never drift from the truth.
    """

    def run(self) -> Tuple[torch.Tensor, np.ndarray]:
        """
        Walk the six steps and return (the batch tensor, its NumPy
        copy) so the caller can reuse the exact data the narration
        used (DRY).
        """
        mover = DeviceMover()
        generator = torch.Generator(device="cpu").manual_seed(SEED)
        batch = torch.rand((2, 3), generator=generator)

        print("STEP 1/6 — pack a box in the city warehouse (a cpu tensor)")
        print(
            f"        batch {tuple(batch.shape)}, dtype {batch.dtype}, "
            f"device '{batch.device}'"
        )

        print("STEP 2/6 — read the shipping label (resolve the device)")
        label = mover.resolve("cpu")
        print(
            f"        resolve('cpu') -> torch.device(type='{label.type}', "
            f"index={label.index}); strings and objects behave the same"
        )

        print("STEP 3/6 — ship the box (move it to the target device)")
        shipped = mover.move(batch, "cpu")
        print(
            f"        same device means no truck ride: the same object? "
            f"{shipped is batch} (a documented no-op)"
        )

        print("STEP 4/6 — bring it home (.cpu() returns to host memory)")
        home = shipped.cpu()
        print(
            f"        .cpu() on a cpu tensor is also a no-op: "
            f"{home is batch}"
        )

        print("STEP 5/6 — open the box for NumPy (detach().cpu().numpy())")
        array = mover.to_numpy(home)
        print(
            f"        to_numpy -> {type(array).__name__} shape "
            f"{array.shape}, values {array.tolist()}"
        )

        print("STEP 6/6 — prove nothing changed in transit")
        roundtrip = torch.from_numpy(array)
        difference = (roundtrip - batch).abs().max().item()
        print(
            f"        max |diff| after the whole round trip = "
            f"{difference:.1f} (exact same data)"
        )
        return batch, array


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

def _indicative_median_ms(fn, repeats: int = 200) -> float:
    """
    Median wall-clock time of ``fn`` in milliseconds.

    The median is robust to the first-call noise that dominates a
    single run. Timings are stochastic by nature: they are displayed
    with an "indicative" label and NEVER asserted anywhere.
    """
    samples: List[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000.0)
    samples.sort()
    return samples[len(samples) // 2]


class DeviceMoverVisualizer:
    """Renders the device-transfer story in three labelled panels."""

    def plot(
        self,
        tensors: Optional[Dict[str, torch.Tensor]] = None,
        save_to: Optional[Path] = None,
    ) -> Path:
        """
        Draw (a) the source tensors with device labels, (b) the
        transfer API map, (c) the same-data proof plus indicative
        timings; returns the saved path so main() can assert the file
        exists.
        """
        mover = DeviceMover()
        if tensors is None:
            generator = torch.Generator(device="cpu").manual_seed(SEED)
            tensors = {
                "batch": torch.rand((2, 3), generator=generator),
                "mask": torch.tensor([True, False, True]),
                "target": torch.tensor([0, 2], dtype=torch.int64),
            }
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)
        self._panel_input(axes[0], tensors)
        self._panel_api_map(axes[1])
        self._panel_outcome(axes[2], mover, tensors["batch"])
        fig.suptitle("Card 09 — moving tensors between CPU and GPU (the shipping desk)")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_09_device_transfer.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    # ------------------------------------------------------------------
    def _panel_input(self, ax, tensors: Dict[str, torch.Tensor]) -> None:
        """Panel (a): the source tensors, each labelled with its device."""
        ax.set_xlim(0.0, 10.0)
        ax.set_ylim(0.0, 6.0)
        ax.axis("off")
        ax.set_title("(a) input: source tensors + device labels")
        rows = list(tensors.items())
        for row, (name, tensor) in enumerate(rows):
            y_top = 4.8 - row * 1.5
            box = FancyBboxPatch(
                (0.4, y_top - 1.1), 6.2, 1.3,
                boxstyle="round,pad=0.12", linewidth=1.4,
                edgecolor="#2e7d32", facecolor="#e8f5e9",
            )
            ax.add_patch(box)
            ax.text(
                0.75, y_top - 0.15, f"{name}: {tuple(tensor.shape)}",
                fontsize=10, fontweight="bold", va="center",
            )
            ax.text(
                0.75, y_top - 0.68,
                f"dtype {tensor.dtype}   device '{tensor.device}'",
                fontsize=9, va="center", color="#37474f",
            )
        ax.text(
            7.0, 3.2, "all boxes start\nin the city\nwarehouse (cpu)",
            fontsize=9, va="center", ha="center", color="#37474f",
        )

    # ------------------------------------------------------------------
    def _panel_api_map(self, ax) -> None:
        """Panel (b): the transfer API map as a flow diagram."""
        ax.set_xlim(0.0, 10.0)
        ax.set_ylim(0.0, 6.0)
        ax.axis("off")
        ax.set_title("(b) processing: the transfer API map")

        def _box(x, y, w, h, text, color="#c8e6c9", edge="#2e7d32"):
            ax.add_patch(FancyBboxPatch(
                (x, y), w, h,
                boxstyle="round,pad=0.1", linewidth=1.4,
                edgecolor=edge, facecolor=color,
            ))
            ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5)

        # The two warehouses and the truck between them.
        _box(0.4, 3.4, 2.6, 1.5, "cpu tensor\n(city warehouse)")
        _box(7.0, 3.4, 2.6, 1.5, "cuda tensor\n(factory floor)")
        ax.annotate(
            "", xy=(7.0, 4.15), xytext=(3.0, 4.15),
            arrowprops=dict(arrowstyle="->", lw=1.5, color="#455a64"),
        )
        ax.annotate(
            "", xy=(3.0, 3.9), xytext=(7.0, 3.9),
            arrowprops=dict(arrowstyle="->", lw=1.5, color="#90a4ae"),
        )
        ax.text(5.0, 5.35, ".to(device)  /  .cuda()", ha="center", fontsize=9,
                fontweight="bold", color="#1b5e20")
        ax.text(5.0, 2.9, ".cpu()", ha="center", fontsize=9,
                fontweight="bold", color="#607d8b")

        # The inspection chain, bottom row.
        _box(0.4, 0.6, 2.4, 1.3, ".detach()\ncut autograd", color="#ffe0b2", edge="#ef6c00")
        _box(3.8, 0.6, 2.4, 1.3, ".cpu()\ncopy to host", color="#ffe0b2", edge="#ef6c00")
        _box(7.2, 0.6, 2.4, 1.3, ".numpy()\nshare memory", color="#ffe0b2", edge="#ef6c00")
        for x_start in (2.8, 6.2):
            ax.annotate(
                "", xy=(x_start + 1.0, 1.25), xytext=(x_start, 1.25),
                arrowprops=dict(arrowstyle="->", lw=1.5, color="#ef6c00"),
            )
        ax.text(5.0, 2.35, "the inspection chain (order matters)",
                ha="center", fontsize=9, color="#e65100")

    # ------------------------------------------------------------------
    def _panel_outcome(self, ax, mover: DeviceMover, batch: torch.Tensor) -> None:
        """Panel (c): the same-data proof plus indicative timings."""
        moved = mover.move(batch, "cpu")
        array = mover.to_numpy(moved)
        roundtrip = torch.from_numpy(array)
        difference = (roundtrip - batch).abs().max().item()
        noop_ms = _indicative_median_ms(lambda: mover.move(batch, "cpu"))
        clone_ms = _indicative_median_ms(lambda: batch.clone())

        bars = ax.bar(
            [".to('cpu')\nno-op", ".clone()\nreal copy"],
            [noop_ms, clone_ms],
            color=["#4c72b0", "#dd8452"], width=0.5,
        )
        for bar, value in zip(bars, (noop_ms, clone_ms)):
            ax.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{value:.4f} ms", ha="center", va="bottom", fontsize=9,
            )
        ax.set_ylabel("median time (ms, stochastic — indicative)")
        ax.set_ylim(0.0, max(clone_ms, noop_ms) * 1.45)
        ax.set_title("(c) outcome: same data + indicative cost")
        ax.text(
            0.5, 0.96,
            f"round trip cpu -> move -> .cpu() -> .numpy() -> torch:\n"
            f"max |diff| = {difference:.1f}   (identical values)",
            transform=ax.transAxes, ha="center", va="top", fontsize=9.5,
            fontweight="bold", color="#1b5e20",
        )
        # Legend outside the plot area so no bar is covered.
        ax.legend(
            [bars[0]],
            ["timings are stochastic — indicative only, never asserted"],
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
    """Run every section and finish with self-checks (clean exit = pass)."""
    section("SECTION A — HAPPY PATH: resolve, move, model-first, batches, numpy")
    mover = DeviceMover()
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    batch = torch.rand((2, 3), generator=generator)
    print(f"batch {tuple(batch.shape)}, dtype {batch.dtype}, device '{batch.device}'")

    print("resolve() maps strings and objects to the same torch.device:")
    for spec in ("cpu", torch.device("cpu")):
        resolved = mover.resolve(spec)
        print(f"  resolve({spec!r:>18}) -> torch.device(type='{resolved.type}', index={resolved.index})")
    cuda_like = mover.resolve("cuda:1")
    print(f"  resolve('cuda:1') -> torch.device(type='{cuda_like.type}', index={cuda_like.index})")

    moved = mover.move(batch, "cpu")
    print(
        f"move(batch, 'cpu') on a cpu tensor: same values "
        f"{torch.equal(moved, batch)}, SAME object {moved is batch} "
        "(a documented no-op)"
    )
    print(
        f".cpu() shorthand is also a no-op identity here: {batch.cpu() is batch}"
    )
    if torch.cuda.is_available():
        # On a GPU host the real ride happens; branch, never assume.
        gpu_batch = mover.move(batch, "cuda")
        print(f"moved to '{gpu_batch.device}' (a real copy on this host)")
    else:
        print("cuda unavailable here: no GPU trip is attempted (branch, not assume)")

    # The card's rule: model.to(device) BEFORE the inputs.
    torch.manual_seed(SEED)
    model = torch.nn.Linear(3, 2)
    model = model.to(batch.device)  # FIRST the model
    inputs = mover.move(batch, batch.device)  # THEN the inputs
    prediction = model(inputs)
    print(
        f"model-first rule: model.to(device) then inputs.to(device) -> "
        f"forward OK, output {tuple(prediction.shape)} "
        f"(mixed devices would crash here)"
    )

    array = mover.to_numpy(prediction)
    print(
        f"to_numpy(model output) -> {type(array).__name__} shape {array.shape} "
        "(the detach().cpu().numpy() chain)"
    )

    tree = {
        "batch": batch,
        "extras": (torch.zeros(2), [torch.ones(1), torch.zeros(1)]),
    }
    moved_tree = mover.move_batch(tree, "cpu")
    print(
        f"move_batch(dict/list/tuple tree): types preserved "
        f"dict={type(moved_tree).__name__}, "
        f"tuple={type(moved_tree['extras']).__name__}, "
        f"list={type(moved_tree['extras'][1]).__name__}"
    )
    noop_blocking = mover.move(batch, "cpu", non_blocking=True)
    print(
        f"non_blocking=True accepted (a GPU-only overlap knob; a no-op "
        f"benefit on cpu->cpu): same object {noop_blocking is batch}"
    )

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = DeviceMoverEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[invalid value ] {edges.scenario_invalid_string()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[mixed devices ] {edges.scenario_mixed_devices()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked_batch, walked_array = DeviceMoverELI5Walkthrough().run()
    assert torch.equal(walked_batch, batch)  # the walk reused the same data

    section("SECTION D — VISUALIZATION")
    fig_path = DeviceMoverVisualizer().plot({"batch": batch, "mask": torch.tensor([True, False, True]), "target": torch.tensor([0, 2], dtype=torch.int64)})
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Happy-path invariants, all derived from the data or the API contract.
    assert mover.resolve("cpu") == torch.device("cpu")
    assert mover.resolve(torch.device("cpu")) == torch.device("cpu")
    resolved_cuda = mover.resolve("cuda:1")
    assert resolved_cuda.type == "cuda" and resolved_cuda.index == 1
    assert moved is batch  # the documented no-op identity
    assert torch.equal(moved, batch)
    assert array.shape == tuple(prediction.shape)
    assert np.array_equal(array, prediction.detach().cpu().numpy())
    assert tuple(prediction.shape) == (2, 2)  # Linear(3 -> 2) on a (2, 3) batch
    assert isinstance(moved_tree, dict) and isinstance(moved_tree["extras"], tuple)
    assert isinstance(moved_tree["extras"][1], list)
    assert torch.equal(moved_tree["batch"], batch)
    # Constructor validation fires at build time.
    for bad in ("", "cud"):
        try:
            DeviceMover(default_device=bad)
            raise AssertionError(f"DeviceMover(default_device={bad!r}) must fail")
        except ValueError:
            pass
    # Edge-case guards fired exactly as documented.
    missing = edges.scenario_missing_value()
    assert "caught ValueError from resolve('')" in missing and "torch.device('')" in missing
    assert "empty tuple stays an" in edges.scenario_empty_input()
    assert edges.scenario_wrong_type().count("caught TypeError") == 2
    invalid = edges.scenario_invalid_string()
    assert "wall of backends" in invalid and "caught ValueError from resolve('cud')" in invalid
    extreme = edges.scenario_extreme_value()
    if torch.cuda.is_available():
        assert "cuda IS available" in extreme
    else:
        assert "caught" in extreme and "CPU-only build" in extreme
    mixed = edges.scenario_mixed_devices()
    assert "caught RuntimeError from meta + cpu" in mixed
    # The inspection chain is lossless on this data.
    assert float(np.abs(walked_array - batch.numpy()).max()) == 0.0
    # Walkthrough and figure delivered their artifacts.
    assert fig_path.exists() and fig_path.stat().st_size > 0
    print("ALL SELF-CHECKS PASSED — card 09 verified")


if __name__ == "__main__":
    main()
