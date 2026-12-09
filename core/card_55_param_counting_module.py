"""
====================================================================
 Module Card 55 — Counting total and trainable model parameters
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

The card's own picture is a machine covered in tuning knobs: total
parameters count every knob, and trainable parameters count only the
knobs the optimizer is allowed to turn while training. Some knobs are
locked on purpose — a frozen pretrained backbone keeps its settings
fixed so the knowledge learned earlier survives. Counting is a simple
walk over the model's parts: for each parameter tensor, numel() reports
how many scalars live inside it, and the walk adds them up. Memory
follows immediately, because every float32 scalar occupies exactly four
bytes — the same element_size() arithmetic introduced in the profiling
card 50. This module walks a small two-layer network whose numbers are
small enough to check by hand, then audits freezing, tied weights, and
buffers with the same one-line walk.

SECTION 2 — USE CASES

2.1 Reporting model size in papers and logs

Every published model report ends with the same sentence: this network
has so many parameters. The number is not decoration — it is the first
fact a reader uses to place a model on the capacity scale between a
toy and a competitor. The counting walk behind it is one line of
PyTorch: iterate model.parameters(), sum p.numel() for each tensor,
and the scalar that falls out is the size in tunable knobs. Because the
count is cheap — O(P) over parameter tensors, milliseconds even for
large networks — there is no reason to print it only at the end of
training; a log line per epoch turns the number into a guard that
never changes, and any change that appears is proof that something
structural happened. This module makes the walk explicit on a
hand-counted two-layer network, then formats the result with thousands
separators so logs stay readable: 3,412,032 rather than 3412032.
Reporting both totals matters the moment freezing enters the picture:
total = 3,412,032 together with trainable = 1,204,544 tells the reader
the backbone was frozen, while a bare total hides that decision
completely. The same count drives the comparisons reviewers ask for —
against the previous checkpoint, against the ablation, and against the
baseline in the table next door. A beginner who can produce this
number from first principles, and can explain why the bias of
Linear(4, 3) contributes exactly 3, can read any paper's model table
with confidence.

2.2 Verifying that backbone freezing worked

Transfer learning starts with a promise: freeze the pretrained
backbone, train only the new head, and the expensive knowledge survives
untouched. Freezing in PyTorch is one attribute flip per tensor — set
requires_grad = False on every backbone parameter — and the failure
mode is equally silent: a layer you meant to freeze stays trainable,
the optimizer quietly reshapes it, and the pretrained features dissolve
over a few epochs. The parameter counter is the cheapest possible
audit of that promise. Before training it records two numbers: the
total and the trainable count, which skips any tensor whose
requires_grad flag is False.
After flipping the freeze switches, the same two numbers tell the
whole story at a glance: the total must not move — freezing changes no
shapes and deletes nothing — while the trainable count must drop by
exactly the frozen layers' worth of scalars. A trainable count that
fails to drop means the freeze loop missed a submodule; a total that
changes means something far worse: a model rebuilt by mistake.
This module demonstrates the audit on a small network where every
number is hand-checkable: the first layer holds 144 scalars and
freezes, the second holds 68 and keeps learning, and the counter prints
total = 212 with trainable = 68. The card's own notes call a
non-decreasing trainable count the fastest correctness check after
freezing — and after this walk a beginner can run that check on any
checkpoint in one line.

2.3 Comparing architectures before training

Suppose a table must be filled before any GPU time is spent: a
two-layer network, a four-layer network, and one wide hidden layer,
all candidates for the same task. Parameter counts put real numbers in
that table before the first forward pass, because the walk works on a
freshly constructed model with random weights — the count depends only
on the architecture, never on training. The comparison is not about
bigger-is-better; it is about price tags. A model with 4,096,008
parameters costs four million multiply-adds of memory traffic per unit
width and, at float32, sixteen megabytes of storage before an optimizer
state doubles or triples it. When two candidate architectures land
within a few thousand parameters of each other, the count confirms
they are the same price, and the decision moves to depth, activation
choice, or inductive bias — exactly where it belongs. This module
counts three small networks built from nn.Linear blocks with the same
one-line walk, and formats a per-layer breakdown so the comparison is
visible layer by layer rather than as a single opaque total. The
breakdown also teaches the arithmetic every beginner eventually
internalizes: Linear(in, out) always costs in times out for weights
plus out for bias, so Linear(512, 512) holds 262,656 scalars and
stacking two of them costs simply twice that. After this exercise,
sizing a proposed architecture by hand becomes a thirty-second habit
that prevents the classic oversized-first-attempt mistake.

2.4 Sizing memory budgets before hardware allocation

A model that fits in memory on the development laptop can die with an
out-of-memory error on the deployment box — or the team buys an
oversized GPU for a network that never needed one. The parameter count
converts directly into the memory arithmetic that answers both
questions: every float32 scalar occupies element_size() = 4 bytes, so
parameter memory is the count times four, computed as a sum of
p.numel() * p.element_size() without ever materializing anything
large. The crucial engineering trick, practiced in this module, is
computing the memory of a layer that is never built: Linear(10000,
10000) would hold one hundred million weights plus ten thousand
biases, and the arithmetic says 100,010,000 scalars, 400,040,000 bytes,
about 381.5 mebibytes — answered from two integers while the
hypothetical tensor is never allocated. The same projection chains
upward through the training budget, where an Adam optimizer keeps two
extra state tensors per parameter, so the weights alone are only a
third of the footprint during training. This is the static half of
the memory discipline that the profiling card 50 measures at runtime;
activations, the dynamic half, depend on batch size and must be
measured or bounded separately, while parameters are exact from the
start. A beginner who runs this arithmetic before launching a job
saves the most expensive kind of debugging: the kind that happens
after the queue finally delivers the GPUs and the first batch dies.

2.5 Debugging tied weights and shared parameters

Some architectures deliberately use the same weight tensor in two
places. Weight tying in language models shares one matrix between the
input embedding and the output projection, and ALBERT shares entire
blocks across layers; the design saves real memory, and it also breaks
naive counting. PyTorch's parameters() iterator deduplicates by object
identity by default, so a tied weight appears once and the count
reflects the true, distinct memory. The catch — verified on this exact
torch 2.15.0+cpu build and recorded in Section 3 — is that the
remove_duplicate switch lives on named_parameters(), not on
parameters(): calling parameters(remove_duplicate=False) raises a
TypeError, and the double-counting view must be requested as
named_parameters(remove_duplicate=False), which reports the tied
tensor under both of its names. Knowing both numbers is diagnostic
gold. If a checkpoint file is much larger than the reported count
predicts, hidden duplicates are the classic explanation: the count
said one million while serialization wrote two, because the saving and
the counting disagreed about deduplication. Conversely, a count that
collapses unexpectedly means sharing worked when intended — or
happened by accident, as it does when the same module object is
registered under two attributes. The card's implementation guide
suggests guarding with a seen-identity set; this module uses the
built-in switch that does the same job, and the exercises prove both
counts on a tied model with both numbers asserted.

2.6 Estimating checkpoint sizes for storage and deployment

Every training run becomes a file, usually several: the weights, the
optimizer state, perhaps the gradients, and the model card describing
them. The parameter count predicts the size of the first and largest
one almost exactly: a PyTorch .pt checkpoint stores each parameter
tensor plus a little metadata, so a ten-million-parameter float32
model lands around forty megabytes before compression, and optimizer
state adds one or two tensors of the same shape per parameter. The
counter therefore doubles as a storage calculator: multiply the count
by element_size(), add the multiplier for optimizer state, and the
number tells the team whether a hundred checkpoints fit in the artifact
bucket or whether retention needs a written policy. The same
arithmetic drives deployment planning, where a model must fit inside a
container image limit, a serverless bundle cap, or the memory of an
edge device with a fixed budget. The per-layer breakdown adds insight
that totals cannot: a count dominated by one giant embedding layer
suggests different compression options — quantization, tying, or
pruning that layer specifically — than a count spread evenly across
many small layers. This module prints the byte figure next to the
scalar figure for every model it audits, so the habit forms early:
never report a parameter count without its memory shadow. The tie
exercise completes the story by showing how a deliberate share can
halve the real footprint while the naive count and the file disagree.

2.7 Reading unfamiliar codebases through parameter audits

Every engineer inherits a repository that trains something, and the
first honest question — what is this model? — is answered surprisingly
well by a parameter audit. The per-layer
breakdown from named_parameters() is an x-ray of the architecture: it
names every submodule, exposes every tensor shape, and reveals
structure the code obscures, like a classification head quietly wider
than advertised or a normalization layer the README never mentions.
Because the breakdown is generated from the live object rather than
from documentation, it cannot drift; it is the truth of what was
actually constructed. The audit also answers the size questions that
guide onboarding decisions: a fifty-thousand-parameter model can be
understood end to end and debugged with print statements, while a
fifty-million-parameter one deserves profiling tools and disciplined
experiment tracking from day one. Frozen layers show up as a gap
between total and trainable counts, which tells the newcomer that
transfer learning is in play and points at exactly which part of the
network was kept from the previous task. Buffers expose the running
statistics of normalization layers — state that is updated in forward
passes but never learned through gradients (card 54 drew that line in
detail). A new team member who runs this audit as a first act starts
with a factual map of the system, and can ask sharp questions
immediately: why is this layer frozen, why is the head so wide, and
why does the checkpoint weigh twice what the count predicts?

2.8 Building automated release gates and model cards

Model cards and release checklists ask for facts, not vibes: how many
parameters, how much memory, how many are trainable. Those fields are
exactly what a parameter counter produces, and the numbers belong in an
automated pipeline rather than a hand-edited document that ages badly.
A release gate that counts parameters at build time catches classic
regressions before they ship: an accidental layer widening that
triples the model, a forgotten freeze that leaves the whole backbone
trainable, or a refactor that silently untied weights and doubled the
checkpoint. Each of these mistakes passes every functional test —
outputs still look fine — and only a structural audit notices, which
is why the check belongs next to the unit tests in continuous
integration. The gate is a few lines: build the model, count total and
trainable parameters, compare against a budget file, and fail the
build loudly when a number crosses its threshold. Budgets can be hard
caps for constrained targets or soft warnings asking a human to
confirm intended growth. The same two numbers feed the quantitative
section of the model card, giving auditors the capacity facts in
machine-checkable form. This module is that gate in miniature: the
self-check assertions assert the total, trainable, and memory figures
against hand-computed values, so any change that shifts the count
fails the run. A beginner who internalizes this pattern ships model sizes as tested properties of
the code, not numbers pasted from last month's log.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0 (validated on
  2.15.0+cpu). The technical card is the source of truth and mandates
  PyTorch, so torch is used in addition to the usual NumPy/Matplotlib
  baseline.
- VERIFIED DISCREPANCY on this build: nn.Module.parameters() does NOT
  accept a remove_duplicate keyword — the call raises TypeError
  ("Module.parameters() got an unexpected keyword argument
  'remove_duplicate'"). The dedup switch exists only on
  named_parameters() / named_buffers() (signature:
  named_parameters(prefix='', recurse=True, remove_duplicate=True)).
  This module therefore implements the no-dedup count via
  named_parameters(remove_duplicate=False) and demonstrates both
  counts; the card's phrasing ("remove_duplicate to avoid tied-weight
  double counts") is honored through that API.
- parameters() deduplicates by object identity by default, so a tied
  nn.Parameter shared by two modules is counted once by default and
  twice through named_parameters(remove_duplicate=False). Both counts
  are asserted in the self-checks.
- Buffers (e.g. BatchNorm running statistics) are NOT part of
  parameters() and are not counted as parameters; their numel is
  reported separately so the omission is visible, not silent.
- An empty nn.Sequential() has zero parameters; the counter returns 0
  and never raises — verified on this build.
- Passing a non-module (None, a string, a list) is rejected with
  TypeError by this module's fail-fast validation before torch's own
  AttributeError could surface (verified: int has no .parameters).
- All counts are integers and fully deterministic; SEED = 42 only
  fixes the random initialization of demo models, which cannot change
  any count. The module behaves identically on CPU-only hosts (this
  sandbox) and on CUDA hosts; counting is device-agnostic and never
  moves tensors.
- The headless environment forces the matplotlib Agg backend; figures
  are written to files and never displayed.

SECTION 4 — SOURCE DATASETS

- This card requires no dataset: its input_dataset field states "An
  nn.Module instance; no tensors required." The objects being audited
  are small synthetic models (nn.Linear stacks, a tied-weight pair, a
  BatchNorm module) constructed by the code in this file.
- Every model is self-generated (CC0 — no license restrictions) and
  fully specified by the code below; SEED = 42 fixes the only
  randomness (weight initialization), which never affects any count.
- No external dataset name, URL, or license is claimed, because none
  is used; inventing one would violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself (every scenario is an
  nn.Module / Tensor.numel() / requires_grad operation); this is the
  only addition to the usual NumPy/Matplotlib baseline.
- matplotlib >= 3.5 (Section D figure).
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the counting walk exists exactly once (count_params and the
  trainable filter built on the same iteration); the no-dedup
  variant reuses named_parameters() instead of re-implementing
  identity deduplication.
- Dataclasses: ParameterCounter and the edge-case class are dataclass
  types, trivially instantiable and inspectable.
- Single responsibility: counting (Section A), demonstrating failure
  modes (Section B), teaching (Section C), and plotting (Section D)
  never share a method.
- Fail fast with actionable messages: the constructor rejects
  non-modules with a TypeError that names the received type; big-layer
  arithmetic validates its integers before multiplying.
- Reproducibility: SEED = 42 fixes the only stochastic input (demo
  weight init); every count is an exact integer that any run can
  verify by hand.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): for the demo MLP Linear(8, 16) + ReLU +
  Linear(16, 4) the per-layer table reports 128, 16, 64, 4 scalars;
  total = 212, trainable = 212, memory = 848 bytes. For the tied pair
  (two Linear(4, 4, bias=False) sharing one weight): default count =
  16, no-dedup count = 32. For BatchNorm1d(4): 8 parameters and 9
  buffer elements, the buffers excluded from every count.
- Freezing audit: after freezing the first Linear of the demo MLP the
  total stays 212 while trainable drops to 68 (asserted).
- Big-layer arithmetic: Linear(10000, 10000) is computed, never
  allocated: 100,010,000 parameters, 400,040,000 bytes at float32
  (asserted, cross-checked against the real Linear(4, 3) = 15).
- Edge case 1, missing value: ParameterCounter(model=None) raises
  TypeError naming NoneType; the demo catches and prints it.
- Edge case 2, empty input: nn.Sequential() counts 0 total, 0
  trainable, 0 bytes, with an empty breakdown; no crash (asserted).
- Edge case 3, wrong type: count_params("not a model") raises
  TypeError; the demo catches and prints it, including the raw
  AttributeError torch would raise without the guard.
- Edge case 4, extreme value: the 4-terabyte hypothetical
  Linear(1000000, 1000000) is sized by arithmetic alone (1,000,001
  million scalars; 4,000,004,000,000 bytes) without allocating it.
- ELI5 walkthrough: six "STEP k/6" lines hand-count Linear(4, 3) = 15,
  then Linear(3, 2) = 8, total 23, verify the walk, freeze layer one
  (trainable 8), and price the memory (92 bytes).
- Figure: figures/fig_card_55_param_counting.png exists, non-blank,
  with three titled panels — (a) the demo architecture with layer
  sizes, (b) the counting walk with numel accumulation and the
  trainable filter, (c) the per-layer bar chart plus total / trainable
  / memory table.
- Self-checks: main() ends with assertions covering every deterministic
  invariant above; a clean exit certifies they all passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Hand-count prover: build Linear(6, 4), Linear(5, 2), and
an MLP 3 -> 5 -> 2, hand-compute each count from the in*out + out
rule, and assert the hand values equal count_params. Hint: Linear(6,
4) is 6*4 weights + 4 bias = 28; the MLP needs the rule applied twice
plus both biases.

Exercise 2 — Trainable auditor: build the 4 -> 8 -> 8 -> 3 MLP, freeze
the first two Linear layers, hand-compute the trainable count, and
assert total stays unchanged while trainable drops exactly to it.
Hint: only the final layer 8*3 + 3 = 27 scalars remain trainable.

Exercise 3 — Tie counter: make two modules share one nn.Parameter,
assert the default parameters() count reports the tied tensor once and
named_parameters(remove_duplicate=False) reports it twice. Hint: on
torch 2.15 parameters() has no remove_duplicate keyword — that switch
lives on named_parameters(); assign module_b.weight = module_a.weight
to create the tie.

SECTION 9 — HOW TO RUN

    python card_55_param_counting_module.py

Saves figure figures/fig_card_55_param_counting.png (Agg backend —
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
from matplotlib.patches import FancyBboxPatch

import torch
import torch.nn as nn

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixes demo weight init; counts never depend on values
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class ParameterCounter:
    """
    The "knob auditor": counts every tunable scalar in a model, splits
    total from trainable, prices memory in bytes, and walks the layers.

    This is the happy-path core of the card. Every metric the card
    names — total parameter count, trainable parameter count, per-layer
    breakdown, memory footprint — is answered by one method of this
    class, exactly once (DRY).

    Attributes
    ----------
    model : nn.Module
        Any PyTorch module: a single Linear, an nn.Sequential stack,
        a custom container. Buffers are visited separately and are
        never counted as parameters.
    """

    model: nn.Module

    def __post_init__(self) -> None:
        """Validate the constructor input — fail fast, act fast."""
        self._require_module(self.model)

    # ------------------------------------------------------------------
    # Validation (shared by every static entry point — DRY)
    # ------------------------------------------------------------------
    @staticmethod
    def _require_module(model: object) -> None:
        """
        Reject anything that is not an nn.Module with a clear TypeError.

        Without this guard the raw failure is torch's AttributeError
        ("... object has no attribute 'parameters'"), which a beginner
        cannot act on. Verified on this build: int, str, list and None
        all lack ``.parameters``.
        """
        if not isinstance(model, nn.Module):
            raise TypeError(
                "model must be an nn.Module, got "
                f"{type(model).__name__}"
            )

    # ------------------------------------------------------------------
    # The two headline counts (the card's benchmark metrics)
    # ------------------------------------------------------------------
    @staticmethod
    def count_params(model: nn.Module) -> int:
        """
        Total number of scalar parameters — every knob, frozen or not.

        The walk itself is the card's one-liner:
        ``sum(p.numel() for p in model.parameters())``. ``parameters()``
        deduplicates tied tensors by object identity by default (see
        :meth:`count_tied_params` for the no-dedup view).
        """
        ParameterCounter._require_module(model)
        return sum(p.numel() for p in model.parameters())

    @staticmethod
    def count_trainable_params(model: nn.Module) -> int:
        """
        Number of scalars whose ``requires_grad`` flag is still True.

        This is the count the optimizer actually updates; the gap to the
        total is exactly what a freezing audit inspects (card's "non-
        decreasing trainable count" correctness check).
        """
        ParameterCounter._require_module(model)
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    @staticmethod
    def count_tied_params(model: nn.Module, dedup: bool = True) -> int:
        """
        Parameter count with explicit control over tied (shared) tensors.

        VERIFIED on torch 2.15.0+cpu: ``parameters()`` has NO
        ``remove_duplicate`` keyword — the call raises TypeError. The
        switch lives on ``named_parameters()`` only, so the no-dedup
        view requests it there, where the tied tensor appears under
        both of its attribute names.

        Parameters
        ----------
        model : nn.Module
            The model to count.
        dedup : bool
            True (default) counts a shared tensor once — the honest
            memory footprint. False counts every appearance, which is
            what naive sums and some serializers report.
        """
        ParameterCounter._require_module(model)
        if dedup:
            # parameters() already dedups by object identity.
            return sum(p.numel() for p in model.parameters())
        # The kwarg lives HERE, not on parameters() (verified above).
        return sum(
            p.numel() for _, p in model.named_parameters(remove_duplicate=False)
        )

    @staticmethod
    def set_trainable(module: nn.Module, flag: bool) -> None:
        """
        Flip ``requires_grad`` on every parameter of ``module``.

        The freezing helper for the audit demo: freezing must change
        the trainable count and leave the total untouched.
        """
        for p in module.parameters():
            p.requires_grad = flag

    # ------------------------------------------------------------------
    # Per-layer breakdown (the x-ray view)
    # ------------------------------------------------------------------
    def per_layer(self) -> List[Dict[str, object]]:
        """
        One row per parameter tensor: name, shape, numel, trainability.

        Shapes are reported as tuples so the table can be asserted in
        tests and compared across runs.
        """
        rows: List[Dict[str, object]] = []
        for name, p in self.model.named_parameters():
            rows.append(
                {
                    "name": name,
                    "shape": tuple(p.shape),
                    "numel": p.numel(),
                    "trainable": bool(p.requires_grad),
                }
            )
        return rows

    def buffer_numel(self) -> int:
        """
        Total scalars living in buffers (e.g. BatchNorm statistics).

        Reported separately because ``parameters()`` never yields
        buffers — they are updated in forward passes, not learned
        through gradients (see the params-and-buffers card 54).
        """
        return sum(b.numel() for b in self.model.buffers())

    # ------------------------------------------------------------------
    # Memory arithmetic (numel * element_size, nothing allocated)
    # ------------------------------------------------------------------
    def memory_bytes(self) -> int:
        """Exact parameter memory: sum of numel * element_size()."""
        return sum(p.numel() * p.element_size() for p in self.model.parameters())

    @staticmethod
    def element_size_bytes(dtype: torch.dtype = torch.float32) -> int:
        """
        Bytes per scalar of ``dtype`` without allocating anything big.

        One zero-element tensor of the dtype answers element_size();
        the same trick prices hypothetical layers the profiler card 50
        would otherwise have to measure.
        """
        return torch.zeros((), dtype=dtype).element_size()

    @staticmethod
    def big_layer_param_count(
        in_features: int, out_features: int, bias: bool = True
    ) -> int:
        """
        Parameter count of Linear(in, out) from pure integer arithmetic.

        The layer is NEVER constructed — that is the point: sizing a
        4-terabyte layer must not allocate 4 terabytes.
        """
        for name, value in (("in_features", in_features),
                            ("out_features", out_features)):
            # bool is an int subclass; True is not a layer width.
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be int, got {type(value).__name__}")
            if value < 0:
                raise ValueError(f"{name} must be >= 0, got {value}")
        return in_features * out_features + (out_features if bias else 0)

    @staticmethod
    def big_layer_memory_bytes(
        in_features: int,
        out_features: int,
        dtype: torch.dtype = torch.float32,
        bias: bool = True,
    ) -> int:
        """Byte footprint of a hypothetical Linear, by arithmetic only."""
        return (
            ParameterCounter.big_layer_param_count(in_features, out_features, bias)
            * ParameterCounter.element_size_bytes(dtype)
        )

    # ------------------------------------------------------------------
    # One-line summary (the "model card" numbers)
    # ------------------------------------------------------------------
    def summary(self) -> Dict[str, object]:
        """
        JSON-friendly snapshot: total, trainable, frozen, memory, buffers.

        ``buffer_numel_excluded`` is reported so the buffer omission is
        visible rather than silent (the card lists this as a known
        limitation of naive counting).
        """
        total = self.count_params(self.model)
        trainable = self.count_trainable_params(self.model)
        return {
            "total_params": total,
            "trainable_params": trainable,
            "frozen_params": total - trainable,
            "param_memory_bytes": self.memory_bytes(),
            "buffer_numel_excluded": self.buffer_numel(),
        }

    def format_breakdown(self) -> str:
        """Render the per-layer table with thousands separators."""
        header = f"{'layer':<12} {'shape':<12} {'numel':>10} {'trainable':>9}"
        lines = [header, "-" * len(header)]
        for row in self.per_layer():
            shape = str(tuple(row["shape"])).replace(",)", ")")  # (8, 16) style
            lines.append(
                f"{row['name']:<12} {shape:<12} {row['numel']:>10,} "
                f"{str(row['trainable']):>9}"
            )
        s = self.summary()
        lines.append("-" * len(header))
        lines.append(
            f"total={s['total_params']:,} trainable={s['trainable_params']:,} "
            f"memory={s['param_memory_bytes']:,} B "
            f"(buffers excluded: {s['buffer_numel_excluded']:,} scalars)"
        )
        return "\n".join(lines)


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class ParameterCounterEdgeCases:
    """
    Demonstrates the four canonical failure shapes named in the module
    brief — missing value, empty input, wrong type, extreme value.

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: None where a model is expected.

        The fail-fast guard raises a TypeError naming NoneType before
        torch could raise its unhelpful raw AttributeError.
        """
        try:
            ParameterCounter(model=None)  # type: ignore[arg-type]
        except TypeError as exc:
            # For contrast: without the guard, torch would fail with
            # AttributeError("'NoneType' object has no attribute
            # 'parameters'") — far less actionable (verified).
            return f"caught TypeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover — unreachable by design

    def scenario_empty_input(self) -> str:
        """
        Empty input: an nn.Sequential with zero submodules.

        Verified on this build: no crash — parameters() yields nothing,
        so total = trainable = memory = 0. Zero is a legitimate count,
        not an error, and the breakdown is an empty table.
        """
        empty = nn.Sequential()
        counter = ParameterCounter(empty)
        total = counter.count_params(empty)
        trainable = counter.count_trainable_params(empty)
        assert total == 0 and trainable == 0  # verified empty-model contract
        return (
            f"empty Sequential: total={total}, trainable={trainable}, "
            f"memory={counter.memory_bytes()} B, "
            f"breakdown rows={len(counter.per_layer())} — zero is a valid count"
        )

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: a plain string where a module is expected.

        count_params validates first and raises TypeError; the demo
        also shows the raw torch failure that the guard prevents.
        """
        try:
            ParameterCounter.count_params("not a model")  # type: ignore[arg-type]
        except TypeError as exc:
            return f"caught TypeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: a hypothetical Linear(1_000_000, 1_000_000).

        At float32 that layer would need four terabytes — so it is
        sized by integer arithmetic alone and never allocated. The
        formula is trusted because it is cross-checked against a real,
        small Linear elsewhere in this module.
        """
        params = ParameterCounter.big_layer_param_count(1_000_000, 1_000_000)
        bytes_ = ParameterCounter.big_layer_memory_bytes(1_000_000, 1_000_000)
        gib = bytes_ / (1024 ** 3)
        return (
            f"Linear(1,000,000 x 1,000,000): {params:,} scalars = "
            f"{bytes_:,} bytes (~{gib:,.1f} GiB) — computed, never allocated"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class ParameterCounterELI5Walkthrough:
    """
    Narrates the knob audit in six steps, in plain language, on a toy
    two-layer network whose numbers a beginner can verify by hand.
    """

    def run(self) -> nn.Module:
        """
        Walk through the six counting steps and return the toy model.

        Returning the model lets the caller reuse the same object
        instead of constructing a second one (DRY).
        """
        print("STEP 1/6 — build a tiny machine: Linear(4, 3) + ReLU + Linear(3, 2)")
        torch.manual_seed(SEED)  # deterministic init; counts don't care anyway
        model = nn.Sequential(
            nn.Linear(4, 3), nn.ReLU(), nn.Linear(3, 2)
        )
        counter = ParameterCounter(model)

        print("STEP 2/6 — hand-count the first layer like a receipt:")
        print("        4 inputs * 3 outputs = 12 weights, + 3 bias knobs = 15")

        print("STEP 3/6 — hand-count the second layer the same way:")
        print("        3 * 2 = 6 weights, + 2 bias knobs = 8; total = 15 + 8 = 23")

        print("STEP 4/6 — let the walk do it: sum p.numel() over parameters()")
        walked = counter.count_params(model)
        print(f"        the walk says {walked}; the hand count says 23")

        print("STEP 5/6 — lock the first layer (freeze) and audit the knobs")
        ParameterCounter.set_trainable(model[0], False)
        total = counter.count_params(model)
        trainable = counter.count_trainable_params(model)
        print(f"        total stays {total} but trainable drops to {trainable}")

        print("STEP 6/6 — price the memory: 23 scalars * 4 bytes each")
        print(f"        {counter.memory_bytes()} bytes of float32 parameter memory")
        return model


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class ParameterCounterVisualizer:
    """Renders the knob audit in three labelled panels."""

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the architecture, (b) the counting walk, (c) the audit
        outcome, and return the saved path so main() can assert it.
        """
        # The demo model: Linear(8,16) + ReLU + Linear(16,4), first layer
        # frozen — the exact model audited in the expected outcomes.
        torch.manual_seed(SEED)
        demo = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
        ParameterCounter.set_trainable(demo[0], False)
        counter = ParameterCounter(demo)

        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)
        self._panel_input(axes[0], counter)
        self._panel_process(axes[1], counter)
        self._panel_outcome(axes[2], counter)
        fig.suptitle("Card 55 — Counting total and trainable model parameters")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_55_param_counting.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax, counter: ParameterCounter) -> None:
        """Panel (a): the demo architecture with layer sizes."""
        ax.set_title("(a) input: 2-layer MLP (8 -> 16 -> 4)")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.axis("off")
        boxes = [
            (0.6, "Input\n8"),
            (2.8, "Linear\n8x16\n+16"),
            (5.0, "ReLU\n(no\nknobs)"),
            (7.2, "Linear\n16x4\n+4"),
            (9.0, "Output\n4"),
        ]
        for x, label in boxes:
            box = FancyBboxPatch(
                (x, 2.6), 1.4, 1.8, boxstyle="round,pad=0.08",
                linewidth=1.4, edgecolor="#455a64", facecolor="#e3f2fd",
            )
            ax.add_patch(box)
            ax.text(x + 0.7, 3.5, label, ha="center", va="center", fontsize=8)
        for x in (2.0, 4.2, 6.4, 8.6):  # arrows between the five boxes
            ax.annotate("", xy=(x + 0.35, 3.5), xytext=(x, 3.5),
                        arrowprops=dict(arrowstyle="->", linewidth=1.2, color="#455a64"))
        total = counter.count_params(counter.model)
        ax.text(5.0, 5.4, f"total knobs to audit: {total:,}", ha="center",
                fontsize=11, fontweight="bold")
        ax.text(5.0, 1.4, "Linear(in, out) = in*out weights + out bias",
                ha="center", fontsize=9, style="italic")

    def _panel_process(self, ax, counter: ParameterCounter) -> None:
        """Panel (b): the counting walk with numel accumulation."""
        ax.set_title("(b) processing: the counting walk")
        rows = counter.per_layer()
        labels = [str(r["name"]) for r in rows]
        nums = [int(r["numel"]) for r in rows]
        trainable = [int(r["numel"]) if r["trainable"] else 0 for r in rows]
        cum_total: List[int] = []
        cum_train: List[int] = []
        run_t = run_tr = 0
        for n, t in zip(nums, trainable):
            run_t += n
            run_tr += t
            cum_total.append(run_t)
            cum_train.append(run_tr)
        xs = range(len(rows))
        ax.plot(xs, cum_total, marker="o", color="#1f77b4", label="cumulative total")
        ax.plot(xs, cum_train, marker="s", color="#2e7d32", label="cumulative trainable")
        for x, n, ct in zip(xs, nums, cum_total):
            ax.annotate(f"+{n}", (x, ct), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=8)
        ax.set_xticks(list(xs))
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.set_ylabel("accumulated scalars")
        ax.set_ylim(0, max(cum_total) * 1.25)
        # Legend outside the axes so curves are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), fontsize=8, ncol=2)

    def _panel_outcome(self, ax, counter: ParameterCounter) -> None:
        """Panel (c): per-layer bars + the audit table."""
        ax.set_title("(c) outcome: per-layer knobs + audit table")
        rows = counter.per_layer()
        names = [str(r["name"]) for r in rows]
        train_vals = [int(r["numel"]) if r["trainable"] else 0 for r in rows]
        frozen_vals = [0 if r["trainable"] else int(r["numel"]) for r in rows]
        xs = range(len(rows))
        ax.bar(xs, train_vals, color="#2e7d32", label="trainable")
        ax.bar(xs, frozen_vals, bottom=train_vals, color="#c62828", label="frozen")
        for x, n in zip(xs, [int(r["numel"]) for r in rows]):
            ax.text(x, n + 3, f"{n}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(list(xs))
        ax.set_xticklabels(names, rotation=20, ha="right")
        ax.set_ylabel("parameters (scalars)")
        s = counter.summary()
        note = (
            f"total    : {s['total_params']:,}\n"
            f"trainable: {s['trainable_params']:,}\n"
            f"frozen   : {s['frozen_params']:,}\n"
            f"memory   : {s['param_memory_bytes']:,} B"
        )
        ax.text(0.98, 0.95, note, transform=ax.transAxes, ha="right", va="top",
                fontsize=9, family="monospace",
                bbox=dict(boxstyle="round,pad=0.4", facecolor="#fffde7",
                          edgecolor="#9e9d24"))
        # Legend outside the plot area so bars are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), fontsize=8, ncol=2)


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
    section("SECTION A — HAPPY PATH: count knobs on a demo MLP")
    torch.manual_seed(SEED)
    demo = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
    counter = ParameterCounter(demo)
    print(counter.format_breakdown())
    print(f"summary: {counter.summary()}")

    # The tied pair: two modules sharing ONE nn.Parameter object.
    shared = nn.Linear(4, 4, bias=False)
    tied = nn.Sequential(shared, nn.Linear(4, 4, bias=False))
    tied[1].weight = shared.weight  # the tie: same tensor, two names
    print(f"tied weights: default (dedup) = "
          f"{counter.count_tied_params(tied)}, "
          f"no-dedup = {counter.count_tied_params(tied, dedup=False)}")

    # Buffers are state, not knobs: BatchNorm statistics are excluded.
    bn_counter = ParameterCounter(nn.BatchNorm1d(4))
    print(f"BatchNorm1d(4): params = {counter.count_params(nn.BatchNorm1d(4))} "
          f"(weight 4 + bias 4), buffer scalars = {bn_counter.buffer_numel()} "
          f"(running_mean 4 + running_var 4 + num_batches_tracked 1)")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = ParameterCounterEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    toy = ParameterCounterELI5Walkthrough().run()
    assert ParameterCounter(toy).count_params(toy) == 23  # walkthrough contract

    section("SECTION D — VISUALIZATION")
    fig_path = ParameterCounterVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # --- hand-computed ground truth (the receipt) ----------------------
    assert ParameterCounter.count_params(nn.Linear(4, 3)) == 15  # 12 + 3
    assert [r["numel"] for r in counter.per_layer()] == [128, 16, 64, 4]
    assert counter.count_params(demo) == 212  # 144 + 68
    assert counter.memory_bytes() == 212 * 4  # 848 B of float32

    # --- freezing audit: total fixed, trainable drops ------------------
    before_total = counter.count_params(demo)
    before_trainable = counter.count_trainable_params(demo)
    ParameterCounter.set_trainable(demo[0], False)
    assert counter.count_params(demo) == before_total  # total unchanged
    assert counter.count_trainable_params(demo) == before_trainable - 144
    assert counter.count_trainable_params(demo) == 68  # hand-checked: 64 + 4

    # --- tied weights: both counts verified on this build --------------
    assert ParameterCounter.count_params(tied) == 16  # dedup: one object
    assert ParameterCounter.count_tied_params(tied, dedup=False) == 32
    # And the verified discrepancy: parameters() has no remove_duplicate.
    try:
        list(tied.parameters(remove_duplicate=False))  # type: ignore[call-arg]
        raise AssertionError("parameters() unexpectedly accepted remove_duplicate")
    except TypeError:
        pass  # verified on torch 2.15.0+cpu: the kwarg lives on named_parameters

    # --- buffers never counted ------------------------------------------
    bn = nn.BatchNorm1d(4)
    assert ParameterCounter.count_params(bn) == 8
    assert ParameterCounter(bn).buffer_numel() == 9

    # --- empty model is a valid zero -------------------------------------
    empty_counter = ParameterCounter(nn.Sequential())
    assert empty_counter.count_params(nn.Sequential()) == 0

    # --- guards fire ------------------------------------------------------
    try:
        ParameterCounter(model=None)  # type: ignore[arg-type]
        raise AssertionError("None model was accepted")
    except TypeError:
        pass

    # --- big-layer arithmetic, cross-checked then extrapolated ----------
    assert ParameterCounter.big_layer_param_count(4, 3) == 15  # matches real Linear
    assert ParameterCounter.big_layer_param_count(10_000, 10_000) == 100_010_000
    assert ParameterCounter.big_layer_memory_bytes(10_000, 10_000) == 400_040_000
    assert ParameterCounter.element_size_bytes(torch.float32) == 4

    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 55 verified")


if __name__ == "__main__":
    main()
