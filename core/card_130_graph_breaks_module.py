"""
====================================================================
 Module Card 130 — Debugging graph breaks in torch.compile
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

TorchDynamo reads your Python like a very fast stenographer: it
converts the model's forward pass into one connected instruction
sheet (an FX graph) that Inductor can fuse and speed up. But some
Python the stenographer simply cannot write down — asking "is this
tensor's sum bigger than zero?" forces a peek at the data, and the
answer changes from run to run. At that point Dynamo stops writing,
hands the pencil back to normal eager PyTorch for a while, and
starts a fresh sheet later. Those hand-back points are graph
breaks, and this module is the diary that lists them. torch.
_dynamo.explain runs your function and reports exactly how many
sheets were started, where each break happened, and why — then
torch.where, hoisting and masking turn the un-writable code into
code that traces as one clean graph.

SECTION 2 — USE CASES

2.1 Diagnosing unexpected compile slowdowns

The most confusing torch.compile experience is the one where
compiling made things slower, and the cause is almost never
visible in the timing numbers alone. The usual suspect is a
cluster of graph breaks: every break means Dynamo stopped tracing,
executed a fragment in ordinary eager mode, and traced a new graph
after it. Each break costs two ways. First, the eager fragment
loses every optimization — no fusion, no kernel generation, the
plain dispatch every op would have had without compiling. Second,
each break adds boundary overhead: guards evaluated, tensors
marshaled between compiled and interpreted execution, CPU caches
trashed by the switch. A model with ten breaks can spend more time
at boundaries than the fused middle saves, and the profiler shows
only "slow" without saying why. The technical card's first use
case names this scenario directly, and the remedy is structural:
run the detector, list the breaks, and count them before assuming
anything about speed. This module builds exactly that diagnostic as
a lab — one call that reports the break count, the graph count, and
the reason string for every break — so the slowdown investigation
starts with evidence instead of folklore. Wall-clock claims stay
out of it: break counts are the deterministic currency, and the
module asserts those instead.

2.2 Refactoring code to be compile-friendly

Once the detector names the breakers, the second job is rewriting
them, and the good news is that the standard fixes are small and
mechanical. The most common breaker in the wild is data-dependent
control flow: `if tensor.sum() > 0:` branches on a value that only
exists at run time, and Dynamo refuses to guess which side to
trace. The fix is to move the decision into tensor math:
torch.where (the same masking tool card 18 teaches) computes both
sides and selects elementwise, so the graph stays whole and the GPU
does the choosing. A second classic is `.item()` — pulling a
scalar to Python for an `if` or a plain variable — which is a host
synchronization Dynamo will not trace by default; the fix is to
hoist the decision out of the compiled region and pass the choice
in as a plain argument. A third is branching that masks naturally:
arithmetic with a 0/1 mask replaces the branch entirely. This
module verifies every fix the same honest way: explain before the
fix reports one or more breaks, explain after the fix reports
exactly zero, asserted on this build — so a fix is proven by the
detector, not by a hunch that the code "looks cleaner". The
refactoring loop ends when the report shows one unbroken graph.

2.3 CI checks on graph break counts

A regression test for compiler friendliness is a quiet superpower:
it stops performance bugs at the pull request instead of at the
serving review. The idea from the technical card is to run
torch._dynamo.explain over the model in continuous integration and
fail the build when the break count grows. The machinery fits CI
perfectly: explain runs on CPU, needs no GPU, finishes in seconds
on small models, and returns structured numbers — graph count,
break count, reason strings — that a test can assert exactly. A
sensible policy has three tiers: a hard cap on total breaks (zero
for the serving path, a small number for training code), a
graph-count floor (a model that used to trace as two graphs should
never silently become eight), and a deny-list on reason strings
(a regression from "data-dependent branching" is worth a named
error message). The module in this file is the building block for
all three tiers: its probe method returns the same dict a CI job
would assert on — break_count, graph_count, reasons — computed
deterministically under SEED 42 on every run, on any host, CPU or
GPU. Because the counts are integers, not timings, the checks are
stable in CI: no flaky thresholds, no machine-speed dependence,
just the same break list failing in exactly the same way until
someone fixes the code.

2.4 Verifying which constructs actually break on YOUR build

Every list of "things Dynamo cannot trace" found online is a
snapshot of some torch version that is not yours, and the honest
way to teach the taxonomy is to measure it live. This module does
exactly that: each candidate construct is wrapped in a tiny seeded
function, run through explain on THIS build, and the measured
break count and reason become the taxonomy entry. The verified
findings here are instructive precisely because several folklore
entries fail the measurement. Measured as breaking: `.item()`
("Unsupported Tensor.item() call with capture_scalar_outputs=
False"), a tensor condition in an `if` ("generic_jump
TensorVariable()"), printing a tensor ("Failed to trace builtin
operator"), and pulling a Python scalar out of a NumPy conversion
("Data dependent operator"). Measured as NOT breaking on this
build, contrary to folklore: bare `tensor.numpy()` assigned and
unused, printing a plain string, a NumPy scalar inside tensor
arithmetic, mutating a global with a plain constant, appending a
tensor to a Python list, and reading a closure variable. The
lesson generalizes beyond this list: before refactoring production
code because the internet said a construct breaks, spend one
explain call and measure the construct on the build you actually
run — the API surface moves faster than the documentation of it.

2.5 Fixing data-dependent control flow with torch.where and masks

The data-dependent branch is the flagship breaker, and it deserves
its own treatment because the fix pattern transfers everywhere.
The broken shape reads naturally — `if x.sum() > 0: y = x * 2 else:
y = x * 3` — but the condition's truth exists only at run time,
after the kernel could have run, so Dynamo cannot commit to one
side while tracing. The tensor-native rewrite computes both sides
and selects with a mask: `torch.where(x > 0, x * 2, x * 3)` keeps
the decision inside the graph, elementwise, exactly the boolean
masking idea from card 18. When the branch is on a reduction, an
arithmetic mask does the same job: multiply by a 0/1 tensor
instead of branching. This module verifies both rewrites reduce
the measured break count to exactly zero on this build, and it
verifies the subtle corollary beginners miss: the escape hatch
torch._dynamo.config.capture_scalar_outputs = True makes `.item()`
itself traceable (break count zero), but an `if` on the captured
scalar still breaks, because the branch remains data-dependent
even when the scalar is available. That is the real lesson of this
fix family: the problem is never reading the value, it is letting
the value steer Python control flow. Move the steering into
tensor ops and the graph closes.

2.6 The explain-fix-re-explain debugging loop

Graph-break debugging is a loop, not a one-shot command, and the
discipline is the same as any debugging: instrument, fix the top
offender, re-instrument, repeat. The loop this module demonstrates
in full, one iteration from a real broken function to a clean
report. Step one: run explain on the function as written and read
the reason strings — this build names the first break "Unsupported
Tensor.item() call with capture_scalar_outputs=False", pointing at
a specific line. Step two: apply the matching fix pattern (here,
the where-rewrite). Step three: re-run explain and read the new
count — zero breaks, one graph — then decide whether to continue
(the loop ends when the count stops falling). Two practical notes
make the loop pleasant. The environment variable TORCH_LOGS=
graph_breaks prints break locations while a compiled model runs,
which complements explain nicely: explain is the structured
after-action report, the log setting is the live commentary. And
because each iteration is a pure measurement — no timing, no
machine dependence — the loop's progress is reproducible: the same
function yields the same break list before and after the fix on
every run of this module, which is what lets the module assert
the iteration's start (one break) and end (zero breaks) as facts.

2.7 Understanding what each break costs

Knowing where a break sits is half the diagnosis; pricing it is
the other half. Every graph break splits what could have been one
fused region into at least two, and the price has three
components. The first is lost fusion: the operations in the eager
fragment run as individual dispatched kernels, so the classic
eager overheads — per-op dispatch, intermediate tensor
materialization, memory traffic — return exactly as if the region
had never been compiled. The second is boundary cost: at each
break, Dynamo evaluates guards, synchronizes state between the
compiled and interpreted worlds, and re-enters tracing afterward;
a fragment of two ops between two breaks can cost more at its
boundaries than the two ops save anywhere. The third is
fragmentation of optimization opportunity: fusions that would
have spanned the break point — a normalization folded into a
neighboring activation, say — become impossible, because the
compiler only sees each fragment separately. The module's
deterministic proxy for the first two costs is structural: a
function with five verified breakers on this build produces SIX
graphs (each break starts a new one), and the fix that removes all
five breaks produces ONE — evidence you can count, not a
speedup you have to trust. The honest closing note mirrors card
129: breaks in a rarely-executed logging path may not matter, and
the count is the instrument, not the verdict.

2.8 Escape hatches and when they still break

Not every breaker needs a rewrite, because Dynamo ships hatches —
and knowing their limits is as valuable as knowing they exist. The
hatch this module verifies empirically is torch._dynamo.config.
capture_scalar_outputs = True: with it, `.item()` stops breaking
(break count zero on this build), because Dynamo captures the
scalar as a graph output instead of refusing to trace the host
synchronization. The limits arrive immediately after. A branch on
the captured scalar — `s = t.sum().item(); if s > 0:` — still
breaks, with reason "generic_jump SymNodeVariable()": the
condition is data-dependent, capture or no capture. The second
hatch family is code motion: hoist the `.item()` call out of the
compiled region entirely and pass the scalar (or the decision it
drove) in as an argument — this module measures the hoisted
version at exactly zero breaks. The third hatch is placement:
sometimes the cleanest fix is to shrink the compiled region so the
untraceable code simply lives outside it, compiled-neighbors
untouched. The general principle the module teaches by
measurement: hatches convert untraceable reads into traceable
data, but nothing converts data-dependent Python control flow
except rewriting it as tensor math. When you reach for a hatch,
measure after applying it — the break counter, not the
documentation, decides whether it worked on your build.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch 2.15.0+cpu. The
  card's detector is torch._dynamo.explain, so torch is required;
  matplotlib renders the figure; numpy appears only inside probe
  functions (it is part of the behavior being measured).
- The explain API on THIS build has TWO call shapes: the modern
  torch._dynamo.explain(f)(*args) used throughout this module, and
  the legacy explain(f, *args), which emits a FutureWarning
  ("explain(f, *args, **kwargs) is deprecated, use explain(f)(
  *args, **kwargs) instead"). The modern form is warning-free and
  is used exclusively.
- ExplainOutput on this build exposes break_reasons, compile_times,
  graph_break_count, graph_count, graphs, op_count, ops_per_graph
  and out_guards. A clean function reports graph_count 1,
  graph_break_count 0, break_reasons [] — verified, not assumed.
- Breaker taxonomy, MEASURED on this build (breaks): .item()
  ("Unsupported Tensor.item() call with capture_scalar_outputs=
  False"); a tensor condition in an if ("generic_jump
  TensorVariable()"); print(tensor) ("Failed to trace builtin
  operator"); a Python scalar pulled from tensor.numpy() ("Data
  dependent operator"). MEASURED as NOT breaking on this build:
  bare tensor.numpy(), print of a plain string, np.float32 in
  tensor arithmetic, global mutation with a plain constant,
  list.append(tensor.sum()), closure reads of a global.
- Fixes, MEASURED at break count exactly 0: torch.where instead of
  a data-dependent if; hoisting the .item() decision out of the
  region; arithmetic masking instead of branching; and the hatch
  capture_scalar_outputs=True for .item() itself — with the limit
  that an if on the captured scalar still breaks ("generic_jump
  SymNodeVariable()"). The config flag is saved and restored
  around the demonstration (side-effect-free imports and runs).
- fullgraph=True on this build: compiles a clean function; refuses
  a breaker with torch._dynamo.exc.Unsupported ("Unsupported:
  Data-dependent branching") — caught broadly so the demo stays
  correct where other builds phrase it as UserError.
- A five-breaker function measured 5 breaks and 6 graphs on this
  build; the assertions encode those observed counts.
- explain(None) and explain(42) raise AssertionError ("A callable
  function is expected, but <class ...> is provided."); calling
  the probe with no arguments raises TypeError (missing required
  positional argument) — verified.
- The environment is headless: matplotlib uses the Agg backend,
  figures go to files, nothing is displayed. Behavior is identical
  on CPU-only hosts (this sandbox) and CUDA hosts: explain runs
  wherever its inputs live; no device is assumed.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed. Every tensor is
  synthetic and self-generated (CC0 — no license restrictions)
  under the fixed SEED = 42: a generator-seeded input batch of
  shape (4, 8) feeds every probe, and every probe function is
  defined inline in this file — the "data" of this card is the
  taxonomy of functions under test, not a dataset.
- The only external references are the torch APIs themselves,
  which are the object of study rather than a data source.
- No dataset name, URL, or license is claimed, because none is
  used; inventing one would violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on 3.12).
- torch >= 2.0 — torch.compile, Dynamo and torch._dynamo.explain
  exist only from 2.0 onward; validated on 2.15.0+cpu.
- numpy — imported only inside probe functions, because NumPy
  interop is one of the behaviors the taxonomy measures.
- matplotlib >= 3.5 for the Section D figure (Agg backend,
  headless).
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: one probe method wraps torch._dynamo.explain for every
  measurement in the file — taxonomy, fixes, workflow, edges — so
  the detector exists exactly once.
- Dataclasses: the lab and every edge-case runner are @dataclass
  types, trivially instantiable and inspectable.
- Single responsibility: Section A measures, Section B fails on
  purpose, Section C teaches, Section D draws; no method mixes
  two of those jobs.
- Fail fast with actionable messages: the constructor validates
  its configuration and probe() rejects non-callables before
  torch's own error text confuses a beginner.
- Reproducibility: SEED = 42 fixes every probe input; every
  reported number is a break count, a graph count or a reason
  string — integers and text, deterministic on every run and
  every host.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): a clean function reports 0 breaks, 1
  graph, an empty reason list; the measured taxonomy reports
  breakers (.item(), tensor-if, print(tensor), NumPy scalar
  extraction) with their reason strings and non-breakers (bare
  .numpy(), print(string), global constant mutation, list append,
  closure read) at 0; every fix pattern reports 0 breaks after;
  the capture hatch makes .item() traceable (0 breaks) while an
  if on the captured scalar still breaks (1); the workflow demo
  shows one full explain -> fix -> re-explain iteration (1 break
  before, 0 after).
- fullgraph=True: the clean function compiles and runs; the
  breaker refuses with "Unsupported: Data-dependent branching" on
  this build — caught and printed with the type name.
- Edge case 1, missing value: explain(None) raises AssertionError
  ("A callable function is expected, but <class 'NoneType'> is
  provided.") — caught and printed.
- Edge case 2, empty input: probing a one-argument function with
  no arguments raises TypeError (missing required positional
  argument) — caught and printed.
- Edge case 3, wrong type: explain(42) raises AssertionError
  ("A callable function is expected, but <class 'int'> is
  provided.") — caught and printed.
- Edge case 4, extreme value: the five-breaker function reports
  5 breaks and 6 graphs on this build, with reasons containing
  "Unsupported Tensor.item()" (three times), "Failed to trace
  builtin operator" and "Data dependent operator" — asserted as
  the measured counts.
- ELI5 walkthrough: six STEP k/6 lines narrate clean, broken,
  fixed and gated reports.
- Figure: figures/fig_card_130_graph_breaks.png exists, non-blank,
  with panels (a) the one-graph vs fragments concept, (b) the
  measured breaker taxonomy table, (c) the fix before/after break
  counts.
- Self-checks: main() ends with assertions over every deterministic
  invariant above; a clean exit certifies they all passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Detector prover: run the detector on a clean function
and on each verified breaker, and assert the counts. Hint: the
modern call is torch._dynamo.explain(f)(*args); read graph_break_
count and the reason strings from the result; clean gives 0, each
verified breaker gives at least 1 on this build.

Exercise 2 — Fix prover: verify that the torch.where rewrite and
at least one more verified fix reduce the break count to exactly
zero. Hint: probe the broken function first, then the fixed
variant; hoisting the .item() decision out of the region and an
arithmetic mask are both verified fixes on this build.

Exercise 3 — Fullgraph prover: verify that fullgraph=True raises
on a breaker and compiles the fixed function. Hint: catch
broadly (Unsupported on this build, UserError on some others) and
assert "data-dependent" appears in the message; then compile the
where-fixed function under fullgraph=True and check its output
against the eager result.

SECTION 9 — HOW TO RUN

    python card_130_graph_breaks_module.py

Saves figure figures/fig_card_130_graph_breaks.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike; all asserted numbers are break counts, graph
counts and reason strings, never timings.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# The Agg backend renders figures straight to files without a display
# server — this sandbox (and most CI runners) is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

import torch  # noqa: E402
import torch._dynamo as dynamo  # noqa: E402

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed random seed: the probe input is identical on every run
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

# A module-level scratch cell: mutating it with a PLAIN constant is one of
# the measured NON-breakers on this build (tensor-derived values are not).
_MODULE_STATE = [0]
_FACTOR = 2.5  # closure-read constant used by a non-breaker probe


@dataclass
class GraphBreaksLab:
    """
    The break detector's lab: one probe method around
    torch._dynamo.explain serves every measurement in the file —
    taxonomy, fixes, workflow, hatch limits, extremes (DRY).

    Every reported number is deterministic under SEED 42: break counts,
    graph counts and reason strings are identical on every run and on
    any host, CPU or GPU. Nothing is timed and nothing is asserted on
    wall-clock.

    Attributes
    ----------
    batch_rows, dim : int
        Shape of the fixed seeded probe input (both >= 1).
    seed : int
        The single fixed seed every probe input derives from.
    """

    batch_rows: int = 4
    dim: int = 8
    seed: int = SEED

    def __post_init__(self) -> None:
        """Fail fast with actionable messages before any probe runs."""
        for name in ("batch_rows", "dim", "seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be int, got {type(value).__name__}")
        if self.batch_rows < 1:
            raise ValueError(f"batch_rows must be >= 1, got {self.batch_rows}")
        if self.dim < 1:
            raise ValueError(f"dim must be >= 1, got {self.dim}")

    # ------------------------------------------------------------------
    # The one detector wrapper every measurement goes through
    # ------------------------------------------------------------------
    def fixed_input(self) -> torch.Tensor:
        """The seeded probe input every function is measured on."""
        generator = torch.Generator().manual_seed(self.seed)
        return torch.randn(self.batch_rows, self.dim, generator=generator)

    def probe(self, fn: Callable, *args: object) -> Dict[str, object]:
        """
        Run torch._dynamo.explain (the modern two-step call) on ``fn``
        and return the structured report: graph_count, break_count,
        op_count and the reason string of every break.

        Raises
        ------
        TypeError
            If ``fn`` is not callable — validated here so torch's own
            AssertionError never surprises a beginner.
        """
        if not callable(fn):
            raise TypeError(f"fn must be callable, got {type(fn).__name__}")
        result = dynamo.explain(fn)(*args)
        reasons = [str(b.reason) for b in (result.break_reasons or [])]
        return {
            "graph_count": int(result.graph_count),
            "break_count": int(result.graph_break_count),
            "op_count": int(result.op_count),
            "reasons": reasons,
        }

    # ------------------------------------------------------------------
    # The baseline: a clean function traces as ONE graph
    # ------------------------------------------------------------------
    def clean_function(self) -> Callable[[torch.Tensor], torch.Tensor]:
        """A clean, fully traceable function (the control sample)."""
        return lambda t: torch.relu(t @ t.mT) * 2.0 + 1.0

    def clean_report(self) -> Dict[str, object]:
        """The clean baseline: 0 breaks, 1 graph, no reasons."""
        return self.probe(self.clean_function(), self.fixed_input())

    # ------------------------------------------------------------------
    # The taxonomy, MEASURED live on this build
    # ------------------------------------------------------------------
    def taxonomy(self) -> List[Dict[str, object]]:
        """
        Probe every candidate construct and record the MEASURED break
        count and reason — the table below is what this build does, not
        what folklore says it should do.
        """
        x = self.fixed_input()

        def breaker_item(t):
            s = t.sum().item()  # host sync: Dynamo refuses to trace it
            return t * s

        def breaker_if(t):
            if t.sum() > 0:  # data-dependent branch
                return t * 2
            return t * 3

        def breaker_print(t):
            y = t * 2
            print("y =", y)  # printing a tensor
            return y + 1

        def breaker_numpy_scalar(t):
            u = t.numpy()
            return t + float(u.sum()) + 1  # python scalar from numpy

        def ok_bare_numpy(t):
            u = t.numpy()  # bare conversion, no scalar extraction
            return t * 2 + 1

        def ok_print_string(t):
            print("hello")  # printing a plain string is traceable
            return t * 2

        def ok_global_mutation(t):
            _MODULE_STATE[0] = 5  # mutating a global with a constant
            return t * 2

        def ok_list_append(t):
            lst = []
            lst.append(t.sum())  # python side effect on a list
            return t * 2 + 1

        def ok_closure_read(t):
            return t * _FACTOR + 1  # reading a closure/global constant

        entries: List[Tuple[str, Callable, bool]] = [
            ("tensor.item()", breaker_item, True),
            ("if tensor.sum() > 0:", breaker_if, True),
            ("print(tensor)", breaker_print, True),
            ("float(t.numpy().sum())", breaker_numpy_scalar, True),
            ("bare t.numpy()", ok_bare_numpy, False),
            ("print('string')", ok_print_string, False),
            ("global = plain constant", ok_global_mutation, False),
            ("list.append(tensor.sum())", ok_list_append, False),
            ("closure reads a global", ok_closure_read, False),
        ]
        rows: List[Dict[str, object]] = []
        for name, fn, expected_breaker in entries:
            report = self.probe(fn, x)
            rows.append({
                "construct": name,
                "breaks": report["break_count"],
                "graphs": report["graph_count"],
                "reason": (report["reasons"][0].split("\n")[0]
                           if report["reasons"] else "-"),
                "expected_breaker": expected_breaker,
            })
        return rows

    # ------------------------------------------------------------------
    # The fix patterns, verified to reach exactly zero breaks
    # ------------------------------------------------------------------
    def fixes(self) -> List[Dict[str, object]]:
        """
        Three fix patterns, each measured before and after: the broken
        form breaks, the fixed form traces with exactly 0 breaks.
        """
        x = self.fixed_input()

        def broken_branch(t):
            if t.sum() > 0:  # data-dependent branch
                return t * 2
            return t * 3

        def fixed_where(t):
            return torch.where(t > 0, t * 2, t * 3)  # card 18's masking tool

        def broken_item_branch(t):
            if t.sum().item() > 0:  # host sync + branch
                return t * 2
            return t * 3

        def fixed_hoist(t, use_double):
            # the .item() decision was hoisted OUT of the compiled region
            return t * 2 if use_double else t * 3

        def broken_masked_branch(t):
            if (t > 0).any():  # branch that masking can express
                return t * 2
            return t * 0.5

        def fixed_mask(t):
            m = (t > 0).to(t.dtype)  # arithmetic mask instead of branching
            return t * 2 * m + t * 0.5 * (1 - m)

        patterns = [
            ("torch.where instead of a data-dependent if",
             broken_branch, fixed_where, (x,)),
            ("hoist the .item() decision out of the region",
             broken_item_branch, fixed_hoist, (x, True)),
            ("arithmetic mask instead of branching",
             broken_masked_branch, fixed_mask, (x,)),
        ]
        rows: List[Dict[str, object]] = []
        for name, broken, fixed, fixed_args in patterns:
            before = self.probe(broken, x)
            after = self.probe(fixed, *fixed_args)
            rows.append({
                "pattern": name,
                "breaks_before": before["break_count"],
                "breaks_after": after["break_count"],
            })
        return rows

    # ------------------------------------------------------------------
    # The capture_scalar_outputs hatch, and its limit
    # ------------------------------------------------------------------
    def capture_hatch(self) -> Dict[str, object]:
        """
        With capture_scalar_outputs=True, .item() itself stops breaking;
        but branching ON the captured scalar still breaks — the branch
        is data-dependent either way. The config flag is saved and
        restored (no global-state leak).
        """
        original = dynamo.config.capture_scalar_outputs
        try:
            dynamo.config.capture_scalar_outputs = True

            def item_only(t):
                s = t.sum().item()  # captureable scalar output
                return t * s

            def item_then_if(t):
                s = t.sum().item()
                if s > 0:  # still a data-dependent branch
                    return t * 2
                return t * 3

            item_report = self.probe(item_only, self.fixed_input())
            if_report = self.probe(item_then_if, self.fixed_input())
            return {
                "item_with_capture": item_report["break_count"],
                "item_reason": (item_report["reasons"][0].split("\n")[0]
                                if item_report["reasons"] else "-"),
                "if_on_captured_scalar": if_report["break_count"],
                "if_reason": (if_report["reasons"][0].split("\n")[0]
                              if if_report["reasons"] else "-"),
            }
        finally:
            dynamo.config.capture_scalar_outputs = original

    # ------------------------------------------------------------------
    # The debugging workflow: explain -> fix -> re-explain
    # ------------------------------------------------------------------
    def workflow_demo(self) -> Dict[str, object]:
        """One full iteration of the loop on a real broken function."""

        def broken(t):
            if t.sum() > 0:
                return t * 2
            return t * 3

        def fixed(t):
            return torch.where(t > 0, t * 2, t * 3)

        x = self.fixed_input()
        before = self.probe(broken, x)
        after = self.probe(fixed, x)
        return {
            "breaks_before": before["break_count"],
            "reason_before": (before["reasons"][0].split("\n")[0]
                              if before["reasons"] else "-"),
            "breaks_after": after["break_count"],
            "graphs_after": after["graph_count"],
        }

    # ------------------------------------------------------------------
    # The fullgraph gate
    # ------------------------------------------------------------------
    def fullgraph_checks(self) -> Dict[str, object]:
        """fullgraph=True: clean compiles and matches eager; breaker refuses."""
        x = self.fixed_input()

        def broken(t):
            if t.sum() > 0:
                return t * 2
            return t * 3

        def fixed(t):
            return torch.where(t > 0, t * 2, t * 3)

        compiled_clean = torch.compile(fixed, fullgraph=True)
        out = compiled_clean(x)
        ref = fixed(x)
        report: Dict[str, object] = {
            "clean_compiled": bool(torch.allclose(out, ref)),
        }
        try:
            compiled_breaker = torch.compile(broken, fullgraph=True)
            compiled_breaker(x)
            report["breaker"] = "ran (unexpected)"
        except Exception as exc:  # Unsupported on this build; broad on purpose
            report["breaker"] = f"{type(exc).__name__}: {str(exc)[:130]}"
        return report

    # ------------------------------------------------------------------
    # The extreme: a function with many verified breakers
    # ------------------------------------------------------------------
    def many_breakers_report(self) -> Dict[str, object]:
        """Five verified breakers: measured 5 breaks, 6 graphs on this build."""
        x = self.fixed_input()

        def many_breakers(t):
            s = t.sum().item()          # breaker 1: .item()
            if t.mean().item() > 0:     # breaker 2: .item() + branch
                y = t * 2
            else:
                y = t * 3
            print("s =", s)             # breaker 3: print with a computed value
            u = float(t.numpy().sum())  # breaker 4: python scalar from numpy
            if t.max().item() > 5:      # breaker 5: .item() + branch
                y = y + u
            return y + 1

        report = self.probe(many_breakers, x)
        reason_heads = [r.split("\n")[0] for r in report["reasons"]]
        return {"break_count": report["break_count"],
                "graph_count": report["graph_count"],
                "reason_heads": reason_heads}


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class GraphBreaksLabEdgeCases:
    """
    The four canonical failure shapes, each caught and printed: the
    demo shows the failure, it never *is* the failure.
    """

    def scenario_missing_value(self) -> str:
        """Missing value: no function to explain at all."""
        try:
            dynamo.explain(None)(torch.randn(2, 2))
            return "no error (unexpected)"
        except AssertionError as exc:
            return f"caught AssertionError: {str(exc)[:100]}"
        except Exception as exc:  # other builds may phrase it differently
            return f"caught {type(exc).__name__}: {str(exc)[:100]}"

    def scenario_empty_input(self) -> str:
        """Empty input: probing a one-argument function with no arguments."""
        def needs_arg(t):
            return t * 2

        try:
            dynamo.explain(needs_arg)()
            return "no error (unexpected)"
        except TypeError as exc:
            return f"caught TypeError: {str(exc)[-60:]}"
        except Exception as exc:
            return f"caught {type(exc).__name__}: {str(exc)[:100]}"

    def scenario_wrong_type(self) -> str:
        """Wrong type: explaining an int instead of a callable."""
        try:
            dynamo.explain(42)(torch.randn(2, 2))
            return "no error (unexpected)"
        except AssertionError as exc:
            return f"caught AssertionError: {str(exc)[:100]}"
        except Exception as exc:
            return f"caught {type(exc).__name__}: {str(exc)[:100]}"

    def scenario_extreme_value(self) -> str:
        """Extreme value: a function with five verified breakers."""
        lab = GraphBreaksLab()
        report = lab.many_breakers_report()
        heads = "; ".join(h[:44] for h in report["reason_heads"])
        return (f"{report['break_count']} breaks, {report['graph_count']} graphs "
                f"on this build | reasons: {heads}")


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class GraphBreaksELI5Walkthrough:
    """
    The stenographer's story in six steps: a clean sheet, a sheet that
    had to be abandoned, the diary entry, the rewrite, and the gate.
    """

    def run(self, lab: Optional[GraphBreaksLab] = None) -> GraphBreaksLab:
        """Narrate the toy run and return the lab for reuse (DRY)."""
        lab = lab or GraphBreaksLab()
        x = lab.fixed_input()

        print("STEP 1/6 — write a clean function and read the diary")
        clean = lab.clean_function()
        report = lab.probe(clean, x)
        print(f"        clean function: {report['break_count']} breaks, "
              f"{report['graph_count']} graph, {report['op_count']} ops traced")

        print("STEP 2/6 — add a data-dependent branch (the classic breaker)")
        def broken(t):
            if t.sum() > 0:
                return t * 2
            return t * 3

        report = lab.probe(broken, x)
        print(f"        broken function: {report['break_count']} break(s), "
              f"{report['graph_count']} graphs")
        print(f"        the diary names it: {report['reasons'][0].split(chr(10))[0]}")

        print("STEP 3/6 — add a print(tensor): another break, another reason")
        def with_print(t):
            y = t * 2
            print("y =", y)
            return y + 1

        report = lab.probe(with_print, x)
        print(f"        print version: {report['break_count']} break(s) — "
              "reason starts: " + report["reasons"][0][:38])

        print("STEP 4/6 — rewrite the branch with torch.where (card 18)")
        def fixed(t):
            return torch.where(t > 0, t * 2, t * 3)

        report = lab.probe(fixed, x)
        print(f"        fixed function: {report['break_count']} breaks, "
              f"{report['graph_count']} graph — one clean sheet")

        print("STEP 5/6 — the fullgraph=True gate: broken refuses, fixed runs")
        checks = lab.fullgraph_checks()
        verdict = str(checks["breaker"]).split(":")[0]
        print(f"        gate on the broken one: refuses ({verdict}) | "
              f"gate on the fixed one: compiles, matches eager "
              f"{checks['clean_compiled']}")

        print("STEP 6/6 — the loop, summarized")
        print("        explain -> fix the named breaker -> re-explain -> repeat")
        print("        until the break count reaches zero; every count here is")
        print("        deterministic under SEED 42, so the loop is reproducible.")
        return lab


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class GraphBreaksLabVisualizer:
    """Renders the concept, the measured taxonomy and the fix evidence."""

    def plot(
        self,
        taxonomy: List[Dict[str, object]],
        fixes: List[Dict[str, object]],
        save_to: Optional[Path] = None,
    ) -> Path:
        """
        Draw (a) the one-graph vs fragments concept, (b) the measured
        breaker taxonomy table, (c) the fix before/after break counts.
        Returns the saved path so main() can assert it exists.
        """
        fig = plt.figure(figsize=(12.5, 7.6), constrained_layout=True)
        grid = fig.add_gridspec(2, 3)
        ax_a = fig.add_subplot(grid[:, 0])
        ax_b = fig.add_subplot(grid[:, 1])
        ax_c = fig.add_subplot(grid[:, 2])
        self._panel_concept(ax_a)
        self._panel_taxonomy(ax_b, taxonomy)
        self._panel_fixes(ax_c, fixes)
        fig.suptitle("Card 130 — Graph breaks: find them, price them, fix them")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_130_graph_breaks.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_concept(self, ax) -> None:
        """Panel (a): one fused graph vs fragments with eager gaps."""
        ax.set_title("(a) input: one graph vs fragments")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        # Top lane: one unbroken graph.
        ax.text(5.0, 8.7, "clean function: ONE fused graph", ha="center",
                fontsize=9, fontweight="bold", color="#2e7d32")
        for i in range(6):
            box = FancyBboxPatch((0.7 + i * 1.5, 6.9), 1.2, 1.1,
                                 boxstyle="round,pad=0.06", linewidth=1.2,
                                 edgecolor="#2e7d32", facecolor="#c8e6c9")
            ax.add_patch(box)
            if i < 5:
                ax.annotate("", xy=(0.7 + (i + 1) * 1.5, 7.45),
                            xytext=(0.7 + i * 1.5 + 1.2, 7.45),
                            arrowprops=dict(arrowstyle="->", color="#2e7d32"))
        # Bottom lane: fragments with eager gaps.
        ax.text(5.0, 4.6, "broken function: fragments + eager gaps",
                ha="center", fontsize=9, fontweight="bold", color="#c62828")
        faces = [("#c8e6c9", "#2e7d32"), ("#ffcdd2", "#c62828"),
                 ("#c8e6c9", "#2e7d32"), ("#ffcdd2", "#c62828"),
                 ("#c8e6c9", "#2e7d32")]
        labels = ["graph", "EAGER", "graph", "EAGER", "graph"]
        for i, (face, edge) in enumerate(faces):
            box = FancyBboxPatch((0.7 + i * 1.9, 2.8), 1.6, 1.1,
                                 boxstyle="round,pad=0.06", linewidth=1.4,
                                 edgecolor=edge, facecolor=face)
            ax.add_patch(box)
            ax.text(0.7 + i * 1.9 + 0.8, 3.35, labels[i], ha="center",
                    va="center", fontsize=8,
                    color="#c62828" if labels[i] == "EAGER" else "#1b5e20")
            if i < 4:
                ax.plot(0.7 + i * 1.9 + 1.75, 3.35, "x", color="#c62828",
                        markersize=9, markeredgewidth=2.0)
        ax.text(5.0, 1.2, "red x marks: graph breaks (reason recorded by explain)",
                ha="center", fontsize=8, color="#c62828")

    def _panel_taxonomy(self, ax, taxonomy: List[Dict[str, object]]) -> None:
        """Panel (b): the measured breaker table for THIS build."""
        ax.set_title("(b) processing: measured on this build", fontsize=10)
        ax.axis("off")
        rows = [(str(r["construct"]), str(r["breaks"]),
                 ("BREAKS" if r["expected_breaker"] else "traces fine"))
                for r in taxonomy]
        table = ax.table(
            cellText=rows,
            colLabels=["construct", "breaks", "verdict"],
            cellLoc="center",
            loc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7.5)
        table.scale(1.0, 1.55)
        for (row, col), cell in table.get_celld().items():
            if col == 2 and row > 0:
                cell.get_text().set_color(
                    "#c62828" if rows[row - 1][2] == "BREAKS" else "#2e7d32")

    def _panel_fixes(self, ax, fixes: List[Dict[str, object]]) -> None:
        """Panel (c): break counts before and after each verified fix."""
        names = ["torch.where\nrewrite", "hoist the\n.item() out", "arithmetic\nmask"]
        before = [int(f["breaks_before"]) for f in fixes]
        after = [int(f["breaks_after"]) for f in fixes]
        positions = range(len(fixes))
        width = 0.36
        ax.bar([p - width / 2 for p in positions], before, width=width,
               color="#ef6c00", label="before the fix (broken)")
        ax.bar([p + width / 2 for p in positions], after, width=width,
               color="#2e7d32", label="after the fix (verified: 0)")
        for p, b, a in zip(positions, before, after):
            ax.text(p - width / 2, b + 0.05, str(b), ha="center", fontsize=9)
            ax.text(p + width / 2, a + 0.05, str(a), ha="center", fontsize=9)
        ax.set_xticks(list(positions))
        ax.set_xticklabels(names, fontsize=8)
        ax.set_ylabel("graph break count (measured)")
        ax.set_ylim(0, max(before) + 0.6)
        ax.set_title("(c) outcome: every fix reaches exactly 0 breaks")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)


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
    section("SECTION A — HAPPY PATH: the detector at work")
    lab = GraphBreaksLab()
    clean = lab.clean_report()
    print(f"clean baseline: {clean['break_count']} breaks, "
          f"{clean['graph_count']} graph, {clean['op_count']} ops, "
          f"reasons={clean['reasons']}")

    print("taxonomy, measured live on this build:")
    taxonomy = lab.taxonomy()
    for row in taxonomy:
        verdict = "BREAKS " if row["expected_breaker"] else "traces "
        print(f"  [{verdict}] {str(row['construct']):<26} "
              f"breaks={row['breaks']} reason={str(row['reason'])[:58]}")

    print("fix patterns, verified before/after:")
    fixes = lab.fixes()
    for row in fixes:
        print(f"  {row['pattern']}: {row['breaks_before']} -> "
              f"{row['breaks_after']} breaks")

    hatch = lab.capture_hatch()
    print(f"capture hatch: .item() with capture=True breaks "
          f"{hatch['item_with_capture']}x | if on the captured scalar still "
          f"breaks {hatch['if_on_captured_scalar']}x ({hatch['if_reason'][:40]})")

    flow = lab.workflow_demo()
    print(f"workflow iteration: {flow['breaks_before']} break "
          f"({flow['reason_before'][:40]}) -> fix -> {flow['breaks_after']} "
          f"breaks, {flow['graphs_after']} graph")

    gate = lab.fullgraph_checks()
    print(f"fullgraph: clean compiles (matches eager: {gate['clean_compiled']}) | "
          f"breaker: {str(gate['breaker'])[:120]}")

    extreme = lab.many_breakers_report()
    print(f"extreme: {extreme['break_count']} breaks, "
          f"{extreme['graph_count']} graphs")
    for head in extreme["reason_heads"]:
        print(f"  - {head[:70]}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = GraphBreaksLabEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    GraphBreaksELI5Walkthrough().run(lab)

    section("SECTION D — VISUALIZATION")
    fig_path = GraphBreaksLabVisualizer().plot(taxonomy, fixes)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # --- clean baseline --------------------------------------------------
    assert clean["break_count"] == 0 and clean["graph_count"] == 1, clean
    assert clean["reasons"] == [], "clean function must report no reasons"
    # --- taxonomy (all measured on this build) ---------------------------
    by_name = {str(r["construct"]): r for r in taxonomy}
    for name in ("tensor.item()", "if tensor.sum() > 0:", "print(tensor)",
                 "float(t.numpy().sum())"):
        row = by_name[name]
        assert int(row["breaks"]) >= 1, f"{name} should break on this build"
        assert int(row["graphs"]) >= 2, f"{name} break should start a new graph"
    for name in ("bare t.numpy()", "print('string')", "global = plain constant",
                 "list.append(tensor.sum())", "closure reads a global"):
        assert int(by_name[name]["breaks"]) == 0, \
            f"{name} measured as a breaker on this build — update the table"
    assert "Unsupported Tensor.item()" in str(by_name["tensor.item()"]["reason"])
    assert "generic_jump" in str(by_name["if tensor.sum() > 0:"]["reason"])
    assert "Failed to trace builtin operator" in str(by_name["print(tensor)"]["reason"])
    assert "Data dependent operator" in str(by_name["float(t.numpy().sum())"]["reason"])
    # --- fixes (verified to reach exactly zero) ---------------------------
    for row in fixes:
        assert int(row["breaks_before"]) >= 1, "broken form should break"
        assert int(row["breaks_after"]) == 0, "fix did not reach zero breaks"
    # --- capture hatch and its limit --------------------------------------
    assert int(hatch["item_with_capture"]) == 0, "capture should fix .item()"
    assert int(hatch["if_on_captured_scalar"]) >= 1, \
        "branch on captured scalar must still break"
    assert dynamo.config.capture_scalar_outputs is False, "config leaked"
    # --- workflow loop, one full iteration --------------------------------
    assert int(flow["breaks_before"]) >= 1 and int(flow["breaks_after"]) == 0
    assert int(flow["graphs_after"]) == 1
    # --- fullgraph gate -----------------------------------------------------
    assert gate["clean_compiled"] is True
    breaker_line = str(gate["breaker"])
    assert ("Unsupported" in breaker_line or "UserError" in breaker_line)
    assert "data-dependent" in breaker_line.lower()
    # --- extreme: the observed counts on this build -------------------------
    assert int(extreme["break_count"]) == 5, extreme
    assert int(extreme["graph_count"]) == 6, extreme
    heads = " | ".join(extreme["reason_heads"])
    assert heads.count("Unsupported Tensor.item()") >= 2
    assert "Failed to trace builtin operator" in heads
    assert "Data dependent operator" in heads
    # --- edge scenarios (each caught its documented failure) ----------------
    assert "callable function is expected" in edges.scenario_missing_value()
    assert "TypeError" in edges.scenario_empty_input()
    assert "callable function is expected" in edges.scenario_wrong_type()
    extreme_line = edges.scenario_extreme_value()
    assert "5 breaks, 6 graphs" in extreme_line
    # --- probe validation -----------------------------------------------------
    try:
        lab.probe("not-a-function")
        raise SystemError("probe accepted a non-callable")
    except TypeError as exc:
        assert "callable" in str(exc)
    # --- figure ------------------------------------------------------------------
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing or empty"
    print("ALL SELF-CHECKS PASSED — card 130 verified")


if __name__ == "__main__":
    main()
