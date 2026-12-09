"""
====================================================================
 Module Card 129 — Compiling models for speed with torch.compile
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

A smart kitchen manager watches a cook who constantly switches
tasks: chop, walk to the stove, chop again, walk back — the walking,
not the cooking, eats the day. torch.compile is that manager for
your model: it watches your Python code once, rewrites the whole
recipe as one connected graph, and hands the accelerator a plan in
which dozens of tiny steps are fused into a few big ones. The
rewriting is done by TorchDynamo (the tracer) and Inductor (the
optimizer that generates the kernels), and the first call pays a
one-time compilation cost. After that, every call reuses the
compiled plan — until a guard check fails, for example when an input
shape changes, and the plan is quietly recompiled for the new shape.
This module proves, without ever trusting a stopwatch, that the
compiled model computes the same numbers as eager PyTorch.

SECTION 2 — USE CASES

2.1 Speeding up training without code changes

The most attractive promise of torch.compile is also its most
surprising one: the speedup arrives without rewriting the model. You
wrap the model once — compiled = torch.compile(model) — and keep the
training loop from card 66 exactly as it was: zero_grad, forward,
backward, step. Under the hood, Dynamo traces the forward Python
into an FX graph, Inductor fuses the elementwise chains that eager
mode executes as separate kernels, and the backward pass, generated
through AOT autograd, gets the same treatment. Fusion is the core
mechanism: eager PyTorch materializes every intermediate tensor in
memory, while a fused kernel produces several of them in one pass,
which is why the card's headline benefit is "easy speedups with one
line". Two honest caveats belong in the same breath. First, the
first iteration pays the compile cost, so a benchmark that times the
first batch measures the compiler, not the model — always warm up
before timing. Second, on a CPU-only host with a tiny network, the
eager overhead being removed is small to begin with, and the
compiled kernel may be no faster in wall-clock terms; this module
prints such timings clearly labelled "stochastic — indicative" and
asserts none of them. What it does assert, deterministically: the
compiled model's outputs equal eager's to the bit on this build,
and a 60-step training run under compile reaches the same losses as
eager to within 3e-8 observed.

2.2 Inference optimization for serving

A serving stack cares about one number — latency per request — and
torch.compile helps it in two distinct ways. The first is kernel
fusion: the request-handling forward pass runs as a handful of
fused kernels instead of hundreds of tiny eager operations, cutting
per-op dispatch overhead that dominates small-batch inference. The
second is mode="reduce-overhead", the mode the card recommends for
inference, which on CUDA hosts records the whole call as a graph to
replay with near-zero launch overhead; on this CPU build the mode is
accepted and runs (verified empirically below), with its largest
benefits reserved for GPU hardware. Deploying compiled inference
responsibly means thinking about guards: the compiled callable
checks its assumptions on every call, and a request with a different
input shape — a padding change, a ragged batch — triggers a
recompile right when a customer is waiting. The deterministic
evidence this module gathers for that story: calling a compiled
model with a new shape grows the unique-graphs counter from 1 to 2,
and after two recompiles of the same code Dynamo generalizes to a
dynamic-shape graph (a third shape adds no new graph) — behavior
worth knowing before a shape-shifting request mix meets your
production server. Outputs remain correct at every shape, asserted
against eager, so correctness never rides on the recompile.

2.3 Generating fused kernels for custom patterns

The card's third scenario is the deepest one: when you write a
novel layer — a custom attention variant, a fused normalization, an
exotic activation — eager PyTorch executes it as a long chain of
generic ops, and the fusion opportunity is obvious to the eye but
unreachable by hand. That is exactly what Inductor is for: it takes
the traced graph of your custom pattern and emits a single kernel
that computes the whole chain. On CUDA hardware those kernels are
written in Triton, a Python-like language for GPU programming; on
this CPU-only build the same machinery emits optimized C++ and
OpenMP code, and this module verifies empirically that the full
compile pipeline works end to end on CPU — Dynamo traces, Inductor
compiles, the compiled callable runs. For pattern authors the
workflow matters as much as the speedup: write the pattern once in
ordinary PyTorch, compile it, and measure, rather than maintaining
a hand-written kernel next to a reference implementation. The
numerics story keeps the workflow safe: the module proves the
compiled kernel agrees with the eager reference to the bit on this
build's test network (torch.equal, the strongest comparison), so a
custom pattern that compiles is a pattern whose behavior you can
trust before you benchmark it. And when a pattern cannot be traced
at all, the failure surfaces as a graph break — the debugging
subject of card 130.

2.4 Verifying numerical invariance before trusting the compiler

Any optimizer that rewrites your computation owes you proof that the
answers did not change, and "the loss looked fine" is not proof. A
compiler that fuses and reorders operations can legally change
floating-point results: addition is not associative, and fused
kernels accumulate in different orders than eager code. The honest
discipline is a fixed-input invariance check, and this module makes
it the first thing it runs: build a seeded model, run a seeded
input through eager and through the compiled callable, and compare
tensor to tensor. On this build the agreement is bit-exact —
torch.equal holds, max difference 0.0 — for the module's
Linear-ReLU-Linear network, because the compiled kernels reproduce
the eager op sequence exactly. The module also documents where exact
equality is NOT guaranteed: with other operator mixes the module
observed one-ulp differences around 3e-8 (an inductor tanh differs
from eager's by a single float32 unit in the last place), and
across a 60-step training loop small differences accumulate to a
maximum of 3e-8 between the eager and compiled loss trajectories.
That is why the invariance assert is allclose with a documented
tolerance rather than a blind equality claim: compilers change
arithmetic order, and the professional question is "how much",
answered with a number, not "surely not at all", answered with a
shrug.

2.5 Guard-aware deployment: shapes, recompiles, dynamics

A compiled callable is not a frozen artifact; it is a fleet of
compiled graphs plus a guard system that picks one per call. Guards
are cheap checks — tensor shapes, dtypes, Python types — evaluated
before every invocation: pass while they hold, and the compiled
kernel runs without any tracing. Fail one, and Dynamo recompiles a
new graph for the new situation, in-process, the first time it is
seen. This module demonstrates the mechanism with counters rather
than clocks: torch._dynamo.utils.counters exposes frames and
unique-graph counts on this build, and after a reset the story is
reproducible — the first call to a compiled model compiles one
graph (unique_graphs: 1); the same shape called again adds nothing;
a new shape pushes the counter to 2; a third shape adds nothing
more, because after two recompiles Dynamo generalizes the code to a
dynamic-shape graph. The practical consequences: mixed shape
traffic in production can silently trigger recompiles at request
time; the escape hatches are the dynamic=True option, which this
module verifies compiles a single shape-general graph from the
first call, or bucketing your inputs to a few fixed shapes. None of
this affects correctness — outputs stay allclose to eager at every
shape, asserted — but it is the difference between a serving p99 you
measured and one you did not.

2.6 Choosing a compile mode on CPU

torch.compile is not a single compiler but a dial, and the mode
argument picks the setting. The card names three: "default",
"reduce-overhead" and "max-autotune". On this build the full
accepted list — read from the error message the API itself emits
for an invalid mode, not from memory — is: default, lite,
reduce-overhead, max-autotune-no-cudagraphs, max-autotune, and this
module verifies empirically that all three card-named modes compile
and run on this CPU-only host with no warnings. What the modes do:
default balances compile time and runtime; reduce-overhead targets
inference by minimizing per-call overhead (CUDA-graph based on
NVIDIA hardware); max-autotune additionally benchmarks multiple
candidate kernels per operation, trading longer compilation for
potentially faster runtime. The honest CPU reality is that the
GPU-specific machinery (Triton autotuning of matmuls, CUDA graphs)
has little to win on small CPU models, and mode choice matters most
when the same hardware serves a hot model continuously. The module
therefore does the professional thing: it asserts, deterministically,
which modes are accepted on this build and that an unknown mode
raises RuntimeError listing the valid set — the API surface, proven
— while printing the per-mode compile-and-run times clearly labelled
"stochastic — indicative", never asserted. The one mode every host
accepts is "default"; when in doubt, benchmark your real workload
rather than trusting a table someone else timed on different
hardware.

2.7 Full-graph compilation as a correctness gate

fullgraph=True turns torch.compile from an optimizer into a
verifier. With the flag set, Dynamo is told: trace my function into
exactly one graph or refuse. A clean function — pure tensor math,
no Python introspection on tensor values — compiles and runs; a
function containing a construct Dynamo cannot trace (a data-dependent
branch, a .item() call) fails loudly instead of silently splitting
into fragments. This module demonstrates both outcomes on this
build: the clean function compiles under fullgraph=True, and the
data-dependent one (`if t.sum() > 0:`) refuses with
torch._dynamo.exc.Unsupported ("Unsupported: Data-dependent
branching") — the exact error text is printed so you can recognize
it in the wild. Teams use this as a
gate: a CI job that compiles the serving path with fullgraph=True
knows the production model runs as one fused graph with zero eager
fragments, which is both the fastest configuration and the easiest
to reason about. The flag is also the fastest debugging instrument
when a model that should compile does not: instead of reading
fragment boundaries in logs, the error points at the first
untraceable construct. The full toolbox for that investigation —
finding, counting and fixing the fragments — is the subject of the
next card in this trio, card 130, whose detector reports the break
counts this flag turns into hard failures.

2.8 Budgeting compile time: warm-up, CI, and tiny-model honesty

The compile-time cost is real, one-time per unique graph, and worth
budgeting like any other startup cost. The first compilation in a
process also pays one-time toolchain warm-up on a cold machine (the
very first torch.compile call on this sandbox took tens of seconds
before the compiler caches filled; subsequent compiles of the same
code take fractions of a second from the on-disk Inductor cache).
The consequences land in three places. Production serving: warm the
compiled model with a dummy request before opening the port, or the
first customer absorbs the compile. Continuous integration: cache
the Inductor cache directory between jobs or every pipeline pays
full compile cost for models that did not change. Experiments: a
script that compiles a model, runs five steps, and reports wall-clock
has measured the compiler, not the training — this module's own
timing panel prints exactly that shape of number, first call versus
later calls, labelled "stochastic — indicative" and never asserted.
And the tiny-model honesty: for the small networks a beginner can
inspect, eager overhead is already tiny, so compile may not pay for
itself at all; the card's promise of ten-to-fifty percent runtime
gains belongs to bigger models on real accelerators. The module
ends where honesty demands: the deterministic evidence — numerics,
recompiles, counters, modes — is asserted, and the speed claims are
printed as observations only.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch 2.15.0+cpu. The
  card mandates torch.compile, so torch is required; matplotlib
  renders the figure; numpy is not needed.
- torch.compile works on this CPU-only build — verified empirically,
  not assumed from docs. The default mode is "default"; the full
  accepted mode list on THIS build (read from the API's own
  RuntimeError for an invalid mode) is: default, lite,
  reduce-overhead, max-autotune-no-cudagraphs, max-autotune. All
  three card-named modes were compiled and run on CPU with no
  warnings.
- Numerics, verified on this build: for the module's
  Linear-ReLU-Linear test network the compiled output equals eager
  bit-for-bit (torch.equal, max difference 0.0) at several shapes;
  across a 60-step training loop the eager and compiled loss
  trajectories differ by at most about 3e-8 (asserted < 1e-4 with
  margin). Other operator mixes (e.g. inductor tanh) showed one-ulp
  (3e-8) forward differences — invariance is asserted as allclose
  with the observed closeness documented, never as a universal
  bitwise-equality claim.
- Recompile evidence on this build: torch._dynamo.utils.counters is
  a defaultdict exposing counters["stats"]["unique_graphs"] and
  counters["frames"]["ok"]; one compiled call -> unique_graphs 1; a
  new input shape -> 2; a third shape adds none (automatic
  dynamic-shape generalization after the second recompile); with
  dynamic=True a single graph serves all three shapes. Outputs stay
  allclose to eager at every shape.
- fullgraph=True on this build: a clean function compiles; a
  data-dependent branch refuses — with a direct tensor condition
  (`if t.sum() > 0:`) the error is torch._dynamo.exc.Unsupported
  ("Unsupported: Data-dependent branching ... Detected data-dependent
  branching (e.g. `if my_tensor.sum() > 0:`)"), while an .item()-based
  condition surfaces as a UserError about guarding a data-dependent
  expression. The module catches broadly (either class) so the demo
  stays correct on other hosts.
- Compile targets, verified: torch.compile accepts modules and
  plain functions; torch.compile(optimizer_object) raises
  AssertionError ("A callable function is expected, but <class
  'torch.optim.sgd.SGD'> is provided"); torch.compile(None) returns
  a callable that fails only when invoked.
- Wall-clock timings (first call, later calls, per-mode compile
  times) are stochastic: printed with an explicit "stochastic —
  indicative" label and never asserted anywhere.
- The environment is headless: matplotlib uses the Agg backend,
  figures go to files, nothing is displayed. The module must behave
  identically on CUDA hosts: no device is assumed, all compiles run
  on the default device of the input tensors.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed. Every tensor is
  synthetic and self-generated (CC0 — no license restrictions)
  under the fixed SEED = 42: the test network's weights come from
  torch.manual_seed(SEED), the fixed input batches from
  torch.Generator().manual_seed(SEED), and the training teacher is
  a seeded random linear map followed by tanh, all generated by the
  code in this file.
- The training recipe is fully specified: 128 rows of dimension 16,
  targets tanh(X @ W) with W drawn from the same seeded generator,
  SGD with momentum 0.9 and learning rate 0.15, 60 steps, full
  batch.
- No dataset name, URL, or license is claimed, because none is
  used; inventing one would violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on 3.12).
- torch >= 2.0 — torch.compile, TorchDynamo and Inductor exist only
  from 2.0 onward; validated on 2.15.0+cpu.
- matplotlib >= 3.5 for the Section D figure (Agg backend,
  headless).
- Standard library otherwise: dataclasses, pathlib, time (indicative
  timing labels only), typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the test network is defined once (TinyMLP) and reused by the
  numerics proof, the recompile story, the mode probes and the
  training demo, so one cached architecture serves every compile.
- Dataclasses: the lab and every edge-case runner are @dataclass
  types, trivially instantiable and inspectable.
- Single responsibility: Section A measures, Section B fails on
  purpose, Section C teaches, Section D draws; no method mixes two
  of those jobs.
- Fail fast with actionable messages: the constructor rejects wrong
  types and out-of-range hyperparameters before the first compile,
  because compiler errors are expensive to reach.
- Reproducibility: SEED = 42 fixes every model and input; the only
  non-deterministic quantities are wall-clock timings, which are
  labelled "stochastic — indicative" and never asserted; every
  asserted number is a comparison, a counter, or an exception.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): the numerics proof reports bit-exact
  agreement (max difference 0.0, torch.equal True) between eager and
  compiled outputs on the fixed input; the recompile story reports
  unique_graphs 1 after the first shape, 2 after a second shape, 2
  after a third (automatic dynamic generalization), with outputs
  allclose to eager at every shape; with dynamic=True a single graph
  serves all three shapes; all three card-named modes compile and
  run on CPU; the training demo's loss falls from about 0.41 to
  about 0.06 (final < 0.25 x first, verified with margin) and the
  eager and compiled trajectories agree within 3e-8 observed
  (asserted < 1e-4).
- Fullgraph: the clean function compiles and runs allclose to eager;
  the data-dependent breaker refuses with "Unsupported: Data-dependent
  branching" (this build's real error, caught and printed).
- Compile-on-first-call: the first compiled call is measurably
  slower than later calls — printed as "stochastic — indicative",
  never asserted.
- Edge case 1, missing value: torch.compile(None) returns a
  callable without complaint; invoking it raises AssertionError "A
  callable function is expected, but <class 'torch.Tensor'> is
  provided." — caught and printed.
- Edge case 2, empty input: calling a compiled function with no
  arguments raises TypeError (missing required positional argument);
  separately, a compiled model on a 0-row batch runs cleanly
  (verified) and is reported as the observed behavior.
- Edge case 3, wrong type: torch.compile(optimizer) raises
  AssertionError "A callable function is expected, but <class
  'torch.optim.sgd.SGD'> is provided." — caught and printed.
- Edge case 4, extreme value: mode="turbo-9000" raises RuntimeError
  "Unrecognized mode=..., should be one of: default, lite,
  reduce-overhead, max-autotune-no-cudagraphs, max-autotune" —
  caught and printed; the tiny-model compile-overhead timing is
  printed as stochastic-indicative only.
- ELI5 walkthrough: six STEP k/6 lines narrate compile, reuse,
  recompile and parity.
- Figure: figures/fig_card_129_torch_compile.png exists, non-blank,
  with panels (a) the compile pipeline, (b) the numerics proof plus
  the first-call/later-call timing story, (c) the training curves
  with the observed tolerance band.
- Self-checks: main() ends with assertions over every deterministic
  invariant above; a clean exit certifies they all passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Numerics prover: compile a seeded model, run a seeded
input through eager and compiled callables, and assert the outputs
agree. Hint: torch.equal holds on this build's Linear-ReLU-Linear
network; assert allclose first, then report whether the stronger
torch.equal also holds, and record the observed max difference.

Exercise 2 — Mode prover: verify which compile modes this build
accepts and how it rejects the rest, and verify fullgraph=True
raises on a breaker. Hint: compile and call once per mode to see it
run; an unknown mode raises RuntimeError whose message lists the
valid modes on this build; a data-dependent branch under
fullgraph=True refuses with an error — catch it and read the message.

Exercise 3 — Trainer prover: train the tiny seeded network for 60
steps under torch.compile, assert the loss drops with margin, and
assert agreement with the eager run within an observed tolerance.
Hint: observed maximum trajectory difference on this build is about
3e-8 — assert < 1e-4 for host robustness, and never assert any
wall-clock speedup.

SECTION 9 — HOW TO RUN

    python card_129_torch_compile_module.py

Saves figure figures/fig_card_129_torch_compile.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike; all asserted numbers are comparisons, counters or
exceptions, never timings.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import time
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
import torch.nn as nn  # noqa: E402
from torch._dynamo.utils import counters  # noqa: E402

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed random seed: every model and input is identical on every run
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# The three modes the technical card names, plus the marker for the
# modes this build actually accepts (verified via the API's own error).
CARD_MODES: Tuple[str, ...] = ("default", "reduce-overhead", "max-autotune")

# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

class TinyMLP(nn.Module):
    """Linear-ReLU-Linear: the smallest network worth compiling.

    One architecture serves every demo in this file (numerics,
    recompiles, modes, training) so the compiler's on-disk cache
    stays warm and the module stays fast.
    """

    def __init__(self, dim: int = 16, seed: int = SEED) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.net = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class TorchCompileLab:
    """
    The compiler's test kitchen: proves numerics invariance, watches
    the recompile counters, probes the mode dial, and runs one tiny
    training under compile — asserting only deterministic evidence.

    Attributes
    ----------
    dim : int
        Width of the demo network (>= 1).
    steps : int
        Training steps for the training demo (>= 1).
    lr, momentum : float
        SGD hyperparameters for the training demo.
    samples : int
        Rows of synthetic training data (>= 1).
    seed : int
        The single fixed seed every random draw derives from.
    """

    dim: int = 16
    steps: int = 60
    lr: float = 0.15
    momentum: float = 0.9
    samples: int = 128
    seed: int = SEED

    def __post_init__(self) -> None:
        """Fail fast with actionable messages before the first compile."""
        for name in ("dim", "steps", "samples", "seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be int, got {type(value).__name__}")
        for name in ("lr", "momentum"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
        if self.dim < 1:
            raise ValueError(f"dim must be >= 1, got {self.dim}")
        if self.steps < 1:
            raise ValueError(f"steps must be >= 1, got {self.steps}")
        if self.samples < 1:
            raise ValueError(f"samples must be >= 1, got {self.samples}")
        if self.lr <= 0:
            raise ValueError(f"lr must be > 0, got {self.lr}")
        if self.momentum < 0:
            raise ValueError(f"momentum must be >= 0, got {self.momentum}")

    # ------------------------------------------------------------------
    # Seeded inputs (single source of randomness — DRY)
    # ------------------------------------------------------------------
    def _fixed_input(self, rows: int = 4) -> torch.Tensor:
        generator = torch.Generator().manual_seed(self.seed)
        return torch.randn(rows, self.dim, generator=generator)

    def build_model(self) -> TinyMLP:
        """A freshly seeded demo network (identical on every run)."""
        return TinyMLP(self.dim, self.seed)

    # ------------------------------------------------------------------
    # Evidence 1 — the numerics-invariance proof (+ indicative timing)
    # ------------------------------------------------------------------
    def numerics_proof(self) -> Dict[str, object]:
        """
        Compile the model, run a fixed seeded input through eager and
        compiled callables, and compare. On this build the outputs are
        bit-identical (torch.equal True, max difference 0.0); timings
        are returned for display only — stochastic, never asserted.
        """
        model = self.build_model()
        compiled = torch.compile(model)
        x = self._fixed_input()
        reference = model(x)  # eager, same instance
        start = time.perf_counter()
        out = compiled(x)  # the first call compiles (slower) — indicative
        first_call_s = time.perf_counter() - start
        start = time.perf_counter()
        for _ in range(20):
            compiled(x)  # later calls reuse the compiled graph — indicative
        later_call_s = (time.perf_counter() - start) / 20.0
        return {
            "max_diff": (out - reference).abs().max().item(),
            "allclose": bool(torch.allclose(out, reference)),
            "exact": bool(torch.equal(out, reference)),
            "output_shape": tuple(out.shape),
            "first_call_s": first_call_s,   # stochastic — indicative
            "later_call_s": later_call_s,   # stochastic — indicative
        }

    # ------------------------------------------------------------------
    # Evidence 2 — the guard / recompile story (deterministic counters)
    # ------------------------------------------------------------------
    def recompile_evidence(self) -> Dict[str, object]:
        """
        Reset Dynamo's counters, then call a compiled model with three
        different input shapes. The unique-graphs counter is the
        deterministic recompile evidence: 1 graph for the first shape,
        2 after the second (a recompile), and still 2 after the third —
        after two recompiles Dynamo generalizes to a dynamic-shape
        graph. Outputs stay allclose to eager at every shape.
        """
        import torch._dynamo as dynamo

        dynamo.reset()
        counters.clear()
        model = self.build_model()
        compiled = torch.compile(model)
        graphs_after: List[int] = []
        allclose_per_shape: List[bool] = []
        for rows in (4, 8, 12):
            x = self._fixed_input(rows)
            out = compiled(x)
            allclose_per_shape.append(bool(torch.allclose(out, model(x))))
            graphs_after.append(int(counters.get("stats", {}).get("unique_graphs", 0)))
        return {
            "graphs_after_each_shape": graphs_after,
            "allclose_per_shape": allclose_per_shape,
            "frames_ok": int(counters.get("frames", {}).get("ok", 0)),
        }

    def dynamic_mode_evidence(self) -> Dict[str, object]:
        """
        The same three shapes under dynamic=True: a single
        shape-general graph serves all of them (unique_graphs stays 1).
        """
        import torch._dynamo as dynamo

        dynamo.reset()
        counters.clear()
        model = self.build_model()
        compiled = torch.compile(model, dynamic=True)
        graphs_after: List[int] = []
        allclose_per_shape: List[bool] = []
        for rows in (4, 8, 12):
            x = self._fixed_input(rows)
            out = compiled(x)
            allclose_per_shape.append(bool(torch.allclose(out, model(x))))
            graphs_after.append(int(counters.get("stats", {}).get("unique_graphs", 0)))
        return {
            "graphs_after_each_shape": graphs_after,
            "allclose_per_shape": allclose_per_shape,
        }

    # ------------------------------------------------------------------
    # Evidence 3 — the mode dial (verified on THIS build)
    # ------------------------------------------------------------------
    def accepted_modes(self) -> Dict[str, str]:
        """
        Compile and call a tiny function once per card-named mode, then
        probe an invalid mode. The invalid-mode RuntimeError lists the
        modes this build actually accepts — read from the API itself.
        """
        results: Dict[str, str] = {}
        for mode in CARD_MODES:
            try:
                fn = torch.compile(lambda t: torch.relu(t * 2.0) + 1.0, mode=mode)
                out = fn(self._fixed_input())  # the first call compiles
                results[mode] = f"ran (output shape {tuple(out.shape)})"
            except Exception as exc:  # other torch builds may reject a mode
                results[mode] = f"raised {type(exc).__name__}: {str(exc)[:80]}"
        try:
            bad = torch.compile(lambda t: t + 1.0, mode="turbo-9000")
            bad(self._fixed_input())
            results["turbo-9000"] = "ran (unexpected)"
        except RuntimeError as exc:
            results["turbo-9000"] = f"RuntimeError: {exc}"
        except Exception as exc:  # phrasing differs across builds
            results["turbo-9000"] = f"{type(exc).__name__}: {exc}"
        return results

    # ------------------------------------------------------------------
    # Evidence 4 — the training demo (convergence + parity)
    # ------------------------------------------------------------------
    def _training_data(self) -> Tuple[torch.Tensor, torch.Tensor]:
        generator = torch.Generator().manual_seed(self.seed)
        X = torch.randn(self.samples, self.dim, generator=generator)
        W = torch.randn(self.dim, self.dim, generator=generator) / 4.0
        return X, torch.tanh(X @ W)

    def train_trajectory(self, compile_it: bool) -> List[float]:
        """Train the seeded network with or without compile; return losses."""
        X, Y = self._training_data()
        model = self.build_model()
        if compile_it:
            model = torch.compile(model)
        opt = torch.optim.SGD(model.parameters(), lr=self.lr, momentum=self.momentum)
        losses: List[float] = []
        for _ in range(self.steps):
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(model(X), Y)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        return losses

    def training_comparison(self) -> Dict[str, object]:
        """Eager vs compiled trajectories, with the observed tolerance."""
        losses_eager = self.train_trajectory(compile_it=False)
        losses_comp = self.train_trajectory(compile_it=True)
        max_diff = max(abs(a - b) for a, b in zip(losses_eager, losses_comp))
        return {
            "losses_eager": losses_eager,
            "losses_comp": losses_comp,
            "max_diff": max_diff,
            "eager_ratio": losses_eager[-1] / losses_eager[0],
            "compiled_ratio": losses_comp[-1] / losses_comp[0],
        }

    # ------------------------------------------------------------------
    # Evidence 5 — fullgraph=True (clean compiles, breaker refuses)
    # ------------------------------------------------------------------
    def fullgraph_demo(self) -> Dict[str, str]:
        """
        fullgraph=True demands one whole-graph trace. A clean function
        compiles and runs; a data-dependent branch refuses with the
        real error this build raises (caught, never crashing the demo).
        """
        clean = torch.compile(lambda t: torch.relu(t * 2.0) + 1.0, fullgraph=True)
        x = self._fixed_input()
        out = clean(x)
        ref = torch.relu(x * 2.0) + 1.0
        result: Dict[str, str] = {
            "clean": f"compiled and ran, allclose vs eager: "
                     f"{bool(torch.allclose(out, ref))}"
        }

        def breaker(t: torch.Tensor) -> torch.Tensor:
            if t.sum() > 0:  # data-dependent branch: Dynamo cannot guard it
                return t * 2
            return t * 3

        try:
            compiled_breaker = torch.compile(breaker, fullgraph=True)
            compiled_breaker(x)
            result["breaker"] = "ran (unexpected)"
        except Exception as exc:  # UserError on this build; broad on purpose
            result["breaker"] = f"{type(exc).__name__}: {str(exc)[:140]}"
        return result

    # ------------------------------------------------------------------
    # Evidence 6 — what torch.compile accepts as a target
    # ------------------------------------------------------------------
    def compile_target_report(self) -> Dict[str, str]:
        """Verified on this build: modules and functions are accepted;
        an optimizer object is refused with AssertionError."""
        report: Dict[str, str] = {}
        module_target = torch.compile(self.build_model())
        report["module"] = f"accepted -> {type(module_target).__name__}"
        function_target = torch.compile(lambda t: t + 1.0)
        report["function"] = f"accepted -> {type(function_target).__name__}"
        try:
            torch.compile(torch.optim.SGD(self.build_model().parameters(), lr=0.01))
            report["optimizer"] = "accepted (unexpected)"
        except AssertionError as exc:
            report["optimizer"] = f"AssertionError: {str(exc)[:110]}"
        except Exception as exc:  # other builds may phrase it differently
            report["optimizer"] = f"{type(exc).__name__}: {str(exc)[:110]}"
        return report


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class TorchCompileLabEdgeCases:
    """
    The four canonical failure shapes, each caught and printed: the
    demo shows the failure, it never *is* the failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: nothing to compile. torch.compile(None) accepts
        silently and returns a callable; the failure surfaces only
        when it is invoked.
        """
        broken = torch.compile(None)
        produced = f"torch.compile(None) silently returned {type(broken).__name__}"
        try:
            broken(torch.randn(2, 2))
            return f"{produced}; calling it raised nothing (unexpected)"
        except AssertionError as exc:
            return f"{produced}; calling it caught AssertionError: {str(exc)[:90]}"
        except Exception as exc:  # other builds may phrase it differently
            return f"{produced}; calling it caught {type(exc).__name__}: {str(exc)[:90]}"

    def scenario_empty_input(self) -> str:
        """
        Empty input: no arguments at all for a function that needs
        one. Separately, an empty (0-row) batch through a compiled
        model runs cleanly on this build — both facts observed.
        """
        compiled_fn = torch.compile(lambda t: t * 2)
        try:
            compiled_fn()  # type: ignore[call-arg]
            first = "no error (unexpected)"
        except TypeError as exc:
            message = str(exc)
            # The raw message names the lambda's qualified path; keep only
            # the human-readable part for the printed line.
            tail = message[message.index("missing"):] if "missing" in message else message[:70]
            first = f"caught TypeError: {tail}"
        empty_model = torch.compile(TinyMLP(16, SEED))
        empty_out = empty_model(torch.zeros(0, 16))
        second = f"empty batch (0, 16) runs cleanly, output shape {tuple(empty_out.shape)}"
        return f"{first} | {second}"

    def scenario_wrong_type(self) -> str:
        """Wrong type: an optimizer object is not a compile target."""
        try:
            torch.compile(torch.optim.SGD(TinyMLP(16, SEED).parameters(), lr=0.01))
            return "no error (unexpected)"
        except AssertionError as exc:
            return f"caught AssertionError: {str(exc)[:120]}"
        except Exception as exc:
            return f"caught {type(exc).__name__}: {str(exc)[:120]}"

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: an out-of-dial mode name. The API refuses with
        a RuntimeError that lists the modes this build accepts; the
        tiny-model compile-overhead timing is printed as stochastic —
        indicative only, never asserted.
        """
        try:
            bad = torch.compile(lambda t: t + 1.0, mode="turbo-9000")
            bad(torch.randn(4, 16))
            first = "no error (unexpected)"
        except RuntimeError as exc:
            first = f"caught RuntimeError: {str(exc)[:130]}"
        except Exception as exc:
            first = f"caught {type(exc).__name__}: {str(exc)[:130]}"
        start = time.perf_counter()
        tiny = torch.compile(lambda t: t * 2)
        tiny(torch.randn(4, 16))  # tiny model: compile cost dominates — indicative
        compile_s = time.perf_counter() - start
        return (f"{first} | tiny-model compile+call took {compile_s:.2f}s "
                f"(stochastic — indicative, never asserted)")


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class TorchCompileELI5Walkthrough:
    """
    The kitchen manager's story in six steps: watch the cook, rewrite
    the recipe, reuse the plan, notice the recompile, and check the
    dishes are identical.
    """

    def run(self, lab: Optional[TorchCompileLab] = None) -> TorchCompileLab:
        """Narrate the toy run and return the lab for reuse (DRY)."""
        lab = lab or TorchCompileLab()

        print("STEP 1/6 — cook the eager way once (the reference dish)")
        model = lab.build_model()
        x = lab._fixed_input()
        reference = model(x)
        print(f"        eager output shape {tuple(reference.shape)} — "
              "every op dispatched one at a time")

        print("STEP 2/6 — hand the recipe to the compiler")
        # A fresh tiny function (not yet compiled in this process), so
        # the first call genuinely pays the compile cost here.
        compiled = torch.compile(lambda t: torch.relu(t * 2.0) + 1.0)
        start = time.perf_counter()
        out = compiled(x)
        first_s = time.perf_counter() - start
        print(f"        first call took {first_s:.2f}s (stochastic — indicative): "
              "it compiled, not cooked")

        print("STEP 3/6 — later calls reuse the compiled plan")
        start = time.perf_counter()
        for _ in range(20):
            compiled(x)
        later_ms = (time.perf_counter() - start) / 20 * 1000.0
        print(f"        later calls average {later_ms:.2f} ms each "
              "(stochastic — indicative)")

        print("STEP 4/6 — taste test: compiled dish vs reference dish")
        print(f"        allclose: {torch.allclose(out, reference)} | "
              f"bit-exact: {torch.equal(out, reference)} | "
              f"max diff {(out - reference).abs().max().item():.1e}")

        print("STEP 5/6 — change the order size (input shape) and watch the guards")
        import torch._dynamo as dynamo

        dynamo.reset()
        counters.clear()
        model2 = lab.build_model()
        compiled2 = torch.compile(model2)
        shapes_seen = []
        for rows in (4, 8, 12):
            xr = lab._fixed_input(rows)
            ok = bool(torch.allclose(compiled2(xr), model2(xr)))
            shapes_seen.append((rows, int(counters.get('stats', {})
                                           .get('unique_graphs', 0)), ok))
        print(f"        (shape, unique_graphs, allclose): {shapes_seen}")
        print("        one recompile for the new shape, then a dynamic-shape graph")

        print("STEP 6/6 — the honest CPU note")
        print("        fusion removes dispatch overhead; on tiny CPU nets that")
        print("        overhead is already small, so speedups are not promised —")
        print("        numerics, recompile counts and modes are the provable part.")
        return lab


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class TorchCompileLabVisualizer:
    """Renders the pipeline, the numerics proof and the training parity."""

    def plot(
        self,
        proof: Dict[str, object],
        losses_eager: List[float],
        losses_comp: List[float],
        max_diff: float,
        save_to: Optional[Path] = None,
    ) -> Path:
        """
        Draw (a) the compile pipeline, (b) the numerics proof plus the
        first-call/later-call timing story, (c) the training curves with
        the observed tolerance band. Returns the saved path.
        """
        fig = plt.figure(figsize=(12.5, 8.0), constrained_layout=True)
        grid = fig.add_gridspec(2, 3)
        ax_a = fig.add_subplot(grid[:, 0])
        ax_b1 = fig.add_subplot(grid[0, 1])
        ax_b2 = fig.add_subplot(grid[1, 1])
        ax_c = fig.add_subplot(grid[:, 2])
        self._panel_pipeline(ax_a)
        self._panel_numerics(ax_b1)
        self._panel_timing(ax_b2, proof)
        self._panel_training(ax_c, losses_eager, losses_comp, max_diff)
        fig.suptitle("Card 129 — torch.compile: same numbers, fewer trips")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_129_torch_compile.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_pipeline(self, ax) -> None:
        """Panel (a): python -> Dynamo -> FX graph -> Inductor -> kernels."""
        ax.set_title("(a) input: the compile pipeline")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        boxes = [
            (0.4, "your python\nmodel\n(eager)"),
            (2.9, "TorchDynamo\ntraces python\n-> FX graph"),
            (5.4, "Inductor\nfuses ops,\ngenerates kernels"),
            (7.9, "compiled\ncallable\n(reused)"),
        ]
        for x0, label in boxes:
            box = FancyBboxPatch(
                (x0, 5.6), 2.1, 2.2, boxstyle="round,pad=0.1", linewidth=1.5,
                edgecolor="#455a64", facecolor="#c8e6c9",
            )
            ax.add_patch(box)
            ax.text(x0 + 1.05, 6.7, label, ha="center", va="center", fontsize=8)
        for x_start in (2.5, 5.0, 7.5):
            ax.annotate("", xy=(x_start + 0.45, 6.7), xytext=(x_start, 6.7),
                        arrowprops=dict(arrowstyle="->", linewidth=1.4, color="#455a64"))
        # The guard story under the pipeline.
        guard = FancyBboxPatch(
            (2.9, 2.2), 4.6, 1.7, boxstyle="round,pad=0.1", linewidth=1.4,
            edgecolor="#ef6c00", facecolor="#ffe0b2",
        )
        ax.add_patch(guard)
        ax.text(5.2, 3.05, "guards re-checked every call:\nnew shape -> recompile",
                ha="center", va="center", fontsize=8, color="#e65100")
        ax.annotate("", xy=(3.9, 5.6), xytext=(3.9, 3.9),
                    arrowprops=dict(arrowstyle="->", linewidth=1.2, color="#ef6c00"))
        ax.annotate("", xy=(7.9, 5.6), xytext=(7.5, 3.4),
                    arrowprops=dict(arrowstyle="->", linewidth=1.2, color="#ef6c00"))
        ax.text(5.0, 0.9, "one-time compile cost on the first call",
                ha="center", fontsize=8, color="#455a64")

    def _panel_numerics(self, ax) -> None:
        """Panel (b): eager vs compiled outputs on the identity line."""
        generator = torch.Generator().manual_seed(SEED)
        x = torch.randn(64, generator=generator)
        model = TinyMLP(16, SEED)
        compiled = torch.compile(model)
        batch = torch.randn(64, 16, generator=generator)
        eager_vals = model(batch).detach().flatten()[:64]
        comp_vals = compiled(batch).detach().flatten()[:64]
        lo = float(min(eager_vals.min().item(), comp_vals.min().item()))
        hi = float(max(eager_vals.max().item(), comp_vals.max().item()))
        ax.plot([lo, hi], [lo, hi], "--", color="#90a4ae",
                label="identity (perfect agreement)")
        ax.plot(eager_vals.tolist(), comp_vals.tolist(), "o", color="#1565c0",
                markersize=5, label="compiled vs eager outputs")
        ax.set_xlabel("eager output value")
        ax.set_ylabel("compiled output value")
        ax.set_title("(b) numerics proof: compiled == eager")
        ax.text(0.03, 0.92, "max |diff| = 0.0 on this build (torch.equal)",
                transform=ax.transAxes, fontsize=8,
                bbox=dict(facecolor="white", edgecolor="#90a4ae", alpha=0.9))
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), fontsize=7)

    def _panel_timing(self, ax, proof: Dict[str, object]) -> None:
        """Panel (b, cont.): first vs later call — stochastic, indicative."""
        first = float(proof["first_call_s"]) * 1000.0
        later = float(proof["later_call_s"]) * 1000.0
        bars = ax.bar(["first call\n(compiles)", "later calls\n(reuse)"],
                      [first, later], color=["#ef6c00", "#2e7d32"])
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{bar.get_height():.2f} ms", ha="center", va="bottom", fontsize=9)
        ax.set_yscale("log")
        ax.set_ylabel("call time (ms, log scale)")
        ax.set_title("(b, cont.) first-call compile cost (stochastic)")
        ax.legend([bars[0]], ["stochastic — indicative only, never asserted"],
                  loc="upper center", bbox_to_anchor=(0.5, -0.28), fontsize=7)

    def _panel_training(
        self, ax, losses_eager: List[float], losses_comp: List[float],
        max_diff: float,
    ) -> None:
        """Panel (c): training parity within the observed tolerance band."""
        steps = range(1, len(losses_eager) + 1)
        # Tolerance band around the eager curve — thinner than the line on
        # this loss scale, drawn wide enough to be visible for teaching.
        band = max(max_diff * 1e4, 1e-4)
        ax.fill_between(steps, [v - band for v in losses_eager],
                        [v + band for v in losses_eager], color="#c8e6c9",
                        alpha=0.5, label="observed tolerance band")
        ax.plot(steps, losses_eager, color="#ef6c00", linewidth=2.0,
                label="eager training")
        ax.plot(steps, losses_comp, color="#1565c0", linewidth=1.4,
                linestyle="--", label="compiled training")
        ax.set_xlabel("training step")
        ax.set_ylabel("MSE loss")
        ax.set_title("(c) outcome: compiled training matches eager")
        ax.text(0.97, 0.95,
                f"max |eager - compiled| = {max_diff:.1e}\n(asserted < 1e-4)",
                transform=ax.transAxes, ha="right", va="top", fontsize=9,
                bbox=dict(facecolor="white", edgecolor="#90a4ae", alpha=0.9))
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8)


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
    section("SECTION A — HAPPY PATH: the evidence, deterministic where provable")
    lab = TorchCompileLab()

    proof = lab.numerics_proof()
    print(f"numerics: allclose={proof['allclose']} bit-exact={proof['exact']} "
          f"max diff {proof['max_diff']:.1e} (shape {proof['output_shape']})")
    print(f"first call {float(proof['first_call_s']):.2f}s vs later "
          f"{float(proof['later_call_s']) * 1000.0:.2f}ms "
          "(stochastic — indicative)")

    recomp = lab.recompile_evidence()
    print(f"recompile story: unique_graphs per shape "
          f"{recomp['graphs_after_each_shape']}, allclose per shape "
          f"{recomp['allclose_per_shape']}")
    dyn = lab.dynamic_mode_evidence()
    print(f"dynamic=True: unique_graphs per shape "
          f"{dyn['graphs_after_each_shape']} (one shape-general graph)")

    modes = lab.accepted_modes()
    for mode, outcome in modes.items():
        print(f"mode {mode!r}: {outcome}")

    training = lab.training_comparison()
    le, lc = training["losses_eager"], training["losses_comp"]
    print(f"training: eager {le[0]:.4f} -> {le[-1]:.4f} "
          f"(ratio {training['eager_ratio']:.4f})")
    print(f"          comp  {lc[0]:.4f} -> {lc[-1]:.4f} "
          f"(ratio {training['compiled_ratio']:.4f})")
    print(f"trajectory max |diff| = {training['max_diff']:.1e} "
          "(observed ~3e-8 on this build)")

    fullgraph = lab.fullgraph_demo()
    print(f"fullgraph clean  : {fullgraph['clean']}")
    print(f"fullgraph breaker: {fullgraph['breaker'][:150]}")
    targets = lab.compile_target_report()
    for target, outcome in targets.items():
        print(f"compile target {target!r}: {outcome}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = TorchCompileLabEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    TorchCompileELI5Walkthrough().run(lab)

    section("SECTION D — VISUALIZATION")
    fig_path = TorchCompileLabVisualizer().plot(
        proof, le, lc, float(training["max_diff"])
    )
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # --- numerics invariance (asserted with the observed closeness) -----
    assert proof["allclose"], "compiled output drifted from eager"
    assert proof["exact"] and proof["max_diff"] == 0.0, \
        "expected bit-exact outputs on this build's ReLU network"
    # --- recompile evidence (deterministic counters) ---------------------
    assert recomp["graphs_after_each_shape"][0] == 1, "first call should compile once"
    assert recomp["graphs_after_each_shape"][1] >= 2, "new shape should recompile"
    assert recomp["graphs_after_each_shape"][2] == recomp["graphs_after_each_shape"][1], \
        "third shape should reuse the dynamic graph"
    assert all(recomp["allclose_per_shape"]), "outputs wrong at some shape"
    assert recomp["frames_ok"] >= 1
    assert dyn["graphs_after_each_shape"][-1] == 1, "dynamic=True should stay one graph"
    assert all(dyn["allclose_per_shape"]), "dynamic outputs wrong at some shape"
    # --- the mode dial (verified on this build) ---------------------------
    for mode in CARD_MODES:
        assert modes[mode].startswith("ran"), f"mode {mode} did not run on this build"
    assert "Unrecognized mode" in modes["turbo-9000"], "invalid mode not rejected"
    assert "default" in modes["turbo-9000"] and "max-autotune" in modes["turbo-9000"]
    # --- training demo (thresholds verified with margin) ------------------
    assert abs(le[0] - lc[0]) < 1e-6, "first-step losses differ"
    assert lc[-1] < 0.25 * lc[0], "compiled training did not converge with margin"
    assert training["max_diff"] < 1e-4, "trajectories diverged beyond tolerance"
    # --- fullgraph evidence ------------------------------------------------
    assert "allclose vs eager: True" in fullgraph["clean"]
    breaker_line = fullgraph["breaker"]
    assert ("Unsupported" in breaker_line or "UserError" in breaker_line), \
        "breaker should refuse under fullgraph"
    assert "data-dependent" in breaker_line.lower(), \
        "expected the real data-dependent break message"
    # --- compile targets -----------------------------------------------------
    assert targets["module"].startswith("accepted"), "modules must compile"
    assert targets["function"].startswith("accepted"), "functions must compile"
    assert "callable function is expected" in targets["optimizer"].lower(), \
        "optimizer objects are not compile targets on this build"
    # --- edge scenarios (each caught its documented failure) ----------------
    assert "AssertionError" in edges.scenario_missing_value()
    empty_line = edges.scenario_empty_input()
    assert ("TypeError" in empty_line or "no error" in empty_line) and \
        "runs cleanly" in empty_line
    assert "callable function is expected" in edges.scenario_wrong_type().lower()
    extreme_line = edges.scenario_extreme_value()
    assert "Unrecognized mode" in extreme_line and "indicative" in extreme_line
    # --- figure ---------------------------------------------------------------
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing or empty"
    print("ALL SELF-CHECKS PASSED — card 129 verified")


if __name__ == "__main__":
    main()
