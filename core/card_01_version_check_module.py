"""
====================================================================
 Module Card 01 — Check PyTorch version & CUDA availability
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Before a family road trip, a sensible driver checks the engine and the
fuel: what kind of engine is this, and is the tank full? A PyTorch
program does exactly the same check before it starts working. The
version string is the engine's nameplate — it tells you which PyTorch
build you are driving. The CUDA availability check is the fuel gauge —
it tells you whether a fast GPU is attached and ready to be used. When
the tank is empty, a good program does not give up; it switches to the
slower CPU engine and keeps driving, and this module builds a small
inspector class that reads the nameplate, checks the gauge, prints a
full trip report, and picks the right engine automatically.

SECTION 2 — USE CASES

2.1 Bootstrapping a training script with automatic device selection

Every training script has to answer one question before it does anything
else: where should the math actually run? Answering it by hand is
surprisingly fragile. A script that hard-codes the string "cuda" works
perfectly on the GPU workstation where it was written, then crashes with
a RuntimeError the moment it lands on a laptop, a CI runner, or a
CPU-only server. A script that hard-codes "cpu" is even worse in a
different way: it runs everywhere, but silently ignores an expensive GPU
that somebody forgot to use, wasting hours of training time on every
run. The probe pattern replaces both mistakes with one cheap, explicit
check at startup. It reads torch.cuda.is_available() once, derives a
single device string, and every tensor, model, and optimizer in the rest
of the program is placed through that one value. Because PyTorch refuses
to mix tensors that live on different devices, deciding the device
first also prevents the single most common beginner error, the famous
"Expected all tensors to be on the same device" crash. The same check
unlocks the follow-up decisions automatically: whether mixed-precision
training is possible, whether the data loader should pin memory, and how
many data-loading workers make sense. This is why the technical card
lists device bootstrapping as its first use case scenario: it is the
front door through which every other PyTorch program walks. The check
itself costs five lines and runs in constant time, so there is no
excuse to skip it.

2.2 CI logs that record the runtime environment for reproducibility

A machine-learning experiment that cannot be recreated is closer to a
rumor than a result. Continuous-integration pipelines are the natural
place to capture the facts that make recreation possible, and the version
probe is the cheapest possible sensor to install there. A CI job that
prints torch.__version__, torch.version.cuda, and the CUDA device count
into its log produces an automatic receipt: anyone reading the log later
knows exactly which engine built the model, without trusting a comment
in the README that was last edited eight months ago. This matters
because PyTorch ships real behavioral changes between releases — default
dtypes, random-number generator behavior, and kernel implementations
have all shifted across major versions — so "works on my machine" often
translates to "mysteriously different accuracy on the CI machine".
Recording the environment also turns flaky test investigations from
archaeology into lookup: when a pipeline fails only on Thursday nights,
the first question is whether a base image quietly upgraded torch from
one minor version to another, and the answer is sitting in the job log.
Teams that archive these reports next to their model artifacts get a
second benefit: when an auditor or a customer asks which software stack
produced a particular prediction, the answer is a stored report rather
than a shrug. Finally, the probe runs in constant time and touches no
GPU state, so adding it to a pipeline costs milliseconds while buying
durable evidence for every future debugging session.

2.3 Conditional installation of GPU or CPU wheels in notebooks

Notebooks that set up their own environment are increasingly common in
workshops, classrooms, and onboarding guides, and they immediately hit a
packaging trap: the default PyTorch wheel on Linux drags in gigabytes of
NVIDIA libraries that a CPU-only laptop will never use, while the lean
CPU wheel completely disables a GPU machine. Downloading the wrong one
wastes either disk space and install time or the whole point of having
a GPU. A version-and-CUDA probe run before installation resolves the
choice programmatically: the notebook calls torch.cuda.is_available() if
torch is already present, or inspects the platform for GPU hints when it
is not, then selects the correct wheel from the right index URL for its
pip or conda command. The same branch can pick sensible builds for Apple
Silicon, where the MPS backend replaces CUDA entirely and a different
wheel applies. Instructors get the biggest win: a single shared notebook
now works unchanged for a classroom where half the students own gaming
laptops, a quarter own MacBooks, and the rest use cloud CPU instances,
because the notebook adapts its installation cell instead of asking
beginners to edit code they do not yet understand. The probe also
protects the reinstall path: environments drift, kernels get restarted,
and a conditional install cell that re-checks the environment on every
run avoids stacking conflicting builds on top of each other. One import
guarded by one boolean turns a fragile tutorial into something a
beginner can actually run on the first try.

2.4 Hardware audits before deploying a trained model to production

Deployment is where sloppy hardware assumptions become customer-visible
incidents. A model that trained comfortably on a research GPU with
twenty-four gigabytes of memory can fail loudly on a serving instance
with half of that, or fail quietly by paging tensors through system
memory until latency budgets explode. A pre-deployment probe turns those
surprises into a checklist: it records the torch version, confirms the
CUDA runtime the wheel was built against, counts the visible devices,
reads each device name, and reports the compute capability, which
decides whether modern fused kernels and mixed-precision code paths can
run at all. That report answers the practical capacity-planning
questions a platform team actually asks. Can this instance host two
replicas of the model, or only one? Is the batch size that won the
offline benchmark still legal on the smaller serving card? Is the cloud
instance billed at GPU rates while exposing zero devices because of a
missing driver — an error the probe catches in one second instead of
after a week of invoices? Audits also protect against the drift nobody
announces: a routine base-image refresh can swap the CUDA driver
version, silently invalidating the exact torch wheel the team pinned
months earlier. Recording the environment report as a deployment
artifact gives the on-call engineer a first diagnostic step that takes
seconds: compare the environment that passed the audit with the
environment that is now misbehaving, and the difference usually names
the culprit.

2.5 Diagnosing an available-but-broken CUDA configuration

The ugliest class of GPU problems is the one where every simple check
says everything is fine. The technical card calls this out honestly in
its cons list: torch.cuda.is_available() can return True even when the
stack is misconfigured, because the call only asks whether a
CUDA-capable driver answered, not whether the whole pipeline is actually
usable. The classic failure mode is a version mismatch: the PyTorch wheel
was built against one CUDA runtime, the machine has a different driver,
and the first real kernel launch dies with a cryptic error while the
availability probe still reports success. A version-aware probe gives the
debugger a second data point for exactly this moment: torch.version.cuda
states which CUDA runtime the wheel was compiled for, and comparing it
with the driver's reported version reveals the mismatch in seconds
instead of hours. Another silent trap is memory: the GPU is visible but
another process has already filled its memory, so allocations fail even
though the device counts as available. The probe's report — device
count, device name, and compute capability alongside the version
strings — lets a support engineer classify the failure from one output
instead of a long ping-pong of questions. Adding a tiny allocation smoke
test after the probe completes the picture: if the device can be seen but
a small tensor cannot be created on it, the report says the stack is
visible but not usable, which is the single most valuable phrase a
frustrated user can hand to an administrator.

2.6 Gating distributed training jobs on multi-GPU nodes

Distributed training multiplies every device assumption by the number of
processes. A multi-GPU node launches one worker process per accelerator,
and each worker must bind to exactly one device, traditionally through
the pattern cuda:local_rank where local_rank is the process's position
within the node. A version probe that reports torch.cuda.device_count()
gives the launcher the ground truth it needs: the job should refuse to
start four workers on a machine that exposes two devices, rather than
letting all four processes pile onto the same GPU and quietly training
at a quarter of the expected speed. The same count drives the sanity
check in the other direction: a node that bills for eight GPUs but
reports zero visible devices usually means the container is missing the
device plugin, the driver, or the environment variables that expose the
hardware, and catching that before the scheduler allocates a full
training window saves both money and a debugging session. The version
string matters here too, because process groups created with
torch.distributed behave differently across torch releases, and mixing
versions across the nodes of one job produces some of the most confusing
errors in the ecosystem. A startup gate that prints the probe report on
every rank turns the classic "why is the loss NaN only on node three"
investigation into a simple file comparison between two text reports.
The probe itself is constant-time and touches no collective
communication, so adding it to the bootstrap of every worker costs
nothing measurable.

2.7 Deciding eligibility for mixed-precision training

Mixed-precision training is one of the largest free speedups in modern
deep learning: it stores activations in 16-bit floating point while
keeping a 32-bit master copy of the weights, roughly halving memory
traffic and often doubling throughput on tensor-core GPUs. But the
speedup is conditional on hardware, and the conditions live exactly in
the metadata this probe exposes. Tensor cores require a compute
capability of at least 7.0, the Volta generation; the more robust
bfloat16 format, which avoids most overflow headaches, requires 8.0, the
Ampere generation; and on CPU-only hosts autocast either does nothing
useful or errors out depending on the operation. A training script that
asks the probe for the compute capability before enabling autocast gets
the right answer per machine instead of a one-size-fits-all guess that
crashes on old hardware or leaves modern hardware underused. The same
gate informs the memory story: a card with tensor cores but limited
memory might still prefer full 32-bit arithmetic when the model is
small and the batches are tiny, because the casting overhead outweighs
the bandwidth savings. There is a reproducibility angle as well:
reduction order in 16-bit accumulation differs from 32-bit, so runs
change numerically when autocast flips on, and experiment trackers
should record the precision decision next to the random seed. Wrapping
the whole decision in one probe call means the training loop reads a
single boolean, and the hardware audit that justified it lives in a
saved report attached to the experiment log.

2.8 Reproducibility checklists for research code releases

When a paper releases code, the first thing every reader tries is
running it, and the first thing that breaks is almost never the science
— it is the environment. Reviewers, replicators, and downstream
engineers arrive with whatever hardware they have, and the difference
between the authors' data-center GPU and a reader's laptop is exactly
the gap a version probe documents. A released script that prints its
environment report on startup — torch version, CUDA runtime version,
device count, device names, compute capability — performs two jobs at
once. First, it is an honest disclaimer: if the paper's numbers depend
on a top-end GPU and the reader owns a gaming card, the report sets
expectations before the first epoch finishes instead of after a week of
training produces different numbers. Second, it is a debugging
instrument: when an issue tracker fills with reports that the loss
diverges, the first triage question becomes a request to paste the
environment report, and answers arrive in a consistent format instead
of free text that must be re-asked five times. Community reproducibility
checklists for machine learning ask authors to state the exact software
stack; embedding the probe in the code makes the statement
self-verifying rather than aspirational. The cost is negligible —
constant-time introspection with no data dependency — which is why this
pattern appears in nearly every well-maintained reference
implementation, usually as the first function the main script calls.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); PyTorch >= 2.0 (validated on
  2.15.0+cpu). The technical card is the source of truth and mandates
  PyTorch, so torch is used in addition to the usual NumPy/Matplotlib
  baseline.
- The demonstration must behave identically on CPU-only hosts (this
  sandbox reports torch.cuda.is_available() == False) and on CUDA hosts;
  no expected outcome below assumes a GPU is present.
- On CPU-only builds torch.version.cuda is None. That is a documented
  missing value, reported explicitly, never an error.
- The MPS backend object exists in modern torch builds but reports
  unavailable on Linux hosts; the probe records that fact instead of
  crashing.
- The environment is headless: matplotlib uses the non-interactive Agg
  backend, so figures are saved to files and never displayed.
- No network access and no external datasets are used; the module runs
  fully offline.
- Output literals (version strings, GPU names) vary by machine, so
  expected outcomes state patterns and invariants: exact values where
  deterministic, tolerance notes where machine-dependent.
- Scope is limited to environment introspection as defined by the card;
  training correctness is out of scope, and the timing shown is
  indicative only.

SECTION 4 — SOURCE DATASETS

- This card requires no dataset: its input_dataset field states "No data
  input; relies on the installed PyTorch package and the host's CUDA
  driver/toolkit". The data of interest is runtime environment metadata.
- The only synthetic values are (a) the fixed SEED = 42 used to build the
  illustrative matrix behind the timing panel and (b) the toy environment
  facts narrated in the ELI5 walkthrough. Both are self-generated (CC0 —
  no license restrictions), fully specified by the code in this file, and
  reproducible on every run.
- No external dataset name, URL, or license is claimed, because none is
  used; inventing one would violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself (every scenario in the card
  is a torch API call); this is the only addition to the prompt's usual
  NumPy/pandas/scikit-learn/Matplotlib baseline.
- matplotlib >= 3.5 (figure in Section D).
- Standard library only, otherwise: json, re, sys, time, dataclasses,
  pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the device decision exists exactly once, in select_device(); every
  demo path calls it, and report() is the single source for every printed
  fact.
- Dataclasses: EnvironmentProbe and DeviceCandidate are dataclass types,
  so they stay trivially instantiable, inspectable, and comparable.
- Single responsibility: probing (Section A), demonstrating failure modes
  (Section B), teaching (Section C), and plotting (Section D) never mix
  in one method.
- Fail fast with actionable messages: the constructor validates inputs;
  device queries translate cryptic library errors into messages that name
  the visible device count.
- Reproducibility: SEED = 42 fixes the only random input; wall-clock
  timings are stochastic and are therefore printed as indicative and
  never asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): a JSON-formatted report prints. On this
  CPU-only sandbox it shows cuda_available = False, cuda_runtime as the
  string "None (CPU-only build)", cuda_device_count = 0, and a
  torch_version matching <major>.<minor>.<patch> optionally followed by
  "+cpu". select_device() returns "cpu" here and returns "cuda" on any
  host where CUDA is available.
- Edge case 1, missing value: torch.version.cuda is None on CPU builds;
  the report renders it as "None (CPU-only build)" instead of crashing.
- Edge case 2, empty input: constructing EnvironmentProbe(candidates=[])
  raises ValueError("at least one device candidate is required"); the
  demo catches and prints it.
- Edge case 3, wrong type: constructing EnvironmentProbe with
  probe_device_index="0" raises TypeError naming the expected type; the
  demo catches and prints it.
- Edge case 4, extreme value: requesting CUDA device ordinal 99 when
  zero devices are visible raises RuntimeError containing "invalid
  device ordinal"; the demo catches and prints it.
- ELI5 walkthrough: five "STEP k/5" lines narrate the trip inspection
  and end with the chosen engine.
- Figure: figures/fig_card_01_version_check.png exists, non-blank, with
  three titled panels — (a) input facts, (b) the fallback cascade,
  (c) the engine choice plus an indicative matmul timing.
- Self-checks: main() ends with assertions covering every deterministic
  invariant above; a clean exit certifies they all passed. Timing values
  are stochastic and are never asserted.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — JSON environment report: extend EnvironmentProbe with a
to_dict() method that is JSON-serializable, and write it to
environment_report.json with sorted keys. Hint: json.dumps(...,
sort_keys=True, indent=2) chokes on tuples and custom objects — convert
them first.

Exercise 2 — Compute-capability gate: implement
require_compute_capability(min_major, min_minor) that returns the
detected capability tuple, or raises RuntimeError when CUDA is absent or
the GPU is older than requested. Hint: torch.cuda.get_device_capability
and guard the call with torch.cuda.is_available().

Exercise 3 — Cross-device speed probe: time a small matrix
multiplication on every available device and add the timings to the
module's outcome figure. Hint: time.perf_counter around the loop; on
CUDA call torch.cuda.synchronize() before stopping the clock; timings
are stochastic, so print them but never assert them.

SECTION 9 — HOW TO RUN

    python card_01_version_check_module.py

Saves figure figures/fig_card_01_version_check.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and GPU
hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import json
import re
import sys
import time
from dataclasses import dataclass, field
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

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed random seed: the demo matrix is identical on every run
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# Device names the fallback cascade understands. Adding a new backend
# means adding one entry here and one probe method — nothing else.
_KNOWN_DEVICES: Tuple[str, ...] = ("cuda", "mps", "cpu")


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass(frozen=True)
class DeviceCandidate:
    """
    One device the fallback cascade is allowed to choose.

    Attributes
    ----------
    name : str
        Device key understood by :meth:`EnvironmentProbe.select_device`;
        must be one of ``cuda``, ``mps`` or ``cpu``.
    description : str
        Human-readable label printed in reports and figures.
    """

    name: str
    description: str


@dataclass
class EnvironmentProbe:
    """
    The "trip inspector": reads the PyTorch nameplate, checks the CUDA
    fuel gauge, and picks the engine to drive.

    This is the happy-path core of the card. Everything the card's
    benchmark-metrics list names — version string, CUDA availability,
    device count, device name, compute capability — is answered by one
    method of this class, exactly once (DRY).

    Attributes
    ----------
    probe_device_index : int
        Which CUDA ordinal to inspect when several GPUs are visible.
    candidates : list of DeviceCandidate
        Ordered fallback list; the first available candidate wins.
    """

    probe_device_index: int = 0
    candidates: List[DeviceCandidate] = field(default_factory=lambda: [
        DeviceCandidate("cuda", "NVIDIA GPU via the CUDA runtime"),
        DeviceCandidate("mps", "Apple-Silicon GPU via the Metal backend"),
        DeviceCandidate("cpu", "host CPU (always available)"),
    ])

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast with actionable messages."""
        # bool is a subclass of int in Python, so exclude it explicitly:
        # probe_device_index=True is a bug, not an index.
        if isinstance(self.probe_device_index, bool) or not isinstance(
            self.probe_device_index, int
        ):
            raise TypeError(
                "probe_device_index must be int, got "
                f"{type(self.probe_device_index).__name__}"
            )
        if self.probe_device_index < 0:
            raise ValueError(
                f"probe_device_index must be >= 0, got {self.probe_device_index}"
            )
        if not self.candidates:
            raise ValueError("at least one device candidate is required, got an empty list")
        for cand in self.candidates:
            if not isinstance(cand, DeviceCandidate):
                raise TypeError(
                    "candidates must contain DeviceCandidate objects, got "
                    f"{type(cand).__name__}"
                )
            if cand.name not in _KNOWN_DEVICES:
                raise ValueError(
                    f"unknown device name {cand.name!r}; expected one of {_KNOWN_DEVICES}"
                )

    # ------------------------------------------------------------------
    # Individual facts (each answers exactly one card metric)
    # ------------------------------------------------------------------
    def torch_version(self) -> str:
        """Installed PyTorch version string, e.g. ``2.15.0+cpu``."""
        return torch.__version__

    def cuda_available(self) -> bool:
        """True when a CUDA-capable driver answered — the card's fuel gauge."""
        return torch.cuda.is_available()

    def cuda_runtime_version(self) -> Optional[str]:
        """
        CUDA runtime version this torch wheel was built against.

        Returns None on CPU-only wheels — the canonical *missing value*
        of this card, handled explicitly rather than crashed on.
        """
        return torch.version.cuda

    def device_count(self) -> int:
        """Number of visible CUDA devices (0 on CPU-only hosts)."""
        return torch.cuda.device_count()

    def mps_available(self) -> bool:
        """True when the Apple-Silicon Metal backend is usable (False on Linux/CI)."""
        backend = getattr(torch.backends, "mps", None)
        # Very old torch builds lack the attribute entirely, hence getattr.
        return bool(backend is not None and backend.is_available())

    def device_name(self, index: Optional[int] = None) -> str:
        """
        Name of CUDA device ``index`` (defaults to the probe's own index).

        Parameters
        ----------
        index : int or None
            CUDA ordinal to name; ``None`` means ``probe_device_index``.

        Returns
        -------
        str
            Marketing name of the GPU, e.g. ``"NVIDIA A100-SXM4-40GB"``.

        Raises
        ------
        RuntimeError
            If the ordinal is out of range. The message names the number
            of visible devices, because torch's raw message on hosts
            without any GPU is famously easy to misread.
        """
        idx = self.probe_device_index if index is None else index
        visible = self.device_count()
        if idx >= visible:
            raise RuntimeError(
                f"invalid device ordinal {idx}: only {visible} CUDA device(s) visible"
            )
        return torch.cuda.get_device_name(idx)

    def compute_capability(self) -> Optional[Tuple[int, int]]:
        """
        ``(major, minor)`` compute capability of the probed GPU.

        Returns None when CUDA is absent, so callers never need to wrap
        this call in try/except on CPU-only hosts.
        """
        if not self.cuda_available():
            return None
        return tuple(torch.cuda.get_device_capability(self.probe_device_index))

    # ------------------------------------------------------------------
    # Derived decisions
    # ------------------------------------------------------------------
    def report(self) -> Dict[str, object]:
        """
        One JSON-friendly snapshot of every fact this card names.

        GPU-dependent entries are collected defensively: on a CPU-only
        host the GPU name is recorded as None instead of letting an
        exception escape, because a report that crashes is useless.
        """
        gpu_name: Optional[str] = None
        if self.cuda_available():
            try:
                gpu_name = self.device_name()
            except RuntimeError:
                gpu_name = None  # visible but unnameable: record, do not crash
        return {
            "torch_version": self.torch_version(),
            "python_version": sys.version.split()[0],
            "cuda_available": self.cuda_available(),
            "cuda_runtime": self.cuda_runtime_version() or "None (CPU-only build)",
            "cuda_device_count": self.device_count(),
            "gpu_name": gpu_name,
            "compute_capability": self.compute_capability(),
            "mps_available": self.mps_available(),
        }

    def select_device(self) -> str:
        """
        Pick the first available candidate, in list order.

        This is the single decision point (DRY): every other part of the
        program asks this method instead of re-implementing the cascade.
        """
        availability = {
            "cuda": self.cuda_available(),
            "mps": self.mps_available(),
            "cpu": True,  # the host CPU is always a legal engine
        }
        for candidate in self.candidates:
            if availability[candidate.name]:
                return candidate.name
        return "cpu"  # safety net; unreachable with the default list


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class EnvironmentProbeEdgeCases:
    """
    Demonstrates the four canonical failure shapes named in the module
    brief — missing value, empty input, wrong type, extreme value.

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: ``torch.version.cuda`` is None on CPU-only wheels.

        The report translates the missing value into an explicit string
        instead of printing a bare ``None`` a beginner would misread.
        """
        runtime = EnvironmentProbe().cuda_runtime_version()
        if runtime is None:
            return ("torch.version.cuda = None -> report renders it as "
                    "'None (CPU-only build)' instead of failing")
        return f"torch.version.cuda = {runtime} (GPU wheel)"

    def scenario_empty_input(self) -> str:
        """Empty input: an environment with zero fallback candidates is unusable."""
        try:
            EnvironmentProbe(candidates=[])  # type: ignore[arg-type]
        except ValueError as exc:
            return f"caught ValueError: {exc}"
        return "no error (unexpected)"  # pragma: no cover — unreachable by design

    def scenario_wrong_type(self) -> str:
        """Wrong type: a device index passed as a string is rejected early."""
        try:
            EnvironmentProbe(probe_device_index="0")  # type: ignore[arg-type]
        except TypeError as exc:
            return f"caught TypeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: CUDA ordinal 99 on a host with zero visible GPUs.

        The probe raises a RuntimeError whose message names the visible
        count, translating torch's driver-level error into something a
        beginner can act on.
        """
        try:
            EnvironmentProbe().device_name(99)
        except RuntimeError as exc:
            return f"caught RuntimeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class EnvironmentProbeELI5Walkthrough:
    """
    Narrates the inspection in five steps, in plain language, as if
    speaking to a five-year-old, using the garage metaphor from the
    module docstring.
    """

    def run(self) -> EnvironmentProbe:
        """
        Walk through the five inspection steps and return the probe.

        Returning the probe lets the caller reuse the same object
        instead of constructing a second one (DRY).
        """
        probe = EnvironmentProbe()

        print("STEP 1/5 — read the engine's nameplate (the version string)")
        print(f"        the nameplate says: torch {probe.torch_version()}")

        print("STEP 2/5 — look at the fuel gauge (is a fast GPU attached?)")
        gauge = "FULL — a CUDA GPU is attached" if probe.cuda_available() \
            else "EMPTY — no usable CUDA GPU here"
        print(f"        the gauge reads: {gauge}")

        print("STEP 3/5 — peek into the other garage bay (the MPS bay)")
        mps = "open" if probe.mps_available() else "locked on this machine"
        print(f"        the MPS bay is: {mps}")

        print("STEP 4/5 — count the engines that can actually start")
        print(f"        engines ready: {probe.device_count()} CUDA + 1 CPU")

        print("STEP 5/5 — pick the best engine that starts")
        print(f"        today we drive the '{probe.select_device()}' engine")
        return probe


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

def _indicative_matmul_ms(device: str, n: int = 128, repeats: int = 20) -> float:
    """
    Median wall-clock time of a small matmul on ``device``, in ms.

    Why the median: a single run is dominated by first-call overhead and
    scheduler noise; the median over repeats is a far more stable
    teaching number. Timings are stochastic -> displayed, never asserted.

    Parameters
    ----------
    device : str
        ``"cpu"`` or ``"cuda"``.
    n : int
        Side length of the square demo matrix.
    repeats : int
        Number of timed runs; the median of these is returned.
    """
    generator = torch.Generator(device="cpu").manual_seed(SEED)  # same input every run
    matrix = torch.rand((n, n), generator=generator).to(device)
    times_ms: List[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        _ = matrix @ matrix
        if device.startswith("cuda"):
            torch.cuda.synchronize()  # CUDA kernels are async: wait before stopping the clock
        times_ms.append((time.perf_counter() - start) * 1000.0)
    times_ms.sort()
    return times_ms[len(times_ms) // 2]


class EnvironmentProbeVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, probe: EnvironmentProbe, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) input facts, (b) the fallback cascade, (c) the outcome.

        Returns the saved path so ``main()`` can assert the file exists.
        """
        fig, axes = plt.subplots(
            1, 3, figsize=(12.5, 4.2), constrained_layout=True
        )
        self._panel_input(axes[0], probe)
        self._panel_process(axes[1], probe)
        self._panel_outcome(axes[2], probe)
        fig.suptitle("Card 01 — PyTorch version & CUDA availability")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_01_version_check.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax, probe: EnvironmentProbe) -> None:
        """Panel (a): the raw environment facts, green = True, red = False."""
        facts = [
            ("cuda_available", probe.cuda_available()),
            ("mps_available", probe.mps_available()),
            ("cuda_runtime known", probe.cuda_runtime_version() is not None),
            ("cuda_device_count > 0", probe.device_count() > 0),
        ]
        grid = [[1.0 if value else 0.0] for _, value in facts]
        ax.imshow(grid, cmap="RdYlGn", vmin=0.0, vmax=1.0, aspect="auto")
        ax.set_xticks([0])
        ax.set_xticklabels(["value"])
        ax.set_yticks(range(len(facts)))
        ax.set_yticklabels([name for name, _ in facts])
        for row, (_, value) in enumerate(facts):
            ax.text(0, row, str(value), ha="center", va="center",
                    fontsize=11, fontweight="bold")
        ax.set_title("(a) input: environment facts")

    def _panel_process(self, ax, probe: EnvironmentProbe) -> None:
        """Panel (b): the fallback cascade cuda -> mps -> cpu as a flow diagram."""
        ax.set_title("(b) processing: fallback cascade")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.axis("off")
        availability = {
            "cuda": probe.cuda_available(),
            "mps": probe.mps_available(),
            "cpu": True,
        }
        chosen = probe.select_device()
        boxes = [
            (1.0, "cuda\navailable?"),
            (4.2, "mps\navailable?"),
            (7.4, "use cpu"),
        ]
        for x_center, label in boxes:
            name = label.split("\n")[0]
            ok = availability.get(name, True)
            # The chosen engine is highlighted; dead ends are greyed out.
            is_chosen = name == chosen or name == "use cpu" and chosen == "cpu"
            face = "#c8e6c9" if is_chosen else ("#f0f0f0" if not ok else "#c8e6c9")
            box = FancyBboxPatch(
                (x_center, 2.4), 2.0, 1.6,
                boxstyle="round,pad=0.1", linewidth=1.6,
                edgecolor="#2e7d32" if is_chosen else "#9e9e9e",
                facecolor=face,
            )
            ax.add_patch(box)
            ax.text(x_center + 1.0, 3.2, label, ha="center", va="center", fontsize=9)
            mark = "OK" if ok else "X"
            ax.text(x_center + 1.0, 1.9, mark, ha="center", va="center", fontsize=10,
                    color="#2e7d32" if ok else "#c62828", fontweight="bold")
        for x_start in (3.0, 6.2):  # arrows between the three boxes
            ax.annotate(
                "", xy=(x_start + 1.2, 3.2), xytext=(x_start, 3.2),
                arrowprops=dict(arrowstyle="->", linewidth=1.4, color="#455a64"),
            )
        ax.text(5.0, 5.2, f"chosen engine: '{chosen}'", ha="center",
                fontsize=11, fontweight="bold")

    def _panel_outcome(self, ax, probe: EnvironmentProbe) -> None:
        """Panel (c): the chosen device plus an indicative matmul timing."""
        chosen = probe.select_device()
        devices = ["cpu"] + (["cuda"] if probe.cuda_available() else [])
        timings = {device: _indicative_matmul_ms(device) for device in devices}
        colors = ["#1f77b4" if d != chosen else "#2e7d32" for d in devices]
        bars = ax.bar(range(len(devices)), [timings[d] for d in devices], color=colors)
        for bar, device in zip(bars, devices):
            ax.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{timings[device]:.2f} ms", ha="center", va="bottom", fontsize=9,
            )
        ax.set_xticks(range(len(devices)))
        ax.set_xticklabels(devices)
        ax.set_ylabel("median matmul time (ms, indicative)")
        ax.set_title("(c) outcome: engine choice + indicative speed")
        ax.text(
            0.02, 0.95, f"selected device: '{chosen}'",
            transform=ax.transAxes, va="top", fontsize=10, fontweight="bold",
        )
        # Legend kept outside the plot area so bars are never covered.
        ax.legend(
            [bars[0]], ["timings are stochastic — indicative only"],
            loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8,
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
    section("SECTION A — HAPPY PATH: probe the environment")
    probe = EnvironmentProbe()
    print(json.dumps(probe.report(), indent=2, default=str))
    print(f"selected device: {probe.select_device()}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = EnvironmentProbeEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = EnvironmentProbeELI5Walkthrough().run()
    assert walked is probe or walked.torch_version() == probe.torch_version()

    section("SECTION D — VISUALIZATION")
    fig_path = EnvironmentProbeVisualizer().plot(probe)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only — timings are stochastic by nature.
    assert re.match(r"^\d+\.\d+(\.\d+)?", probe.torch_version()), "bad version string"
    assert probe.select_device() in _KNOWN_DEVICES, "unknown device selected"
    if not probe.cuda_available():  # this sandbox branch
        assert probe.select_device() != "cuda", "cuda selected without a GPU"
        assert probe.compute_capability() is None, "capability without CUDA"
    report = probe.report()
    assert report["cuda_device_count"] == probe.device_count()
    assert report["gpu_name"] is None or probe.cuda_available()
    assert edges.scenario_empty_input().startswith("caught ValueError"), "empty-input guard failed"
    assert edges.scenario_wrong_type().startswith("caught TypeError"), "wrong-type guard failed"
    assert "invalid device ordinal" in edges.scenario_extreme_value(), "extreme-value guard failed"
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing or empty"
    print("ALL SELF-CHECKS PASSED — card 01 verified")


if __name__ == "__main__":
    main()
