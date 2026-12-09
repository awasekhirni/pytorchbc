"""
====================================================================
 Module Card 37 — Setting random seeds for reproducibility
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Imagine a board game where every dice roll comes from a special
shuffling machine. If you write down the machine's exact starting
position — the seed — anyone can set their machine the same way and
replay your entire game, roll for roll. PyTorch's random numbers work
exactly like that: torch.manual_seed(42) sets the starting position,
and every rand, randn, and randint then pulls the next number from one
fixed sequence. Each draw moves the machine forward one step, so two
draws in a row are different, but reseeding rewinds the machine and
replays the sequence. This module builds a small manager that seeds
the machine, replays sequences, proves the replay, and shows the two
honest limits: private torch.Generator streams do not disturb the
shared machine, and the replay guarantee is scoped to the same torch
version and build.

SECTION 2 — USE CASES

2.1 Reproducible training runs for ablations

An ablation study answers one narrow question: does changing a single
ingredient move the final metric? The answer is only trustworthy when
everything except that ingredient is held fixed, and the random number
stream is one of those ingredients. Weight initialization, shuffled
batch order, dropout masks, and data augmentation all consume random
numbers, so two unseeded runs of the same configuration can differ
from each other more than either differs from the ablation being
tested — the experiment then measures noise instead of the change.
The fix is the card's set_seed pattern: call torch.manual_seed(42) at
the very top of the script, follow it with torch.cuda.manual_seed_all
(42) so every visible GPU stream matches, and seed Python's random
and NumPy too, because loaders and augmentation libraries often draw
from those streams instead of torch. Placed once, before any model or
data code runs, those calls pin the starting state of every generator
the training loop will touch, and rerunning the script replays the
same initialization, the same shuffling, and the same dropout masks
element by element. The module's SeedManager.run_twice() demonstrates
exactly this on a small three-operation pipeline and asserts that both
runs produce identical tensors, giving a beginner a template they can
copy into a real training script and check with one call.

2.2 Deterministic unit tests of stochastic code

A test suite that asserts on the output of random code needs the
randomness pinned, or it fails on Tuesdays and passes on Fridays. The
standard pattern is a pytest fixture that calls torch.manual_seed(SEED)
before each test, so every test starts from the same known state
regardless of which tests ran before it. With the seed fixed,
assertions can be exact: torch.equal(a, b) rather than a fuzzy
allclose, which makes regressions loud and specific instead of
approximately right. One subtle trap deserves a warning here: the
global pseudo-random stream advances with every draw, so a test that
consumes three draws leaves the stream in a different state than a
test that consumes one. Seeding per test rather than per session
removes that coupling entirely, and torch.Generator objects remove it
even further by giving each test a private stream that cannot be
disturbed by library code drawing from the global stream. The
exercise set in this module builds both muscles: the reproducibility
harness reseeds between two runs of a three-operation pipeline, and
the generator sandbox proves that drawing from a private generator
leaves the global stream's next value untouched. Both properties are
asserted with torch.equal, so the exercise solutions are themselves
examples of deterministic tests of stochastic code.

2.3 Sharing a notebook whose random outputs must match

Teaching notebooks, blog posts, and internal tutorials all make an
implicit promise: if the reader runs the cells in order, they will
see the same numbers the author saw. Without a seed, that promise is
broken within the first random call — the reader's first torch.randn
lands on a completely different state than the author's did, and
every downstream table and figure silently disagrees with the prose.
Seeding the first cell with torch.manual_seed(42) restores the
promise for a fresh run-all, because the entire notebook replays the
same sequence of draws the author executed. The key word is fresh:
kernels restart, cells get re-executed out of order, and a reader who
re-runs a middle cell without reseeding sees different numbers than
the author did at that point, because the stream had already
advanced. Honest documentation for any shared notebook therefore
says run all cells from the top, and this module's divergence
exercise demonstrates exactly why: two consecutive randn calls
without reseeding are different tensors by construction, while
reseeding makes the second call replay the first. There is also a
version caveat that responsible notebooks state openly: the random
streams are a property of the torch build, so numbers match across
machines running the same version and may drift across major
versions — pin the version in the notebook's install cell.

2.4 Generator-scoped streams that leave the global stream alone

torch.Generator is a private, self-contained random number stream:
seeding it, drawing from it, and exhausting it changes nothing about
the global stream that torch.randn uses by default. That isolation is
exactly what larger projects need. A data-augmentation module can own
a generator seeded once at construction, a dropout research harness
can own another, and a synthetic-data factory can own a third, and
none of them can accidentally consume numbers that the training loop
was depending on for its shuffling order. Two generators seeded with
the same value produce identical draws — the module asserts this —
which makes generator-based streams reproducible in exactly the same
way as the global one, but without the risk that unrelated code
shifts them. The isolation is worth verifying rather than assuming,
and the module's SeedManager verifies it empirically: it fixes the
global stream, draws from a private generator, and then shows that
the global stream's next value is bit-for-bit what it would have been
had the generator never been touched. Beginners should note the small
API detail that generator draws pass the stream explicitly, as in
torch.randn(4, generator=g), which is also why generator-scoped
randomness composes so safely with code that was never written with
generators in mind: functions that do not receive the generator
simply cannot touch it.

2.5 Seeding DataLoader workers reproducibly

Multi-process data loading adds a reproducibility hazard that the
single-process seeding pattern does not cover. When a DataLoader
spawns workers, each worker process inherits a different random
state, so without intervention the shuffling, augmentation, and any
random transforms performed inside the workers vary from run to run
even when the parent script called torch.manual_seed(42). The card's
implementation note gives the standard fix: a worker_init_fn that
reseeds each worker deterministically from its worker id, for example
torch.manual_seed(base_seed + worker_id), so worker 0 always starts
from base_seed and worker 1 from base_seed plus one, on every run.
The same idea extends to NumPy and Python's random inside the
workers, because augmentation libraries frequently draw from those
streams instead of torch's. Two consequences follow. First, the
effective seed space becomes base_seed plus the number of workers, so
changing the worker count changes the data order — a documented,
expected difference rather than a mystery. Second, seeding workers
this way keeps runs comparable across machines with different CPU
counts only if the worker count itself is pinned, which is why
serious reproducibility configurations also fix num_workers. This
module covers the foundation those workers build on: what a seed is,
how a stream advances draw by draw, and how reseeding replays a
sequence — the exact machinery worker_init_fn exploits.

2.6 Checkpointing RNG state for resumable training

Long training runs get interrupted: preempted clusters, autoscaling
limits, and plain crashes. Resuming a run so that it continues
identically to an uninterrupted run requires saving more than model
weights and optimizer state — it requires the random number generator
state, or the epochs after the resume draw different numbers than
they would otherwise have drawn. torch.get_rng_state() returns an
opaque byte tensor capturing the entire current state of the CPU
generator, and torch.set_rng_state() restores it; the card lists
this pair among its pros precisely because they make resumable runs
possible. The verified behavior, demonstrated in this module, is
that restoring a snapshot state and drawing again replays the exact
values first drawn after the snapshot was taken — the state tensor is
the whole story, and the original seed is not even needed anymore. A
complete resume recipe therefore saves the model, the optimizer, and
get_rng_state() together, and on CUDA hosts adds each generator
state that torch.cuda.get_rng_state(device) exposes. One
beginner-sized warning belongs here: the state snapshot is only
meaningful for the same generator it came from and, like the seed
itself, is a property of the torch build — a checkpoint resumed under
a different version may not replay identical numbers, which the
module's assumptions section states as a documented limitation rather
than pretending otherwise.

2.7 The honest limits: cross-version and cross-device reproducibility

A seed promises that the same code, on the same torch build, produces
the same numbers — and that is the whole promise. The card's
benchmark metrics include cross-device reproducibility, CPU versus
GPU, and the honest answer is that a seed alone does not deliver it:
CPU and CUDA generators are separate implementations with separate
streams, torch.manual_seed seeds the CPU generator,
torch.cuda.manual_seed_all seeds the CUDA ones, and even with both
seeded, floating-point kernels execute in different orders on
different hardware, so losses and metrics can drift in their last
bits. Across versions the streams themselves can change: random
number generation is free to be re-implemented, so two major versions
may produce different draws from the same seed. The professional
practice is to record the exact torch version next to the seed in
experiment logs, and to state the scope of a reproducibility claim —
identical within torch 2.15.0+cpu on CPU — rather than an
unqualified reproducible. This module follows that practice: every
verification runs against this build, the demo prints the torch
version alongside the seed so its evidence is self-describing, and
the expected-outcomes section scopes every equality claim to the
same version and build. Beginners who internalize this scoping habit
avoid the most demoralizing reproducibility bug of all: hunting for
a code difference that never existed.

2.8 Deterministic-algorithm mode when exactness matters more than speed

Seeding fixes the inputs to random number generation, but some
operations add their own nondeterminism on top: kernels whose
parallel reductions run in a scheduling-dependent order can return
slightly different results from identical inputs, and a few CUDA
kernels pick different algorithms from run to run. For bit-exact
training runs the card's implementation guide lists the full recipe:
torch.use_deterministic_algorithms(True) selects deterministic kernel
implementations where they exist, torch.backends.cudnn.deterministic
set to True with torch.backends.cudnn.benchmark set to False stops
cuDNN from autotuning, and on CUDA the CUBLAS_WORKSPACE_CONFIG
environment variable must be set before launch for matrix
multiplications to be deterministic. Every one of those switches has
a price — the card's cons section says it plainly: deterministic
kernels are often slower than their non-deterministic counterparts,
and some operations raise a hard error when no deterministic
implementation exists at all. That trade makes the flag a deliberate
decision rather than a default: interactive exploration usually
skips it, while published experiments and regression tests turn it
on and accept the slowdown. This module documents the flag and its
companions because they complete the reproducibility story that
seeding starts — seeds decide which numbers are drawn, deterministic
algorithms decide whether the arithmetic on those numbers always
lands the same way — while noting that on this CPU-only sandbox the
CUDA-specific switches are documented and the CPU verification path
is the one demonstrated.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0 (validated
  on 2.15.0+cpu). This sandbox has no CUDA device; every demo branches
  on torch.cuda.is_available(), so the same file behaves correctly on
  a GPU host — there torch.cuda.manual_seed_all(seed) is also called.
- EMPIRICAL CORRECTION (verified on this build, demonstrated in Section
  B): the module brief guessed that torch.manual_seed("42") raises
  TypeError. It does NOT on torch 2.15.0+cpu — torch accepts anything
  int() accepts, so manual_seed("42") seeds exactly like 42 and
  manual_seed(3.5) truncates to 3. The wrong-type demo shows the real
  behavior; the SeedManager class itself stays strict (TypeError for
  any non-int, bools included) so caller bugs surface early.
- EMPIRICAL CORRECTION (verified): negative seeds do NOT raise an
  "Invalid seed" RuntimeError on this build; torch.manual_seed(-1) is
  accepted silently. The real legal range verified here is
  -2**63 <= seed <= 2**64 - 1 (torch.initial_seed() reports the seed
  as an unsigned 64-bit value). Outside that range torch raises
  ValueError("Overflow when unpacking long long"); caught broadly.
- torch.manual_seed(None) and torch.manual_seed([]) raise TypeError
  ("int() argument must be a string, a bytes-like object or a real
  number, not ...") — the real missing-value and empty-input behavior.
- Reproducibility claims are scoped to one torch version/build (this
  module: 2.15.0+cpu). Cross-version streams may differ; cross-device
  (CPU vs GPU) streams are separate implementations. Stated as a
  documented limitation, never assumed identical.
- All deterministic invariants are asserted with torch.equal (bitwise);
  no wall-clock timing is asserted anywhere in this card.
- The environment is headless: matplotlib uses the Agg backend; figures
  are written to files and never displayed.

SECTION 4 — SOURCE DATASETS

- No dataset exists or is needed: the card's input_dataset field is
  "An integer seed; no tensor data". The data of interest is the
  sequence of pseudo-random draws itself.
- Every tensor in this module is synthetic and self-generated (CC0 —
  no license restrictions), fully specified by SEED = 42 and the code
  in this file: the demo draws rand(4) / randn(4) / randint(0, 100,
  (4,)), the 4x4 heatmap draws, and the walkthrough toy draws.
- No external dataset name, URL, or license is claimed, because none
  is used; inventing one would violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself: every scenario is a
  torch RNG call (manual_seed, initial_seed, Generator, get_rng_state).
- numpy >= 1.26 — the card's set_seed recipe also seeds NumPy's stream
  (np.random.seed), so the full-stack seeding demo needs it.
- matplotlib >= 3.5 (figure in Section D).
- Standard library otherwise: random, dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the seeding recipe exists exactly once, in
  SeedManager.seed_everything(); every demo path calls it, and the
  figure computes its evidence through the same methods main() asserts.
- Dataclasses: SeedManager and the scenario runner are dataclasses, so
  they stay trivially instantiable, inspectable, and comparable.
- Single responsibility: seeding (A), demonstrating failure shapes (B),
  teaching (C), and plotting (D) never mix in one method.
- Fail fast with actionable messages: the constructor rejects non-int
  seeds with a TypeError and out-of-range seeds with a ValueError that
  names the real legal range verified on this build.
- Reproducibility: SEED = 42 fixes every draw; every equality claim is
  bit-exact (torch.equal) and scoped to this torch version and build.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): seed_everything(42) then torch.initial_seed()
  reports 42; two runs of the three-op pipeline (rand, randn, randint)
  produce IDENTICAL tensors (torch.equal on each pair, both printed);
  the same seed followed by a second draw gives DIFFERENT values (the
  PRNG state advances with every draw — printed and asserted); two
  torch.Generator objects seeded with 7 produce equal draws (assert);
  drawing from a private generator leaves the global stream's next
  value untouched (assert); torch.cuda.manual_seed_all is called only
  when CUDA is available (skipped and reported on this CPU host).
- Edge case 1, missing value: torch.manual_seed(None) raises TypeError
  ("int() argument must be ... not 'NoneType'"); caught and printed.
- Edge case 2, empty input: torch.manual_seed([]) raises TypeError
  (not 'list'); caught and printed.
- Edge case 3, wrong type: torch.manual_seed("42") is ACCEPTED on this
  build (int("42") == 42 — the brief's expected TypeError is a real
  discrepancy, demonstrated); SeedManager(seed="42") raises TypeError.
- Edge case 4, extreme value: seeds -2**63, -1, 2**63 and 2**64 - 1 are
  accepted; 2**64 and -2**63 - 1 raise ValueError("Overflow when
  unpacking long long"); caught and printed with the real range.
- ELI5 walkthrough: six "STEP k/6" lines narrate the dice-machine story
  and end with the seed-once rule.
- Figure: figures/fig_card_37_random_seeds.png exists, non-blank, with
  three titled panels — (a) two identical seeded heatmaps vs a different
  seed, (b) the seed -> PRNG state -> sequence flow for seeds 42 and 43,
  (c) the live equality table plus the initial_seed printout.
- Self-checks: main() ends with assertions covering every deterministic
  invariant above; a clean exit certifies they all passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Reproducibility harness: run a three-op pipeline (rand,
randn, randint) twice, reseeding before each run, and assert every
output pair is elementwise identical with torch.equal. Hint: reseed at
the start of each run; equality is bitwise, so do not use allclose.

Exercise 2 — Generator sandbox: two torch.Generator objects seeded with
the same value produce equal draws, and drawing from a generator must
not change what the global stream yields next. Hint: fix the global
stream with torch.manual_seed, snapshot the expected next value, draw
from the generator in between, then compare with torch.equal.

Exercise 3 — Divergence prover: WITHOUT reseeding, two consecutive
randn draws differ (the state advances) — assert it; then reseed and
show the second draw replays the first. Hint: torch.equal for the
negative case is asserted with not torch.equal, never a tolerance.

SECTION 9 — HOW TO RUN

    python card_37_random_seeds_module.py

Saves figure figures/fig_card_37_random_seeds.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike; no timing is asserted.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# Agg renders figures straight to files: this sandbox (and most CI
# runners) has no display server.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import torch

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # the one fixed seed of this card: every draw replays from it
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# The REAL legal seed range of torch.manual_seed on this build, verified
# empirically (Section B's extreme-value scenario exercises both ends).
SEED_MIN = -(2**63)
SEED_MAX = 2**64 - 1


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class SeedManager:
    """
    The "dice-machine manager": sets the machine's starting position
    (the seed), replays sequences, and proves the replay.

    This is the happy-path core of the card. Everything the card names
    — torch.manual_seed, torch.cuda.manual_seed_all, torch.initial_seed,
    torch.Generator, get/set_rng_state — is answered by one method of
    this class, exactly once (DRY).

    Attributes
    ----------
    seed : int
        The starting position of the global torch RNG stream.
    """

    seed: int = SEED

    def __post_init__(self) -> None:
        """Validate the seed — fail fast with actionable messages.

        Deliberately stricter than torch: on this build torch.manual_seed
        accepts anything int() accepts (Section 3 documents that "42"
        and 3.5 slip through), but a seed arriving as a string or a
        float is almost always a caller bug, so it is rejected here.
        """
        # bool is a subclass of int — exclude it: seed=True is a bug.
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError(
                f"seed must be int, got {type(self.seed).__name__}"
            )
        if not (SEED_MIN <= self.seed <= SEED_MAX):
            raise ValueError(
                f"seed must be in [{SEED_MIN}, {SEED_MAX}] on this torch "
                f"build, got {self.seed}"
            )

    # ------------------------------------------------------------------
    # Seeding
    # ------------------------------------------------------------------
    def seed_everything(self) -> int:
        """
        The card's full-stack seeding recipe: torch + CUDA + NumPy +
        Python's random, all pinned to ``seed``.

        Returns the value torch.initial_seed() reports right after
        seeding (the CPU stream's seed, as an unsigned 64-bit int).
        """
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            # Separate CUDA streams exist only on a GPU host; branching
            # keeps this file correct on both host kinds (card con).
            torch.cuda.manual_seed_all(self.seed)
        # NumPy's legacy seed must be a non-negative 32-bit value;
        # the modulo maps our legal range onto that without collisions
        # for the common small-seed case.
        np.random.seed(self.seed % (2**32))
        random.seed(self.seed)
        return self.initial_seed()

    def initial_seed(self) -> int:
        """The seed the CPU stream currently reports (torch.initial_seed)."""
        return int(torch.initial_seed())

    # ------------------------------------------------------------------
    # Replay proofs
    # ------------------------------------------------------------------
    def demo_pipeline(self) -> List[torch.Tensor]:
        """Seed once, then the three canonical draws (rand, randn, randint)."""
        self.seed_everything()
        uniform = torch.rand(4)
        normal = torch.randn(4)
        ints = torch.randint(0, 100, (4,))
        return [uniform, normal, ints]

    def run_twice(self) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Run the pipeline twice (each run reseeds first, the card's
        seed-once-at-the-top pattern applied per run).

        Both runs must match elementwise — the reproducibility claim
        this card is about; main() asserts it with torch.equal.
        """
        return self.demo_pipeline(), self.demo_pipeline()

    def consecutive_draws_differ(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Same seed, two consecutive draws: different values, because the
        PRNG state advances with every draw (the advancing-state rule).
        """
        self.seed_everything()
        return torch.randn(4), torch.randn(4)

    def replay_after_reseed(self) -> bool:
        """Reseeding mid-script replays the first two draws of a fresh run."""
        first, second = self.consecutive_draws_differ()
        again_first, again_second = self.consecutive_draws_differ()
        return bool(
            torch.equal(first, again_first)
            and torch.equal(second, again_second)
        )

    def snapshot_and_restore(self) -> bool:
        """
        The card's checkpointing pair: get_rng_state / set_rng_state.

        Restoring a snapshotted state replays the exact draws first
        taken after the snapshot — verified here with torch.equal.
        """
        self.seed_everything()
        state = torch.get_rng_state()
        drawn = torch.randn(4)
        torch.set_rng_state(state)
        replayed = torch.randn(4)
        return bool(torch.equal(drawn, replayed))

    # ------------------------------------------------------------------
    # Generator streams
    # ------------------------------------------------------------------
    def make_generator(self, seed: int) -> torch.Generator:
        """A private torch.Generator stream (never touches the global one)."""
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError(f"generator seed must be int, got {type(seed).__name__}")
        generator = torch.Generator()
        generator.manual_seed(seed)
        return generator

    def generator_equality(self, seed: int = 7) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Two generators seeded with the same value produce equal draws.

        Returns the two draws so the caller can assert torch.equal —
        the card's "torch.Generator (per-stream seeding)" dependency.
        """
        g1 = self.make_generator(seed)
        g2 = self.make_generator(seed)
        return torch.randn(4, generator=g1), torch.randn(4, generator=g2)

    def generator_isolation(self) -> bool:
        """
        Drawing from a private generator leaves the global stream's
        next value untouched (verified empirically, asserted here).
        """
        torch.manual_seed(100)
        expected = torch.randn(3)
        torch.manual_seed(100)
        scratch = self.make_generator(7)
        _ = torch.rand(5, generator=scratch)  # must not disturb the global stream
        actual = torch.randn(3)
        return bool(torch.equal(expected, actual))

    # ------------------------------------------------------------------
    # Deterministic-algorithm flag (documented, briefly demonstrated)
    # ------------------------------------------------------------------
    def deterministic_flag_demo(self) -> bool:
        """
        Toggle torch.use_deterministic_algorithms(True) and report the
        flag state, restoring the previous setting afterwards.

        The card's implementation guide lists this flag alongside
        cudnn.deterministic / cudnn.benchmark for bit-exact runs; the
        CUDA-only switches are documented here, not flipped, because
        this host has no CUDA device.
        """
        previous = torch.are_deterministic_algorithms_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            return bool(torch.are_deterministic_algorithms_enabled())
        finally:
            torch.use_deterministic_algorithms(previous)  # never leak global state


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class SeedManagerEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — for seeding.

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure. Torch exceptions are caught broadly enough to stay
    correct on both CPU and GPU hosts (messages vary by build).
    """

    def scenario_missing_value(self) -> str:
        """Missing value: no seed at all (None) is not a legal seed."""
        try:
            torch.manual_seed(None)  # type: ignore[arg-type]
        except TypeError as exc:
            return f"caught TypeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover — verified to raise

    def scenario_empty_input(self) -> str:
        """Empty input: an empty container is not a seed either."""
        try:
            torch.manual_seed([])  # type: ignore[arg-type]
        except TypeError as exc:
            return f"caught TypeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: a seed passed as the string "42".

        The module brief guessed TypeError here; the REAL behavior on
        this build (verified, Section 3): torch accepts anything int()
        accepts, so "42" silently seeds exactly like 42. Both halves —
        torch's permissiveness and SeedManager's strictness — are shown.
        """
        try:
            torch.manual_seed("42")  # type: ignore[arg-type]
            torch_line = (
                'torch.manual_seed("42") ACCEPTED on this build '
                '(int("42") == 42) — no TypeError'
            )
        except TypeError as exc:  # broad enough for other builds
            torch_line = f"caught TypeError: {exc}"
        try:
            SeedManager(seed="42")  # type: ignore[arg-type]
            ours_line = "SeedManager accepted it (WRONG — should raise)"
        except TypeError as exc:
            ours_line = f"SeedManager raises TypeError: {exc}"
        return f"{torch_line}; {ours_line}"

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: the real legal seed range on this build.

        Verified empirically: -2**63 .. 2**64-1 accepted (negative seeds
        do NOT raise "Invalid seed" here); anything outside raises
        ValueError("Overflow when unpacking long long").
        """
        notes: List[str] = []
        for value, label in (
            (SEED_MIN, "seed -2**63"),
            (-1, "negative seed -1"),
            (2**63, "seed 2**63"),
            (SEED_MAX, "seed 2**64-1"),
        ):
            try:
                torch.manual_seed(value)
                notes.append(f"{label}: accepted")
            except (ValueError, RuntimeError, OverflowError) as exc:
                # Broad catch: the class may differ across builds/hosts.
                notes.append(f"{label}: {type(exc).__name__}: {exc}")
        for value, label in (
            (2**64, "seed 2**64"),
            (SEED_MIN - 1, "seed -2**63-1"),
        ):
            try:
                torch.manual_seed(value)
                notes.append(f"{label}: accepted (unexpected)")
            except (ValueError, RuntimeError, OverflowError) as exc:
                notes.append(f"{label}: {type(exc).__name__}: {exc}")
        return "; ".join(notes)


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class SeedManagerELI5Walkthrough:
    """
    Narrates the dice-machine story in six steps, in plain language,
    using the metaphor from the module docstring on toy 4-element data.
    """

    def run(self) -> SeedManager:
        """
        Walk through the six steps and return the manager so the caller
        can reuse it instead of constructing a second one (DRY).
        """
        print("STEP 1/6 — look at the machine's current position")
        print(f"        torch.initial_seed() = {torch.initial_seed()}")
        print("        (a fresh interpreter's position is not promised — never assert it)")

        manager = SeedManager(SEED)
        print("STEP 2/6 — set the starting position (the card's full recipe)")
        print(f"        seed_everything() -> torch.initial_seed() = {manager.seed_everything()}")

        print("STEP 3/6 — roll twice: each draw moves the machine forward")
        first, second = manager.consecutive_draws_differ()
        print(f"        draw 1: {[round(v, 4) for v in first.tolist()]}")
        print(f"        draw 2: {[round(v, 4) for v in second.tolist()]}")
        print(f"        different by construction? {not torch.equal(first, second)}")

        print("STEP 4/6 — rewind the machine: reseed and roll again")
        print(f"        replay identical after reseed? {manager.replay_after_reseed()}")
        print(f"        state snapshot replays too? {manager.snapshot_and_restore()}")

        print("STEP 5/6 — private machines: two generators, same seed 7")
        draw_a, draw_b = manager.generator_equality(7)
        print(f"        equal draws? {torch.equal(draw_a, draw_b)}")
        print(f"        global stream untouched by generator draws? {manager.generator_isolation()}")

        print("STEP 6/6 — the rule: seed once at the top; reseed to replay;")
        print("        scope every equality claim to this torch build")
        return manager


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class SeedManagerVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) seeded heatmap draws, (b) the seed -> state -> sequence
        flow, (c) the live equality report table.

        Returns the saved path so ``main()`` can assert the file exists.
        """
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)
        self._panel_input(axes[0])
        self._panel_process(axes[1])
        self._panel_outcome(axes[2])
        fig.suptitle("Card 37 — Setting random seeds for reproducibility")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_37_random_seeds.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax) -> None:
        """Panel (a): two seeded randn(4,4) draws are identical; a different seed is not."""
        ax.set_title("(a) input: seeded randn(4, 4) draws")
        ax.axis("off")
        torch.manual_seed(42)
        run1 = torch.randn(4, 4)
        torch.manual_seed(42)
        run2 = torch.randn(4, 4)  # same seed -> must be identical
        torch.manual_seed(43)
        other = torch.randn(4, 4)
        blocks = [
            (0.01, "seed 42, run 1", run1),
            (0.36, "seed 42, run 2", run2),
            (0.71, "seed 43", other),
        ]
        for x0, label, data in blocks:
            inset = ax.inset_axes([x0, 0.20, 0.27, 0.60], transform=ax.transAxes)
            inset.imshow(data.numpy(), cmap="coolwarm", vmin=-2.5, vmax=2.5)
            inset.set_xticks([])
            inset.set_yticks([])
            inset.set_title(label, fontsize=8)
        same = bool(torch.equal(run1, run2))
        # Live stamps: the figure itself proves the equality it claims.
        ax.text(0.335, 0.5, "==" if same else "!=",
                transform=ax.transAxes, ha="center", va="center",
                fontsize=17, fontweight="bold",
                color="#2e7d32" if same else "#c62828")
        ax.text(0.685, 0.5, "!=",
                transform=ax.transAxes, ha="center", va="center",
                fontsize=17, fontweight="bold", color="#c62828")

    def _panel_process(self, ax) -> None:
        """Panel (b): seed -> PRNG state -> number sequence, branch 42 vs 43."""
        ax.set_title("(b) processing: seed -> PRNG state -> draws")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        torch.manual_seed(42)
        draws42 = torch.randn(3)
        torch.manual_seed(43)
        draws43 = torch.randn(3)
        fmt = lambda t: ", ".join(f"{v:.3f}" for v in t.tolist())  # noqa: E731
        rows = [
            (8.2, "torch.manual_seed(42)", "PRNG state A", fmt(draws42), "#1f77b4"),
            (2.6, "torch.manual_seed(43)", "PRNG state B", fmt(draws43), "#d62728"),
        ]
        for y, seed_box, state_box, seq, color in rows:
            ax.add_patch(plt.Rectangle((0.2, y), 3.1, 1.3, fill=False,
                                       edgecolor=color, linewidth=1.6))
            ax.text(1.75, y + 0.65, seed_box, ha="center", va="center", fontsize=8.5)
            ax.annotate("", xy=(4.0, y + 0.65), xytext=(3.35, y + 0.65),
                        arrowprops=dict(arrowstyle="->", color=color))
            ax.add_patch(plt.Rectangle((4.05, y), 2.6, 1.3, fill=False,
                                       edgecolor=color, linewidth=1.6))
            ax.text(5.35, y + 0.65, state_box, ha="center", va="center", fontsize=8.5)
            ax.annotate("", xy=(7.0, y + 0.65), xytext=(6.7, y + 0.65),
                        arrowprops=dict(arrowstyle="->", color=color))
            ax.text(7.5, y + 1.05, f"draw 1: {seq.split(',')[0]}", fontsize=8)
            ax.text(7.5, y + 0.65, f"draw 2: {seq.split(',')[1]}", fontsize=8)
            ax.text(7.5, y + 0.25, f"draw 3: {seq.split(',')[2]}", fontsize=8)
        ax.text(5.0, 9.3, "same seed -> same state -> same sequence",
                ha="center", fontsize=10, fontweight="bold")
        ax.text(5.0, 1.1, "each draw advances the state; reseeding rewinds it",
                ha="center", fontsize=9)

    def _panel_outcome(self, ax) -> None:
        """Panel (c): the live equality table + the initial_seed printout."""
        ax.set_title("(c) outcome: equality report")
        ax.axis("off")
        manager = SeedManager(SEED)
        run1, run2 = manager.run_twice()
        torch.manual_seed(43)
        other = torch.randn(4)
        gen_a, gen_b = manager.generator_equality(7)
        rows = [
            ("check", "result"),
            ("two runs, seed 42", str(bool(torch.equal(run1[1], run2[1])))),
            ("seed 42 vs seed 43", str(not torch.equal(run2[1], other))),
            ("two generators, seed 7", str(bool(torch.equal(gen_a, gen_b)))),
            ("generator draw -> global next", str(manager.generator_isolation())),
            ("reseed replays sequence", str(manager.replay_after_reseed())),
        ]
        table = ax.table(
            cellText=rows, colWidths=[0.68, 0.28], loc="center",
            cellLoc="left", bbox=[0.0, 0.18, 1.0, 0.62],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        for (row, _col), cell in table.get_celld().items():
            if row == 0:
                cell.set_facecolor("#e8eaf6")  # header row
        manager.seed_everything()
        ax.text(0.5, 0.06,
                f"torch.initial_seed() reports {manager.initial_seed()} after seeding {SEED}",
                ha="center", fontsize=8.5, fontweight="bold")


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
    section("SECTION A — HAPPY PATH: seed, replay, and prove it")
    manager = SeedManager(SEED)
    print(f"torch build: {torch.__version__} (evidence is scoped to it)")
    if torch.cuda.is_available():
        print("CUDA host: torch.cuda.manual_seed_all(42) is called too")
    else:
        print("CPU-only host: torch.cuda.manual_seed_all skipped (documented branch)")
    print(f"seed_everything() -> torch.initial_seed() = {manager.seed_everything()}")

    run1, run2 = manager.run_twice()
    for name, a, b in zip(("rand", "randn", "randint"), run1, run2):
        print(f"{name:>8}: run1 {a.tolist()}")
        print(f"{'':>8}  run2 {b.tolist()}  identical: {torch.equal(a, b)}")

    first, second = manager.consecutive_draws_differ()
    print(f"consecutive draws after one seed: different? {not torch.equal(first, second)}"
          " (the PRNG state advances with each draw)")

    gen_a, gen_b = manager.generator_equality(7)
    print(f"two generators seeded 7: equal draws? {torch.equal(gen_a, gen_b)}")
    print(f"generator draws leave the global stream untouched? {manager.generator_isolation()}")
    print(f"deterministic-algorithms flag toggles? {manager.deterministic_flag_demo()}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = SeedManagerEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = SeedManagerELI5Walkthrough().run()
    assert walked.seed == manager.seed

    section("SECTION D — VISUALIZATION")
    fig_path = SeedManagerVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Every deterministic invariant of this card, asserted bitwise.
    assert manager.seed_everything() == SEED, "initial_seed must echo the seed"
    r1, r2 = manager.run_twice()
    assert all(torch.equal(a, b) for a, b in zip(r1, r2)), "two seeded runs differ"
    assert not torch.equal(first, second), "consecutive draws must differ"
    assert manager.replay_after_reseed(), "reseeding must replay the sequence"
    assert manager.snapshot_and_restore(), "set_rng_state must replay the snapshot"
    assert torch.equal(gen_a, gen_b), "same-seed generators must agree"
    assert manager.generator_isolation(), "generator draws leaked into the global stream"
    assert "ACCEPTED" in edges.scenario_wrong_type(), "string-seed discrepancy not shown"
    assert "TypeError" in edges.scenario_missing_value(), "missing-value guard failed"
    assert "TypeError" in edges.scenario_empty_input(), "empty-input guard failed"
    extreme = edges.scenario_extreme_value()
    assert "ValueError" in extreme and "2**64" in extreme, "extreme-value guard failed"
    assert "-2**63-1" in extreme, "negative-range boundary not exercised"
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing or empty"
    print("ALL SELF-CHECKS PASSED — card 37 verified")


if __name__ == "__main__":
    main()
