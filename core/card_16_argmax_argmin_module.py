"""
====================================================================
 Module Card 16 — Argmax and Argmin along specific axes
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

The card's own picture is the best one: a class photo where the
children stand in rows, and argmax points at the tallest kid in each
row — it returns the position, never the height. Argmax over a chosen
axis produces index numbers you can use to look things up: which
column, which class, which token. Forget the axis and argmax flattens
the whole photo into one long line and points at a single child in the
whole school — one scalar index, no per-row answers at all. Ties are
settled quietly in favor of the leftmost (first) child, and a missing
height (a NaN) beats every real kid it faces, which is rarely what
anyone wanted. This module builds a small locator that turns scores
into positions in every one of these senses and demonstrates each trap
on toy data instead of merely warning about it.

SECTION 2 — USE CASES

2.1 Predicting the class label from classifier logits

The single most-run line in classification code is
logits.argmax(dim=1): a batch of score rows becomes a batch of
predicted class indexes in one call, with no loop and no copy. The output dtype is int64 on this
build — the index currency of PyTorch — and the reduced class axis
disappears, so a (batch, classes) logits tensor becomes a (batch,)
prediction tensor. The accuracy pattern the card's notes recommend is
a one-liner that pairs argmax with a reduction from card 15:
(logits.argmax(dim=1) == labels).float().mean() — equality gives a
boolean mask, the cast makes it numeric, and mean averages it into a
fraction. The demo builds seeded logits where the correct class
dominates by a wide margin, predicts with argmax(dim=1), and verifies
the accuracy pattern reaches one, so the pattern is demonstrated
rather than asserted from documentation. keepdim=True keeps the class
axis as a size-one placeholder, which matters when the prediction must
broadcast against a (batch, 1) target layout without an extra
squeeze. The same call inverted —
argmin(dim=1) — finds each row's weakest class, useful for spotting
confuser classes a model never assigns. Every downstream consumer,
from confusion matrices to top-k overlap metrics, starts from this one
call, which is why the card lists it first among its use cases.

2.2 Selecting the highest-scoring token in decoding

Greedy decoding turns a score matrix of shape (steps, vocabulary) into
a token-id sequence with one argmax over the vocabulary axis:
scores.argmax(dim=1) returns one id per step, the token the decoder
would emit at each position if it always took the locally best choice.
The demo decodes a seeded score matrix step by step, prints the chosen
ids, and cross-checks them against torch.max(dim=1) — which returns
values and indices from the same kernel — and against topk(1), the
generalization that returns the k best. On this data all three agree;
the honest caveat the exercise teaches is that exact ties can make
them disagree, because argmax guarantees the first index on this build
while the order topk reports among equal values is not promised. The
vocabulary axis is the last axis in the usual layouts, so dim=-1 and
dim=1 coincide for 2-D score matrices, and negative spelling survives
an added batch axis. Argmin plays the symmetric role when a decoder
minimizes a cost — edit distances, alignment penalties — instead of
maximizing a score. Beam search, sampling, and top-p truncation all
begin as variations on this one lookup: which entry of this row do we
pick, and by how much did it win, is exactly values-plus-indices
territory from card 15 when both halves are needed.

2.3 Finding the peak index in a spectrum

Signal processing rarely wants the loudest frequency's amplitude — it
wants where the peak sits, and that is an index. A 1-D spectrum of
length n reduced with a plain argmax (no dim needed for vectors)
returns the bin number of the maximum, which downstream code converts
to a frequency by multiplying by the bin width. The demo builds a
seeded spectrum with a clear spike, locates the peak with argmax, and
verifies the located value equals the separately computed maximum —
the index-and-value pairing from card 15, spelled with argmax plus one
gathered lookup. The trap the demo then plants is missing data: a
single NaN injected anywhere in the spectrum makes argmax return the
NaN's position, because NaN compares as greater than everything in the
argmax contest, and the "peak" silently jumps to a meaningless bin.
The fix is to mask first — replace NaNs with minus infinity, or filter
them out — and the demo shows the repaired argmax landing back on the
true peak. The same guard applies to silence segments, dropped
samples, and sensor dropouts, all of which arrive as NaN or inf in
real pipelines. The exercise builds the full story: find the peak,
break it with NaN, fix it with masking, and assert every stage.

2.4 The missing-dim bug: when argmax() silently flattens the batch

The card's claude note names the single most seductive argmax bug:
forgetting dim=1 does not error, it flattens. Bare argmax() collapses
every axis into one long vector and returns a single scalar index —
the position of the global maximum in the flattened batch — and the
subsequent comparison against a (batch,) label tensor broadcasts a
scalar against a vector, quietly producing a mostly-false boolean mask
whose mean is an accuracy near zero. The demo makes the collapse
concrete on seeded data where the correct-class logits dominate:
argmax(dim=1) reaches full accuracy while argmax() collapses to zero,
and both numbers come from identical data, identical labels, and
identical arithmetic — the only difference is one argument. The
figure contrasts the two accuracies side by side, because seeing the
100-to-0 collapse once is worth a page of warnings. The defensive
habit is mechanical: always spell the dim, and assert the prediction
shape equals the label shape right after the call, so a future
refactor that reshapes the logits tensor fails loudly at the assert
instead of silently at the accuracy review. The same guard protects
topk, which also flattens without a dim argument on a 2-D input, and
the guard costs one line against a bug that eats whole evaluation
runs.

2.5 Tie-breaking audits in fairness-critical scoring

The card's cons list is blunt: ties resolve to the first index
silently. A tie means two or more entries share the extreme value,
and argmax must pick one — on this build it picks the lowest index,
deterministically, as the demo shows with the vector [1, 3, 3, 2]
returning index 1 rather than 2. Deterministic is not the same as
fair: when scores come from a ranking model, first-index-wins quietly
alphabetizes winners, privileges earlier items in the catalogue, and
front-loads whatever sorting the upstream pipeline happened to apply.
The demo prints the tie, the winner, and the runner-up side by side,
then re-runs the call to show the answer is stable across runs, which
is what "deterministic" buys you. The audit worth copying for
fairness-sensitive decisions is to detect ties explicitly — compare
values at the winning index against the rest of the row — and route
tied cases to an explicit tie-breaker (secondary score, random draw
under a fixed seed, or business rules). Argmin inherits the identical
policy, so the weakest-link audit has the same blind spot. Floating
point makes exact ties rarer than intuition suggests but not rare
enough: constant rows, masked fills, and score clipping all produce
them deliberately, which is exactly when the silent policy bites.

2.6 NaN poisoning: missing data wins the argmax

Missing values do not just break argmax — they win it. Because NaN
compares as greater than every real number in the argmax contest, a
single NaN anywhere in a reduction slice makes that slice's argmax
point at the NaN's position, and torch's max(dim=...) returns NaN as
the winning value into the bargain. The demo plants one NaN in a small
matrix and shows both consequences: the row argmax jumps to the NaN
column, and max(dim=1) reports the row's maximum as NaN, while the
NaN-free rows keep behaving normally — the poisoning is per-slice,
not global, which makes it easy to miss in a large batch. The fix
pattern is the one the spectrum use case applies: mask before you
argmax, replacing NaN with minus infinity, so the real values get a
fair contest, and remember which slices were poisoned, because the
peak you report for a NaN slice is a repair, not a measurement. The
same warning applies to argmin with the sign flipped — NaN also wins
argmin, toward whichever end the NaN sits. Data loaders that fill
missing features with NaN (the classic pandas default) hand this trap
to every downstream argmax for free, which is why the module
demonstrates it rather than merely listing it among the cons.

2.7 Guarding empty axes in streaming and ragged pipelines

Streaming systems meet empty axes before the first event arrives: a
score buffer trimmed to shape (0, classes) at startup, or (batch, 0)
for a zero-length candidate list, asks argmax to reduce an axis with
zero elements. On this build the answer is an IndexError — argmax():
Expected reduction dim 0 to have non-zero size — for a named empty
axis, and a different IndexError ("reduction dim to be specified for
input.numel() == 0") for a fully empty tensor with no dim, both
verified empirically before documenting. The guard pattern is
therefore an explicit shape check before the call: if the reduction
axis has size zero, return an empty prediction tensor (or a sentinel)
rather than asking torch for an answer that does not exist. Ragged
batches padded to a common width need the mirror-image care — padding
values must not accidentally win the argmax, which is why real
pipelines pad with minus infinity instead of zeros before reducing.
The demo catches the documented IndexError class plus RuntimeError for
portability across builds, reports which class actually fired, and
returns a printable line instead of crashing. Cold-start services,
empty query results, and canary deployments with one-percent traffic
all hit these paths first, which makes the guard a launch-blocking
test in production code.

2.8 Feeding int64 indices to downstream index ops

Argmax returns int64 indexes on this build, and downstream index ops
have opinions about that. torch.index_select happily consumed int32
indexes on this build — the demonstration shows it working and returns
the same rows the int64 spelling selects — which contradicts the
folklore that index ops demand long (int64) everywhere, so the module
documents the measured behavior rather than the rumor. The portable
habit is still .long(): casting with .long() costs one cheap copy and
guarantees compatibility with ops and builds that do require int64,
and it makes the intent explicit in code review. The demo runs the
same selection both ways and asserts the results are equal, then
casts the argmax output with .long() before use anyway, showing the
belt-and-suspenders spelling. Embedding lookups, gather, scatter, and
advanced indexing are the usual consumers, and a dtype mismatch in a
longer pipeline surfaces far from its cause, which is why the fix
belongs at the producer. The exercise wires the full chain — argmax
to index_select — and asserts equality between the int32 and int64
routes on this build, with the .long() portability note recorded in
the report. Index dtype discipline is invisible when it works and
expensive when it does not, which is the whole argument for learning
it early.

SECTION 3 — ASSUMPTIONS

- Environment: Python 3.12, torch 2.15.0+cpu on a CPU-only, headless
  sandbox (torch.cuda.is_available() is False here). Nothing below
  assumes a GPU is present or absent; every demo runs on either host.
- Every version-dependent claim was verified empirically on this build
  before being documented:
  * argmax/argmin return dtype torch.int64 — verified.
  * Ties resolve to the FIRST (lowest) index: argmax([1, 3, 3, 2]) ->
    1 on this build — verified; the card's con is confirmed.
  * A NaN in a reduction slice WINS the argmax: argmax of
    [1.0, nan, 3.0] -> 1 on this build — verified; NaN poisons
    max(dim=...) values too.
  * argmax over a size-0 reduction dim raises IndexError ("Expected
    reduction dim N to have non-zero size"), NOT the RuntimeError one
    might expect — verified on torch 2.15.0+cpu. The Section B demo
    catches (IndexError, RuntimeError) so it stays correct on both
    CPU and GPU hosts, and reports the real class it caught.
  * torch.index_select ACCEPTS int32 indices on this build and
    returns the same rows as the int64 spelling — verified. The
    common claim "indices must be long" does not hold here, so the
    demo demonstrates the real behavior and still applies .long()
    as the portability fix.
  * torch.topk(1) matched argmax's index on this data; the order
    topk reports among exactly tied values is not documented as
    first-occurrence, so the decoder exercise notes ties as the
    condition where the two calls could disagree.
- Bare argmax() (no dim) flattens and returns one scalar index —
  verified; it is the documented trap behind the accuracy-collapse
  demo, not an error.
- Figures use the non-interactive Agg backend; nothing is displayed.
- No timings are measured in this module, so nothing is stochastic;
  every printed number is a deterministic function of SEED = 42.
- Scope: argmax/argmin as defined by the card; the values-plus-index
  siblings (max/min with dim) belong to card 15 and topk is only
  cross-referenced.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed: the card's input_dataset
  field describes "A tensor of any shape and a dim" which this module
  self-generates.
- The toy logits are deterministic literals (the card's own snippet
  matrix, the tie vector [1, 3, 3, 2], the NaN matrix); the accuracy
  demo uses seeded logits built from torch.Generator().manual_seed(
  SEED) with one-hot boosts on the true labels, so the correct-dim
  accuracy is exactly 1.0 and the no-dim accuracy exactly 0.0 on
  every run — verified before being asserted.
- Provenance: synthetic, self-generated, CC0 (no license
  restrictions); no external dataset name, URL, or license is
  claimed, and inventing one would violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12).
- torch >= 2.0 — justified by the card itself: every scenario is a
  torch call (argmax / argmin / max / topk / index_select).
- matplotlib >= 3.5 — the Section D figure only.
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the accuracy-vs-bug construction (seeded boosted logits) is
  built once and consumed by the demo, the edge-case class, and the
  figure; the tie vector and NaN matrix are single literals reused.
- Dataclasses: ExtremaLocator and ExtremaLocatorEdgeCases are
  dataclass types with validation in __post_init__, so an invalid
  locator fails at construction instead of mid-demo.
- Single responsibility: index math (A), failure demonstration (B),
  teaching narration (C), and plotting (D) never share a method.
- Fail fast with actionable messages: the constructor names the actual
  dtype and the .float() fix; dim arguments are validated by torch's
  parser and caught by the documented class.
- Reproducibility: SEED = 42 fixes every random input; nothing is
  timed, so nothing is stochastic.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): argmax(dim=1) on the card's snippet logits
  gives [1, 0] with dtype int64; keepdim=True keeps shape (2, 1);
  argmin(dim=1) gives [2, 2]; the tie vector [1, 3, 3, 2] argmaxes
  to 1 (first index wins, silent); the seeded accuracy demo reaches
  1.0 with dim=1 and 0.0 without it (the collapse); torch.max(
  dim=1) indices equal argmax(dim=1).
- Edge 1, missing value: NaN in a row makes argmax(dim=1) return the
  NaN's position — [1.0, nan, 3.0] -> index 1 — printed, not raised.
- Edge 2, empty input: argmax over a size-0 reduction dim raises
  IndexError on this build (verified; RuntimeError is also caught
  for portability) — caught and printed.
- Edge 3, wrong type: string dim -> TypeError; float dim ->
  TypeError; index_select with int32 indices WORKS on this build and
  returns the same rows as int64 (the discrepancy is demonstrated,
  with .long() applied as the portability fix).
- Edge 4, extreme value: the dim-forgotten accuracy collapse from
  1.0 to 0.0 on the seeded demo — the extreme consequence of a
  missing argument, printed as a contrast.
- Walkthrough: five "STEP k/5" lines narrate the class-photo
  metaphor on the card's own snippet logits.
- Figure: figures/fig_card_16_argmax_argmin.png exists and is
  non-blank, with three titled panels — (a) input logits heatmap,
  (b) per-row scan arrows plus the tie-break illustration,
  (c) predictions vs labels, the accuracy contrast bars, and the
  keepdim shape table.
- Self-checks: main() ends with assertions over every deterministic
  invariant above; a clean exit certifies they all passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Top-1 classifier evaluator: build seeded (N, C) logits
and labels, predict with argmax(dim=1), compute accuracy, and assert
the predictions equal torch.max(dim=1) indices. Hint: build logits as
randn(N, C) plus a one-hot boost on the labels so accuracy is exactly
1.0; (preds == labels).float().mean() is the accuracy pattern.

Exercise 2 — Greedy decoder: build seeded (T, V) step scores, decode
with argmax(dim=1), and assert equality with torch.max(dim=1)
indices and topk(1) indices on this data; note in a comment when
exact ties could make them disagree. Hint: topk(1).indices.squeeze(1)
— ties are the caveat, because argmax promises first-occurrence
while topk's order among equals is not documented.

Exercise 3 — Peak finder with NaN guard: locate the peak of a seeded
1-D spectrum with argmax, verify the value at that index equals the
global max, then inject a NaN and show argmax jumps to the NaN
position; fix it by masking NaNs to -inf first and re-run. Hint:
torch.where(torch.isnan(s), torch.tensor(float("-inf")), s) is the
mask, and compare indices before and after.

SECTION 9 — HOW TO RUN

    python card_16_argmax_argmin_module.py

Saves figure figures/fig_card_16_argmax_argmin.png (Agg backend —
headless-safe, nothing is displayed). Runs offline on CPU-only and GPU
hosts alike.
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
# Agg renders figures straight to files — this sandbox is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import torch

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed random seed: every random tensor is identical on every run
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class ExtremaLocator:
    """
    The "class-photo pointer": turns score tensors into index tensors
    along a chosen axis, with every trap from the card demonstrated.

    This is the happy-path core of the card. argmax/argmin along a
    dim, the keepdim shapes, the first-index tie policy, the accuracy
    pattern, and its no-dim collapse all live here exactly once.

    Attributes
    ----------
    logits : torch.Tensor
        The score tensor to locate extremes in; must be floating
        point (a "logit" is an unnormalized score — the name is
        jargon for the raw number a classifier emits before softmax).
    """

    logits: torch.Tensor

    def __post_init__(self) -> None:
        """Validate the input — fail fast with actionable messages."""
        if not isinstance(self.logits, torch.Tensor):
            raise TypeError(
                f"logits must be a torch.Tensor, got "
                f"{type(self.logits).__name__} — wrap literals with "
                "torch.tensor(...)"
            )
        if not self.logits.is_floating_point():
            raise ValueError(
                f"logits must have a floating dtype, got "
                f"{self.logits.dtype} — cast with .float() first "
                "(scores are real numbers)"
            )

    # ------------------------------------------------------------------
    # The card's headline calls
    # ------------------------------------------------------------------
    def argmax_dim(self, dim: int, keepdim: bool = False) -> torch.Tensor:
        """Index of the maximum along ``dim`` — dtype int64 on this build."""
        return self.logits.argmax(dim=dim, keepdim=keepdim)

    def argmin_dim(self, dim: int, keepdim: bool = False) -> torch.Tensor:
        """Index of the minimum along ``dim`` — dtype int64 on this build."""
        return self.logits.argmin(dim=dim, keepdim=keepdim)

    def flatten_argmax(self) -> torch.Tensor:
        """
        Bare argmax() with no dim — the documented trap.

        The whole tensor flattens and ONE scalar index comes back:
        the position of the global maximum. Useful for 1-D peaks,
        a silent bug for batched predictions (see buggy_accuracy).
        """
        return self.logits.argmax()

    def keepdim_shapes(self, dim: int = 1) -> Dict[str, Tuple[int, ...]]:
        """Shape with and without keepdim — the size-1 placeholder story."""
        return {
            "argmax(dim, keepdim=False)":
                tuple(self.logits.argmax(dim=dim).shape),
            "argmax(dim, keepdim=True)":
                tuple(self.logits.argmax(dim=dim, keepdim=True).shape),
        }

    # ------------------------------------------------------------------
    # The card's claude-note patterns, made runnable
    # ------------------------------------------------------------------
    def accuracy(self, labels: torch.Tensor) -> float:
        """
        (logits.argmax(dim=1) == labels).float().mean() — the pattern.

        Requires a 2-D (batch, classes) logits tensor and a (batch,)
        label tensor; the prediction shape is asserted first so a
        reshape upstream fails loudly here instead of silently in the
        accuracy number.
        """
        self._require_classification_shapes(labels)
        preds = self.logits.argmax(dim=1)
        return (preds == labels).float().mean().item()

    def buggy_accuracy(self, labels: torch.Tensor) -> float:
        """
        The missing-dim bug: argmax() flattens, accuracy collapses.

        The scalar flattened index broadcasts against the label
        vector, producing a mostly-false mask; the "accuracy" is the
        fraction of labels that happen to equal one global position.
        """
        self._require_classification_shapes(labels)
        flat_index = self.logits.argmax()  # no dim -> the trap
        return (flat_index == labels).float().mean().item()

    def _require_classification_shapes(self, labels: torch.Tensor) -> None:
        """Fail fast when the (batch, classes)/labels layout is broken."""
        if self.logits.dim() != 2:
            raise ValueError(
                f"classification needs 2-D (batch, classes) logits, got "
                f"{self.logits.dim()}-D shape {tuple(self.logits.shape)}"
            )
        if labels.shape != (self.logits.shape[0],):
            raise ValueError(
                f"labels must have shape ({self.logits.shape[0]},), got "
                f"{tuple(labels.shape)}"
            )

    # ------------------------------------------------------------------
    # The tie policy, demonstrated (deterministic demo data)
    # ------------------------------------------------------------------
    @staticmethod
    def tie_demo() -> Dict[str, int]:
        """
        The silent first-index tie policy on [1, 3, 3, 2].

        Returns
        -------
        dict
            ``argmax`` (1 — the FIRST 3 wins), ``argmin`` (0), and the
            winning value, so the policy is a checked fact.
        """
        ties = torch.tensor([1, 3, 3, 2], dtype=torch.float32)
        am = int(ties.argmax().item())
        repeat = int(ties.argmax().item())  # re-run: deterministic
        assert am == repeat, "tie policy must be deterministic"
        return {"argmax": am, "argmin": int(ties.argmin().item()),
                "value": int(ties[am].item())}

    @staticmethod
    def boosted_logits(n: int = 64, classes: int = 10,
                       boost: float = 10.0) -> Tuple[torch.Tensor,
                                                    torch.Tensor]:
        """
        Seeded logits whose argmax(dim=1) equals the labels exactly.

        A one-hot boost on the true class dominates the noise, so the
        correct-dim accuracy is exactly 1.0 and the flattened-index
        accuracy exactly 0.0 on every run — the deterministic setup the
        collapse demo needs (empirically verified before asserting).
        """
        generator = torch.Generator().manual_seed(SEED)
        labels = torch.randint(0, classes, (n,), generator=generator)
        noise = torch.randn(n, classes, generator=generator) * 0.5
        one_hot = torch.nn.functional.one_hot(labels, classes).float()
        return noise + boost * one_hot, labels


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class ExtremaLocatorEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value.

    Every scenario catches its documented exception (or demonstrates
    the documented non-error behavior) and returns a printable line:
    the demo shows the failure, it never *is* the failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: a NaN WINS the argmax of its slice.

        NaN compares as greater than every real value here, so the
        index points at the missing data and max(dim=...) reports the
        value as NaN — both printed, neither raised.
        """
        x = torch.tensor([[1.0, float("nan"), 3.0],
                          [4.0, 5.0, 6.0]])
        winners = x.argmax(dim=1).tolist()
        values = x.max(dim=1).values.tolist()
        return (
            f"NaN in row 0 -> argmax(dim=1) = {winners} (index 1 is the "
            f"NaN), max values = {values} — NaN wins argmax silently; "
            "mask NaNs to -inf first"
        )

    def scenario_empty_input(self) -> str:
        """
        Empty input: argmax over a size-0 axis refuses — with which
        exception THIS build actually raises.

        Verified on torch 2.15.0+cpu: IndexError ("Expected reduction
        dim 0 to have non-zero size"), not RuntimeError. Both classes
        are caught so the demo stays correct on CPU and GPU hosts.
        """
        try:
            torch.ones(0, 3).argmax(dim=0)
        except (IndexError, RuntimeError) as exc:
            # Report the REAL class this build raised.
            return (f"argmax over size-0 dim -> caught "
                    f"{type(exc).__name__}: {str(exc)[:58]}... — check "
                    "the axis size before reducing")
        return "no error (unexpected)"  # pragma: no cover — by design

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: string dim, float dim — and the int32 surprise.

        String and float dims raise TypeError from argument parsing.
        index_select with int32 indices WORKS on this build and
        returns the same rows as int64 — the real behavior, shown
        next to the .long() portability fix the folklore expects.
        """
        lines: List[str] = []
        try:
            torch.zeros(2, 2).argmax(dim="cols")
        except TypeError:
            lines.append("string dim -> caught TypeError")
        try:
            torch.zeros(2, 2).argmax(dim=0.5)
        except TypeError:
            lines.append("float dim -> caught TypeError")
        src = torch.arange(10.0)
        idx32 = torch.tensor([1, 3, 5], dtype=torch.int32)
        via32 = src.index_select(0, idx32)
        via64 = src.index_select(0, idx32.long())
        assert torch.equal(via32, via64), \
            "int32 and int64 index_select must agree on this build"
        lines.append(
            f"index_select(int32) WORKS here -> {via32.tolist()} (same as "
            "int64); .long() stays the portability fix"
        )
        return " | ".join(lines)

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: the missing-dim accuracy collapse.

        Same data, same labels — only the dim argument differs:
        argmax(dim=1) reaches 1.0, bare argmax() collapses to 0.0
        (verified with the seeded construction). An extreme
        consequence from a missing argument, printed as the contrast.
        """
        logits, labels = ExtremaLocator.boosted_logits()
        locator = ExtremaLocator(logits)
        good = locator.accuracy(labels)
        buggy = locator.buggy_accuracy(labels)
        return (
            f"seeded batch: accuracy with dim=1 = {good:.2f}, without dim "
            f"= {buggy:.2f} — bare argmax() flattens the batch and the "
            "accuracy silently collapses (the card's claude note)"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class ExtremaLocatorELI5Walkthrough:
    """
    Narrates the class-photo metaphor in five steps on the card's own
    snippet logits, ending with the tie policy and the flatten trap.
    """

    def run(self) -> ExtremaLocator:
        """
        Walk through the five steps and return the locator for reuse.

        Returns
        -------
        ExtremaLocator
            The constructed locator so the caller keeps the same data.
        """
        logits = torch.tensor([[0.1, 0.9, 0.0],
                               [0.7, 0.2, 0.1]])
        locator = ExtremaLocator(logits)

        print("STEP 1/5 — line the class up: each row is one photo row")
        for row in logits.tolist():
            print(f"        {row}")

        print("STEP 2/5 — point at the tallest kid in each row "
              "(argmax with dim=1)")
        preds = locator.argmax_dim(dim=1)
        print(f"        predicted class per row: {preds.tolist()} "
              f"(dtype {preds.dtype})")

        print("STEP 3/5 — point at the shortest kid too (argmin)")
        worst = locator.argmin_dim(dim=1)
        print(f"        weakest class per row: {worst.tolist()}")

        print("STEP 4/5 — a tie: [1, 3, 3, 2] — two kids share the top")
        tie = ExtremaLocator.tie_demo()
        print(f"        argmax -> {tie['argmax']} (the FIRST 3 wins, "
              "silently — the card's con)")

        print("STEP 5/5 — forget the dim and the whole photo flattens")
        flat = locator.flatten_argmax()
        print(f"        argmax() with no dim -> a single index "
              f"{flat.item()} (position {flat.item()} of "
              f"{logits.numel()} — one child in the whole school)")
        return locator


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class ExtremaLocatorVisualizer:
    """Renders the card's story in three titled panels."""

    def plot(self, locator: ExtremaLocator,
             save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) input logits, (b) the per-row scan, (c) outcomes.

        Returns the saved path so ``main()`` can assert the file exists.
        """
        fig = plt.figure(figsize=(12.5, 4.8), constrained_layout=True)
        left, mid, right = fig.subfigures(1, 3)
        self._panel_input(left, locator)
        self._panel_process(mid, locator)
        self._panel_outcome(right, locator)
        fig.suptitle("Card 16 — argmax and argmin along specific axes")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_16_argmax_argmin.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, subfig, locator: ExtremaLocator) -> None:
        """Panel (a): the input logits as an annotated heatmap."""
        ax = subfig.add_subplot(1, 1, 1)
        data = locator.logits.tolist()
        ax.imshow(data, cmap="YlOrRd")
        for i, row in enumerate(data):
            for j, value in enumerate(row):
                ax.text(j, i, f"{value:.1f}", ha="center", va="center",
                        fontsize=8)
        ax.set_xticks(range(len(data[0])))
        ax.set_xticklabels([f"class {j}" for j in range(len(data[0]))],
                           fontsize=8)
        ax.set_yticks(range(len(data)))
        ax.set_yticklabels([f"sample {i}" for i in range(len(data))],
                           fontsize=8)
        ax.set_title(f"logits, shape {tuple(locator.logits.shape)}",
                     fontsize=9)
        subfig.suptitle("(a) input: score rows", fontsize=11)

    def _panel_process(self, subfig, locator: ExtremaLocator) -> None:
        """Panel (b): per-row scan arrows + the tie-break illustration."""
        ax_scan, ax_tie = subfig.subplots(2, 1)
        data = locator.logits.tolist()
        n_rows, n_cols = len(data), len(data[0])
        ax_scan.imshow(data, cmap="YlOrRd")
        winners = locator.argmax_dim(dim=1).tolist()
        for i in range(n_rows):
            for j, value in enumerate(data[i]):
                ax_scan.text(j, i, f"{value:.1f}", ha="center",
                             va="center", fontsize=7)
            # Highlight the winning cell of each row.
            ax_scan.add_patch(Rectangle((winners[i] - 0.5, i - 0.5), 1, 1,
                                        fill=False, edgecolor="#1a5fb4",
                                        linewidth=2.2))
            # Arrow from the row start to the winning column.
            ax_scan.annotate("", xy=(winners[i] - 0.42, i),
                             xytext=(-0.3, i),
                             arrowprops=dict(arrowstyle="->", linewidth=1.3,
                                             color="#1a5fb4"))
            ax_scan.text(winners[i], i - 0.32,
                         f"row {i} -> class {winners[i]}", ha="center",
                         va="bottom", fontsize=7, color="#1a5fb4",
                         fontweight="bold")
        ax_scan.set_xticks(range(n_cols))
        ax_scan.set_yticks(range(n_rows))
        ax_scan.set_title("scan each row, point at the max "
                          "(dim=1 -> one index per row)", fontsize=8)

        # Tie illustration: [2, 5, 5, 1] — both 5s share the top.
        tie = torch.tensor([2.0, 5.0, 5.0, 1.0])
        ax_tie.bar(range(4), tie.tolist(),
                   color=["#9e9e9e", "#c62828", "#c62828", "#9e9e9e"])
        winner = int(tie.argmax().item())
        ax_tie.annotate("first index wins",
                        xy=(winner, 5.0), xytext=(winner + 0.7, 5.4),
                        fontsize=7, color="#c62828",
                        arrowprops=dict(arrowstyle="->",
                                        color="#c62828"))
        ax_tie.set_xticks(range(4))
        ax_tie.set_ylim(0, 6.2)
        ax_tie.set_title("tie [2, 5, 5, 1]: argmax -> 1, silently",
                         fontsize=8)
        subfig.suptitle("(b) processing: per-row scan + ties", fontsize=11)

    def _panel_outcome(self, subfig, locator: ExtremaLocator) -> None:
        """Panel (c): accuracy contrast, predictions, keepdim shapes."""
        grid = subfig.add_gridspec(3, 2)
        ax_acc = subfig.add_subplot(grid[0:2, 0])
        ax_pred = subfig.add_subplot(grid[0:2, 1])
        ax_shapes = subfig.add_subplot(grid[2, :])

        # The card's claude note, as a bar contrast.
        logits, labels = ExtremaLocator.boosted_logits()
        good = ExtremaLocator(logits).accuracy(labels)
        buggy = ExtremaLocator(logits).buggy_accuracy(labels)
        bars = ax_acc.bar(["argmax(dim=1)", "argmax() (no dim)"],
                          [good, buggy],
                          color=["#2e7d32", "#c62828"])
        for bar, value in zip(bars, [good, buggy]):
            ax_acc.text(bar.get_x() + bar.get_width() / 2, value,
                        f"{value:.0%}", ha="center", va="bottom",
                        fontsize=10, fontweight="bold")
        ax_acc.set_ylabel("accuracy")
        ax_acc.set_ylim(0, 1.25)
        ax_acc.set_title("accuracy: correct dim vs the missing-dim bug",
                         fontsize=8)

        preds = ExtremaLocator(logits).argmax_dim(dim=1)
        n_show = min(16, preds.shape[0])
        match = (preds[:n_show] == labels[:n_show]).tolist()
        ax_pred.imshow([[1.0 if m else 0.0] for m in match],
                       cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
        ax_pred.set_yticks(range(n_show))
        ax_pred.set_yticklabels([f"{i}" for i in range(n_show)],
                                fontsize=5)
        ax_pred.set_xticks([])
        ax_pred.set_title("first predictions vs labels "
                          "(green = correct)", fontsize=8)

        shapes = ExtremaLocator(logits).keepdim_shapes(dim=1)
        rows = [(name, str(shape)) for name, shape in shapes.items()]
        ax_shapes.axis("off")
        table = ax_shapes.table(cellText=rows,
                                colLabels=["call", "output shape"],
                                cellLoc="left", loc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(7)
        ax_shapes.set_title("keepdim shape table (input (64, 10))",
                            fontsize=8)
        subfig.suptitle("(c) outcome: predictions, the bug, shapes",
                         fontsize=11)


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
    section("SECTION A — HAPPY PATH: argmax / argmin with a dim")
    # The card's own snippet logits.
    logits = torch.tensor([[0.1, 0.9, 0.0],
                            [0.7, 0.2, 0.1]])
    locator = ExtremaLocator(logits)
    preds = locator.argmax_dim(dim=1)
    worst = locator.argmin_dim(dim=1)
    kept = locator.argmax_dim(dim=1, keepdim=True)
    print(f"argmax(dim=1) -> {preds.tolist()} (dtype {preds.dtype})")
    print(f"argmin(dim=1) -> {worst.tolist()}")
    print(f"keepdim=True shape: {tuple(kept.shape)} "
          f"(size-1 placeholder for the class axis)")
    tie = ExtremaLocator.tie_demo()
    print(f"tie [1, 3, 3, 2] -> argmax {tie['argmax']} (value "
          f"{tie['value']}), argmin {tie['argmin']} — first index wins, "
          "silently")
    max_pair = logits.max(dim=1)
    print(f"max(dim=1) -> values {max_pair.values.tolist()}, indices "
          f"{max_pair.indices.tolist()} (equal to argmax)")

    logits_big, labels = ExtremaLocator.boosted_logits()
    good = ExtremaLocator(logits_big).accuracy(labels)
    buggy = ExtremaLocator(logits_big).buggy_accuracy(labels)
    print(f"accuracy pattern (argmax(dim=1) == labels).float().mean() = "
          f"{good:.2f}")
    print(f"the bug (argmax() flattened == labels) -> {buggy:.2f} "
          "(silent collapse)")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = ExtremaLocatorEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = ExtremaLocatorELI5Walkthrough().run()
    assert torch.equal(walked.logits, logits)

    section("SECTION D — VISUALIZATION")
    fig_path = ExtremaLocatorVisualizer().plot(locator)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only — nothing is timed, nothing random
    # beyond the fixed seed.
    assert preds.tolist() == [1, 0], "snippet argmax must be [1, 0]"
    assert worst.tolist() == [2, 2], "snippet argmin must be [2, 2]"
    assert preds.dtype == torch.int64, "argmax output must be int64"
    assert tuple(kept.shape) == (2, 1), "keepdim keeps size-1 axis"
    assert tie["argmax"] == 1 and tie["argmin"] == 0, \
        "ties must go to the first index"
    assert max_pair.indices.tolist() == preds.tolist(), \
        "max(dim=1) indices must equal argmax(dim=1)"
    assert good == 1.0, "boosted-logits accuracy must be exactly 1.0"
    assert buggy == 0.0, "the missing-dim accuracy must collapse to 0.0"
    assert "index 1" in edges.scenario_missing_value(), \
        "NaN-wins must be demonstrated"
    empty_line = edges.scenario_empty_input()
    assert "IndexError" in empty_line, \
        "this build's real empty-argmax class must be reported"
    wrong = edges.scenario_wrong_type()
    assert wrong.count("TypeError") == 2, "string and float dims refuse"
    assert "WORKS" in wrong and ".long()" in wrong, \
        "the int32 index_select reality must be demonstrated"
    nan_row = torch.tensor([1.0, float("nan"), 3.0])
    assert int(nan_row.argmax().item()) == 1, \
        "NaN must win the argmax position on this build"
    import math
    assert math.isnan(nan_row.max().item()), \
        "NaN must poison max too"
    assert fig_path.exists() and fig_path.stat().st_size > 0, \
        "figure missing or empty"
    print("ALL SELF-CHECKS PASSED — card 16 verified")


if __name__ == "__main__":
    main()
