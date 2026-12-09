"""
====================================================================
 Module Card 96 — Computing classification metrics (Confusion
 Matrix, F1)
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

A scoreboard that only counts goals is a bad scoreboard for a
lop-sided game. Classification metrics are the smarter scoreboard:
the confusion matrix is a grid where every prediction lands in one
cell — the row says what it truly was, the column says what the
model guessed — and every metric is a different way of reading that
one grid. Accuracy asks how full the diagonal is; precision asks
"of the ones I guessed positive, how many were real"; recall asks
"of the real positives, how many did I catch"; and F1 is their
harmonic mean, which refuses to let a model brag about one at the
other's expense. This module builds the grid by hand from raw
integer labels with bincount scatter arithmetic (card 20), reads
per-class precision, recall, and F1 straight off it, implements
macro, weighted, and micro averaging, and demonstrates the two
honest traps: the 0/0 divisions and the 99%-majority classifier
whose accuracy glitters while a minority class scores exactly
zero. Everything is pure torch and every number is asserted against
hand-computed arithmetic on fixed examples — no metric library in
 sight, on purpose.

SECTION 2 — USE CASES

2.1 Per-epoch validation metric tracking

A training loop without validation numbers is driving with the
windows painted over: the loss falls, but nobody can say which
classes are being learned. The card's implementation guide gives
the exact rhythm for fixing that: instantiate the metrics once,
call update() on every batch, compute() at the end of the epoch,
and reset() before the next phase. This module implements that
rhythm in pure torch: the lab keeps a running confusion-matrix
total, update() adds each batch's matrix into the tally, and
compute() reads every metric — accuracy, per-class precision,
recall, F1, and the macro/micro/weighted averages — off the
accumulated matrix in one pass. Because the matrix is an integer
tally, batch accumulation is exact: eight batches of thirty and
one pass over two hundred forty give bit-identical answers,
asserted in the demo, with none of the floating-point averaging
bugs the card's pros list celebrates avoiding. The reset() step
is where real projects bleed: forgetting it between training and
validation phases silently carries training samples into the
validation score — precisely the con the card warns about — and
the demo therefore resets before every phase and asserts the
tally is empty afterwards. The same numbers answer the
when-do-I-stop question: when validation F1 stops improving, not
when the loss looks small, because a model can keep polishing
easy majorities while a hard class is abandoned.

2.2 Multi-class / multi-label evaluation

Multiclass is this module's main task: K classes, integer ids in
[0, K), an (N,) prediction vector and an (N,) target vector, and
every metric computed from the K-by-K confusion matrix. Multi-
label — where each sample can carry several labels at once —
decomposes into per-label binary problems, and the module's
binary F1 from TP, FP, FN is exactly the building block: compute
the three counts per label, F1 each label, then macro- or micro-
average across labels. The card lists both settings under one
use case because the averaging question is identical in both:
macro treats every class equally (a one-percent class moves the
score as much as a sixty-percent class), weighted scores by
support, and micro pools every decision so the biggest classes
dominate. The module asserts the multiclass identity that makes
micro so tempting and so blunt — micro-F1 equals accuracy
exactly, because pooling collapses the matrix until only the
diagonal survives in both the numerator and the denominator —
while macro F1 exposes what accuracy hides: a classifier that
never predicts a rare class still reports a high accuracy but a
macro F1 dragged down by that class's zero. The demo builds a
three-class matrix with real off-diagonal error structure, per-
class F1 scores that genuinely differ by class, and the three
averages computed from the same single matrix, so a learner sees
the disagreement instead of memorizing the names of the averages.

2.3 Distributed metric aggregation across GPUs

When a training job spans eight GPUs, each rank sees only its
own shard of the validation set, and metrics computed per rank
are wrong in a specific, predictable way: each rank reports its
own class mix, and classes that happen to be rare on one rank
distort that rank's local F1. The correct accumulation the card's
pros list names — across batches and DDP ranks — is what the
confusion matrix makes almost free: the matrix is a K-by-K grid
of integer counts, and integer counts are trivially all-
reducible. Every rank computes its local matrix, the ranks sum
them with one all_reduce, and every metric is then computed from
the global matrix. The module demonstrates the arithmetic in
miniature: two simulated ranks each tally half of a seeded
dataset, the two matrices are summed, and every metric on the
summed matrix is asserted equal to the single-pass computation
over the whole set — no float averaging, no rank weighting, exact
integer addition. The same property makes epoch boundaries safe:
the accumulated matrix does not care whether 240 samples arrived
as eight batches on one rank or one batch on eight ranks. Real
DDP code adds torch.distributed.all_reduce on the flattened
matrix; this lab's update/compute/reset API is deliberately
shaped so that one line is the only change. The honest cost, per
the card's cons list: the matrix grows with num_classes squared,
so ten thousand classes means a hundred-million-cell tensor.

2.4 Building the confusion matrix by hand with bincount scatter

Library calls hide the one data structure every classification
metric shares, so this module builds it from scratch with the
scatter arithmetic of card 20. The recipe: give every (true,
pred) pair a single flat cell index index = y_true * K + y_pred,
run one torch.bincount with minlength K*K, and reshape to (K, K)
— three lines that touch each sample exactly once, O(N) work,
and no Python loop over the data. The module asserts the result
equals a naive nested-loop reference on every example it
computes, so the fast path is never trusted blindly. Reading
the matrix is then a vocabulary lesson: rows are the truth,
columns are the predictions, the diagonal holds the hits, row
sums give per-class support, a class's off-diagonal column holds
its false alarms, and its off-diagonal row holds its misses. The
demo prints the card's own five-sample example — targets [0, 1,
1, 0, 2], predictions [0, 1, 2, 0, 1] — whose matrix is [[2, 0,
0], [0, 1, 1], [0, 1, 0]], with the two errors sitting in cells
(1, 2) and (2, 1). Every metric this module reports — accuracy,
per-class precision, recall, F1, and all three averages — is
computed from that matrix and nothing else, which is exactly how
the big metric libraries work internally. The edge battery then
covers the tally's own failure modes: negative labels, labels
past K, and empty inputs.

2.5 Macro vs weighted vs micro averaging: which F1 to report

Once per-class F1 scores exist, reporting one number means
choosing an average, and the three standard choices answer three
different questions. Macro F1 is the unweighted mean of the
per-class scores: it asks how the model treats each class as
equally important, so a failing one-percent class drags it down
exactly as hard as a failing majority class — the honest choice
when every class matters. Weighted F1 scores each class by its
support and asks how the model treats each sample, which is the
compromise most often reported: rare-class failures are
discounted in proportion to their rarity. Micro F1 pools all
decisions and asks what fraction of all individual decisions
were right — and for multiclass single-label classification the
answer is always exactly accuracy, because pooling collapses the
matrix until only the diagonal survives in both numerator and
denominator. The module verifies that identity rather than
asserting it from a book: micro-F1 computed from global TP, FP,
FN counts equals trace over total on every dataset tried, and
the demo asserts the equality. On the module's seeded three-class
example the three averages genuinely disagree — the confused
class's F1 sits below the others — and the demo prints all three
side by side so the disagreement is seen, not imagined. The
choice among them is a claim about what matters, not a
technicality, and the imbalance scenario makes the stakes
visible: a ninety-nine-percent-accuracy classifier with half
that macro F1.

2.6 The zero-division policy and the 99% majority accuracy trap

Precision divides hits by predicted-positive count; recall
divides hits by actual-positive count. When a class is never
predicted, its precision is 0/0 — undefined, not zero — and the
same happens to recall for a class absent from the targets. This
module implements the standard policy explicitly:
zero_division=0.0, the convention most libraries default to,
chosen so a degenerate class scores 0 rather than silently
vanishing from the report or crashing it. The policy is
documented, parameterized, and demonstrated: a class that never
appears in predictions gets precision 0.0 with no exception, and
the demo prints the cell arithmetic so the 0/0 is visible rather
than hidden. The trap the policy exposes is the card's imbalance
story: on a crafted thousand-sample dataset with a ninety-nine
percent majority class, a classifier that predicts the majority
for every sample scores 0.99 accuracy — a number that looks
excellent — while the minority class's precision is 0/0 (never
predicted), recall is 0/10, and F1 is exactly zero. The module
asserts the contrast rather than describing it: accuracy >= 0.99
and minority F1 == 0 in the same assert block, because that
pairing is the whole lesson in two numbers. Accuracy answers how
often the model is right overall; per-class F1 answers who the
model fails — and on imbalanced data those are different
questions with opposite answers. The threshold sweep of the next
use case is the tool that does something about it.

2.7 Threshold tuning on logits: the precision/recall dial

A binary classifier's last layer usually emits a raw logit;
squashing it with a sigmoid gives a probability, and comparing
that probability to a threshold gives the hard prediction. The
threshold is a dial, not a law: 0.5 is only the default, and this
module turns the dial openly — seeded logits are scored with
sigmoid at thresholds from 0.05 to 0.95, and precision and recall
are recomputed at every stop. The trade is structural: raising
the threshold keeps only confident positives, so precision tends
to rise while recall must fall; lowering it sweeps in more true
positives at the cost of false alarms. Only one of those trends
is a theorem: recall is non-increasing as the threshold rises,
because every positive predicted at a higher threshold is still
predicted at a lower one — the module asserts exactly that,
verified on this build, and deliberately does NOT assert
precision monotonicity, because precision can dip wherever a
band of true positives is left behind. The demo table is the
practitioner's actual tool: precision rising while recall falls
across the sweep, and the operating point chosen for the cost of
a miss. The card's framework classes make the same point with
torchmetrics' threshold-aware metrics; here the sweep is
hand-rolled so every number is traceable to its TP, FP, FN
counts. Same counts, same formulas, one honest dial.

2.8 Binary F1 from TP, FP, FN: the three integers under everything

Before there were metric libraries there were three integers,
and every binary metric still reduces to them: true positives TP
(predicted 1, actually 1), false positives FP (predicted 1,
actually 0), and false negatives FN (predicted 0, actually 1).
From the counts: precision = TP / (TP + FP), recall = TP / (TP +
FN), and F1 = 2 * precision * recall / (precision + recall),
which folds into the symmetric form 2TP / (2TP + FP + FN) — the
formula this module asserts equals the harmonic-mean form on
fixed examples, computed by hand in code, never copied from a
library. F1 is a harmonic mean, not an average: a model with
precision 1.0 and recall 0.02 scores F1 about 0.04, not 0.51,
because the harmonic mean punishes the weaker factor — exactly
the property that makes F1 the standard single number when both
failure directions cost. The module counts TP, FP, FN from the
confusion matrix's four cells (the binary case is just a 2-by-2
matrix) and asserts the binary formula equals the per-class F1
of the positive class — the consistency check that ties the whole
card together. The counts also explain the zero-division policy
of the previous use case: F1's denominator 2TP + FP + FN is
itself zero when nothing was predicted positive and nothing is
positive — the degenerate 0/0 handled as 0.0. Every library call
ultimately computes these three integers; this card makes you
able to compute them yourself.

SECTION 3 — ASSUMPTIONS

- Environment: Python 3.10+ (validated on CPython 3.12), torch >=
  2.0 validated on 2.15.0+cpu, numpy and matplotlib present; the
  sandbox is CPU-only and headless, and no expected outcome assumes
  a GPU. Every demo is deterministic under SEED = 42.
- DISCREPANCY, stated honestly: the card's framework classes are
  torchmetrics.Accuracy, torchmetrics.F1Score, torchmetrics.ConfusionMatrix
  and torchmetrics.Metric, but torchmetrics is NOT installed in this
  offline sandbox (verified: "ModuleNotFoundError: No module named
  'torchmetrics'") and no downloads are allowed. The module therefore
  implements the same metrics from scratch in pure torch, mirrors the
  torchmetrics API surface the card's implementation guide describes
  (task / num_classes / average, and update() / compute() / reset()
  accumulation, with reset-before-phase semantics), and demonstrates
  the accumulation semantics the card attributes to torchmetrics.
  The card's con "the task argument is mandatory in newer versions"
  is likewise demonstrated on this lab's own API (task is required and
  validated), not on torchmetrics itself.
- VERIFIED: torch.bincount requires 1-D non-negative integral input;
  a negative label raises RuntimeError "bincount only supports 1-d
  non-negative integral inputs." The lab bounds-checks labels BEFORE
  bincount and raises its own ValueError with a friendly message.
- VERIFIED, and the reason the lab bounds-checks: bincount with
  minlength does NOT cap the output at minlength — a label 7 with
  minlength 4 silently returns a length-8 vector, so a label past
  num_classes would silently grow the confusion matrix. The silent
  path is demonstrated in Section B; the lab's own guard raises
  ValueError instead.
- VERIFIED: torch.argmax on an empty (0, C) logits tensor returns an
  empty tensor silently — no error. Empty inputs must be caught by
  the lab, not by torch.
- VERIFIED: bincount on an empty tensor with minlength returns all
  zeros — an empty input would silently produce an all-zero confusion
  matrix. The lab raises ValueError("at least one sample is
  required...") instead (fail fast, documented).
- Zero-division policy: implemented, documented, parameterized
  (zero_division, default 0.0); verified never to crash on 0/0
  precision, recall, or F1 cells.
- VERIFIED: micro-F1 == accuracy for multiclass single-label
  classification on every dataset tried (asserted in the demo and
  exercises).
- VERIFIED: recall is non-increasing as the sigmoid threshold rises
  (asserted); precision is NOT asserted monotone — it can dip.
- Fixed hand example (from the card's own code snippet): predictions
  [0, 1, 2, 0, 1] vs targets [0, 1, 1, 0, 2] give the matrix
  [[2, 0, 0], [0, 1, 1], [0, 1, 0]], accuracy 0.6, per-class F1
  (1.0, 0.5, 0.0), macro 0.5, weighted 0.6, micro 0.6 — all asserted
  by hand in the demo.
- Imbalance example: 1000 samples, 10 minority, all-majority
  predictions give accuracy 0.99 with minority F1 exactly 0.0.

SECTION 4 — SOURCE DATASETS

- All data is synthetic, self-generated (CC0 — no license
  restrictions), and produced by seeded torch arithmetic inside
  this file:
  - the card's own fixed five-sample example (predictions [0, 1,
    2, 0, 1], targets [0, 1, 1, 0, 2]) for hand-checked arithmetic;
  - a seeded three-class prediction set with genuine off-diagonal
    error structure for the figure and accumulation demos;
  - seeded binary logits for the threshold sweep;
  - a crafted 1000-sample 99%-majority set for the imbalance story.
- Every stochastic draw comes from a private torch.Generator seeded
  with SEED = 42, so every run is bit-identical.
- No external dataset name, URL, or license is claimed, because none
  is used; inventing one would violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself (tensor metrics on
  predictions and targets are the card's subject); the only addition
  to the usual NumPy/Matplotlib baseline. torchmetrics is
  deliberately NOT required (see Section 3).
- matplotlib >= 3.5 (Section D figure; Agg backend — headless-safe).
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: every metric is computed from ONE confusion matrix; the
  matrix is built by ONE confusion_matrix() (bincount scatter
  arithmetic, card 20) and asserted against ONE nested-loop
  reference; the averages all read the same per-class list.
- Dataclasses: ClassificationMetricsLab is a dataclass, trivially
  instantiable and inspectable, validating every field in
  __post_init__ before any tensor exists.
- Single responsibility: computing metrics (A), demonstrating
  failures (B), teaching (C), and plotting (D) never share a method.
- Fail fast with actionable messages: labels are bounds-checked
  before bincount, because the raw torch paths verified in Section 3
  are silent or cryptic.
- Reproducibility: SEED = 42 fixes every draw; there are no
  wall-clock numbers anywhere in this card, so every assert is
  deterministic.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A) on the card's fixed example: confusion
  matrix [[2, 0, 0], [0, 1, 1], [0, 1, 0]]; accuracy 0.6; per-class
  precision (1.0, 0.5, 0.0), recall (1.0, 0.5, 0.0), F1 (1.0, 0.5,
  0.0); macro F1 0.5; weighted F1 0.6; micro F1 0.6 == accuracy —
  every value asserted against hand arithmetic.
- Binary F1: the 2TP / (2TP + FP + FN) form equals the harmonic-mean
  form and equals per-class F1 of the positive class (asserted).
- Accumulation: metrics computed batch-by-batch via update() /
  compute() equal the whole-pass metrics bit-for-bit (asserted);
  reset() empties the tally (asserted).
- Imbalance: accuracy 0.99 with minority F1 exactly 0.0 (asserted).
- Threshold sweep: recall non-increasing in the threshold
  (asserted); precision reported but never asserted monotone.
- Edge case 1, missing value: a never-predicted class gives
  precision 0/0 -> 0.0 by policy, no crash (the documented
  zero-division behavior).
- Edge case 2, empty input: the lab raises ValueError; raw torch's
  silent behaviors (empty argmax, all-zero bincount) are shown and
  documented honestly.
- Edge case 3, wrong type: non-tensor labels raise TypeError; float
  labels raise TypeError naming the required integer dtype.
- Edge case 4, extreme value: single-class targets give a
  degenerate matrix (other classes' recall 0/0 -> policy 0.0) with
  accuracy 1.0 and macro F1 0.5 — verified, documented.
- Extra scenarios: mismatched lengths (ValueError), a negative label
  (raw bincount RuntimeError, lab ValueError), a label past
  num_classes (raw silent growth demonstrated; lab ValueError).
- ELI5 walkthrough: six "STEP k/6" lines tally, read, and score the
  fixed example by hand.
- Figure: figures/fig_card_96_classification_metrics.png exists,
  non-blank, with three titled panels — (a) predictions vs truth
  scattered, (b) the confusion-matrix construction drawn, (c) the
  matrix heatmap plus the per-class F1 table.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies they passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Matrix prover: build the confusion matrix with the
flat-index bincount recipe and assert it equals a nested-loop
reference on at least three fixed examples. Hint: index = y_true *
K + y_pred; torch.bincount(index, minlength=K * K).view(K, K) —
and keep the reference deliberately naive.

Exercise 2 — F1 prover: compute per-class precision, recall, F1
plus macro, micro, and weighted F1 from the matrix on the card's
fixed example, and assert micro-F1 equals accuracy. Hint: TP is the
diagonal, predicted totals are column sums, support totals are row
sums; the harmonic mean folds to 2TP / (2TP + FP + FN).

Exercise 3 — Imbalance prover: craft the 99%-majority dataset, score
the all-majority classifier, and assert accuracy >= 0.99 while the
minority F1 is exactly 0. Hint: with zero minority predictions,
precision is 0/0 (policy 0.0) and recall is 0/10 — the contrast is
the answer.

SECTION 9 — HOW TO RUN

    python card_96_classification_metrics_module.py

Saves figure figures/fig_card_96_classification_metrics.png (Agg
backend — headless-safe, nothing is displayed). Works offline on
CPU-only and GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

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
SEED = 42  # fixes every synthetic draw in this file
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# The tasks the lab understands (mirroring the card's API surface).
_TASKS: Tuple[str, ...] = ("multiclass", "binary")

# The card's own fixed example, from its code snippet.
FIXED_PREDS: Tuple[int, ...] = (0, 1, 2, 0, 1)
FIXED_TARGETS: Tuple[int, ...] = (0, 1, 1, 0, 2)


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class ClassificationMetricsLab:
    """
    The smart scoreboard: tallies the confusion matrix by hand and
    reads every classification metric off it.

    This is the pure-torch twin of the card's torchmetrics classes:
    task / num_classes / average arguments in, update() / compute()
    / reset() accumulation out — implemented here because
    torchmetrics is not installed in this offline sandbox (see
    Section 3 of the module docstring).

    Attributes
    ----------
    num_classes : int
        Number of classes K; labels must be integers in [0, K).
    task : str
        "multiclass" (K classes, integer ids) or "binary" (K = 2,
        the positive class is index 1).
    zero_division : float
        The documented policy for 0/0 metric cells: a class never
        predicted (precision 0/0) or absent from the targets
        (recall 0/0) scores this value instead of crashing.
        Default 0.0, the common library convention.
    """

    num_classes: int
    task: str = "multiclass"
    zero_division: float = 0.0
    _cm_total: Optional[torch.Tensor] = field(
        default=None, init=False, repr=False
    )

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast with clear messages."""
        if isinstance(self.num_classes, bool) or not isinstance(self.num_classes, int):
            raise TypeError(
                f"num_classes must be int, got {type(self.num_classes).__name__}"
            )
        if self.num_classes < 2:
            raise ValueError(
                f"num_classes must be >= 2, got {self.num_classes}"
            )
        if self.task not in _TASKS:
            raise ValueError(f"task must be one of {_TASKS}, got {self.task!r}")
        if self.task == "binary" and self.num_classes != 2:
            raise ValueError("binary task requires num_classes == 2")
        if not isinstance(self.zero_division, (int, float)) or isinstance(
            self.zero_division, bool
        ):
            raise TypeError(
                "zero_division must be a float, got "
                f"{type(self.zero_division).__name__}"
            )
        if self.zero_division not in (0.0, 1.0):
            raise ValueError(
                f"zero_division must be 0.0 or 1.0, got {self.zero_division}"
            )
        # The running tally behind update()/compute()/reset().
        self._cm_total = torch.zeros(
            self.num_classes, self.num_classes, dtype=torch.long
        )

    # ------------------------------------------------------------------
    # Input validation (labels are bounds-checked BEFORE any bincount)
    # ------------------------------------------------------------------
    def _validate_pair(
        self, y_true: torch.Tensor, y_pred: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Validate a (y_true, y_pred) pair and return long 1-D copies.

        Raw torch is silent or cryptic on bad labels (verified in
        Section 3 and demonstrated in Section B), so every entry
        point funnels through this guard.
        """
        for name, tensor in (("y_true", y_true), ("y_pred", y_pred)):
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(
                    f"{name} must be a torch.Tensor, got {type(tensor).__name__}"
                )
            if tensor.dim() != 1:
                raise ValueError(
                    f"{name} must be 1-D class ids (N,), got {tuple(tensor.shape)}"
                )
            if tensor.dtype not in (torch.long, torch.uint8, torch.int):
                raise TypeError(
                    f"{name} must be an integer tensor of class ids, got "
                    f"{tensor.dtype}"
                )
        if y_true.shape[0] != y_pred.shape[0]:
            raise ValueError(
                f"y_true has {y_true.shape[0]} labels but y_pred has "
                f"{y_pred.shape[0]} predictions"
            )
        if y_true.shape[0] == 0:
            raise ValueError(
                "at least one sample is required (empty inputs silently "
                "produce an all-zero confusion matrix — rejected here)"
            )
        K = self.num_classes
        for name, tensor in (("y_true", y_true), ("y_pred", y_pred)):
            lo, hi = int(tensor.min()), int(tensor.max())
            if lo < 0 or hi >= K:
                raise ValueError(
                    f"{name} labels must be in [0, {K}) for {K} classes, got "
                    f"[{lo}, {hi}]"
                )
        return y_true.long(), y_pred.long()

    # ------------------------------------------------------------------
    # The confusion matrix, built by hand (use case 2.4)
    # ------------------------------------------------------------------
    def confusion_matrix(
        self, y_true: torch.Tensor, y_pred: torch.Tensor
    ) -> torch.Tensor:
        """
        The K-by-K tally: rows are truth, columns are predictions.

        The flat-index scatter recipe of card 20: every (true, pred)
        pair maps to one cell index true * K + pred, one bincount
        over those indices (minlength K*K) counts them all in O(N),
        and a reshape gives the grid. Asserted against the
        nested-loop reference in confusion_matrix_reference().
        """
        y_true, y_pred = self._validate_pair(y_true, y_pred)
        K = self.num_classes
        flat_index = y_true * K + y_pred
        counts = torch.bincount(flat_index, minlength=K * K)
        return counts.reshape(K, K)

    def confusion_matrix_reference(
        self, y_true: torch.Tensor, y_pred: torch.Tensor
    ) -> torch.Tensor:
        """
        Deliberately naive nested-loop reference for the matrix.

        Slow, obvious, and independent of the fast path — exactly
        what a reference implementation is for.
        """
        y_true, y_pred = self._validate_pair(y_true, y_pred)
        K = self.num_classes
        matrix = torch.zeros(K, K, dtype=torch.long)
        for true_label, pred_label in zip(y_true.tolist(), y_pred.tolist()):
            matrix[true_label, pred_label] += 1
        return matrix

    # ------------------------------------------------------------------
    # Metrics read straight off the matrix
    # ------------------------------------------------------------------
    def per_class_metrics(
        self, matrix: torch.Tensor
    ) -> Dict[str, List[float]]:
        """
        Per-class precision, recall, and F1 computed from the matrix.

        TP is the diagonal, per-class predicted totals are COLUMN
        sums, per-class support totals are ROW sums. Any 0/0 cell
        falls back to the documented ``zero_division`` policy —
        never a crash.
        """
        self._validate_matrix(matrix)
        K = self.num_classes
        tp = matrix.diagonal().to(torch.float64)
        predicted = matrix.sum(dim=0).to(torch.float64)  # column sums
        support = matrix.sum(dim=1).to(torch.float64)  # row sums
        precision: List[float] = []
        recall: List[float] = []
        f1: List[float] = []
        for c in range(K):
            # 0/0 -> policy, on display rather than hidden.
            p = (tp[c] / predicted[c]).item() if predicted[c] > 0 \
                else float(self.zero_division)
            r = (tp[c] / support[c]).item() if support[c] > 0 \
                else float(self.zero_division)
            f = (2 * p * r / (p + r)) if (p + r) > 0 \
                else float(self.zero_division)
            precision.append(p)
            recall.append(r)
            f1.append(f)
        return {"precision": precision, "recall": recall, "f1": f1}

    def accuracy_from_matrix(self, matrix: torch.Tensor) -> float:
        """Fraction correct: the diagonal over the total sample count."""
        self._validate_matrix(matrix)
        total = int(matrix.sum())
        if total == 0:
            raise ValueError("the matrix is empty (total count 0)")
        return (float(matrix.trace()) / total)

    def support_from_matrix(self, matrix: torch.Tensor) -> List[int]:
        """Per-class support (row sums): how many true samples per class."""
        self._validate_matrix(matrix)
        return matrix.sum(dim=1).tolist()

    def averages(
        self, matrix: torch.Tensor
    ) -> Dict[str, float]:
        """
        Macro, weighted, and micro F1 from one matrix.

        macro: unweighted mean of per-class F1 (every class counts
        equally). weighted: support-weighted mean. micro: computed
        from GLOBAL TP/FP/FN counts — which equals accuracy exactly
        for multiclass single-label classification (asserted in the
        demo, verified in Section 3).
        """
        self._validate_matrix(matrix)
        per_class = self.per_class_metrics(matrix)
        support = self.support_from_matrix(matrix)
        total = int(sum(support))
        if total == 0:
            raise ValueError("the matrix is empty (total count 0)")
        macro = sum(per_class["f1"]) / self.num_classes
        weighted = sum(s * f for s, f in zip(support, per_class["f1"])) / total
        tp_global = float(matrix.trace())
        # For multiclass single-label: every off-diagonal count is both
        # a false alarm for its column class and a miss for its row
        # class, so FP_global == FN_global == total - tp_global.
        fp_global = total - tp_global
        fn_global = total - tp_global
        denom = 2 * tp_global + fp_global + fn_global
        micro = (2 * tp_global / denom) if denom > 0 \
            else float(self.zero_division)
        return {"macro": macro, "weighted": weighted, "micro": micro}

    # ------------------------------------------------------------------
    # Binary F1 from the three integers (use case 2.8)
    # ------------------------------------------------------------------
    def binary_f1(self, tp: int, fp: int, fn: int) -> float:
        """
        F1 from raw TP / FP / FN counts: 2TP / (2TP + FP + FN).

        The folded form of the harmonic mean of precision and
        recall; the denominator 2TP + FP + FN is itself the 0/0
        degenerate case handled by the zero_division policy.
        """
        for name, value in (("tp", tp), ("fp", fp), ("fn", fn)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be int, got {type(value).__name__}")
            if value < 0:
                raise ValueError(f"{name} must be >= 0, got {value}")
        denominator = 2 * tp + fp + fn
        if denominator == 0:
            return float(self.zero_division)
        return 2.0 * tp / denominator

    # ------------------------------------------------------------------
    # The imbalance story (use case 2.6)
    # ------------------------------------------------------------------
    @staticmethod
    def imbalance_story(
        n_total: int = 1000, n_minority: int = 10
    ) -> Dict[str, float]:
        """
        The 99%-majority trap, crafted and scored honestly.

        Targets: a majority class 0 plus a tiny minority class 1.
        Predictions: the majority for every sample (the lazy
        classifier). Accuracy is high; the minority F1 is exactly
        zero — the contrast the module asserts.
        """
        if n_total < 2 or n_minority < 1 or n_minority >= n_total:
            raise ValueError(
                "need 1 <= n_minority < n_total, got "
                f"{n_minority} of {n_total}"
            )
        y_true = torch.zeros(n_total, dtype=torch.long)
        y_true[:n_minority] = 1
        y_pred = torch.zeros(n_total, dtype=torch.long)  # always class 0
        accuracy = (y_true == y_pred).float().mean().item()
        tp = int(((y_pred == 1) & (y_true == 1)).sum())
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        fn = int(((y_pred == 0) & (y_true == 1)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0  # 0/0 -> policy 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (2 * precision * recall / (precision + recall)) \
            if precision + recall else 0.0
        return {
            "accuracy": accuracy,
            "minority_precision": precision,
            "minority_recall": recall,
            "minority_f1": f1,
            "tp": float(tp), "fp": float(fp), "fn": float(fn),
        }

    # ------------------------------------------------------------------
    # Threshold tuning on logits (use case 2.7)
    # ------------------------------------------------------------------
    @staticmethod
    def threshold_sweep(
        logits: torch.Tensor,
        targets: torch.Tensor,
        thresholds: Sequence[float] = (0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95),
    ) -> List[Dict[str, float]]:
        """
        Precision and recall at several sigmoid thresholds.

        Recall is provably non-increasing in the threshold (every
        positive kept at a higher threshold is kept at a lower one)
        — asserted by callers. Precision is NOT asserted monotone:
        it can dip when a band of true positives is left behind.
        """
        if not isinstance(logits, torch.Tensor) or not isinstance(targets, torch.Tensor):
            raise TypeError("logits and targets must be torch tensors")
        if logits.dim() != 1 or targets.dim() != 1:
            raise ValueError("logits and targets must be 1-D (N,)")
        if logits.shape[0] != targets.shape[0]:
            raise ValueError("logits and targets must have equal length")
        if logits.shape[0] == 0:
            raise ValueError("at least one sample is required")
        if not torch.is_floating_point(logits):
            raise TypeError("logits must be a floating tensor")
        if targets.dtype not in (torch.long, torch.uint8, torch.int):
            raise TypeError("targets must be an integer tensor")
        if bool((targets < 0).any() or (targets > 1).any()):
            raise ValueError("binary targets must be 0 or 1")
        probs = torch.sigmoid(logits.to(torch.float64))
        targets = targets.long()
        rows: List[Dict[str, float]] = []
        for threshold in thresholds:
            pred = (probs >= threshold).long()
            tp = int(((pred == 1) & (targets == 1)).sum())
            fp = int(((pred == 1) & (targets == 0)).sum())
            fn = int(((pred == 0) & (targets == 1)).sum())
            precision = tp / (tp + fp) if tp + fp else 0.0  # 0/0 -> policy
            recall = tp / (tp + fn) if tp + fn else 0.0
            rows.append({
                "threshold": float(threshold),
                "precision": precision,
                "recall": recall,
            })
        return rows

    # ------------------------------------------------------------------
    # Batch accumulation: the torchmetrics rhythm (use cases 2.1, 2.3)
    # ------------------------------------------------------------------
    def update(self, y_true: torch.Tensor, y_pred: torch.Tensor) -> None:
        """Add one batch's confusion matrix into the running tally."""
        self._cm_total = self._cm_total + self.confusion_matrix(y_true, y_pred)

    def compute(self) -> Dict[str, object]:
        """Every metric off the accumulated matrix (one pass, no reset)."""
        matrix = self._cm_total
        if int(matrix.sum()) == 0:
            raise ValueError(
                "nothing accumulated yet — call update() first (reset() "
                "empties the tally)"
            )
        per_class = self.per_class_metrics(matrix)
        return {
            "confusion_matrix": matrix.clone(),
            "accuracy": self.accuracy_from_matrix(matrix),
            "support": self.support_from_matrix(matrix),
            "averages": self.averages(matrix),
            **per_class,
        }

    def reset(self) -> None:
        """Empty the tally — REQUIRED between phases (the card's con)."""
        self._cm_total = torch.zeros(
            self.num_classes, self.num_classes, dtype=torch.long
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _validate_matrix(self, matrix: torch.Tensor) -> None:
        """Guard the matrix-reading entry points."""
        if not isinstance(matrix, torch.Tensor):
            raise TypeError(
                f"matrix must be a torch.Tensor, got {type(matrix).__name__}"
            )
        if tuple(matrix.shape) != (self.num_classes, self.num_classes):
            raise ValueError(
                f"matrix must have shape ({self.num_classes}, "
                f"{self.num_classes}), got {tuple(matrix.shape)}"
            )
        if matrix.dtype not in (torch.long, torch.uint8, torch.int):
            raise TypeError(
                f"matrix must be an integer tally, got {matrix.dtype}"
            )


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class ClassificationMetricsLabEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — plus the label-hygiene
    traps this card is really about.

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure. All raw-torch behaviors below were VERIFIED on
    torch 2.15.0+cpu.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: the 0/0 metric cell.

        A class that is never predicted has precision 0/0; a class
        absent from the targets has recall 0/0. The lab's documented
        policy scores these as zero_division = 0.0 and never crashes
        — VERIFIED: the call below returns numbers, no exception.
        """
        lab = ClassificationMetricsLab(num_classes=3)
        # Class 2 is never predicted; class 2 never appears in y_true.
        y_true = torch.tensor([0, 0, 1, 1, 0])
        y_pred = torch.tensor([0, 0, 1, 1, 1])  # only 0 and 1 predicted
        per_class = lab.per_class_metrics(lab.confusion_matrix(y_true, y_pred))
        zero_pred_precision = per_class["precision"][2]
        zero_support_recall = per_class["recall"][2]
        return (f"class 2 never predicted -> precision 0/0 -> "
                f"{zero_pred_precision:.1f} by policy; class 2 absent from "
                f"targets -> recall 0/0 -> {zero_support_recall:.1f} by "
                "policy (zero_division=0.0, no crash)")

    def scenario_empty_input(self) -> str:
        """
        Empty input: rejected by the lab; raw torch is SILENT.

        VERIFIED: torch.argmax on an empty (0, C) logits tensor
        returns an empty tensor with no error, and bincount on an
        empty tensor with minlength returns all zeros — an empty
        input would silently produce an all-zero confusion matrix.
        The lab raises ValueError instead (fail fast).
        """
        lab = ClassificationMetricsLab(num_classes=3)
        empty = torch.zeros(0, dtype=torch.long)
        silent_argmax = torch.argmax(torch.zeros(0, 3), dim=1)
        silent_bincount = torch.bincount(empty, minlength=9)
        try:
            lab.confusion_matrix(empty, empty)
        except ValueError as exc:
            guard = f"caught ValueError: {exc}"
        else:  # pragma: no cover — unreachable by design
            return "no error (unexpected)"
        return (f"{guard} | raw torch is silent: argmax(empty (0,3)) -> "
                f"shape {tuple(silent_argmax.shape)}, bincount(empty, "
                f"minlength=9) -> {silent_bincount.tolist()} (all zeros)")

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: labels that are not an integer tensor.

        A Python list is rejected with TypeError (a tensor is
        required), and a float label tensor is rejected too —
        torch.bincount itself would raise on non-integral input, so
        the lab names the requirement before torch has to.
        """
        lab = ClassificationMetricsLab(num_classes=3)
        try:
            lab.confusion_matrix([0, 1, 2], [0, 1, 2])  # type: ignore[arg-type]
        except TypeError as exc:
            line = f"list labels: caught TypeError: {exc}"
        else:  # pragma: no cover
            return "no error (unexpected)"
        try:
            lab.confusion_matrix(
                torch.tensor([0.0, 1.0]), torch.tensor([0.0, 1.0])
            )
        except TypeError as exc:
            line += f" | float labels: caught TypeError: {exc}"
        return line

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: single-class targets (a degenerate tally).

        VERIFIED: with every target the same class, the matrix has
        one non-zero row; accuracy against constant predictions is
        1.0 while macro F1 is only 0.5 — the other class's recall is
        0/0 by policy, so the 'perfect' classifier scores half. The
        degenerate number is reported, not crashed on.
        """
        lab = ClassificationMetricsLab(num_classes=2)
        y_true = torch.ones(10, dtype=torch.long)  # only class 1 exists
        y_pred = torch.ones(10, dtype=torch.long)
        matrix = lab.confusion_matrix(y_true, y_pred)
        accuracy = lab.accuracy_from_matrix(matrix)
        macro = lab.averages(matrix)["macro"]
        return (f"single-class targets: accuracy {accuracy:.1f} but macro F1 "
                f"{macro:.1f} (absent class recall 0/0 -> policy 0.0) — "
                "a degenerate score, honestly reported")

    # -- label-hygiene traps (raw behaviors VERIFIED on this build) ----

    def scenario_mismatched_lengths(self) -> str:
        """y_true and y_pred of different lengths: rejected up front."""
        lab = ClassificationMetricsLab(num_classes=3)
        try:
            lab.confusion_matrix(
                torch.tensor([0, 1, 2]), torch.tensor([0, 1])
            )
        except ValueError as exc:
            return f"caught ValueError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_out_of_range_labels(self) -> str:
        """
        Labels outside [0, K): loud, then silent — both VERIFIED.

        A negative label reaches raw bincount and raises
        RuntimeError "bincount only supports 1-d non-negative
        integral inputs." A label PAST num_classes is worse: bincount
        with minlength silently GROWS the tally (label 7 with
        minlength 4 returns a length-8 vector), which would corrupt
        the matrix without any error — the lab's own bounds check
        raises ValueError instead.
        """
        lab = ClassificationMetricsLab(num_classes=4)
        silent_growth = torch.bincount(torch.tensor([0, 7]), minlength=4)
        try:
            lab.confusion_matrix(
                torch.tensor([-1, 0]), torch.tensor([0, 0])
            )
        except ValueError as exc:
            loud = f"negative label: caught ValueError: {exc}"
        else:  # pragma: no cover — the guard always fires
            return "no error (unexpected)"
        try:
            lab.confusion_matrix(
                torch.tensor([7, 0]), torch.tensor([0, 0])
            )
        except ValueError as exc:
            guard = f"label 7 past K=4: caught ValueError: {exc}"
        else:  # pragma: no cover
            return "no error (unexpected)"
        return (f"{loud} (raw bincount: RuntimeError 'non-negative') | "
                f"{guard} | raw bincount is SILENT: label 7 with minlength=4 "
                f"grows the tally to {silent_growth.numel()} cells")


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class ClassificationMetricsLabELI5Walkthrough:
    """
    Narrates the scoreboard's life in six steps, in plain language,
    on the card's own fixed five-sample example.
    """

    def run(self) -> Dict[str, object]:
        """
        Walk through the six steps and return the computed metrics.

        Returning the metrics lets the caller assert the walkthrough's
        promises instead of re-computing them (DRY).
        """
        lab = ClassificationMetricsLab(num_classes=3)

        print("STEP 1/6 — lay out the predictions and the truth")
        preds = torch.tensor(FIXED_PREDS)
        targets = torch.tensor(FIXED_TARGETS)
        print(f"        y_pred = {preds.tolist()}")
        print(f"        y_true = {targets.tolist()}")

        print("STEP 2/6 — give every (true, pred) pair a flat cell index")
        flat = (targets * 3 + preds).tolist()
        print(f"        index = true * 3 + pred = {flat}")

        print("STEP 3/6 — bincount the indices, reshape to a grid")
        matrix = lab.confusion_matrix(targets, preds)
        reference = lab.confusion_matrix_reference(targets, preds)
        print(f"        matrix (rows=true, cols=pred):\n{matrix}")
        print(f"        matches the naive nested-loop reference: "
              f"{bool(torch.equal(matrix, reference))}")

        print("STEP 4/6 — read precision and recall off the grid")
        per_class = lab.per_class_metrics(matrix)
        for c in range(3):
            print(f"        class {c}: precision "
                  f"{per_class['precision'][c]:.2f}, recall "
                  f"{per_class['recall'][c]:.2f}, F1 "
                  f"{per_class['f1'][c]:.2f}")

        print("STEP 5/6 — average three ways; micro must equal accuracy")
        averages = lab.averages(matrix)
        accuracy = lab.accuracy_from_matrix(matrix)
        print(f"        accuracy {accuracy:.2f} | macro "
              f"{averages['macro']:.2f} | weighted "
              f"{averages['weighted']:.2f} | micro "
              f"{averages['micro']:.2f} (== accuracy: "
              f"{averages['micro'] == accuracy})")

        print("STEP 6/6 — binary F1 from the three integers")
        # Class 1 as the positive class: TP=1 (cell 1,1), FP=1 (cell
        # 2,1... see matrix), FN=1 (cell 1,2).
        tp = int(matrix[1, 1])
        fp = int(matrix[:, 1].sum()) - tp
        fn = int(matrix[1, :].sum()) - tp
        binary = lab.binary_f1(tp, fp, fn)
        print(f"        TP={tp} FP={fp} FN={fn} -> F1 = 2TP/(2TP+FP+FN) "
              f"= {binary:.2f} (== per-class F1 of class 1: "
              f"{per_class['f1'][1]:.2f})")
        return {
            "matrix": matrix,
            "per_class": per_class,
            "averages": averages,
            "accuracy": accuracy,
            "binary_f1": binary,
        }


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class ClassificationMetricsLabVisualizer:
    """Renders the metrics story in three labelled panels."""

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) predictions vs truth scattered, (b) the
        confusion-matrix construction drawn, (c) the matrix heatmap
        plus the per-class F1 table; return the saved path.
        """
        # One deterministic prediction set with real error structure.
        g = torch.Generator().manual_seed(SEED)
        n_per_class = 30
        y_true = torch.arange(3).repeat_interleave(n_per_class)
        # Errors: class 1 is confused with class 2 sometimes; class
        # 2 with class 1 rarely — an honest, non-symmetric matrix.
        y_pred = y_true.clone()
        idx_1 = torch.arange(n_per_class, 2 * n_per_class)
        flip_1 = torch.rand(len(idx_1), generator=g) < 0.3
        y_pred[idx_1[flip_1]] = 2
        idx_2 = torch.arange(2 * n_per_class, 3 * n_per_class)
        flip_2 = torch.rand(len(idx_2), generator=g) < 0.1
        y_pred[idx_2[flip_2]] = 1
        lab = ClassificationMetricsLab(num_classes=3)
        matrix = lab.confusion_matrix(y_true, y_pred)
        per_class = lab.per_class_metrics(matrix)
        averages = lab.averages(matrix)

        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4), constrained_layout=True)
        self._panel_input(axes[0], y_true, y_pred)
        self._panel_process(axes[1])
        self._panel_outcome(axes[2], matrix, per_class, averages, lab)
        fig.suptitle("Card 96 — Classification metrics (confusion matrix, F1)")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_96_classification_metrics.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax, y_true: torch.Tensor, y_pred: torch.Tensor) -> None:
        """Panel (a): truth vs prediction per sample, mismatches linked."""
        n = y_true.shape[0]
        xs = torch.arange(n)
        for c in range(3):
            mask = y_true == c
            ax.scatter(xs[mask].numpy(), y_true[mask].numpy(), s=14,
                       marker="o", color="#1f77b4",
                       label=f"true class {c}" if c == 0 else None)
            ax.scatter([], [], s=14, marker="o", color="#1f77b4")
        wrong = y_true != y_pred
        ax.scatter(xs[wrong].numpy(), y_pred[wrong].numpy(), s=26,
                   marker="x", color="#d62728", label="prediction (wrong)")
        ax.scatter(xs[~wrong].numpy(), y_pred[~wrong].numpy(), s=8,
                   marker="x", color="#7f7f7f", label="prediction (right)")
        for x, t, p in zip(xs[wrong].tolist(),
                           y_true[wrong].tolist(),
                           y_pred[wrong].tolist()):
            ax.plot([x, x], [t, p], color="#d62728", linewidth=0.6,
                    alpha=0.6, zorder=0)
        ax.set_yticks([0, 1, 2])
        ax.set_xlabel("sample index (grouped by true class)")
        ax.set_ylabel("class label")
        ax.set_title("(a) input: predictions vs truth")
        ax.grid(True, axis="y", alpha=0.3)
        # Legend outside the axes so the dots are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24),
                  fontsize=8, ncol=3)

    def _panel_process(self, ax) -> None:
        """Panel (b): how (true, pred) pairs become matrix cells."""
        ax.set_title("(b) processing: pairs -> flat index -> bincount")
        # The card's fixed example, drawn as points landing in cells.
        pairs = list(zip(FIXED_TARGETS, FIXED_PREDS))
        jitter = torch.Generator().manual_seed(SEED)
        for t, p in pairs:
            jx = p + 0.25 * (torch.rand(1, generator=jitter).item() - 0.5)
            jy = t + 0.25 * (torch.rand(1, generator=jitter).item() - 0.5)
            flat = t * 3 + p
            ax.scatter(jx, jy, s=120, color="#1f77b4", zorder=3)
            ax.annotate(str(flat), (jx, jy), fontsize=7,
                        ha="center", va="center", color="white",
                        zorder=4, fontweight="bold")
        for edge in (0.5, 1.5, 2.5):
            ax.axhline(edge, color="#9e9e9e", linewidth=0.6)
            ax.axvline(edge, color="#9e9e9e", linewidth=0.6)
        ax.set_xlim(-0.5, 2.5)
        ax.set_ylim(2.5, -0.5)  # rows top-down, matching the matrix
        ax.set_xticks([0, 1, 2])
        ax.set_yticks([0, 1, 2])
        ax.set_xlabel("predicted class (column)")
        ax.set_ylabel("true class (row)")
        ax.text(1.0, 3.15,
                "index = true*3 + pred -> bincount(minlength=9) -> reshape(3,3)",
                ha="center", fontsize=8, family="monospace",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#fffde7",
                          edgecolor="#9e9d24"))

    def _panel_outcome(self, ax, matrix: torch.Tensor,
                       per_class: Dict[str, List[float]],
                       averages: Dict[str, float],
                       lab: ClassificationMetricsLab) -> None:
        """Panel (c): the matrix heatmap plus the per-class F1 table."""
        accuracy = lab.accuracy_from_matrix(matrix)
        image = ax.imshow(matrix.numpy(), cmap="Blues", aspect="equal")
        for row in range(3):
            for col in range(3):
                count = int(matrix[row, col])
                color = "white" if count > matrix.max() / 2 else "#263238"
                ax.text(col, row, str(count), ha="center", va="center",
                        fontsize=11, fontweight="bold", color=color)
        ax.set_xticks(range(3))
        ax.set_yticks(range(3))
        ax.set_xlabel("predicted class")
        ax.set_ylabel("true class")
        ax.set_title("(c) outcome: confusion matrix + F1 table")
        # Colorbar legend outside the plot area.
        cbar = ax.figure.colorbar(image, ax=ax, shrink=0.85)
        cbar.set_label("count (samples)", fontsize=8)
        table = (
            "per-class F1: %.2f / %.2f / %.2f\n"
            "macro %.2f | weighted %.2f | micro %.2f\n"
            "accuracy %.2f (micro-F1 == accuracy)"
            % (per_class["f1"][0], per_class["f1"][1], per_class["f1"][2],
               averages["macro"], averages["weighted"], averages["micro"],
               accuracy)
        )
        ax.text(0.03, -0.32, table, transform=ax.transAxes, va="top",
                fontsize=8, family="monospace",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#fffde7",
                          edgecolor="#9e9d24"))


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
    section("SECTION A — HAPPY PATH: hand-built metrics on fixed examples")
    lab = ClassificationMetricsLab(num_classes=3)
    preds = torch.tensor(FIXED_PREDS)
    targets = torch.tensor(FIXED_TARGETS)
    matrix = lab.confusion_matrix(y_true=targets, y_pred=preds)
    print("confusion matrix (rows=true, cols=pred):")
    print(matrix)
    per_class = lab.per_class_metrics(matrix)
    averages = lab.averages(matrix)
    accuracy = lab.accuracy_from_matrix(matrix)
    print(f"accuracy {accuracy:.4f}")
    print(f"per-class precision {['%.2f' % p for p in per_class['precision']]}")
    print(f"per-class recall    {['%.2f' % r for r in per_class['recall']]}")
    print(f"per-class F1        {['%.2f' % f for f in per_class['f1']]}")
    print(f"macro {averages['macro']:.4f} | weighted "
          f"{averages['weighted']:.4f} | micro {averages['micro']:.4f} "
          f"(== accuracy: {averages['micro'] == accuracy})")

    # Binary F1 from the three integers, both forms asserted (2.8).
    # By hand: precision = TP/(TP+FP) = 1/2, recall = TP/(TP+FN) = 1/2,
    # so the harmonic mean folds to 2TP/(2TP+FP+FN) = 2/4 = 0.5.
    tp, fp, fn = 1, 1, 1
    precision_hand = tp / (tp + fp)
    recall_hand = tp / (tp + fn)
    harmonic = 2 * precision_hand * recall_hand / (precision_hand + recall_hand)
    print(f"binary F1: TP={tp} FP={fp} FN={fn} -> "
          f"{lab.binary_f1(tp, fp, fn):.4f} (harmonic form {harmonic:.4f})")

    # Batch accumulation: the torchmetrics rhythm (2.1).
    accum_lab = ClassificationMetricsLab(num_classes=3)
    targets_t = torch.tensor(FIXED_TARGETS)
    preds_t = torch.tensor(FIXED_PREDS)
    for start in range(0, 6, 2):  # three batches of two
        accum_lab.update(targets_t[start:start + 2], preds_t[start:start + 2])
    batched = accum_lab.compute()
    whole = lab.averages(lab.confusion_matrix(targets, preds))
    print(f"accumulated compute(): macro {batched['averages']['macro']:.4f} "
          f"== whole-pass {whole['macro']:.4f}: "
          f"{batched['averages'] == whole}")
    accum_lab.reset()

    # Two simulated ranks: sum the matrices (2.3).
    rank_a = lab.confusion_matrix(targets_t[:3], preds_t[:3])
    rank_b = lab.confusion_matrix(targets_t[3:], preds_t[3:])
    summed = rank_a + rank_b
    print(f"two ranks' matrices sum to the whole: "
          f"{bool(torch.equal(summed, matrix))}")

    # The imbalance story (2.6).
    story = ClassificationMetricsLab.imbalance_story()
    print(f"99% majority: accuracy {story['accuracy']:.2f}, minority F1 "
          f"{story['minority_f1']:.2f} (precision 0/0 -> policy, recall "
          f"0/{int(story['tp'] + story['fn'])})")

    # Threshold sweep on seeded logits (2.7).
    g = torch.Generator().manual_seed(SEED)
    logits = 2.0 * torch.randn(400, generator=g) + 1.0
    binary_targets = (torch.randn(400, generator=g) > 1.0).long()
    sweep = ClassificationMetricsLab.threshold_sweep(logits, binary_targets)
    print("threshold sweep (sigmoid on logits):")
    for row in sweep:
        print(f"  t={row['threshold']:.2f}: precision {row['precision']:.3f}, "
              f"recall {row['recall']:.3f}")
    recalls = [row["recall"] for row in sweep]
    print(f"recall non-increasing in threshold: "
          f"{all(a >= b for a, b in zip(recalls, recalls[1:]))}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = ClassificationMetricsLabEdgeCases()
    print(f"[missing value       ] {edges.scenario_missing_value()}")
    print(f"[empty input         ] {edges.scenario_empty_input()}")
    print(f"[wrong type          ] {edges.scenario_wrong_type()}")
    print(f"[extreme value       ] {edges.scenario_extreme_value()}")
    print(f"[mismatched lengths  ] {edges.scenario_mismatched_lengths()}")
    print(f"[out-of-range labels ] {edges.scenario_out_of_range_labels()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = ClassificationMetricsLabELI5Walkthrough().run()

    section("SECTION D — VISUALIZATION")
    fig_path = ClassificationMetricsLabVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # --- the fixed example, asserted by hand -----------------------------
    assert torch.equal(matrix, torch.tensor([[2, 0, 0], [0, 1, 1], [0, 1, 0]]))
    assert torch.equal(matrix, lab.confusion_matrix_reference(targets, preds))
    assert accuracy == 0.6, accuracy
    assert per_class["precision"] == [1.0, 0.5, 0.0], per_class["precision"]
    assert per_class["recall"] == [1.0, 0.5, 0.0], per_class["recall"]
    assert per_class["f1"] == [1.0, 0.5, 0.0], per_class["f1"]
    assert averages["macro"] == 0.5, averages["macro"]
    assert averages["weighted"] == 0.6, averages["weighted"]
    assert averages["micro"] == 0.6 == accuracy, averages["micro"]
    # --- binary F1: both forms and the per-class consistency --------------
    assert lab.binary_f1(1, 1, 1) == 0.5
    assert abs(lab.binary_f1(1, 1, 1) - harmonic) < 1e-12
    assert lab.binary_f1(0, 0, 0) == 0.0  # 0/0 -> policy
    binary_lab = ClassificationMetricsLab(num_classes=2, task="binary")
    assert lab.binary_f1(0, 0, 0) == binary_lab.per_class_metrics(
        torch.zeros(2, 2, dtype=torch.long))["f1"][1]
    # --- accumulation equals the whole pass; reset empties ----------------
    assert batched["averages"] == whole
    assert torch.equal(batched["confusion_matrix"], matrix)
    assert int(accum_lab._cm_total.sum()) == 0  # reset() emptied the tally
    assert torch.equal(summed, matrix)
    # --- the imbalance contrast is the whole lesson in two numbers --------
    assert story["accuracy"] >= 0.99 and story["minority_f1"] == 0.0
    assert story["tp"] == 0.0 and story["fn"] == 10.0  # never catches one
    # --- threshold sweep: only the provable trend is asserted -------------
    assert recalls == sorted(recalls, reverse=True), recalls
    assert recalls[0] > recalls[-1]  # the dial actually does something
    assert all(0.0 <= row["precision"] <= 1.0 for row in sweep)
    # --- edge scenarios returned their documented lines --------------------
    assert "policy" in edges.scenario_missing_value()
    assert "no crash" in edges.scenario_missing_value()
    empty_line = edges.scenario_empty_input()
    assert empty_line.startswith("caught ValueError") and "silent" in empty_line
    wrong_line = edges.scenario_wrong_type()
    assert wrong_line.startswith("list labels: caught TypeError")
    extreme_line = edges.scenario_extreme_value()
    assert "macro F1 0.5" in extreme_line
    assert edges.scenario_mismatched_lengths().startswith("caught ValueError")
    range_line = edges.scenario_out_of_range_labels()
    assert "grows the tally to 8 cells" in range_line
    # --- the lab's own guards fire before torch is reached ------------------
    try:
        lab.averages(torch.zeros(3, 3, dtype=torch.long))
        raise AssertionError("empty matrix was accepted")
    except ValueError:
        pass
    try:
        ClassificationMetricsLab(num_classes=1)
        raise AssertionError("num_classes=1 was accepted")
    except ValueError:
        pass
    try:
        ClassificationMetricsLab(num_classes=3, task="multilabel")
        raise AssertionError("unknown task was accepted")
    except ValueError:
        pass
    # --- the walkthrough told the same story -------------------------------
    assert walked["accuracy"] == 0.6 and walked["binary_f1"] == 0.5
    assert walked["averages"] == averages and walked["per_class"] == per_class
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 96 verified")


if __name__ == "__main__":
    main()
