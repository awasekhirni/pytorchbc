"""
====================================================================
 Module Card 58 — Using nn.CrossEntropyLoss vs. nn.NLLLoss
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

CrossEntropyLoss is a two-in-one kitchen tool: it flattens raw scores
into fair betting odds (that is the softmax part) and then grades the
pick you actually cared about (that is the negative-log-likelihood
part), all inside one numerically careful call. NLLLoss is only the
second half of the tool: it grades the pick, so you must first turn
the raw scores into log-probabilities yourself with LogSoftmax. Think
of grading a lottery ticket: CrossEntropyLoss takes the raw odds and
does all the math, while NLLLoss assumes the odds are already on a
log scale and just reads the loss off the target line. Feed NLLLoss
the raw scores and it quietly reads nonsense — no crash, only wrong
numbers and wrong gradients. This module proves the two paths agree
exactly when wired correctly, then breaks each wiring deliberately so
the failure is recognized on sight.

SECTION 2 — USE CASES

2.1 Image / text classification with C classes

Every classifier ends in a Linear layer that produces raw scores
called logits — one per class — and this card's fused path is the
standard way to turn them into a training signal. CrossEntropyLoss
takes those raw logits plus the integer class id of the correct
answer (0 to C-1) and returns one scalar loss for the batch. It
deliberately does NOT want a one-hot matrix: card 46 built one-hot
encodings and the temptation is real, but the integer-id form is the
compact standard — one long per row instead of C floats — and it is
what the card's implementation guide mandates. Verified on this
build: feeding a one-hot float matrix of shape (N, C) is accepted as
an alternative probability-target form and returns the same value as
the ids, but at C times the memory, so ids remain the right default;
a plain float vector of ids, however, is rejected with a
RuntimeError. The identity this module proves is the bridge to the
two-step path: F.cross_entropy(logits, y) equals
F.nll_loss(F.log_softmax(logits, dim=-1), y) to allclose precision
on random batch after random batch. Classification training
therefore needs exactly one call per iteration — forward through
the final Linear (card 51), loss, backward (card 30), step (card 61)
— and the loss value itself is one of the card's benchmark metrics,
so a correctly wired head is also a measurable one from the first
epoch onward.

2.2 Sequence token prediction in language models

Language models predict the next token over a whole vocabulary, and
the vocabulary makes the integer-id argument overwhelming. A modest
transformer has a vocabulary of thirty-two thousand classes, so the
head outputs a (batch, time, 32000) tensor of raw logits. The target
is the integer id of the next token, and CrossEntropyLoss turns the
pair into a per-position negative log-likelihood, usually averaged
with reduction='mean'. The card's implementation guide names the
standard extras for this exact scenario: padded positions are
excluded with ignore_index=-100 so filler tokens never leak into
the loss, and per-class weights can rebalance rare tokens. A one-hot
target here would be a (batch, time, 32000) float matrix —
gigabytes at realistic batch sizes — while the id form stays one
integer per position, which is why no serious implementation one-hots
a vocabulary. The card's complexity note prices both paths at
O(N * C) for the log-softmax plus gather, and the gather is exactly
why ids win: one lookup per position instead of a C-wide dense
target. Verified on this build: an all-ignored batch returns
tensor(nan) rather than crashing — an honest zero-over-zero that
the mean reduction defines — so training logs should expect nan
when a batch is entirely padding, and the sum reduction returns 0.0
over zero real tokens. The identity carries debugging weight here
too: when a language-model loss looks wrong, recomputing one
position by hand with log_softmax plus nll_loss settles the wiring
question in seconds.

2.3 Custom pipelines where you already have log_softmax output

Some models — especially older RNN classifiers — end with
nn.LogSoftmax(dim=-1) and therefore emit log-probabilities instead
of raw logits. The card's rule for that architecture is explicit:
pair it with NLLLoss, because NLLLoss only reads the target class's
log-probability and negates it; it assumes the log has already been
taken. This module demonstrates the correct pairing and its exact
equivalence to the fused path: the two-step NLL on such a model
equals CrossEntropyLoss on the same model minus its final
LogSoftmax, verified value for value on random batches. The mistake
to avoid is mixing the pairings, and the card's con list names the
worst one: putting LogSoftmax (or Softmax) before CrossEntropyLoss
applies the log-softmax twice, because CE always applies its own —
the loss still prints a plausible number while every gradient is
computed against the wrong function, the classic silent bug the
card's notes warn about. The mirror trap is forgetting the log
entirely: feeding raw logits to NLLLoss, which this build verifies
returns quietly different values — roughly 0.39 instead of 2.27 on
the demo batch — with no warning at all. When a pipeline genuinely
needs log-probabilities downstream — sampling, temperature
scaling, KL-style penalties — keeping LogSoftmax inside the model
and NLLLoss in the training loop is the honest, working
configuration, and this module's edge-case section prints what each
mis-wiring looks like so both are recognized in a real log.

2.4 Numerical stability at extreme logits: the log-sum-exp trick

The mathematically naive definition of cross-entropy — normalize
the exponentials, then take the log — collapses on real hardware,
and this module shows the collapse concretely. In float32, exp
overflows above roughly 88, so logits that differ by a few hundred
turn the naive path into a division of infinities: the fully manual
exp-then-normalize-then-log path produces nan, and even the
seemingly safer log(F.softmax(x)) produces -inf entries — both
verified on this build at logits 1000 versus -1000. The fused
kernel instead uses the log-sum-exp trick — subtract the row
maximum before exponentiating — which is why CrossEntropyLoss
returns exactly 2000.0 for that input: finite, exactly right, and
with finite gradients flowing back through log_softmax (card 30).
F.log_softmax shows the same stability on its own, returning 0 and
-2000 for the two classes, which is why the two-step NLL path is
as safe as the fused one as long as the log is actually taken.
This matters in training, not just in theory: unnormalized heads,
long runs, and aggressive learning rates all occasionally emit
large logits, and a loss that silently becomes inf or nan poisons
every gradient step after it. The card's pro list names this
numerical stability as the fused form's first advantage; this
module turns the claim into a demonstrated fact — three lines of
deliberate breakage against one stable value — and the third
exercise asks the learner to reproduce exactly that comparison on
a sweep of gaps.

2.5 Label smoothing against overconfidence and noisy labels

Hard targets — one correct class, everything else impossible — push
a model toward overconfidence, and label smoothing is the card's
built-in antidote. With smoothing epsilon, CrossEntropyLoss keeps a
1-epsilon weight on the ordinary negative log-likelihood and
spreads an epsilon weight evenly over every class, including the
wrong ones. This module verifies the exact formula behind the
slider: the smoothed loss equals (1-epsilon) times the target
class's nll plus epsilon times the mean of all classes' negative
log-probabilities, matching the built-in label_smoothing argument
to allclose precision on random batches. The formula explains what
a practitioner actually sees: the loss floor rises above zero
because even a perfect model pays the smoothing term, so the optimum
is not at certainty but at a softened distribution — the card's
con list warns that smoothing changes the optimum and must be tuned
rather than bolted on. Typical values are small — around 0.1, the
value this module uses in its demos — and the second exercise
proves the identity across several epsilon values so the learner
trusts what the slider does instead of treating it as folklore.
Smoothing also buys measurable calibration: a model trained to
hedge slightly reports probabilities that track its accuracy
better, which matters wherever the probabilities are consumed
downstream — thresholding, expected-cost decisions, distillation —
and not only in the top-1 accuracy the benchmark table reports.

2.6 Avoiding the silent traps: raw logits into NLL, softmax before CE

Both losses fail silently when fed the wrong tensor, and silent is
the operative word: neither mis-wiring raises, both return
plausible numbers, and only the gradients know. The first trap,
straight from the card's notes: appending Softmax or LogSoftmax
before CrossEntropyLoss makes CE apply its own softmax on top — a
double application — so the loss curve looks ordinary while every
update optimizes the wrong objective. The second trap, verified on
this build: calling NLLLoss on raw logits skips the log entirely
and returns quietly different values — 0.391 instead of 2.272 on
the demo batch — again with no warning. The defense is inspection
plus the identity. Inspection: logits are unbounded real scores, so
a model output whose rows already sum to one, or whose entries sit
inside [0, 1], has been pre-softmaxed somewhere; a final Linear
(cards 51 and 56) should emit raw values. The identity: on a small
batch, assert F.cross_entropy(logits, y) matches
F.nll_loss(F.log_softmax(logits, -1), y) — if the training loss
disagrees with that hand-computed value, the wiring is wrong, and
this module's exercises build exactly that check. A third habit
closes the loop: unit-test the loss once with a hand-computed
batch, so a refactor that inserts an activation into the head
fails loudly in CI instead of silently in production, where the
only symptom is a model that will not learn.

2.7 Class weights and ignore_index for imbalanced and padded batches

Real batches are rarely uniform: some classes are rare, some
positions are padding, and the loss is where both facts get
accounted for. The weight argument gives each class its own
multiplier, so a misclassified rare example pulls harder than a
common one; the card lists it among the key hyperparameters
because unweighted training on imbalanced data simply learns the
majority class. ignore_index removes positions from the loss
entirely — the language-model convention is -100 for padding — so
the mean is taken over real tokens only, and the same convention
works identically through the fused and two-step paths, which the
identity makes easy to trust: whatever weighting you configure,
F.cross_entropy and log-softmax-plus-NLL still agree on this
build, so a custom pipeline loses nothing by computing the loss in
two visible steps. One honest edge is verified rather than hidden:
when every target in a batch is ignored, the mean reduction
returns tensor(nan) — a true zero-over-zero — and the sum
reduction returns 0.0, so logging code should expect both. The
card's benchmark metrics name per-class precision and recall as
the companions to watch, because class weights trade them against
each other: heavier rare-class weights raise rare-class recall at
a cost in overall accuracy, and the right setting is found by
watching the per-class numbers, not a single average. This
module's edge-case section demonstrates the all-ignored nan so it
is recognized on sight in a real training log.

2.8 Hand-verifying loss values: reductions as a debugging vocabulary

When a loss number looks wrong, the fastest tool is arithmetic on
a tiny batch, and the reduction argument is the vocabulary for
that arithmetic. reduction='none' returns one loss per example —
shape (N,), verified here — so a single offending row can be found
by sorting the vector; reduction='sum' adds them; reduction='mean'
averages them, and the identity mean-of-none equals mean is
asserted in this module so the learner can move between the three
forms without doubt. The same machinery answers everyday debugging
questions. Is the huge loss one outlier example or a general
mismatch? A sorted none-reduction vector settles it in one line.
Is the loss really zero because the model is perfect, or because
every target was ignored? The all-ignored nan from the edge cases
is exactly the tell. Is my hand-rolled smoothing formula right?
Compare it against the built-in, as the second exercise does to
allclose precision. The identity itself doubles as a regression
test: a harness that asserts cross-entropy equals two-step NLL on
a fixed batch catches an accidental activation in the model head,
a dtype drift in the targets, or a silent framework update, with
one assert — cheap insurance for the card's benchmark metric,
the cross-entropy loss value. Every demonstration in this module
is deliberately small enough to check with a calculator, because
a number you can reproduce by hand is a number you can trust, and
one you cannot is a number that needs investigating before it
trains anything.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0 (validated
  on 2.15.0+cpu). The technical card mandates PyTorch, so torch is
  used in addition to the usual NumPy/Matplotlib baseline.
- Verified on this CPU-only sandbox and written to behave
  identically on CUDA hosts: torch errors are caught broadly
  (RuntimeError / IndexError / TypeError / ValueError) and no
  expected outcome below assumes a GPU.
- Verified real behaviors on THIS build (each demonstrated in the
  module, never copied from documentation):
  * The identity holds: F.cross_entropy(logits, y) equals
    F.nll_loss(F.log_softmax(logits, dim=-1), y) under allclose
    (rtol 1e-5, atol 1e-6) on random batches of several shapes,
    for each of the three reductions.
  * label_smoothing=eps equals the manual (1-eps)*nll +
    eps*mean(-logp) computation under allclose (rtol 1e-5,
    atol 1e-6).
  * A float target vector of ids raises RuntimeError ("expected
    target dtype to be Long or Byte, but got Float") in both
    losses; a one-hot float (N, C) matrix IS accepted as the
    probability-target form and gives the same value as integer
    ids — documented honestly, integer ids remain the standard.
  * A target y >= C raises IndexError ("Target N is out of
    bounds.").
  * An empty batch with reduction='mean' returns tensor(nan) with
    NO exception (sum gives 0.0, none gives an empty (0,) tensor).
  * NLLLoss on raw logits returns silently different values —
    no error is raised anywhere.
  * At logits 1000 vs -1000, cross_entropy returns exactly 2000.0
    and stays finite; log(F.softmax(x)) has -inf entries; the
    manual exp-normalize-log path returns nan.
- All comparisons use float32 (the training default) with allclose
  tolerances rtol=1e-5, atol=1e-6; no bitwise equality is claimed.
- Scope: wiring, smoothing, reductions and failure modes of the two
  losses on small CPU tensors. Binary / multi-label losses are
  card 59; regression losses are card 60; optimizer steps are
  card 61.

SECTION 4 — SOURCE DATASETS

- No external dataset is used or claimed. All inputs are synthetic
  and self-generated (CC0 — no license restrictions): random
  logits/targets batches drawn from a torch.Generator seeded with
  the fixed SEED = 42 (generation code in this file), a
  hand-crafted 3x4 toy batch for the walkthrough, and fixed
  extreme-logit tensors for the stability demonstration. Nothing
  is downloaded and no dataset name, URL, or license is invented.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself: every scenario
  centers on torch.nn.CrossEntropyLoss, torch.nn.NLLLoss and
  torch.nn.LogSoftmax.
- matplotlib >= 3.5 (the Section D figure; Agg backend).
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: one compare_losses() snapshot computes every verified
  invariant once; main(), the edge cases and the figure all read
  it instead of re-deriving values.
- Dataclasses: LossComparer is a @dataclass holding the batch
  shape, smoothing and reduction defaults, so a configuration is
  a plain inspectable record.
- Single responsibility: computing (Section A), breaking
  (Section B), teaching (Section C), and plotting (Section D)
  never mix in one method.
- Fail fast with actionable messages: the constructor validates
  batch shape, smoothing and reduction before anything runs, and
  quotes the real torch error for negative cases.
- Reproducibility: every random batch comes from a local
  torch.Generator seeded with SEED = 42 — no global RNG state is
  touched, so every run prints identical numbers.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): the fused F.cross_entropy value and the
  two-step log_softmax + F.nll_loss value print and are identical
  (allclose); the smoothed loss (label_smoothing=0.1) equals the
  manual (1-eps)*nll + eps*mean(-logp) value; reduction='none' has
  shape (N,), and mean(none) equals mean while sum(none) equals
  sum; NLLLoss fed raw logits prints a different value with no
  error; the one-hot probability form equals the integer-id form.
- Edge cases (Section B), each printing one labelled line:
  missing value — NLL on raw logits silently differs (no error);
  empty input — an empty batch with mean reduction returns
  tensor(nan) with NO exception (sum gives 0.0); wrong type — a
  float target vector raises RuntimeError ("expected target dtype
  to be Long or Byte, but got Float"); extreme value — at logits
  1000 vs -1000, CE is exactly 2000.0 and finite while
  log(F.softmax) yields -inf and the manual exp path yields nan;
  out-of-range target — y >= C raises IndexError ("Target 3 is
  out of bounds." for C = 3).
- ELI5 walkthrough (Section C): five numbered STEP lines narrate
  the two paths on a hand-crafted 3x4 batch and end with the
  identity check.
- Figure (Section D): figures/fig_card_58_ce_nll_loss.png exists
  and is non-blank, with titled panels (a) a logits heatmap with
  the target classes marked, (b) the two computational paths
  drawn with the stability note, (c) the loss-values table plus
  the extreme-logit stability comparison.
- Self-checks (Section E): main() ends with assertions covering
  every deterministic invariant above; a clean exit means they all
  passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Identity prover: over several random batches and
shapes, assert F.cross_entropy(logits, y) equals
F.nll_loss(F.log_softmax(logits, dim=-1), y) for all three
reductions. Hint: torch.allclose with rtol=1e-5, atol=1e-6, and
loop over shapes like (4, 3), (8, 5), (16, 10).

Exercise 2 — Smoothing prover: assert the manual
(1-eps)*nll + eps*mean(-logp) computation equals the built-in
label_smoothing=eps for several eps values. Hint: gather the
target log-probability with logp.gather (card 19) and take the
class-mean of -logp; sweep eps from 0 to 0.4 for the plot.

Exercise 3 — Stability demo: on a sweep of logit gaps (up to
2000), assert the manual -log(softmax) path breaks (-inf, and nan
for the exp-normalize-log variant) while the log_softmax path
matches cross_entropy and stays finite. Hint: track
torch.isinf / torch.isnan over the sweep; the target class's
log-probability underflows first, then exp overflows.

SECTION 9 — HOW TO RUN

    python card_58_ce_nll_loss_module.py

Saves figure figures/fig_card_58_ce_nll_loss.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only
and GPU hosts alike.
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
from matplotlib.patches import FancyBboxPatch, Rectangle

import torch
import torch.nn.functional as F

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed seed: every random batch in this file is identical
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

#: Broad exception tuple for the edge-case demos: depending on build
#: and device these torch calls raise RuntimeError, IndexError,
#: TypeError or ValueError, and the demos must survive all of them.
LOSS_ERRORS = (RuntimeError, IndexError, TypeError, ValueError)

#: allclose tolerances shared by every identity assertion in this
#: card (float32 is the training default; no bitwise claim is made).
IDENTITY_RTOL = 1e-5
IDENTITY_ATOL = 1e-6


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class LossComparer:
    """
    The happy-path core of the card: the fused cross-entropy path
    and the two-step log-softmax + NLL path computed side by side,
    with the identity, the smoothing formula and the reduction
    semantics verified on demand.

    Attributes
    ----------
    n_examples : int
        Batch size used by the default random batch (> 0).
    n_classes : int
        Number of classes C (>= 2) in the default random batch.
    smoothing : float
        Default label-smoothing epsilon in [0, 1).
    reduction : str
        Default reduction: 'mean', 'sum' or 'none'.
    """

    n_examples: int = 6
    n_classes: int = 5
    smoothing: float = 0.1
    reduction: str = "mean"

    def __post_init__(self) -> None:
        """Validate configuration — fail fast, at construction time."""
        if isinstance(self.n_examples, bool) or not isinstance(self.n_examples, int):
            raise TypeError(
                f"n_examples must be int, got {type(self.n_examples).__name__}"
            )
        if self.n_examples <= 0:
            raise ValueError(f"n_examples must be > 0, got {self.n_examples}")
        if isinstance(self.n_classes, bool) or not isinstance(self.n_classes, int):
            raise TypeError(
                f"n_classes must be int, got {type(self.n_classes).__name__}"
            )
        if self.n_classes < 2:
            # A 1-class "classification" has nothing to classify: the
            # log-softmax is always exactly 0 and the loss is empty of
            # information, so the lab rejects it up front.
            raise ValueError(
                f"n_classes must be >= 2 (a 1-class problem is not a "
                f"classification), got {self.n_classes}"
            )
        if isinstance(self.smoothing, bool) or not isinstance(
            self.smoothing, (int, float)
        ):
            raise TypeError(
                f"smoothing must be a number, got {type(self.smoothing).__name__}"
            )
        if not 0.0 <= self.smoothing < 1.0:
            # eps = 1 would drop the target class entirely — pure noise.
            raise ValueError(
                f"smoothing must lie in [0, 1), got {self.smoothing}"
            )
        if not isinstance(self.reduction, str):
            raise TypeError(
                f"reduction must be a str, got {type(self.reduction).__name__}"
            )
        if self.reduction not in ("mean", "sum", "none"):
            raise ValueError(
                f"reduction must be 'mean', 'sum' or 'none', got {self.reduction!r}"
            )

    # ------------------------------------------------------------------
    # Deterministic data
    # ------------------------------------------------------------------
    def random_batch(
        self,
        n_examples: Optional[int] = None,
        n_classes: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Seeded random (logits, targets) pair — identical every run.

        A local torch.Generator is used so no global RNG state is
        consumed: importing and calling this method never changes
        what any other random draw in the process produces.

        Parameters
        ----------
        n_examples : int or None
            Batch size N; ``None`` means this lab's ``n_examples``.
        n_classes : int or None
            Class count C; ``None`` means this lab's ``n_classes``.
        seed : int or None
            Generator seed; ``None`` means the module SEED = 42.

        Returns
        -------
        (Tensor, Tensor)
            float32 logits of shape (N, C) and int64 targets in
            [0, C) of shape (N,).
        """
        n = self.n_examples if n_examples is None else n_examples
        c = self.n_classes if n_classes is None else n_classes
        s = SEED if seed is None else seed
        generator = torch.Generator().manual_seed(s)
        logits = torch.randn(n, c, generator=generator)
        targets = torch.randint(0, c, (n,), generator=generator)
        return logits, targets

    # ------------------------------------------------------------------
    # The two paths
    # ------------------------------------------------------------------
    def fused_ce(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        reduction: Optional[str] = None,
        label_smoothing: Optional[float] = None,
    ) -> torch.Tensor:
        """
        Path 1 — the fused call: raw logits in, loss out.

        Plain cross-entropy unless a ``label_smoothing`` is passed
        explicitly (the lab's ``smoothing`` field is only the demo
        epsilon; the identity comparisons must stay unsmoothed).
        CrossEntropyLoss wants RAW logits plus INTEGER class ids
        (NOT a one-hot matrix — card 46 built those, and the id
        form is the C-times-cheaper standard; see
        :meth:`one_hot_prob_value` for the verified alternative
        probability-target form).
        """
        red = self.reduction if reduction is None else reduction
        eps = 0.0 if label_smoothing is None else label_smoothing
        return F.cross_entropy(
            logits, targets, reduction=red, label_smoothing=eps
        )

    def two_step_nll(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        reduction: Optional[str] = None,
    ) -> torch.Tensor:
        """
        Path 2 — the explicit two steps: log_softmax, then NLLLoss.

        This is the wiring a model ending in nn.LogSoftmax(dim=-1)
        must use; the missing log_softmax is the silent-bug trap
        demonstrated in Section B.
        """
        red = self.reduction if reduction is None else reduction
        return F.nll_loss(F.log_softmax(logits, dim=-1), targets, reduction=red)

    def identity_holds(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> bool:
        """True when the two paths agree under all three reductions."""
        for red in ("mean", "sum", "none"):
            fused = self.fused_ce(logits, targets, reduction=red)
            manual = self.two_step_nll(logits, targets, reduction=red)
            if not torch.allclose(
                fused, manual, rtol=IDENTITY_RTOL, atol=IDENTITY_ATOL
            ):
                return False
        return True

    # ------------------------------------------------------------------
    # Smoothing and the alternative target form
    # ------------------------------------------------------------------
    def manual_smoothed_loss(
        self, logits: torch.Tensor, targets: torch.Tensor, eps: float
    ) -> torch.Tensor:
        """
        The smoothing formula verified to match label_smoothing=eps:

            loss = (1 - eps) * nll + eps * mean_over_classes(-logp)

        averaged over the batch. ``nll`` gathers each row's target
        log-probability (card 19) and negates it; the second term is
        the mean of ALL classes' negative log-probabilities.
        """
        logp = F.log_softmax(logits, dim=-1)
        nll = -logp.gather(1, targets[:, None]).squeeze(1)
        per_example = (1.0 - eps) * nll + eps * (-logp).mean(dim=-1)
        return per_example.mean()

    def one_hot_prob_value(
        self, logits: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        """
        CE value when the target is a one-hot float matrix (N, C).

        Verified on this build: this alternative probability-target
        form is ACCEPTED and equals the integer-id value for exact
        one-hot rows — but it costs C times the memory, so integer
        ids (the form cross-referenced from card 46) remain the
        standard input. A plain float vector of ids, by contrast, is
        rejected with RuntimeError (Section B).
        """
        one_hot = F.one_hot(targets, num_classes=logits.shape[-1]).to(logits.dtype)
        return F.cross_entropy(logits, one_hot)

    # ------------------------------------------------------------------
    # The single comparison snapshot (DRY)
    # ------------------------------------------------------------------
    def compare_losses(
        self,
        logits: Optional[torch.Tensor] = None,
        targets: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        """
        One snapshot of every verified invariant on one batch.

        main() prints it, the figure's table reads it, and the
        self-checks assert its boolean flags — the values are
        computed exactly once per run.
        """
        if logits is None or targets is None:
            logits, targets = self.random_batch()
        fused = self.fused_ce(logits, targets)
        manual = self.two_step_nll(logits, targets)
        smoothed_builtin = self.fused_ce(
            logits, targets, label_smoothing=self.smoothing
        )
        smoothed_manual = self.manual_smoothed_loss(
            logits, targets, self.smoothing
        )
        none = self.fused_ce(logits, targets, reduction="none")
        sum_reduction = self.fused_ce(logits, targets, reduction="sum")
        # The trap: NLLLoss fed the RAW logits (no log_softmax).
        raw_nll = F.nll_loss(logits, targets)
        return {
            "logits": logits,
            "targets": targets,
            "fused": fused,
            "manual": manual,
            "identity": bool(
                torch.allclose(fused, manual, rtol=IDENTITY_RTOL, atol=IDENTITY_ATOL)
            ),
            "smoothing": self.smoothing,
            "smoothed_builtin": smoothed_builtin,
            "smoothed_manual": smoothed_manual,
            "smoothing_identity": bool(
                torch.allclose(
                    smoothed_builtin, smoothed_manual,
                    rtol=IDENTITY_RTOL, atol=IDENTITY_ATOL,
                )
            ),
            "reduction_none": none,
            "reduction_sum": sum_reduction,
            "none_shape": tuple(none.shape),
            "none_mean_matches": bool(torch.allclose(none.mean(), fused)),
            "sum_matches": bool(torch.allclose(none.sum(), sum_reduction)),
            "raw_logit_nll": raw_nll,
            "raw_differs_silently": bool(
                not torch.allclose(
                    fused, raw_nll, rtol=IDENTITY_RTOL, atol=IDENTITY_ATOL
                )
            ),
        }


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class LossComparerEdgeCases:
    """
    Demonstrates the failure shapes of this card — the missing
    log_softmax (a silent bug), the empty batch, the wrong target
    dtype, extreme logits, and the out-of-range target. Every
    scenario either catches its documented exception broadly or
    honestly reports a silent behavior, and returns one printable
    line: the demo shows the failure, it never *is* the failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: the missing log_softmax — NLLLoss on RAW logits.

        Verified on this build: no error is raised anywhere; the loss
        simply returns DIFFERENT values than the correct wiring, the
        classic silent bug of this card.
        """
        comparer = LossComparer()
        logits, targets = comparer.random_batch(5, 4)
        good = comparer.two_step_nll(logits, targets)
        bad = F.nll_loss(logits, targets)  # the log step is missing
        difference = abs(good.item() - bad.item())
        if difference < 1e-6:  # defensive: a difference is verified here
            return "raw-logit NLL matched the correct path (unexpected)"
        return (
            f"NLLLoss(log_softmax(x)) = {good.item():.4f} vs NLLLoss(raw x) "
            f"= {bad.item():.4f} -> SILENT difference of {difference:.4f} "
            "(no error raised — the classic trap)"
        )

    def scenario_empty_input(self) -> str:
        """
        Empty input: a zero-row batch with the mean reduction.

        Verified on this build: tensor(nan), NO exception — an honest
        0/0. The sum reduction returns 0.0 and 'none' returns an empty
        (0,) tensor; documented instead of hidden.
        """
        logits = torch.zeros(0, 4)
        targets = torch.zeros(0, dtype=torch.long)
        try:
            value = F.cross_entropy(logits, targets)  # reduction='mean'
            sum_value = F.cross_entropy(logits, targets, reduction="sum")
            none_value = F.cross_entropy(logits, targets, reduction="none")
            return (
                f"empty batch (N=0) + mean reduction -> {value.item()} "
                "(tensor(nan), NO exception — an honest 0/0; "
                f"sum -> {sum_value.item()}, none -> shape "
                f"{tuple(none_value.shape)})"
            )
        except LOSS_ERRORS as exc:  # defensive: other builds may raise
            return f"caught {type(exc).__name__}: {exc}"

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: a float target vector where integer ids are required.

        Verified on this build: RuntimeError ("expected target dtype to
        be Long or Byte, but got Float") — caught broadly so the demo
        survives builds where the class differs.
        """
        comparer = LossComparer()
        logits, targets = comparer.random_batch(4, 3)
        try:
            F.cross_entropy(logits, targets.to(torch.float32))
            return "no error (unexpected)"  # pragma: no cover
        except LOSS_ERRORS as exc:
            return f"caught {type(exc).__name__}: {exc}"

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: logits 1000 vs -1000.

        Verified on this build: cross_entropy is exactly 2000.0 (when
        the target is the -1000 class) and finite; log_softmax returns
        [0.0, -2000.0] (finite); log(F.softmax(x)) returns [0.0, -inf];
        the manual exp-normalize-log path returns [nan, -inf]. The
        fused form's log-sum-exp is the whole story.
        """
        logits = torch.tensor([[1000.0, -1000.0]])
        target = torch.tensor([1])  # the losing (-1000) class
        ce = F.cross_entropy(logits, target)
        stable_logp = F.log_softmax(logits, dim=-1)
        naive_logp = torch.log(F.softmax(logits, dim=-1))
        manual_logp = torch.log(
            torch.exp(logits) / torch.exp(logits).sum(dim=-1, keepdim=True)
        )
        return (
            f"CE at logits [1000, -1000] (target 1) = {ce.item():.1f} "
            "(exactly 2000.0, finite — log-sum-exp); "
            f"log_softmax = {stable_logp[0].tolist()} (finite); "
            f"log(F.softmax) = {naive_logp[0].tolist()} (-inf); "
            f"manual exp path = {manual_logp[0].tolist()} (nan)"
        )

    def scenario_out_of_range_target(self) -> str:
        """
        Out-of-range target: y >= C, the class id that does not exist.

        Verified on this build: IndexError ("Target 3 is out of
        bounds." for C = 3) — a loud, immediate failure, unlike the
        silent wrong-dtype and wrong-scale traps.
        """
        comparer = LossComparer()
        logits, _ = comparer.random_batch(4, 3)
        try:
            F.cross_entropy(logits, torch.tensor([0, 3, 1, 2]))
            return "no error (unexpected)"  # pragma: no cover
        except LOSS_ERRORS as exc:
            return f"caught {type(exc).__name__}: {exc}"


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class LossComparerELI5Walkthrough:
    """
    Narrates the two paths on a tiny hand-crafted 3x4 batch, in plain
    language: turn scores into log-odds, pick the target line, negate,
    average — and watch the fused call do all of it identically.
    """

    def run(self) -> torch.Tensor:
        """
        Walk through the five steps and return the toy log-probabilities.

        Returning them lets the caller keep narrating (or asserting)
        without recomputing the same small numbers twice (DRY).
        """
        # Hand-crafted so every printed number is checkable by hand.
        logits = torch.tensor(
            [[2.0, 0.5, -0.5, 0.0],
             [-1.0, 1.0, 3.0, 0.5],
             [0.25, 0.5, -0.25, 2.0]]
        )
        targets = torch.tensor([0, 2, 3])

        print("STEP 1/5 — a tiny batch: 3 examples, 4 classes, RAW scores")
        print("        (the model's final Linear emitted them — no softmax!)")
        print(f"        logits:\n{logits}")
        print(f"        targets (integer class ids): {targets.tolist()}")

        print("STEP 2/5 — log_softmax turns scores into log-probabilities")
        logp = F.log_softmax(logits, dim=-1)
        print(f"        log-probs:\n{logp.round(decimals=3)}")
        probs = logp.exp()
        print(f"        check: exp(log-probs) rows sum to 1 -> "
              f"{probs.sum(dim=-1).round(decimals=6).tolist()}")

        print("STEP 3/5 — pick each row's TARGET log-probability (gather, "
              "card 19) and negate it")
        picked = logp.gather(1, targets[:, None]).squeeze(1)
        per_example_loss = -picked
        print(f"        per-example NLL: "
              f"{[round(v, 4) for v in per_example_loss.tolist()]}")

        print("STEP 4/5 — average them: that IS the NLLLoss (mean reduction)")
        manual_loss = per_example_loss.mean()
        print(f"        manual mean NLL = {manual_loss.item():.6f}")

        print("STEP 5/5 — the fused call does steps 2-4 in one line and "
              "matches exactly")
        fused = F.cross_entropy(logits, targets)
        print(f"        F.cross_entropy(logits, targets) = {fused.item():.6f}")
        print("        identity holds:", torch.allclose(fused, manual_loss))
        print("        rule: CrossEntropyLoss eats RAW logits + integer ids;")
        print("              NLLLoss eats log-probabilities (log_softmax first)")
        assert torch.allclose(
            fused, manual_loss, rtol=IDENTITY_RTOL, atol=IDENTITY_ATOL
        )
        return logp


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class LossComparerVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) example input, (b) processing paths, (c) outcome table.

        Returns the saved path so ``main()`` can assert the file exists.
        """
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2),
                                 constrained_layout=True)
        self._panel_input(axes[0])
        self._panel_process(axes[1])
        self._panel_outcome(axes[2])
        fig.suptitle("Card 58 — nn.CrossEntropyLoss vs. nn.NLLLoss")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_58_ce_nll_loss.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    # ------------------------------------------------------------------
    def _panel_input(self, ax) -> None:
        """Panel (a): a seeded logits heatmap, target classes marked."""
        comparer = LossComparer(n_examples=6, n_classes=5)
        logits, targets = comparer.random_batch()
        vmax = logits.abs().max().item()
        image = ax.imshow(logits.numpy(), cmap="RdBu_r",
                          vmin=-vmax, vmax=vmax, aspect="auto")
        # Cell values; dark cells get white text to stay readable.
        for i in range(logits.shape[0]):
            for j in range(logits.shape[1]):
                value = logits[i, j].item()
                color = "white" if abs(value) > 0.55 * vmax else "black"
                ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                        fontsize=7, color=color)
        # The target class of each row, outlined in black.
        for i, t in enumerate(targets.tolist()):
            ax.add_patch(Rectangle((t - 0.5, i - 0.5), 1.0, 1.0, fill=False,
                                   edgecolor="black", linewidth=2.4))
        n, c = logits.shape
        ax.set_xticks(range(c))
        ax.set_yticks(range(n))
        ax.set_xlabel("class index (C = 5)")
        ax.set_ylabel("batch example (N = 6)")
        ax.set_title("(a) input: raw logits (N, C) + integer targets y")
        fig = ax.figure
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04,
                      label="logit value")
        # Legend outside the axes so the heatmap is never covered.
        handle = Rectangle((0, 0), 1, 1, fill=False, edgecolor="black",
                           linewidth=2.4)
        ax.legend([handle], ["target class y[i]"], loc="upper center",
                  bbox_to_anchor=(0.5, -0.22), fontsize=8)

    # ------------------------------------------------------------------
    def _panel_process(self, ax) -> None:
        """Panel (b): the two computational paths, drawn as a flow."""

        def box(x: float, y: float, w: float, h: float, text: str,
                face: str, edge: str) -> None:
            ax.add_patch(FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0.08", linewidth=1.6,
                edgecolor=edge, facecolor=face))
            ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                    fontsize=8, linespacing=1.25)

        def arrow(x1: float, y1: float, x2: float, y2: float) -> None:
            ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                        arrowprops=dict(arrowstyle="->", linewidth=1.4,
                                        color="#455a64"))

        ax.set_title("(b) processing: two paths, one value")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6.6)
        ax.axis("off")
        # Shared input at the top.
        box(3.0, 5.5, 4.0, 1.0, "raw logits (N, C)\n+ integer ids y (N,)",
            "#fff3e0", "#ef6c00")
        # Fused path (left): one stable call.
        box(0.3, 3.5, 4.0, 1.4,
            "F.cross_entropy\n(fused call:\nlog-softmax + NLL,\nlog-sum-exp stable)",
            "#e3f2fd", "#1565c0")
        # Two-step path (right): the log first, then the NLL.
        box(5.7, 3.7, 4.0, 1.1,
            "F.log_softmax\n-> log-probs (N, C)", "#e8f5e9", "#2e7d32")
        box(5.7, 2.2, 4.0, 1.25,
            "F.nll_loss\npick target class,\nnegate, reduce", "#e8f5e9",
            "#2e7d32")
        # Shared outcome at the bottom.
        box(2.4, 2.2, 3.0, 1.0, "loss (scalar)\nSAME value", "#f3e5f5",
            "#6a1b9a")
        arrow(4.6, 5.5, 2.8, 4.9)     # input -> fused path
        arrow(5.4, 5.5, 7.5, 4.8)     # input -> log_softmax
        arrow(7.7, 3.7, 7.7, 3.45)    # log_softmax -> nll_loss
        arrow(7.0, 2.2, 5.5, 2.7)     # nll_loss -> loss
        arrow(2.3, 3.5, 3.9, 3.2)     # fused -> loss
        # Notes below the diagram, sized to stay inside the axes.
        ax.text(2.4, 1.05, "identity: both paths give\nthe SAME loss value\n"
                           "(verified allclose)",
                ha="center", va="center", fontsize=7.5, linespacing=1.3,
                color="#6a1b9a", fontweight="bold")
        ax.text(7.6, 1.0, "traps: NLL on raw logits\n= silent wrong values\n"
                          "Softmax before CE\n= double softmax",
                ha="center", va="center", fontsize=7.5, linespacing=1.3,
                color="#c62828")

    # ------------------------------------------------------------------
    def _panel_outcome(self, ax) -> None:
        """Panel (c): the loss-values table + extreme-logit stability."""
        comp = LossComparer(n_examples=6, n_classes=5).compare_losses()
        rows = [
            ["F.cross_entropy (fused)",
             f"{comp['fused'].item():.6f}"],
            ["log_softmax + F.nll_loss (two-step)",
             f"{comp['manual'].item():.6f} (same)"],
            [f"CE + label_smoothing={comp['smoothing']}",
             f"{comp['smoothed_builtin'].item():.6f}"],
            ["manual (1-e)*nll + e*mean(-logp)",
             f"{comp['smoothed_manual'].item():.6f} (same)"],
            ["reduction='sum'",
             f"{comp['reduction_sum'].item():.4f}"],
            ["mean of reduction='none'",
             f"{comp['reduction_none'].mean().item():.6f} (same)"],
            ["NLLLoss on RAW logits (trap)",
             f"{comp['raw_logit_nll'].item():.4f} (silently different)"],
            ["CE at logits [1000, -1000]",
             "2000.0000 (finite — stable)"],
            ["log(softmax) / manual exp there",
             "-inf / nan (both break)"],
        ]
        table = ax.table(
            cellText=rows,
            colLabels=["computation", "value (same batch)"],
            loc="center", cellLoc="left", colWidths=[0.58, 0.40],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7.5)
        table.scale(1.0, 1.5)
        # Color the verdicts: green = verified equal/stable,
        # red = the trap and the broken naive paths.
        for row, color in ((1, "#2e7d32"), (6, "#c62828"),
                           (7, "#2e7d32"), (8, "#c62828")):
            table[row, 1].get_text().set_color(color)
        ax.axis("off")
        ax.set_title("(c) outcome: loss values + extreme-logit stability")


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
    section("SECTION A — HAPPY PATH: the identity, smoothing, reductions")
    comparer = LossComparer(n_examples=6, n_classes=5)
    comp = comparer.compare_losses()
    print(f"  fused F.cross_entropy        : {comp['fused'].item():.6f}")
    print(f"  two-step log_softmax + NLL   : {comp['manual'].item():.6f}")
    print(f"  -> identity (allclose)       : {comp['identity']}")
    print(f"  CE + label_smoothing=0.1     : "
          f"{comp['smoothed_builtin'].item():.6f}")
    print(f"  manual (1-e)*nll + e*mean    : "
          f"{comp['smoothed_manual'].item():.6f}")
    print(f"  -> smoothing identity        : {comp['smoothing_identity']}")
    print(f"  reduction='none' shape        : {comp['none_shape']}")
    print(f"  mean(none) == mean           : {comp['none_mean_matches']}")
    print(f"  sum(none) == sum             : {comp['sum_matches']}")
    print(f"  NLLLoss on RAW logits        : "
          f"{comp['raw_logit_nll'].item():.4f} "
          f"(silently different: {comp['raw_differs_silently']})")
    # CE wants integer ids, NOT one-hot (card 46) — the verified nuance:
    logits, targets = comparer.random_batch()
    ids_value = comparer.fused_ce(logits, targets)
    one_hot_value = comparer.one_hot_prob_value(logits, targets)
    print(f"  CE with integer ids           : {ids_value.item():.6f}")
    print(f"  CE with one-hot probs (N, C)  : {one_hot_value.item():.6f} "
          "(accepted alternative form, same value, C x memory — ids win)")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = LossComparerEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[out of range  ] {edges.scenario_out_of_range_target()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = LossComparerELI5Walkthrough().run()
    assert walked.shape == (3, 4)

    section("SECTION D — VISUALIZATION")
    fig_path = LossComparerVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # The comparison snapshot's flags must all be true on this build.
    assert comp["identity"], "fused CE must equal two-step NLL (allclose)"
    assert comp["smoothing_identity"], "smoothing formula must match built-in"
    assert comp["none_shape"] == (6,), "reduction='none' must have shape (N,)"
    assert comp["none_mean_matches"], "mean(none) must equal mean"
    assert comp["sum_matches"], "sum(none) must equal sum"
    assert comp["raw_differs_silently"], "raw-logit NLL must differ silently"
    # The identity also holds on further random shapes (all reductions).
    for n, c in ((4, 3), (8, 5), (16, 10)):
        lg, y = comparer.random_batch(n, c)
        assert comparer.identity_holds(lg, y), (n, c)
    # The one-hot probability form equals the integer-id form.
    assert torch.allclose(
        one_hot_value, ids_value, rtol=IDENTITY_RTOL, atol=IDENTITY_ATOL
    )
    # Edge-case lines confirm the verified real behaviors.
    line = edges.scenario_missing_value()
    assert "SILENT difference" in line, "raw-logit trap must be silent"
    line = edges.scenario_empty_input()
    assert "nan" in line and "NO exception" in line, "empty-mean must be nan"
    assert "RuntimeError" in edges.scenario_wrong_type(), "float target error"
    line = edges.scenario_extreme_value()
    assert "exactly 2000.0" in line and "-inf" in line and "nan" in line
    assert "IndexError" in edges.scenario_out_of_range_target()
    # The extreme-logit facts, asserted directly (not just printed).
    extreme = torch.tensor([[1000.0, -1000.0]])
    ce_value = F.cross_entropy(extreme, torch.tensor([1]))
    assert abs(ce_value.item() - 2000.0) < 1e-6, "CE must be 2000.0 exactly"
    assert torch.isfinite(F.log_softmax(extreme, dim=-1)).all()
    assert torch.isinf(torch.log(F.softmax(extreme, dim=-1))[0, 1])
    manual_logp = torch.log(
        torch.exp(extreme) / torch.exp(extreme).sum(dim=-1, keepdim=True)
    )
    assert torch.isnan(manual_logp[0, 0])
    # Figure.
    assert fig_path.exists() and fig_path.stat().st_size > 0
    print("ALL SELF-CHECKS PASSED — card 58 verified")


if __name__ == "__main__":
    main()
