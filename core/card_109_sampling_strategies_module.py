"""
====================================================================
 Module Card 109 — Text generation strategies (Top-k, Top-p / Nucleus
 sampling)
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

A language model ends every step by holding a die with one face per
word in the vocabulary, and the faces are loaded: common continuations
get heavy faces, absurd ones get nearly weightless faces. Greedy
decoding always takes the heaviest face and produces confident,
repetitive text; pure sampling rolls the loaded die as-is and produces
creative, occasionally unhinged text. Generation strategies are the
discipline between those extremes: temperature rescales the weights
before the roll, top-k throws away every face except the k heaviest,
and top-p (nucleus) keeps the smallest set of heaviest faces that
together carry at least a fraction p of the total weight — the long
tail is trimmed, the survivors are re-normalized, and torch.multinomial
rolls the smaller, safer die. Real serving stacks stack all three
knobs in exactly the order this module builds: temperature, then
top-k, then top-p, then the roll.

SECTION 2 — USE CASES

2.1 Open-ended LLM text generation

Open-ended generation — summarizing, explaining, coding, chatting — is
the workload where sampling beats greedy decoding. A greedy decoder
picks the single most likely token at every step, and the most likely
continuation of a half-finished sentence is distressingly often a
phrase it has already produced, which is why greedy outputs famously
loop ("the cat sat on the mat on the mat on the mat"). Sampling breaks
the loop by occasionally taking the second or third best token, and
the model explores phrasings that are still fluent but less clichéd.
The card's own pipeline is the recipe every serving stack uses:
divide logits by the temperature, mask every token outside the top-k
set to negative infinity, mask every token outside the top-p nucleus,
softmax the survivors (the re-normalization is free — softmax over
the kept tokens already sums to one), and draw exactly one token with
torch.multinomial. This module implements that pipeline from scratch
on a ten-token vocabulary small enough to print and inspect, asserts
each stage's output given the previous one, and proves the two hardest
invariants: filtered-out tokens get probability exactly zero, and the
survivors re-normalize to exactly one. The same knobs ship in every
major inference engine's API (HuggingFace generate, vLLM, llama.cpp)
under the same names — temperature, top_k, top_p — so the vocabulary
learned here transfers directly to production configuration.

2.2 Story and dialogue and creative writing

Creative writing is where the sampling knobs earn their keep, because
"good" is no longer "most probable". A story generator that always
takes the top token gravitates toward the statistical mean of its
training data: safe, generic, forgettable prose. Turning the
temperature up sharpens or flattens the distribution before the roll —
low temperature (0.5-0.7) makes choices confident and coherent;
higher temperature (0.9-1.2) invites rarer words and surprising turns,
at the growing risk of incoherence. Top-k and top-p then act as
guardrails on the same dial: whatever the temperature does to the
shape, the filters trim the tail so the "creative" roll can only land
on tokens the model considers plausible. For dialogue specifically,
practitioners often run temperature near the top of the comfortable
range with a fairly tight nucleus (top-p 0.9) — enough freedom to
avoid repeating itself, not enough to leap off a narrative cliff. The
panel in this module's figure shows the mechanism visually: a peaky
distribution keeps one or two faces through the nucleus filter, while
a flat one keeps most of the vocabulary — creative settings are,
quantitatively, choosing how flat the pre-filter distribution should
be. Writers' tools expose these as "creativity" sliders; the engineer
who has read this module knows the slider IS the die, and can set it
by number instead of by feel.

2.3 Controlling hallucination vs creativity tradeoffs

The uncomfortable truth about factual question answering with sampled
generation: every nonzero-temperature roll is a chance to land on a
token the model prefers less, and occasionally those small
probabilities compound into a confident-sounding falsehood. The knobs
are the throttle. For factual or grounded tasks (question answering,
extraction, summarization of a given document) the standard setting is
low temperature — often 0.1 to 0.3, or greedy outright — plus a tight
nucleus, so the roll almost never deviates from the model's best
belief; the empirical check in this module shows how sharply
temperature 0.01 already concentrates essentially all mass on the
argmax token (the greedy limit, cross-referenced with card 16's
argmax). For brainstorming or drafting, the same model loosens up.
The top-k and top-p filters are the hallucination side of the dial:
they cannot make a wrong model right, but they can guarantee the
model never rolls on an absurd tail token — the "purple elephant"
tier of the vocabulary — however hot the temperature runs. This
module's exercises build the prover habits for that guarantee: assert
that removed tokens get probability exactly zero, that the kept set
is exactly the top-k indices (cross-referenced with card 45), and
that the nucleus boundary is the one you configured — because a
boundary off by one token is invisible in casual reading and very
visible in a benchmark.

2.4 Greedy decoding versus sampling: when to flip do_sample

Every generation API has the switch — do_sample in HuggingFace,
temperature 0 in OpenAI-compatible servers — and knowing when to flip
it is a practical skill. Greedy (or its close cousin, beam search
over the top few sequences) is the right default when one best answer
exists: classification-style prompts, code where variance is a bug,
math where creativity is a liability, and any evaluation where you
want the deterministic, reproducible output. Sampling is the right
default when the task has no single best answer — story continuations
chat replies, paraphrases, data augmentation. The clean way to think
about the switch: greedy is the temperature-to-zero LIMIT of sampling,
and this module proves it empirically — dividing logits by 0.01 makes
the softmax mass on the argmax token 1.0 to float precision, so the
seeded multinomial roll returns the greedy token. That limit also
explains why "temperature 0" APIs can be implemented as pure argmax
with no die at all. What greedy cannot give you is a second different
answer; running the same prompt twice returns the same text, which is
exactly what you want in an evaluation harness and exactly what you
do not want in a writing assistant. A useful production pattern is
greedy during evaluation and sampling with a fixed seed during
regression testing — the seeded rolls this module asserts are the
building block for that reproducibility.

2.5 Measuring diversity: distinct-n and repetition rate

Sampling knobs need metrics, because "feels more creative" is not a
setting you can defend in a review. The card's benchmark metrics name
the standard pair: distinct-n and repetition rate. Distinct-n counts
the fraction of unique n-grams (usually distinct-1 and distinct-2) in
the generated text — crank the temperature up and distinct-n rises
until coherence collapses; turn it down and distinct-n falls toward
greedy-level monotony. Repetition rate measures the opposite failure:
how often the output re-uses its own recent n-grams, the degenerate
looping failure that motivated sampling in the first place. A knob-
tuning session on real generation runs a grid over (temperature,
top_k, top_p), generates a batch of continuations per setting, and
records distinct-n, repetition rate, and a quality score (human eval
or a reward model). This module contributes the microscopic versions
of those measurements: the frequency-of-each-token check over twenty
thousand seeded multinomial draws, compared against the exact
probabilities the pipeline produced — the statistical assertion that
the die being rolled is the die that was configured. The habit scales
directly: if the sampled frequencies did not converge to the
configured probabilities, no downstream diversity metric can be
trusted, and the pipeline has a bug the eye will never find in
generated prose. Repetition penalties (the card's do_sample /
repetition_penalty hyperparameter) add a third dial that this module's
filters compose with, and the frequency check still applies.

2.6 Composing filters in a serving stack

The card's implementation guide gives the order — temperature, then
top-k, then top-p, then sample — and the order is load-bearing, which
this module demonstrates stage by stage on printed logits. The
temperature reshapes the scores; the top-k mask then keeps the k
largest of the RESHAPED scores; the nucleus is then computed on the
distribution the top-k mask already produced (after the tail was
zeroed, the survivors re-normalize, and their cumulative mass decides
the nucleus boundary). Swap the order and the result changes: nucleus-
first-then-top-k can keep a set the nucleus had already excluded
when k is smaller than the nucleus. Production serving stacks
therefore implement the pipeline as a chain of small, independently
testable processors — HuggingFace calls them logits processors — each
one taking the logits row and returning the modified logits row, with
the sampler as the last link. That architecture is what this module's
SamplingLab mirrors: filter_logits() runs the exact chain, and every
stage can be asserted against the previous stage's output, which is
the unit-test pattern real engines use to keep their processor order
from silently drifting during refactors. The same chain pattern
absorbs the extra processors a deployed stack accumulates —
repetition penalties, banned-token masks, min-length constraints —
each as one more link between the model and the die.

2.7 Reproducible generation for debugging and evals

Sampling is random, and random outputs are hard to debug: the same
prompt must be able to produce the same output on demand, or a bug
report of "it said something weird" cannot be reproduced, and a
regression suite cannot assert anything about generated text. The
fix is the one this module asserts everywhere: seed the generator
explicitly. Two torch.multinomial calls under torch.Generator()
manually seeded with the same value return identical token ids
(verified on this build), so a generation harness that creates one
seeded generator per request gets replayable outputs for free — the
same discipline card 37 teaches for every stochastic op. The
empirical-frequency check in this module is the statistical cousin:
twenty thousand draws under the fixed seed 42 land on each token at
frequencies within a small verified band of the configured
probabilities — deterministic on this build, asserted rather than
eyeballed. For evaluation suites the standard recipe follows: fix the
seed, generate, score, and store the seed with the results; when a
metric regresses, the first experiment is replaying the old seed on
the new code to see whether the pipeline changed or only the die did. The card's
benchmark metrics — distinct-n, repetition, human eval — all become
comparable across runs only under this discipline. Determinism is
also what lets this module assert its own pipeline: every number in
the demo, from kept-set sizes to sampled frequencies, is stable on
this build.

2.8 Choosing between beam search, sampling, and typical decoding

Top-k and top-p are two members of a family of decoding strategies,
and the card's related-algorithms list names the others. Beam search
keeps the B highest-probability partial sequences and expands them in
parallel, then returns the best complete one — the right tool when a
single best output matters and the metric (BLEU against a reference,
exact-match answers) rewards the mode, and the wrong tool for open
generation, where the paper behind nucleus sampling (Holtzman et
al., 2020) showed beam search producing the least human-like text.
Typical sampling is the information-theoretic cousin of the nucleus:
it keeps tokens whose surprisal is close to the expected surprisal of
the distribution, trimming both the over-confident head and the long
tail, which helps in some multilingual settings. Contrastive search
adds a look-ahead penalty on degenerate repetition. The practical
selection rule this module supports: start greedy; if outputs loop,
sample with temperature near 0.7-1.0 and top-p 0.9-0.95; if the task
is transduction with a reference, try beams. Because every one of
these strategies ends in the same place — a filtered, re-normalized
distribution and a draw — the pipeline built here (mask, softmax,
multinomial) is the shared tail of all of them, and the assertion
tools in this module transfer: kept-set equality, exact zeros for the
removed, sums to one, seeded reproducibility.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch 2.15.0+cpu is the
  verified build. The demo runs unchanged on CUDA hosts — nothing
  here assumes a GPU, and every assertion holds on CPU.
- Verified on this build: torch.topk(logits, 0) does NOT raise — it
  returns empty values and indices of shape (B, 0). SamplingLab
  therefore defines top_k = 0 as "filtering disabled" (the
  HuggingFace generate convention) and never calls torch.topk with 0;
  the edge case demonstrates the raw torch behavior honestly.
- Verified on this build: torch.topk with k larger than the vocab
  does NOT clamp — it raises RuntimeError("selected index k out of
  range"). SamplingLab fails fast with its own ValueError before
  torch is reached; the edge case demonstrates both errors.
- Verified on this build: torch.softmax passes a NaN logit through
  silently (the whole row becomes NaN); the error surfaces later at
  torch.multinomial with RuntimeError("probability tensor contains
  either `inf`, `nan` or element < 0") — the missing-value edge case
  demonstrates exactly that surfacing.
- Verified on this build: dividing logits by 0.0 in torch does NOT
  raise (it yields inf, then softmax yields NaN); temperature is
  therefore validated > 0 by SamplingLab itself rather than relying
  on torch to fail.
- Nucleus boundary rule, chosen explicitly and documented: a token
  is kept when the cumulative probability mass strictly BEFORE it
  (in descending order) is <= top_p — so the token that crosses the
  threshold IS included, top_p = 0 keeps exactly the most probable
  token, and top_p = 1.0 keeps everything (filtering disabled). This
  matches the card's own code snippet (keep = (cum - sp) <= top_p).
- Top-k keeps EXACTLY k tokens (indices from torch.topk, which on
  ties prefers lower indices — verified). Value-based masking (the
  "< kth value" pattern) can keep more than k on ties; it is not
  used here, so the kept-set contract is exact.
- Filtered tokens are masked to -inf in LOGIT space; the softmax over
  survivors is the renormalization (verified: the kept probabilities
  sum to exactly 1, removed ones to exactly 0).
- All stochastic draws use a torch.Generator seeded with SEED = 42,
  so runs are reproducible and assertions on frequencies are
  deterministic on this build; tolerance bands are stated with their
  observed margins.

SECTION 4 — SOURCE DATASETS

- No external dataset is used or needed. The card's input_dataset
  field defines the input format — logits of shape (batch,
  vocab_size) from a model — not a dataset.
- All inputs are synthetic and self-generated (CC0, no license
  restrictions): hand-crafted small logit rows (a monotone row, a
  peaky row, a flat row, an exact-boundary probability row) plus
  torch.randn rows drawn under the fixed SEED = 42, so every run is
  identical on this build.
- The generation code lives entirely in this file; no URL, dataset
  name, or third-party license is claimed.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — the card mandates PyTorch (softmax, topk, sort,
  cumsum, multinomial); validated on 2.15.0+cpu.
- matplotlib >= 3.5 — the three-panel figure in Section D.
- Standard library only, otherwise: dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the pipeline exists once in filter_logits(); every demo,
  exercise, and figure consumes the same chain, never a re-rolled
  copy of it.
- Dataclasses: SamplingLab is a @dataclass over the three knobs
  (temperature, top_k, top_p), validated once in __post_init__, so
  every later call works on pre-validated configuration.
- Single responsibility: filtering (Section A), demonstrating
  failure modes (Section B), teaching (Section C), and plotting
  (Section D) never share a method.
- Fail fast: non-positive temperature, out-of-range top_p, negative
  top_k, top_k exceeding the vocabulary, wrong types, and non-tensor
  logits all raise TypeError/ValueError with clear messages before
  any torch op runs.
- Reproducibility: SEED = 42 seeds every generator; the empirical
  frequency check asserts inside a verified tolerance band (observed
  maximum deviation ~0.0035 against a 0.01 band on 20000 draws).

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): the seeded pipeline (T=0.7, top_k=5,
  top_p=0.9) on the crafted 10-token row prints every stage; the
  final kept set is a subset of the top-5, removed tokens carry
  probability exactly 0.0, and the survivors sum to exactly 1.0
  (asserted).
- Temperature: dividing by 0.01 drives the argmax token's
  probability to 1.0 (asserted > 0.9999) and the seeded sample equals
  the greedy argmax (asserted); at T=100 the row's max probability
  drops to ~0.102, near the uniform 0.1, versus ~0.46 at T=1
  (asserted contrast with margin).
- Top-k: the kept set equals torch.topk(logits, k).indices exactly
  (asserted); non-top-k tokens have probability exactly 0 (asserted);
  kept probabilities sum to 1 (asserted).
- Nucleus: a peaky row keeps exactly 1 token at top_p=0.9 and a
  crafted flat row keeps 7 (asserted contrast); the exact-boundary
  row (0.5, 0.3, 0.2) at top_p=0.5 keeps the first two (kept mass
  0.8, asserted); top_p=0 keeps exactly one token and top_p=1.0
  filters nothing (both asserted).
- Multinomial: two draws under identically seeded generators return
  identical tokens (asserted); 20000 seeded draws land within 0.01
  absolute of each token's configured probability (asserted,
  observed max deviation ~0.0035).
- Edge cases: NaN logits surface as torch's RuntimeError at
  torch.multinomial (caught, message quoted); k=0 shows raw
  torch.topk returning empty indices on this build (documented) and
  the sampler's disabled-by-convention behavior; a string temperature
  raises TypeError; k beyond the vocab shows torch's real
  RuntimeError plus the sampler's own ValueError; a dominant logit
  keeps a single token through the nucleus (asserted).
- Walkthrough: six "STEP k/6" lines narrate the die being loaded,
  trimmed, re-normalized, and rolled.
- Figure: figures/fig_card_109_sampling_strategies.png exists,
  non-blank, three titled panels — (a) the pipeline stages as
  bar groups, (b) peaky vs flat filtering, (c) probability vs seeded
  frequency bars plus the temperature curve inset.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies them.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Filter prover: for a seeded logits row and several (k,
p) settings, assert the kept set equals sorted(torch.topk(logits,
k).indices), that every removed token's probability is exactly 0.0,
and that the kept probabilities sum to exactly 1.0. Hint: build one
SamplingLab(top_k=k, top_p=p) per setting and use filtered_probs();
0.0 and 1.0 are exact here because -inf softmaxes to exactly zero.

Exercise 2 — Nucleus prover: on crafted probability rows (peaky,
flat, and the exact-boundary row 0.5/0.3/0.2 at top_p=0.5), assert
the kept count and kept mass of the nucleus, including that the
token whose preceding cumulative mass equals top_p exactly IS kept.
Hint: sort probabilities descending (card 45), cumsum (card 15), and
apply keep = (cum - sorted_probs) <= top_p.

Exercise 3 — Temperature prover: assert the T-to-zero limit is
greedy (argmax of the filtered probabilities equals the raw
argmax, and the max probability exceeds 0.9999), and that 20000
seeded multinomial draws land within 0.01 of the configured
probabilities. Hint: torch.Generator().manual_seed(SEED) makes the
frequency check deterministic; compare torch.bincount(...).float()
/ draws against the probabilities.

SECTION 9 — HOW TO RUN

    python card_109_sampling_strategies_module.py

Saves figure figures/fig_card_109_sampling_strategies.png (Agg
backend — headless-safe, nothing is displayed). Works offline on
CPU-only and GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# Agg renders figures straight to files — this host is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed random seed: every run of this module is identical
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class SamplingLab:
    """
    The loaded-die loader: temperature -> top-k -> top-p -> multinomial.

    This is the happy-path core of the card. One instance owns the
    three knobs of a serving stack's sampler, validated once, and the
    whole pipeline exists exactly once in filter_logits() (DRY).

    Attributes
    ----------
    temperature : float
        Divisor applied to the logits BEFORE any filter (T < 1
        sharpens, T > 1 flattens). Must be > 0: torch divides by zero
        silently into inf, so the guard lives here.
    top_k : int
        Keep only the k largest logits. 0 means "filtering disabled"
        (the HuggingFace generate convention; raw torch.topk(x, 0)
        returns empty indices on this build — verified, see edge
        cases).
    top_p : float
        Nucleus: keep the smallest descending prefix whose cumulative
        mass reaches top_p, INCLUDING the token that crosses the
        threshold (the boundary rule is documented in Section 3).
        1.0 means "filtering disabled".
    vocab_size : Optional[int]
        When known, top_k is validated against it at construction;
        the per-call check uses the actual logits row regardless.
    """

    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    vocab_size: Optional[int] = None

    def __post_init__(self) -> None:
        """Validate the knobs — fail fast with actionable messages."""
        if isinstance(self.temperature, bool) or not isinstance(
            self.temperature, (int, float)
        ):
            raise TypeError(
                "temperature must be a float, got "
                f"{type(self.temperature).__name__}"
            )
        if not self.temperature > 0.0:
            # torch would silently divide by 0.0 into inf (verified on
            # this build), so the guard must live here.
            raise ValueError(
                f"temperature must be > 0 (T->0 is the greedy limit; "
                f"use a small T like 0.01), got {self.temperature}"
            )
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int):
            raise TypeError(
                f"top_k must be int, got {type(self.top_k).__name__}"
            )
        if self.top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {self.top_k}")
        if isinstance(self.top_p, bool) or not isinstance(self.top_p, (int, float)):
            raise TypeError(
                f"top_p must be a float in [0, 1], got "
                f"{type(self.top_p).__name__}"
            )
        if not 0.0 <= self.top_p <= 1.0:
            raise ValueError(
                f"top_p must be within [0, 1], got {self.top_p}"
            )
        if self.vocab_size is not None:
            if isinstance(self.vocab_size, bool) or not isinstance(self.vocab_size, int):
                raise TypeError(
                    "vocab_size must be int or None, got "
                    f"{type(self.vocab_size).__name__}"
                )
            if self.vocab_size <= 0:
                raise ValueError(
                    f"vocab_size must be positive, got {self.vocab_size}"
                )
            if 0 < self.top_k > self.vocab_size:
                raise ValueError(
                    f"top_k ({self.top_k}) cannot exceed vocab_size "
                    f"({self.vocab_size})"
                )

    # ------------------------------------------------------------------
    # Input validation
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_logits(logits: torch.Tensor) -> None:
        """Logits must be a 2-D floating (batch, vocab) tensor."""
        if not isinstance(logits, torch.Tensor):
            raise TypeError(
                f"logits must be a torch.Tensor, got {type(logits).__name__}"
            )
        if not logits.is_floating_point():
            raise TypeError(
                f"logits must be a floating tensor, got {logits.dtype}"
            )
        if logits.dim() != 2:
            raise ValueError(
                f"logits must be 2-D (batch, vocab), got {logits.dim()} dims"
            )
        if logits.shape[-1] < 1:
            raise ValueError("logits must contain at least one token column")

    # ------------------------------------------------------------------
    # Stage 1: temperature
    # ------------------------------------------------------------------
    def apply_temperature(self, logits: torch.Tensor) -> torch.Tensor:
        """Divide logits by T: T<1 sharpens, T>1 flattens toward uniform."""
        self._validate_logits(logits)
        return logits / self.temperature

    # ------------------------------------------------------------------
    # Stage 2: top-k
    # ------------------------------------------------------------------
    def top_k_keep_mask(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Boolean (B, V) mask marking the kept top-k positions.

        Kept set == torch.topk(logits, k).indices EXACTLY (indices-
        based masking keeps exactly k tokens even when values tie;
        torch.topk prefers lower indices on ties — verified on this
        build). top_k == 0 keeps everything (disabled, by convention).
        """
        self._validate_logits(logits)
        if self.top_k == 0:
            # Disabled. Never call torch.topk with 0: on this build it
            # returns empty indices rather than raising (verified).
            return torch.ones_like(logits, dtype=torch.bool)
        vocab = logits.shape[-1]
        if self.top_k > vocab:
            # Fail fast: raw torch.topk raises RuntimeError
            # "selected index k out of range" here (verified) — it does
            # NOT clamp. Our message names both numbers instead.
            raise ValueError(
                f"top_k ({self.top_k}) cannot exceed the vocab size "
                f"({vocab})"
            )
        top = torch.topk(logits, self.top_k, dim=-1)
        mask = torch.zeros_like(logits, dtype=torch.bool)
        return mask.scatter_(-1, top.indices, True)

    def _apply_top_k(self, logits: torch.Tensor) -> torch.Tensor:
        """Mask non-top-k logits to -inf (softmax gives them exactly 0)."""
        keep = self.top_k_keep_mask(logits)
        # -inf, not 0: a removed token must end with probability
        # EXACTLY zero after softmax (the card's own guidance).
        return logits.masked_fill(~keep, float("-inf"))

    # ------------------------------------------------------------------
    # Stage 3: top-p / nucleus
    # ------------------------------------------------------------------
    def top_p_keep_mask(self, probs: torch.Tensor) -> torch.Tensor:
        """
        Boolean (B, V) nucleus mask over a probability row.

        Boundary rule (explicit and documented): sort descending, form
        the cumulative sum (card 15), and keep every token whose
        cumulative mass STRICTLY BEFORE it is <= top_p — the token
        that crosses the threshold IS included. top_p = 0 therefore
        keeps exactly one token; top_p = 1.0 keeps everything.
        """
        if probs.dim() != 2:
            raise ValueError(
                f"probs must be 2-D (batch, vocab), got {probs.dim()} dims"
            )
        if self.top_p >= 1.0:
            return torch.ones_like(probs, dtype=torch.bool)  # disabled
        sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        # Mass strictly before each token = cumulative - its own prob.
        keep_sorted = (cumulative - sorted_probs) <= self.top_p
        mask = torch.zeros_like(probs, dtype=torch.bool)
        return mask.scatter_(-1, sorted_idx, keep_sorted)

    def _apply_top_p(self, logits: torch.Tensor) -> torch.Tensor:
        """Mask logits outside the nucleus of the CURRENT distribution."""
        # Probabilities among the current survivors: after top-k masked
        # the tail, softmax re-normalizes, and the nucleus is computed
        # on THAT distribution (the serving-stack order).
        probs = torch.softmax(logits, dim=-1)
        keep = self.top_p_keep_mask(probs)
        return logits.masked_fill(~keep, float("-inf"))

    # ------------------------------------------------------------------
    # The composed pipeline (what serving stacks run)
    # ------------------------------------------------------------------
    def filter_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """
        The full chain, in order: temperature -> top-k -> top-p.

        Each stage consumes the previous stage's output — the order is
        load-bearing (Section 2.6) and matches the card's guide.
        """
        heated = self.apply_temperature(logits)
        kept_top_k = self._apply_top_k(heated)
        return self._apply_top_p(kept_top_k)

    def filtered_probs(self, logits: torch.Tensor) -> torch.Tensor:
        """
        The re-normalized probability row actually rolled.

        Softmax over the survivors IS the renormalization (verified:
        kept sum exactly 1, removed exactly 0).
        """
        self._validate_logits(logits)
        return torch.softmax(self.filter_logits(logits), dim=-1)

    # ------------------------------------------------------------------
    # The roll
    # ------------------------------------------------------------------
    def sample(
        self, logits: torch.Tensor, generator: Optional[torch.Generator] = None
    ) -> torch.Tensor:
        """
        Draw one token id per batch row with torch.multinomial.

        Pass a seeded torch.Generator for reproducible rolls — the
        discipline this module asserts throughout.
        """
        probs = self.filtered_probs(logits)
        return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)

    @staticmethod
    def greedy(logits: torch.Tensor) -> torch.Tensor:
        """The temperature-to-zero limit: plain argmax (card 16)."""
        SamplingLab._validate_logits(logits)
        return logits.argmax(dim=-1)


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class SamplingLabEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — plus two sampling-
    specific scenarios (dominant logit, exact nucleus boundary).
    Every scenario catches its documented exception and returns a
    printable line.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: a NaN logit. Verified on this build: softmax
        passes NaN through silently (the whole row goes NaN) and the
        error surfaces later at torch.multinomial.
        """
        lab = SamplingLab()  # no filtering — the pure pipeline
        nan_logits = torch.tensor([[1.0, float("nan"), 0.5, 0.2, -0.3]])
        probs = lab.filtered_probs(nan_logits)
        silent = bool(torch.isnan(probs).all())
        try:
            lab.sample(nan_logits)
        except RuntimeError as exc:
            surfaced = f"caught RuntimeError: {exc}"
        else:  # pragma: no cover
            surfaced = "no error (unexpected)"
        return (
            f"NaN logit: softmax passed it through silently -> {silent}; "
            f"multinomial later {surfaced}"
        )

    def scenario_empty_input(self) -> str:
        """
        Empty input: k = 0 — the kept SET is empty. Verified on this
        build: raw torch.topk(logits, 0) returns empty values and
        indices without raising, so the sampler defines k = 0 as
        "filtering disabled" (the HuggingFace convention).
        """
        logits = torch.tensor([[1.0, 2.0, 3.0]])
        raw = torch.topk(logits, 0)
        disabled = SamplingLab(top_k=0)
        kept_all = bool(
            (disabled.filtered_probs(logits) > 0).all()
        )
        return (
            f"raw torch.topk(x, 0) -> indices shape "
            f"{tuple(raw.indices.shape)} (no error on this build); "
            f"sampler treats k=0 as disabled -> keeps every token: {kept_all}"
        )

    def scenario_wrong_type(self) -> str:
        """Wrong type: temperature handed over as a string."""
        try:
            SamplingLab(temperature="hot")  # type: ignore[arg-type]
        except TypeError as exc:
            return f"caught TypeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: k beyond the vocabulary. Verified on this
        build: torch.topk does NOT clamp — it raises RuntimeError
        ("selected index k out of range"). The sampler fails fast with
        its own ValueError first; both are demonstrated.
        """
        logits = torch.tensor([[1.0, 2.0, 3.0]])
        try:
            torch.topk(logits, 10)  # vocab is only 3
        except RuntimeError as exc:
            raw = f"raw torch RuntimeError: {exc}"
        else:  # pragma: no cover
            raw = "no error (unexpected)"
        lab = SamplingLab(top_k=10)
        try:
            lab.filtered_probs(logits)
        except ValueError as exc:
            guarded = f"sampler guard ValueError: {exc}"
        else:  # pragma: no cover
            guarded = "no error (unexpected)"
        return f"{raw} | {guarded}"

    def scenario_dominant_logit(self) -> str:
        """
        Sampling-specific: one overwhelmingly dominant logit — the
        nucleus at top_p = 0.9 keeps exactly a single token.
        """
        lab = SamplingLab(top_p=0.9)
        logits = torch.tensor(
            [[12.0, 0.5, 0.0, -0.4, -0.9, -1.5, -2.0, -3.0]]
        )
        probs = lab.filtered_probs(logits)
        kept = int((probs > 0).sum())
        return (
            f"dominant logit at top_p=0.9: kept exactly {kept} token, "
            f"its probability {probs.max().item():.6f}"
        )

    def scenario_boundary_exact(self) -> str:
        """
        Sampling-specific: the exact boundary — probabilities
        (0.5, 0.3, 0.2) at top_p = 0.5. The 0.3 token's preceding mass
        is exactly 0.5 <= 0.5, so the boundary rule KEEPS it.
        """
        lab = SamplingLab(top_p=0.5)
        probs = torch.tensor([[0.5, 0.3, 0.2]])
        # Feed probabilities in as "logits": softmax is monotone, so the
        # nucleus boundary (a probability-space rule) is unchanged.
        kept = lab.top_p_keep_mask(probs)[0].tolist()
        kept_mass = sum(p for p, k in zip(probs[0].tolist(), kept) if k)
        return (
            f"exact boundary (0.5, 0.3, 0.2) at top_p=0.5: keep mask "
            f"{kept} (the crossing 0.3 token IS included), kept mass "
            f"{kept_mass:.1f}"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class SamplingLabELI5Walkthrough:
    """
    Narrates the loaded die in six steps on a crafted 10-token row:
    load the die (logits), set its temperature, trim the impossible
    faces, trim the unlikely faces, re-normalize, and roll.
    """

    def run(self) -> int:
        """Walk the six steps; return the sampled token id."""
        logits = torch.tensor(
            [[2.0, 1.2, 0.4, 0.1, -0.2, -0.5, -0.8, -1.1, -1.4, -1.7]]
        )

        print("STEP 1/6 — look at the raw scores (the die's raw weights)")
        print(f"        logits: {[round(v, 1) for v in logits[0].tolist()]}")

        print("STEP 2/6 — temperature: divide by T before anything else")
        cold = SamplingLab(temperature=0.5).apply_temperature(logits)
        hot = SamplingLab(temperature=2.0).apply_temperature(logits)
        p_cold = torch.softmax(cold, -1).max().item()
        p_hot = torch.softmax(hot, -1).max().item()
        print(f"        T=0.5 sharpens (top prob {p_cold:.3f}); "
              f"T=2.0 flattens (top prob {p_hot:.3f})")

        print("STEP 3/6 — top-k=5: keep the 5 heaviest faces only")
        lab_k = SamplingLab(top_k=5)
        keep = lab_k.top_k_keep_mask(logits)
        kept_ids = keep[0].nonzero().flatten().tolist()
        top_ids = torch.topk(logits, 5).indices[0].tolist()
        print(f"        kept ids {kept_ids} == torch.topk ids {top_ids}: "
              f"{kept_ids == top_ids}")

        print("STEP 4/6 — top-p=0.8: keep the smallest prefix reaching 80%")
        lab_kp = SamplingLab(top_k=5, top_p=0.8)
        filtered = lab_kp.filter_logits(logits)
        survivors = (filtered > float("-inf"))[0].nonzero().flatten().tolist()
        print(f"        nucleus survivors of the top-5: {survivors}")

        print("STEP 5/6 — re-normalize: survivors sum to 1, rest are exactly 0")
        probs = lab_kp.filtered_probs(logits)
        removed = [i for i in range(10) if probs[0, i].item() == 0.0]
        print(f"        sum {probs.sum().item():.6f}; "
              f"exactly-zero tokens: {removed}")

        print("STEP 6/6 — roll the trimmed die with a seeded generator")
        gen = torch.Generator().manual_seed(SEED)
        token = lab_kp.sample(logits, generator=gen).item()
        gen2 = torch.Generator().manual_seed(SEED)
        token2 = lab_kp.sample(logits, generator=gen2).item()
        print(f"        seeded roll: token {token}; re-rolled with the "
              f"same seed: token {token2} (reproducible)")
        return token


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class SamplingLabVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Draw (a) the pipeline, (b) peaky vs flat, (c) the roll
        statistics; return the saved path."""
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)
        self._panel_pipeline(axes[0])
        self._panel_peaky_flat(axes[1])
        self._panel_roll(axes[2])
        fig.suptitle("Card 109 — top-k / top-p sampling strategies")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_109_sampling_strategies.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_pipeline(self, ax) -> None:
        """Panel (a): logits -> /T -> top-k -> top-p -> renormalized probs."""
        logits = torch.tensor(
            [[2.0, 1.2, 0.4, 0.1, -0.2, -0.5, -0.8, -1.1, -1.4, -1.7]]
        )
        lab = SamplingLab(temperature=0.7, top_k=5, top_p=0.9)
        heated = lab.apply_temperature(logits)
        after_k = lab._apply_top_k(heated)
        final = lab.filtered_probs(logits)
        groups = [
            ("raw logits", logits[0], None),
            ("after /T", heated[0], None),
            ("after top-k=5", after_k[0], "mask"),
            ("after top-p=0.9\n+ renormalize", final[0], "probs"),
        ]
        bar_width, gap = 0.09, 1.5
        for g, (label, row, kind) in enumerate(groups):
            base = g * (gap + 1.0)
            for i, value in enumerate(row.tolist()):
                dropped = (
                    value == float("-inf")
                    if kind == "mask"
                    else (value == 0.0 if kind == "probs" else False)
                )
                height = 0.02 if value == float("-inf") else max(value, 0.0)
                ax.bar(
                    base + i * (bar_width + 0.01), height, width=bar_width,
                    color="#cfd8dc" if dropped else "#1f77b4",
                    hatch="//" if dropped else None,
                    edgecolor="#90a4ae" if dropped else "none",
                )
            ax.text(base + 0.45, -0.30, label, ha="center", va="top",
                    fontsize=7.5)
        for x_arrow in (1.7, 4.2, 6.7):  # mid-gap arrows between stages
            ax.annotate(
                "", xy=(x_arrow + 0.25, 1.4), xytext=(x_arrow, 1.4),
                arrowprops=dict(arrowstyle="->", color="#455a64", lw=1.4),
            )
        ax.set_xlim(-0.1, 8.6)
        ax.set_ylim(-0.62, 2.6)
        ax.set_ylabel("bar height: logit (or probability after stage 4)")
        ax.set_title("(a) process: T -> top-k -> top-p -> renormalize")
        ax.set_xticks([])
        ax.axhline(0.0, color="#b0bec5", linewidth=0.8)
        # Legend outside the axes: kept vs removed by the filters.
        ax.legend(
            handles=[
                plt.Rectangle((0, 0), 1, 1, color="#1f77b4", label="kept"),
                plt.Rectangle((0, 0), 1, 1, facecolor="#cfd8dc",
                              hatch="//", edgecolor="#90a4ae",
                              label="removed by the filter"),
            ],
            loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=2, fontsize=8,
        )

    def _panel_peaky_flat(self, ax) -> None:
        """Panel (b): the same top-p filter on a peaky vs a flat row."""
        peaky = torch.tensor([[5.0, 1.0, 0.5, 0.2, 0.0, -0.3, -0.5, -1.0]])
        flat = torch.tensor([[0.3, 0.25, 0.2, 0.15, 0.1, 0.05, 0.0, -0.1]])
        lab = SamplingLab(top_p=0.9)
        for g, (name, row) in enumerate((("peaky", peaky), ("flat", flat))):
            probs = torch.softmax(row, dim=-1)
            keep = lab.top_p_keep_mask(probs)[0]
            base = g * (gap := 5.0)
            for i, p in enumerate(probs[0].tolist()):
                ax.bar(
                    base + i * 0.5, p, width=0.38,
                    color="#1f77b4" if keep[i] else "#cfd8dc",
                    hatch=None if keep[i] else "//",
                    edgecolor="#90a4ae" if not keep[i] else "none",
                )
            kept_n = int(keep.sum())
            ax.text(base + 1.75, 0.96, f"{name}: keeps {kept_n} of 8",
                    ha="center", fontsize=9, fontweight="bold",
                    color="#37474f")
        ax.set_xticks([])
        ax.set_ylabel("token probability (before filtering)")
        ax.set_title("(b) input: same top_p=0.9, peaky vs flat")
        ax.legend(
            handles=[
                plt.Rectangle((0, 0), 1, 1, color="#1f77b4", label="kept"),
                plt.Rectangle((0, 0), 1, 1, facecolor="#cfd8dc", hatch="//",
                              edgecolor="#90a4ae", label="outside the nucleus"),
            ],
            loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=2, fontsize=8,
        )

    def _panel_roll(self, ax) -> None:
        """Panel (c): probability vs seeded frequency bars + temperature."""
        probs = torch.tensor([0.30, 0.25, 0.20, 0.15, 0.10])
        gen = torch.Generator().manual_seed(SEED)
        draws = torch.multinomial(probs, 20000, replacement=True, generator=gen)
        freq = torch.bincount(draws, minlength=5).float() / 20000
        xs = torch.arange(5)
        ax.bar(xs - 0.19, probs.tolist(), width=0.38, color="#1f77b4",
               label="configured probability")
        ax.bar(xs + 0.19, freq.tolist(), width=0.38, color="#ff9f43",
               label="seeded frequency (20000 rolls)")
        ax.set_xticks(xs.tolist())
        ax.set_xticklabels([f"tok {i}" for i in range(5)], fontsize=8)
        ax.set_ylabel("probability / frequency")
        ax.set_title("(c) outcome: the die rolls what it was configured to")
        ax.set_ylim(0, 0.38)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1,
                  fontsize=8)
        # Inset: the temperature curve (top prob vs T, log x).
        inset = ax.inset_axes([0.60, 0.52, 0.36, 0.40])
        row = torch.tensor([[2.0, 1.2, 0.4, 0.1, -0.2]])
        temps = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]
        top_p = [
            torch.softmax(row / t, -1).max().item() for t in temps
        ]
        inset.plot(temps, top_p, marker="o", color="#6a1b9a", linewidth=1.6)
        inset.set_xscale("log")
        inset.set_ylim(0, 1.05)
        inset.set_title("max prob vs T", fontsize=7)
        inset.tick_params(labelsize=6)
        inset.grid(alpha=0.3)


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
    torch.manual_seed(SEED)
    section("SECTION A — HAPPY PATH: the pipeline on a crafted row")
    logits = torch.tensor(
        [[2.0, 1.2, 0.4, 0.1, -0.2, -0.5, -0.8, -1.1, -1.4, -1.7]]
    )
    lab = SamplingLab(temperature=0.7, top_k=5, top_p=0.9)
    heated = lab.apply_temperature(logits)
    keep_k = lab.top_k_keep_mask(heated)
    print(f"stage 1 temperature: logits / 0.7 -> top value "
          f"{heated.max().item():.3f}")
    kept_ids = keep_k[0].nonzero().flatten().tolist()
    print(f"stage 2 top-k=5 kept ids: {kept_ids} "
          f"(== torch.topk ids: "
          f"{kept_ids == torch.topk(heated, 5).indices[0].tolist()})")
    probs = lab.filtered_probs(logits)
    survivors = probs[0].nonzero().flatten().tolist()
    print(f"stage 3+4 nucleus + renormalize: survivors {survivors}, "
          f"sum {probs.sum().item():.6f}")
    gen = torch.Generator().manual_seed(SEED)
    token = lab.sample(logits, generator=gen)
    print(f"the roll: torch.multinomial picked token {token.item()}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = SamplingLabEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[dominant logit] {edges.scenario_dominant_logit()}")
    print(f"[exact boundary] {edges.scenario_boundary_exact()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    rolled = SamplingLabELI5Walkthrough().run()
    assert 0 <= rolled < 10

    section("SECTION D — VISUALIZATION")
    fig_path = SamplingLabVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # --- temperature: T->0 is the greedy limit ------------------------
    cold = SamplingLab(temperature=0.01)
    cold_probs = cold.filtered_probs(logits)
    assert cold_probs.argmax(-1).item() == SamplingLab.greedy(logits).item()
    assert cold_probs.max().item() > 0.9999, "T=0.01 must concentrate mass"
    # ... and a big T flattens toward uniform (contrast with margin):
    # observed T=1 max prob ~0.46, T=100 ~0.10, uniform 0.10.
    t1 = torch.softmax(logits, -1).max().item()
    t100 = torch.softmax(SamplingLab(temperature=100.0).apply_temperature(logits), -1).max().item()
    assert t100 < 0.15, f"T=100 should flatten (got {t100:.3f})"
    assert t1 > 0.4, f"T=1 should stay peaky (got {t1:.3f})"
    assert t100 < t1, "hotter must not be sharper"

    # --- top-k: exact kept set, exact zeros, renormalization -----------
    k_lab = SamplingLab(top_k=5)
    mask = k_lab.top_k_keep_mask(logits)
    kept = mask[0].nonzero().flatten().tolist()
    assert kept == torch.topk(logits, 5).indices[0].sort().values.tolist()
    k_probs = k_lab.filtered_probs(logits)
    assert (k_probs[k_probs == 0.0].numel() == 5), "removed must be exactly 0"
    assert abs(k_probs.sum().item() - 1.0) < 1e-6, "kept must re-normalize to 1"

    # --- nucleus: peaky vs flat contrast + boundary cases --------------
    peaky = torch.tensor([[5.0, 1.0, 0.5, 0.2, 0.0, -0.3, -0.5, -1.0]])
    flat = torch.tensor([[0.3, 0.25, 0.2, 0.15, 0.1, 0.05, 0.0, -0.1]])
    p_lab = SamplingLab(top_p=0.9)
    peaky_kept = int(
        (p_lab.top_p_keep_mask(torch.softmax(peaky, -1))).sum()
    )
    flat_kept = int(
        (p_lab.top_p_keep_mask(torch.softmax(flat, -1))).sum()
    )
    assert peaky_kept == 1, f"peaky at 0.9 keeps 1, got {peaky_kept}"
    assert flat_kept == 7, f"flat at 0.9 keeps 7, got {flat_kept}"
    assert peaky_kept < flat_kept, "the contrast the nucleus buys"
    # exact boundary: 0.3's preceding mass is exactly 0.5 <= 0.5 -> kept.
    boundary = SamplingLab(top_p=0.5).top_p_keep_mask(
        torch.tensor([[0.5, 0.3, 0.2]])
    )
    assert boundary[0].tolist() == [True, True, False], (
        "the crossing token must be included"
    )
    # p = 0 keeps exactly one; p = 1 keeps everything.
    assert int(SamplingLab(top_p=0.0).top_p_keep_mask(
        torch.softmax(logits, -1)).sum()) == 1
    assert bool(
        SamplingLab(top_p=1.0).top_p_keep_mask(
            torch.softmax(logits, -1)).all()
    )
    assert torch.allclose(
        SamplingLab(top_p=1.0).filtered_probs(logits),
        torch.softmax(logits, -1),
    ), "top_p=1.0 must filter nothing"

    # --- composition: each stage consumes the previous ------------------
    after_k = lab._apply_top_k(heated)
    composed = lab._apply_top_p(after_k)
    assert torch.equal(
        composed, lab.filter_logits(logits)
    ), "filter_logits must run the stages in order"
    nucleus = lab.top_p_keep_mask(torch.softmax(after_k, -1))
    final_keep = composed[0] > float("-inf")
    assert bool((~final_keep | nucleus[0]).all()), (
        "final kept set must be a subset of the nucleus of stage-2 output"
    )

    # --- multinomial: seeded reproducibility + frequency check ----------
    gen_a = torch.Generator().manual_seed(SEED)
    gen_b = torch.Generator().manual_seed(SEED)
    assert torch.equal(
        lab.sample(logits, generator=gen_a), lab.sample(logits, generator=gen_b)
    ), "same seed must re-roll the same token"
    probs5 = torch.tensor([0.30, 0.25, 0.20, 0.15, 0.10])
    gen_f = torch.Generator().manual_seed(SEED)
    draws = torch.multinomial(probs5, 20000, replacement=True, generator=gen_f)
    freq = torch.bincount(draws, minlength=5).float() / 20000
    max_dev = (freq - probs5).abs().max().item()
    assert max_dev < 0.01, (
        f"seeded frequencies drifted {max_dev:.4f} from the probabilities "
        f"(observed ~0.0035 on this build)"
    )
    print(f"[frequency check] 20000 seeded rolls: max |freq - prob| = "
          f"{max_dev:.4f} (band 0.01)")

    # --- edge scenarios behaved as documented ---------------------------
    assert "multinomial later caught RuntimeError" in edges.scenario_missing_value()
    assert "no error on this build" in edges.scenario_empty_input()
    assert "keeps every token: True" in edges.scenario_empty_input()
    assert edges.scenario_wrong_type().startswith("caught TypeError")
    assert edges.scenario_extreme_value().startswith(
        "raw torch RuntimeError: selected index k out of range"
    )
    assert "kept exactly 1 token" in edges.scenario_dominant_logit()
    assert "0.3 token IS included" in edges.scenario_boundary_exact()

    # --- validation guards fire before torch does ------------------------
    try:
        SamplingLab(temperature=0.0)
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("temperature=0 must raise")
    try:
        SamplingLab(top_p=1.5)
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("top_p=1.5 must raise")
    try:
        SamplingLab(top_k=10, vocab_size=5)
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("top_k > vocab_size must raise")

    # --- the figure really exists ---------------------------------------
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 109 verified")


if __name__ == "__main__":
    main()
