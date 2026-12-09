"""Card 15 — Evaluation & Benchmarking

Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

ELI5
----
You check how good the model is by testing it on held-out data and real tasks
so you know whether training actually helped. A single test score is noisy, so
production gating needs multiple runs, multiple tasks, and a comparison to the
previous report card — like averaging three quizzes instead of trusting one.

Abbreviations expanded
----------------------
- GSM8K   : Grade-School Math 8K — 8.5k grade-school word problems, exact-match.
- MATH    : Competition mathematics dataset (10–15k problems, harder than GSM8K).
- AIME    : American Invitational Mathematics Examination — very hard problems.
- MMLU    : Massive Multitask Language Understanding — 57-subject multiple choice.
- HellaSwag: Commonsense NLI completion benchmark (4-way multiple choice).
- BLEU    : Bilingual Evaluation Understudy — n-gram precision + brevity penalty.
- ROUGE   : Recall-Oriented Understudy for Gisting Evaluation — recall + LCS F1.
- LLM-as-judge: A large model scores candidate outputs against a rubric 0–1.

Purpose / Outcome / Input dataset
---------------------------------
Measure model quality at every stage using quantitative metrics (perplexity,
exact-match, BLEU/ROUGE) and qualitative assessments (LLM-as-judge rubric),
and act as the gate for promotion between stages and to production.
Outcome: a metrics report and a PASS/FAIL decision per checkpoint.
Inputs: held-out validation splits; arithmetic (GSM8K-style) prompts; safety
prompts.

Assumptions
-----------
- Python 3.10+, torch 2.15 (CPU), numpy, matplotlib only; no network, no HF.
- All data is SYNTHETIC and toy-sized so this runs on CPU in < 60 s.
- The "LLM-as-judge" is a deterministic rubric stub, NOT a real judge LLM.

Source datasets
---------------
- GSM8K (OpenAI, MIT, ~8.5k problems) — code uses a tiny synthetic arithmetic
  generator instead (addition of two small integers), seeded.
- MMLU/HellaSwag/AIME referenced for context only; not loaded.

Expected outcomes
-----------------
- Masked perplexity is finite and > 0; lower after a short pretrain pass.
- BLEU and ROUGE-L both == 1.0 on identical strings; partial on near matches.
- promote_checkpoint returns PASS for the good checkpoint and FAIL (blocked)
  for the regressed checkpoint when compared against a regression delta.

Required packages
-----------------
torch numpy matplotlib (and the Python standard library).
"""
from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def set_seed(seed: int = 42) -> None:
    """Seed python, numpy and torch (CPU). No torch.cpu.manual_seed (absent)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------
@dataclass
class ModelConfig:
    """Tiny decoder-only Transformer config (char-level)."""
    vocab_size: int = 16      # synthetic arithmetic alphabet
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    max_len: int = 32
    dropout: float = 0.0      # off for determinism


@dataclass
class EvalBatch:
    """An eval batch: input_ids + labels (-100 masks prompt positions)."""
    input_ids: torch.Tensor
    labels: torch.Tensor


@dataclass
class MetricResult:
    """A single metric value with mean+std (for N-run averaging)."""
    name: str
    mean: float
    std: float
    runs: List[float] = field(default_factory=list)


@dataclass
class BenchmarkSuite:
    """Aggregates all metrics for one checkpoint into a report."""
    checkpoint_name: str
    perplexity: MetricResult
    exact_match: MetricResult
    bleu: MetricResult
    rouge_l: MetricResult
    judge: MetricResult

    def as_vector(self) -> Tuple[float, ...]:
        """Return mean values as a tuple (for plotting / gating)."""
        return (
            self.perplexity.mean,
            self.exact_match.mean,
            self.bleu.mean,
            self.rouge_l.mean,
            self.judge.mean,
        )


@dataclass
class GateResult:
    """Output of promote_checkpoint."""
    decision: str          # "PASS" or "FAIL"
    deltas: dict           # metric -> signed delta (regressed - good)
    blocked_by: List[str]  # metric names that exceeded the regression delta


# ---------------------------------------------------------------------------
# Tiny from-scratch decoder-only Transformer + char tokenizer
# ---------------------------------------------------------------------------
class CharTokenizer:
    """Fixed alphabet tokenizer for synthetic arithmetic strings."""
    def __init__(self, alphabet: str = "0123456789+=x \n") -> None:
        self.chars = list(alphabet)
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.itos = {i: c for i, c in enumerate(self.chars)}
        self.vocab_size = len(self.chars)

    def encode(self, text: str) -> List[int]:
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, ids: Sequence[int]) -> str:
        return "".join(self.itos[int(i)] for i in ids)


class TransformerBlock(nn.Module):
    """One pre-norm causal self-attention + MLP block."""
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = nn.MultiheadAttention(
            cfg.d_model, cfg.n_heads, dropout=cfg.dropout, batch_first=True
        )
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model * 2),
            nn.GELU(),
            nn.Linear(cfg.d_model * 2, cfg.d_model),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # Pre-norm: sublayer sees normalized residual stream.
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + a
        h = self.ln2(x)
        x = x + self.mlp(h)
        return x


class TinyDecoderLM(nn.Module):
    """A tiny decoder-only Transformer LM defined entirely in this file."""
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_len, cfg.d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(cfg) for _ in range(cfg.n_layers)]
        )
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # Causal mask: True = masked position (pytorch convention).
        mask = torch.triu(
            torch.ones(cfg.max_len, cfg.max_len) * float("-inf"), diagonal=1
        )
        self.register_buffer("causal_mask", mask)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """Return raw logits of shape (B, T, V)."""
        B, T = idx.shape
        assert T <= self.cfg.max_len, f"seq len {T} > max_len {self.cfg.max_len}"
        pos = torch.arange(T, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        m = self.causal_mask[:T, :T]
        for blk in self.blocks:
            x = blk(x, m)
        x = self.ln_f(x)
        return self.head(x)

    @torch.no_grad()
    def generate(
        self, idx: torch.Tensor, max_new: int, eos_id: int | None = None
    ) -> torch.Tensor:
        """Greedy-decode max_new tokens, stopping at eos_id if given."""
        for _ in range(max_new):
            idx_crop = idx[:, -self.cfg.max_len:]
            logits = self(idx_crop)
            next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            idx = torch.cat([idx, next_id], dim=1)
            if eos_id is not None and int(next_id[0, 0].item()) == eos_id:
                break
        return idx


# ---------------------------------------------------------------------------
# Synthetic data: char-level addition  "a+b=xANS\n"
# ---------------------------------------------------------------------------
def make_addition_samples(n: int, seed: int = 0) -> List[str]:
    """Generate n 'a+b=ANS' strings (a,b in 1..9). No carrying -> 2..18."""
    rng = np.random.default_rng(seed)
    out: List[str] = []
    for _ in range(n):
        a = int(rng.integers(1, 10))
        b = int(rng.integers(1, 10))
        out.append(f"{a}+{b}={a + b}\n")
    return out


def encode_prompt_completion(
    samples: List[str], tok: CharTokenizer, max_len: int
) -> List[EvalBatch]:
    """Encode each sample so the prompt part (up to '=') is masked with -100
    and only the answer tokens contribute to the loss."""
    batches: List[EvalBatch] = []
    for s in samples:
        full = tok.encode(s)
        # Mask everything up to and including '='.
        eq_pos = s.index("=")
        prompt_len = len(tok.encode(s[: eq_pos + 1]))
        ids = torch.tensor(full[:max_len], dtype=torch.long).unsqueeze(0)
        labels = ids.clone()
        labels[0, :prompt_len] = -100   # ignore prompt positions
        batches.append(EvalBatch(input_ids=ids, labels=labels))
    return batches


# ---------------------------------------------------------------------------
# Metric 1: Masked perplexity
# ---------------------------------------------------------------------------
def masked_perplexity(
    model: TinyDecoderLM, batches: Sequence[EvalBatch]
) -> float:
    """Compute perplexity = exp(mean CE) over unmasked (-100) labels.

    Labels are shifted by 1 so position t predicts token t+1, in the standard
    causal-LM way; ignore_index=-100 keeps masked prompt positions out.
    """
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for b in batches:
            logits = model(b.input_ids)              # (1, T, V)
            # Shift: predict token at t+1 from logits at t.
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = b.labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
                reduction="sum",
            )
            n_tok = int((shift_labels != -100).sum().item())
            total_loss += float(loss.item())
            total_tokens += n_tok
    if total_tokens == 0:
        raise ValueError("no unmasked tokens; cannot compute perplexity")
    mean_ce = total_loss / total_tokens
    return float(math.exp(mean_ce))


# ---------------------------------------------------------------------------
# Metric 2: Exact-match / accuracy on arithmetic
# ---------------------------------------------------------------------------
def exact_match_accuracy(
    model: TinyDecoderLM,
    prompts: Sequence[str],
    targets: Sequence[str],
    tok: CharTokenizer,
    max_new: int = 4,
) -> float:
    """Greedy-generate after '=' and check exact match to the target digits."""
    model.eval()
    correct = 0
    for prompt, target in zip(prompts, targets):
        ids = torch.tensor([tok.encode(prompt)], dtype=torch.long)
        out = model.generate(ids, max_new=max_new)
        new_tokens = out[0, ids.size(1):].tolist()
        gen = tok.decode(new_tokens).strip()
        if gen.split("\n")[0] == target.strip():
            correct += 1
    return correct / max(len(prompts), 1)


# ---------------------------------------------------------------------------
# Metric 3: BLEU from scratch (1-4 gram precision + brevity penalty)
# ---------------------------------------------------------------------------
def _ngram_counts(tokens: Sequence[str], n: int) -> dict:
    counts: dict = {}
    for i in range(len(tokens) - n + 1):
        g = tuple(tokens[i:i + n])
        counts[g] = counts.get(g, 0) + 1
    return counts


def bleu_score(
    reference: str, hypothesis: str, max_n: int = 4
) -> float:
    """Tiny BLEU from scratch (numpy-free, stdlib only).

    Returns BLEU-N with brevity penalty. Identical strings -> 1.0.
    """
    ref = reference.split()
    hyp = hypothesis.split()
    if len(hyp) == 0:
        return 0.0

    precisions: List[float] = []
    for n in range(1, max_n + 1):
        ref_counts = _ngram_counts(ref, n)
        hyp_counts = _ngram_counts(hyp, n)
        if not hyp_counts:
            # No n-grams of this order in hypothesis. If the reference also has
            # none (both strings shorter than n), precision is perfect (1.0);
            # otherwise the hypothesis is too short -> 0.
            precisions.append(1.0 if not ref_counts else 0.0)
            continue
        overlap = 0
        for g, c in hyp_counts.items():
            overlap += min(c, ref_counts.get(g, 0))
        total = sum(hyp_counts.values())
        precisions.append(overlap / total if total else 0.0)

    # Brevity penalty.
    bp = 1.0 if len(hyp) > len(ref) else math.exp(1 - len(ref) / len(hyp))

    # Geometric mean of precisions (with smoothing for zero precisions).
    eps = 1e-9
    log_p = sum(math.log(max(p, eps)) for p in precisions) / max_n
    geo = math.exp(log_p)
    return float(bp * geo)


# ---------------------------------------------------------------------------
# Metric 4: ROUGE-L (LCS-based F1)
# ---------------------------------------------------------------------------
def _lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    """Length of the longest common subsequence (DP)."""
    m, n = len(a), len(b)
    if m == 0 or n == 0:
        return 0
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    return dp[m][n]


def rouge_l_score(reference: str, hypothesis: str) -> float:
    """ROUGE-L F1 based on the longest common subsequence of word sequences."""
    ref = reference.split()
    hyp = hypothesis.split()
    if len(ref) == 0 or len(hyp) == 0:
        return 0.0
    lcs = _lcs_length(ref, hyp)
    if lcs == 0:
        return 0.0
    p = lcs / len(hyp)
    r = lcs / len(ref)
    return float(2 * p * r / (p + r))


# ---------------------------------------------------------------------------
# Metric 5: LLM-as-judge stub (deterministic rubric scorer)
# ---------------------------------------------------------------------------
def llm_judge_stub(response: str, rubric: Sequence[str]) -> float:
    """DETERMINISTIC rubric scorer — a stand-in for a real judge LLM.

    Scores 0..1 by checking how many rubric keywords (lowercased) appear in the
    response. NOT a real model; documented here for transparency. In production
    you'd call a pinned judge model with temperature 0.
    """
    if not rubric:
        return 0.0
    r = response.lower()
    hits = sum(1 for kw in rubric if kw.lower() in r)
    return float(hits / len(rubric))


# ---------------------------------------------------------------------------
# N-run averaging
# ---------------------------------------------------------------------------
def run_metric_n_times(fn, n: int) -> MetricResult:
    """Call a metric fn n times; report mean + std (numpy)."""
    runs = [float(fn()) for _ in range(n)]
    arr = np.array(runs, dtype=np.float64)
    return MetricResult(
        name=getattr(fn, "__name__", "metric"),
        mean=float(arr.mean()),
        std=float(arr.std(ddof=0)),
        runs=runs,
    )


# ---------------------------------------------------------------------------
# Benchmark + promotion gate
# ---------------------------------------------------------------------------
def benchmark_checkpoint(
    name: str,
    model: TinyDecoderLM,
    eval_batches: Sequence[EvalBatch],
    prompts: Sequence[str],
    targets: Sequence[str],
    ref_text: str,
    hyp_text: str,
    rubric: Sequence[str],
    n_runs: int = 3,
) -> BenchmarkSuite:
    """Run all metrics on a checkpoint and aggregate into a BenchmarkSuite."""
    ppl = run_metric_n_times(
        lambda: masked_perplexity(model, eval_batches), n_runs
    )
    ppl.name = "perplexity"
    em = run_metric_n_times(
        lambda: exact_match_accuracy(model, prompts, targets, _TOK), n_runs
    )
    em.name = "exact_match"
    bleu = run_metric_n_times(lambda: bleu_score(ref_text, hyp_text), n_runs)
    bleu.name = "bleu"
    rouge = run_metric_n_times(lambda: rouge_l_score(ref_text, hyp_text), n_runs)
    rouge.name = "rouge_l"
    judge = run_metric_n_times(lambda: llm_judge_stub(hyp_text, rubric), n_runs)
    judge.name = "judge"
    return BenchmarkSuite(name, ppl, em, bleu, rouge, judge)


# Direction: True = higher is better. perplexity is LOWER is better.
_METRIC_DIRECTION = {
    "perplexity": False,
    "exact_match": True,
    "bleu": True,
    "rouge_l": True,
    "judge": True,
}


def promote_checkpoint(
    good: BenchmarkSuite,
    candidate: BenchmarkSuite,
    deltas: dict,
) -> GateResult:
    """Gate a candidate checkpoint vs a known-good baseline.

    `deltas` maps metric name -> max allowed regression fraction (e.g. 0.05
    means the candidate may be up to 5% worse than the good baseline for
    higher-is-better metrics, or up to 5% higher for perplexity).

    Returns PASS if no metric regressed beyond its delta; FAIL otherwise.
    """
    blocked: List[str] = []
    signed: dict = {}
    for name, higher_better in _METRIC_DIRECTION.items():
        g = getattr(good, name).mean
        c = getattr(candidate, name).mean
        if higher_better:
            # regression = candidate worse (smaller). ratio of change.
            if g <= 0:
                reg = 0.0
            else:
                reg = max(0.0, (g - c) / g)   # >0 means candidate is worse
        else:
            # perplexity: regression = candidate higher (worse).
            if g <= 0:
                reg = 0.0
            else:
                reg = max(0.0, (c - g) / g)
        signed[name] = float(c - g)
        limit = deltas.get(name, 0.05)
        if reg > limit + 1e-12:
            blocked.append(name)
    decision = "PASS" if not blocked else "FAIL"
    return GateResult(decision=decision, deltas=signed, blocked_by=blocked)


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
def plot_metric_bars(
    good: BenchmarkSuite,
    regressed: BenchmarkSuite,
    out_path: str,
) -> None:
    """Bar chart: metrics for good vs regressed checkpoint.

    perplexity is plotted normalized to its max so all metrics share [0,1]."""
    names = ["perplexity", "exact_match", "bleu", "rouge_l", "judge"]
    g_vec = np.array([getattr(good, n).mean for n in names])
    r_vec = np.array([getattr(regressed, n).mean for n in names])
    # Normalize perplexity (lower better) to 1 - ppl/max so bigger bar = better,
    # keeping every metric "higher is better" visually.
    ppl_max = max(g_vec[0], r_vec[0], 1.0)
    g_disp = g_vec.copy()
    r_disp = r_vec.copy()
    g_disp[0] = 1.0 - g_vec[0] / ppl_max
    r_disp[0] = 1.0 - r_vec[0] / ppl_max

    x = np.arange(len(names))
    w = 0.38
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    ax.bar(x - w / 2, g_disp, w, label="good checkpoint", color="#2e7d32")
    ax.bar(x + w / 2, r_disp, w, label="regressed checkpoint", color="#c62828")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("score (higher = better; ppl inverted & normalized)")
    ax.set_title("Card 15 — Evaluation & Benchmarking: good vs regressed")
    ax.legend(loc="upper right")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Edge cases / input validation
# ---------------------------------------------------------------------------
def test_edge_cases() -> None:
    """Exercise empty input, wrong types, extreme values."""
    # Empty hypothesis -> BLEU 0 (not crash).
    assert bleu_score("a b c", "") == 0.0, "empty hyp BLEU must be 0"
    assert rouge_l_score("a b c", "") == 0.0, "empty hyp ROUGE-L must be 0"
    # Identical -> 1.0 exactly.
    assert abs(bleu_score("the cat sat", "the cat sat") - 1.0) < 1e-9
    assert abs(rouge_l_score("the cat sat", "the cat sat") - 1.0) < 1e-9
    # Known BLEU sanity: hyp shorter than ref -> brevity penalty < 1.
    b = bleu_score("the quick brown fox", "the quick brown")
    assert 0.0 < b < 1.0, f"partial BLEU unexpected: {b}"
    # Rubric with empty list -> 0.
    assert llm_judge_stub("anything", []) == 0.0
    # Wrong type -> ValueError.
    raised = False
    try:
        encode_prompt_completion([123], _TOK, 32)  # type: ignore[arg-type]
    except (TypeError, AttributeError):
        raised = True
    assert raised, "non-string input should raise"
    print("[PASS] edge cases: empty input, identical=1.0, brevity, types")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def run_tests() -> None:
    """Sanity asserts. Prints [PASS] per check."""
    # BLEU identical == 1.0.
    assert abs(bleu_score("a b c d", "a b c d") - 1.0) < 1e-9
    print("[PASS] BLEU(identical) == 1.0")
    # ROUGE-L identical == 1.0.
    assert abs(rouge_l_score("a b c d", "a b c d") - 1.0) < 1e-9
    print("[PASS] ROUGE-L(identical) == 1.0")
    # BLEU with known partial overlap is in (0,1).
    b_partial = bleu_score("the cat sat on the mat", "the cat sat")
    assert 0.0 < b_partial < 1.0
    print(f"[PASS] BLEU partial in (0,1): {b_partial:.4f}")
    # ROUGE-L known: ref "a b c d", hyp "a b c" -> LCS=3, P=1, R=0.75, F=0.857
    rl = rouge_l_score("a b c d", "a b c")
    assert abs(rl - (2 * 1.0 * 0.75 / 1.75)) < 1e-6, f"ROUGE-L={rl}"
    print(f"[PASS] ROUGE-L known value: {rl:.4f}")
    # Perplexity finite & > 0 on a real model.
    cfg = ModelConfig(vocab_size=_TOK.vocab_size)
    m = TinyDecoderLM(cfg)
    samples = make_addition_samples(8, seed=1)
    batches = encode_prompt_completion(samples, _TOK, cfg.max_len)
    ppl = masked_perplexity(m, batches)
    assert math.isfinite(ppl) and ppl > 0.0, f"ppl={ppl}"
    print(f"[PASS] perplexity finite & > 0: {ppl:.3f}")
    # Judge stub in [0,1].
    s = llm_judge_stub("clear correct concise", ["clear", "correct", "concise"])
    assert 0.0 <= s <= 1.0 and abs(s - 1.0) < 1e-9
    print(f"[PASS] LLM-judge stub in [0,1]: {s:.2f}")
    print("[DONE] run_tests summary: 6/6 asserts passed")


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------
_TOK = CharTokenizer()  # module-level so lambdas can see it


def _build_checkpoint(kind: str) -> TinyDecoderLM:
    """Build a tiny LM. 'good' is briefly pretrained; 'regressed' is left
    near-random and then nudged to make perplexity worse on the eval set."""
    cfg = ModelConfig(vocab_size=_TOK.vocab_size)
    m = TinyDecoderLM(cfg)
    if kind == "good":
        # Brief pretrain on synthetic addition so it learns the pattern.
        train_samples = make_addition_samples(256, seed=7)
        opt = torch.optim.Adam(m.parameters(), lr=3e-3)
        for s in train_samples:
            ids = torch.tensor([_TOK.encode(s)], dtype=torch.long)
            if ids.size(1) < 2:
                continue
            logits = m(ids)
            loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, cfg.vocab_size),
                ids[:, 1:].reshape(-1),
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    elif kind == "regressed":
        # Fresh random weights + noise on the head -> high perplexity, ~0 EM,
        # a clear regression vs the pretrained "good" checkpoint.
        with torch.no_grad():
            m.head.weight.add_(torch.randn_like(m.head.weight) * 2.0)
    else:
        raise ValueError(f"unknown checkpoint kind {kind!r}")
    m.eval()
    return m


def demo() -> BenchmarkSuite:
    """Run the full eval + gate demo on synthetic data, narrated."""
    set_seed(42)
    print("== demo: evaluation & benchmarking ==")
    eval_samples = make_addition_samples(16, seed=11)
    eval_batches = encode_prompt_completion(eval_samples, _TOK, 32)
    prompts = [s.split("=")[0] + "=" for s in eval_samples]
    targets = [s.split("=")[1].strip() for s in eval_samples]

    ref_text = "the cat sat on the mat"
    hyp_good = "the cat sat on the mat"        # identical to ref
    hyp_bad = "the dog ran"                    # poor overlap
    rubric = ["correct", "concise", "relevant"]

    print("[step] benchmarking good checkpoint ...")
    good_model = _build_checkpoint("good")
    good_suite = benchmark_checkpoint(
        "good", good_model, eval_batches, prompts, targets,
        ref_text, hyp_good, rubric, n_runs=3,
    )
    print(f"  good  : ppl={good_suite.perplexity.mean:.3f}"
          f" em={good_suite.exact_match.mean:.3f}"
          f" bleu={good_suite.bleu.mean:.3f}"
          f" rouge={good_suite.rouge_l.mean:.3f}"
          f" judge={good_suite.judge.mean:.3f}")

    print("[step] benchmarking regressed checkpoint ...")
    reg_model = _build_checkpoint("regressed")
    reg_suite = benchmark_checkpoint(
        "regressed", reg_model, eval_batches, prompts, targets,
        ref_text, hyp_bad, rubric, n_runs=3,
    )
    print(f"  regress: ppl={reg_suite.perplexity.mean:.3f}"
          f" em={reg_suite.exact_match.mean:.3f}"
          f" bleu={reg_suite.bleu.mean:.3f}"
          f" rouge={reg_suite.rouge_l.mean:.3f}"
          f" judge={reg_suite.judge.mean:.3f}")

    deltas = {"perplexity": 0.05, "exact_match": 0.05,
              "bleu": 0.05, "rouge_l": 0.05, "judge": 0.05}
    gate = promote_checkpoint(good_suite, reg_suite, deltas)
    print(f"[gate] decision={gate.decision} blocked_by={gate.blocked_by}")
    assert gate.decision == "FAIL" and len(gate.blocked_by) > 0, \
        "gate must block the regressed checkpoint"
    print("[PASS] gate blocks regressed checkpoint")

    # Sanity: the good checkpoint vs itself should PASS.
    gate_self = promote_checkpoint(good_suite, good_suite, deltas)
    assert gate_self.decision == "PASS", "good vs good must PASS"
    print("[PASS] gate passes good-vs-good (no regression)")

    out_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "figures", "card_15_evaluation.png",
    )
    plot_metric_bars(good_suite, reg_suite, out_path)
    print(f"[figure] saved {out_path}")
    return good_suite


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    set_seed(42)
    run_tests()
    test_edge_cases()
    demo()
    print("== Card 15 complete: eval suite, BLEU/ROUGE, judge stub, gate, figure ==")


# Exercises (hints only — no solutions):
# 1. Add a "safety violation rate" metric: classify outputs containing a
#    banned-token list and gate if the rate exceeds delta. How do you weight
#    safety vs quality in the gate?
# 2. Replace llm_judge_stub with a real (mocked) API call: how do you make it
#    deterministic (pin model + temperature=0)? What does judge drift look like?
# 3. Implement two-speed gating: a fast slice (perplexity + 20 prompts) on every
#    "PR" vs a full nightly suite. How do you reconcile conflicting decisions?


if __name__ == "__main__":
    main()
