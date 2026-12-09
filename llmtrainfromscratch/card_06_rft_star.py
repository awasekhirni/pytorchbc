"""Card 06 — Rejection Sampling Fine-Tuning (RFT / Self-Taught Reasoner, STaR)

Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

ELI5
----
You ask the model many times for an answer, keep only the drafts that pass a
verifier (like a teacher grading exams), and study only from the passing drafts.
Repeating this "sample -> grade -> study" loop makes the next round of drafts
better, because the model is now imitating its own winning reasoning. If every
draft fails, the teacher whispers the correct answer once (the STaR "hint") so
the student still has something to learn from.

Abbreviations expanded
----------------------
- RFT  : Rejection Sampling Fine-Tuning — sample k outputs per prompt, keep the
         ones a verifier accepts, fine-tune (SFT) only on those accepted ones.
- STaR : Self-Taught Reasoner — an RFT variant that keeps the *rationale*
         (reasoning trace) attached to a correct answer; when all k samples fail
         it falls back to a teacher "rationalization" hint so a trace still exists.
- ReST : Reinforced Self-Training — iterates an SFT-on-accepted-data step with a
         reward-model-scoring step; the broader family RFT/STaR belong to.

Purpose / Outcome / Input dataset
---------------------------------
Purpose: improve data quality between SFT and RL by generating multiple
candidates per prompt, scoring them with a verifier, and fine-tuning only on
accepted trajectories — a self-training bridge that improves downstream
preference/RL stages.
Outcome: a higher-quality fine-tuning set and a fine-tuned checkpoint that
reduces the burden on later DPO/PPO/GRPO stages.
Input dataset: prompts with reference answers or a verifier (e.g. GSM8K);
optionally a reward model from Step 7.

Assumptions
-----------
- Environment: plain CPU Linux sandbox, Python 3.10+, torch/numpy/matplotlib.
  No GPU, no network, no model downloads, no huggingface/trl/datasets/vllm.
- Data is SYNTHETIC and toy-sized (single-digit addition "a+b=c", max_digit=3,
  24 prompts) so the whole RFT/STaR loop runs on CPU in < 60 s.
- A tiny from-scratch decoder-only Transformer (2 layers, d_model=64, n_heads=4)
  plays the role of the "policy" LM. The "rationale" in this toy is the model's
  sampled continuation; in real STaR this would be a multi-step chain-of-thought.
- All numbers/losses printed are computed by the code, not invented.

Source datasets
---------------
- GSM8K: ~7.5k grade-school math word problems (OpenAI, MIT license, exact-match
  final-answer verifier). The card references it for self-training. NOT downloaded
  here. The code generates a small SYNTHETIC arithmetic dataset with a fixed seed
  in `make_arithmetic_dataset` (problems look like "3+4=" with reference "7").

Expected outcomes
-----------------
- Baseline accuracy after a brief SFT warm-up: ~0.3-0.8 (stochastic).
- Acceptance rate stays > 0 across rounds (no mode collapse), helped by the STaR
  hint fallback that always provides a learning signal.
- Accuracy after RFT >= baseline accuracy - 0.15 (tolerance), and the best round
  reaches at least baseline - 0.05.
- All structural asserts pass: sampling length bounds, verifier correctness,
  filter_accepted is a subset of rollouts, forward logits finite & shaped.

Required packages
-----------------
torch numpy matplotlib (plus Python stdlib: os, re, random, dataclasses, typing).
"""
from __future__ import annotations

import os
import re
import random
from dataclasses import dataclass
from typing import Callable, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Figure path is resolved relative to THIS file so it works from any CWD.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FIGURE_PATH = os.path.join(SCRIPT_DIR, "figures", "card_06_rft_star.png")

# ============================ Reproducibility ============================

def set_seed(seed: int = 42) -> None:
    """Seed Python / numpy / torch (CPU) for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

# ============================ Char tokenizer ============================

class CharTokenizer:
    """Character-level tokenizer with PAD / BOS / EOS special tokens."""
    PAD, BOS, EOS = "<PAD>", "<BOS>", "<EOS>"

    def __init__(self, chars: str) -> None:
        uniq = sorted(set(chars))
        self.itos: List[str] = list(uniq) + [self.PAD, self.BOS, self.EOS]
        self.stoi = {c: i for i, c in enumerate(self.itos)}
        self.pad_id = self.stoi[self.PAD]
        self.bos_id = self.stoi[self.BOS]
        self.eos_id = self.stoi[self.EOS]
        self.vocab_size = len(self.itos)

    def encode(self, s: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        ids: List[int] = []
        if add_bos:
            ids.append(self.bos_id)
        ids.extend(self.stoi[c] for c in s if c in self.stoi)
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: List[int]) -> str:
        """Decode ids back to a string, dropping special tokens."""
        return "".join(
            self.itos[i] for i in ids
            if i not in (self.pad_id, self.bos_id, self.eos_id)
        )

# ============================ Dataclasses ============================

@dataclass
class ModelConfig:
    """Tiny decoder-only Transformer config (the policy LM)."""
    vocab_size: int = 16
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    max_len: int = 32
    pad_id: int = 0

@dataclass
class RFTConfig:
    """Rejection-sampling fine-tuning hyperparameters."""
    k: int = 6                  # samples drawn per prompt
    temperature: float = 1.0    # sampling temperature
    max_new_tokens: int = 4     # generation length per rollout
    epochs_per_round: int = 3
    lr: float = 1e-3
    rounds: int = 3
    hint_fallback: bool = True  # STaR rationalization when all k samples fail

@dataclass
class Sample:
    """One synthetic arithmetic example."""
    prompt: str       # e.g. "3+4="
    reference: str    # e.g. "7"

@dataclass
class RFTStats:
    """Per-round RFT statistics."""
    round_idx: int
    accept_rate: float
    accuracy: float
    n_accepted: int
    n_total: int

# ============================ Decoder-only Transformer ============================

class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention (no RoPE/RMSNorm; learned pos emb)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.scale = self.head_dim ** -0.5

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)                      # (B,T,H,D) each
        q = q.transpose(1, 2)                            # (B,H,T,D)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * self.scale     # (B,H,T,T)
        att = att.masked_fill(mask == 0, float("-inf"))  # causal mask
        att = F.softmax(att, dim=-1)
        out = (att @ v).transpose(1, 2).reshape(B, T, C)
        return self.proj(out)

class TransformerBlock(nn.Module):
    """Pre-norm transformer block: attention + MLP with residual connections."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, 4 * cfg.d_model),
            nn.GELU(),
            nn.Linear(4 * cfg.d_model, cfg.d_model),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), mask)
        x = x + self.mlp(self.ln2(x))
        return x

class DecoderLM(nn.Module):
    """Minimal decoder-only language model (the 'policy')."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_len, cfg.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # weight tying

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        if T > self.cfg.max_len:                  # truncate oldest tokens if too long
            idx = idx[:, -self.cfg.max_len:]
            T = self.cfg.max_len
        pos = torch.arange(T, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        mask = torch.tril(torch.ones(T, T, device=idx.device)).view(1, 1, T, T)
        for blk in self.blocks:
            x = blk(x, mask)
        x = self.ln_f(x)
        return self.head(x)

    @torch.no_grad()
    def sample(self, prompt_ids: List[int], max_new_tokens: int,
               temperature: float = 1.0, eos_id: int | None = None,
               greedy: bool = False) -> List[int]:
        """Autoregressively sample a continuation of `prompt_ids`."""
        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty (pass BOS for empty prompts)")
        self.eval()
        ids = list(prompt_ids)
        temperature = max(float(temperature), 1e-2)   # clamp to avoid div-by-zero
        for _ in range(max_new_tokens):
            ctx = ids[-self.cfg.max_len:]
            x = torch.tensor([ctx], dtype=torch.long, device=next(self.parameters()).device)
            logits = self(x)[:, -1, :]
            if greedy:
                nxt = int(logits.argmax(dim=-1).item())
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                nxt = int(torch.multinomial(probs, num_samples=1).item())
            ids.append(nxt)
            if eos_id is not None and nxt == eos_id:
                break
        return ids

# ============================ Synthetic task + verifier ============================

def make_arithmetic_dataset(n: int, max_digit: int = 3, seed: int = 0) -> List[Sample]:
    """Generate n synthetic single-digit addition problems a+b=c (no carry)."""
    rng = random.Random(seed)
    out: List[Sample] = []
    for _ in range(n):
        a = rng.randint(0, max_digit)
        b = rng.randint(0, max_digit)
        out.append(Sample(prompt=f"{a}+{b}=", reference=str(a + b)))
    return out

def verifier(response: str, reference: str) -> bool:
    """Exact-match-ish verifier: last integer in `response` equals `reference`.

    Stripping + extracting the final digit run makes it tolerant to a leading
    rationale (e.g. "3+4=7" or "the answer is 7!" both match reference "7").
    """
    if not isinstance(response, str) or not isinstance(reference, str):
        raise TypeError("response and reference must be strings")
    nums = re.findall(r"\d+", response.strip())
    if not nums:
        return False
    try:
        return int(nums[-1]) == int(reference.strip())
    except ValueError:
        return False

# ============================ Sampling + filtering ============================

def sample_k_responses(policy: DecoderLM, prompt: str, k: int,
                       temperature: float, max_new_tokens: int,
                       tok: CharTokenizer) -> List[str]:
    """Return k sampled continuations of `prompt` (decoded strings)."""
    if k < 0:
        raise ValueError("k must be >= 0")
    if k == 0:
        return []
    prompt_ids = tok.encode(prompt)
    if not prompt_ids:
        raise ValueError("prompt encodes to no tokens; cannot sample")
    out: List[str] = []
    for _ in range(k):
        ids = policy.sample(prompt_ids, max_new_tokens,
                            temperature=temperature, eos_id=tok.eos_id)
        out.append(tok.decode(ids[len(prompt_ids):]))
    return out

def filter_accepted(rollouts: List[str], reference: str,
                    verify_fn: Callable[[str, str], bool] = verifier) -> List[str]:
    """Return the subset of `rollouts` that pass the verifier."""
    return [r for r in rollouts if verify_fn(r, reference)]

# ============================ Training helpers ============================

def _encode_seq(prompt: str, response: str, tok: CharTokenizer, max_len: int) -> List[int]:
    """Encode prompt + response(+EOS), truncated to max_len."""
    return (tok.encode(prompt) + tok.encode(response, add_eos=True))[:max_len]

def train_on_sequences(policy: DecoderLM, pairs: List[Tuple[str, str]],
                       tok: CharTokenizer, cfg: ModelConfig,
                       epochs: int, lr: float) -> None:
    """SFT: minimise next-token cross-entropy on prompt+response sequences."""
    if not pairs:
        return
    policy.train()
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    for _ in range(epochs):
        random.shuffle(pairs)
        for prompt, response in pairs:
            seq = _encode_seq(prompt, response, tok, cfg.max_len)
            if len(seq) < 2:
                continue
            ids = torch.tensor([seq], dtype=torch.long)
            logits = policy(ids[:, :-1])
            targets = ids[:, 1:]
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=tok.pad_id,
            )
            opt.zero_grad()
            loss.backward()
            opt.step()

def evaluate_accuracy(policy: DecoderLM, prompts: List[str], references: List[str],
                      tok: CharTokenizer, max_new_tokens: int) -> float:
    """Greedy-decode one answer per prompt; return fraction the verifier accepts."""
    if not prompts:
        return 0.0
    policy.eval()
    correct = 0
    for prompt, ref in zip(prompts, references):
        prompt_ids = tok.encode(prompt)
        ids = policy.sample(prompt_ids, max_new_tokens, greedy=True)
        resp = tok.decode(ids[len(prompt_ids):])
        if verifier(resp, ref):
            correct += 1
    return correct / len(prompts)

# ============================ RFT / STaR round ============================

def rft_round(policy: DecoderLM, prompts: List[str], references: List[str],
              k: int, epochs: int, tok: CharTokenizer, mc: ModelConfig,
              rc: RFTConfig, round_idx: int) -> Tuple[DecoderLM, RFTStats]:
    """One RFT/STaR iteration: sample -> filter -> (hint fallback) -> SFT -> eval."""
    accepted_pairs: List[Tuple[str, str]] = []
    n_total = 0
    n_accepted = 0
    for prompt, ref in zip(prompts, references):
        rollouts = sample_k_responses(policy, prompt, k, rc.temperature,
                                      rc.max_new_tokens, tok)
        n_total += len(rollouts)
        accepted = filter_accepted(rollouts, ref)
        n_accepted += len(accepted)
        if accepted:
            # STaR: keep the *rationale* (the rollout) that led to a correct answer.
            accepted_pairs.extend((prompt, r) for r in accepted)
        elif rc.hint_fallback:
            # STaR rationalization: when all k fail, teach the reference as a hint
            # so the policy still has a correct trajectory to imitate this round.
            accepted_pairs.append((prompt, ref))
    train_on_sequences(policy, accepted_pairs, tok, mc, epochs, rc.lr)
    acc = evaluate_accuracy(policy, prompts, references, tok, rc.max_new_tokens)
    stats = RFTStats(
        round_idx=round_idx,
        accept_rate=n_accepted / max(n_total, 1),
        accuracy=acc,
        n_accepted=n_accepted,
        n_total=n_total,
    )
    return policy, stats

# ============================ Visualization ============================

def plot_rft_curves(stats_list: List[RFTStats], baseline_acc: float, path: str) -> None:
    """Save accept-rate and accuracy per RFT round to a PNG figure."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rounds = [s.round_idx for s in stats_list]
    acc_rates = [s.accept_rate for s in stats_list]
    accuracies = [s.accuracy for s in stats_list]
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10, 4))
    ax0.plot(rounds, acc_rates, "o-", color="tab:blue", label="Accept rate")
    ax0.set_xlabel("RFT round")
    ax0.set_ylabel("Acceptance rate")
    ax0.set_title("Acceptance rate per RFT round")
    ax0.set_ylim(-0.05, 1.05)
    ax0.grid(True, alpha=0.3)
    ax0.legend()
    ax1.plot(rounds, accuracies, "o-", color="tab:green", label="Accuracy")
    ax1.axhline(baseline_acc, color="tab:red", linestyle="--",
                label=f"Baseline ({baseline_acc:.2f})")
    ax1.set_xlabel("RFT round")
    ax1.set_ylabel("Greedy-decode accuracy")
    ax1.set_title("Accuracy per RFT round")
    ax1.set_ylim(-0.05, 1.05)
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    fig.suptitle("Card 06 — RFT/STaR: accept-rate & accuracy across rounds")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)
    print(f"[FIG] saved {path}")

# ============================ Edge cases ============================

def test_edge_cases() -> None:
    """Exercise empty input, wrong types, k=0, extreme values."""
    chars = "0123456789+= "
    tok = CharTokenizer(chars)
    mc = ModelConfig(vocab_size=tok.vocab_size, pad_id=tok.pad_id)
    policy = DecoderLM(mc)

    # k = 0 -> empty list (documented fallback)
    out = sample_k_responses(policy, "3+4=", k=0, temperature=1.0,
                             max_new_tokens=3, tok=tok)
    assert out == [], "k=0 should return []"
    print("[PASS] k=0 returns empty list")

    # k negative -> ValueError
    try:
        sample_k_responses(policy, "3+4=", k=-1, temperature=1.0,
                           max_new_tokens=3, tok=tok)
        assert False, "should have raised"
    except ValueError:
        print("[PASS] k<0 raises ValueError")

    # wrong type to verifier -> TypeError
    try:
        verifier(123, "7")
        assert False, "should have raised"
    except TypeError:
        print("[PASS] verifier rejects non-string with TypeError")

    # empty / no-digit response -> False (documented fallback)
    assert verifier("", "7") is False
    assert verifier("abc", "7") is False
    print("[PASS] verifier returns False on empty / no-digit response")

    # extreme temperature -> still returns a string
    r = sample_k_responses(policy, "3+4=", k=1, temperature=1e9,
                           max_new_tokens=3, tok=tok)
    assert len(r) == 1 and isinstance(r[0], str)
    print("[PASS] extreme temperature handled")

    # empty prompt -> ValueError (clear error, no silent crash)
    try:
        sample_k_responses(policy, "", k=1, temperature=1.0,
                           max_new_tokens=3, tok=tok)
        assert False, "should have raised"
    except ValueError:
        print("[PASS] empty prompt raises ValueError")

# ============================ Tests ============================

def run_tests() -> None:
    """Structural asserts: shapes, verifier, subset, finite values."""
    chars = "0123456789+= "
    tok = CharTokenizer(chars)
    mc = ModelConfig(vocab_size=tok.vocab_size, d_model=64, n_heads=4,
                     n_layers=2, max_len=32, pad_id=tok.pad_id)
    policy = DecoderLM(mc)
    prompt = "3+4="

    # 1. sampling length bounds (k >= 1)
    ids = tok.encode(prompt)
    out = policy.sample(ids, max_new_tokens=5, temperature=1.0, eos_id=tok.eos_id)
    assert len(out) >= len(ids), "sample must not drop prompt tokens"
    assert len(out) <= len(ids) + 5, "sample must respect max_new_tokens"
    print(f"[PASS] sample() length bounds (got {len(out)}, "
          f"expected {len(ids)}..{len(ids) + 5})")

    rollouts = sample_k_responses(policy, prompt, k=4, temperature=1.0,
                                  max_new_tokens=5, tok=tok)
    assert len(rollouts) == 4, "sample_k_responses must return k rollouts"
    assert all(isinstance(r, str) for r in rollouts)
    print(f"[PASS] sample_k_responses returns k={len(rollouts)} string rollouts")

    # 2. verifier rejects wrong, accepts right
    assert verifier("7", "7") is True
    assert verifier("5", "7") is False
    assert verifier("3+4=7", "7") is True
    assert verifier("3+4=5", "7") is False
    assert verifier("the answer is 7!", "7") is True   # last integer wins
    print("[PASS] verifier accepts correct / rejects wrong answers")

    # 3. filter_accepted is a subset of rollouts
    rollouts = ["7", "5", "3+4=7", "8", "abc"]
    accepted = filter_accepted(rollouts, "7")
    assert set(accepted).issubset(set(rollouts)), "accepted must be subset"
    assert "7" in accepted and "3+4=7" in accepted
    assert "5" not in accepted and "8" not in accepted
    print(f"[PASS] filter_accepted subset invariant "
          f"(kept {len(accepted)}/{len(rollouts)})")

    # 4. forward pass produces finite logits with correct shape
    seq = tok.encode(prompt, add_eos=True)
    logits = policy(torch.tensor([seq]))
    assert logits.shape == (1, len(seq), tok.vocab_size)
    assert torch.isfinite(logits).all()
    print(f"[PASS] forward logits shape {tuple(logits.shape)}, all finite")

    print("\n--- EXPECTED vs ACTUAL ---")
    print("EXPECTED: sample() length bounds | ACTUAL: len in [len(prompt), len(prompt)+max_new]")
    print("EXPECTED: sample_k returns k     | ACTUAL: returns exactly k strings")
    print("EXPECTED: verifier True/False   | ACTUAL: accepts '7'/'3+4=7', rejects '5'/'8'/'abc'")
    print("EXPECTED: accepted subset       | ACTUAL: kept set is a subset of rollouts")

# ============================ Demo ============================

def demo() -> dict:
    """Run the full RFT/STaR loop on synthetic arithmetic and report metrics."""
    chars = "0123456789+= "
    tok = CharTokenizer(chars)
    mc = ModelConfig(vocab_size=tok.vocab_size, d_model=64, n_heads=4,
                     n_layers=2, max_len=32, pad_id=tok.pad_id)
    rc = RFTConfig(k=6, temperature=1.0, max_new_tokens=4, epochs_per_round=3,
                   lr=1e-3, rounds=3, hint_fallback=True)
    policy = DecoderLM(mc)

    data = make_arithmetic_dataset(n=24, max_digit=3, seed=42)
    prompts = [s.prompt for s in data]
    references = [s.reference for s in data]
    print(f"[demo] {len(prompts)} synthetic addition prompts (max_digit=3, seed=42)")

    # Brief SFT warm-up so the policy is not purely random (prerequisite: Step 5 SFT).
    pre_pairs = [(s.prompt, s.reference) for s in data]
    train_on_sequences(policy, pre_pairs, tok, mc, epochs=12, lr=rc.lr)
    baseline_acc = evaluate_accuracy(policy, prompts, references, tok, rc.max_new_tokens)
    print(f"[demo] baseline accuracy after SFT warm-up: {baseline_acc:.3f}")

    stats_list: List[RFTStats] = []
    for r in range(rc.rounds):
        policy, stats = rft_round(policy, prompts, references, rc.k,
                                  rc.epochs_per_round, tok, mc, rc, round_idx=r)
        stats_list.append(stats)
        print(f"[demo] round {r}: accept_rate={stats.accept_rate:.3f} "
              f"accuracy={stats.accuracy:.3f} "
              f"(accepted {stats.n_accepted}/{stats.n_total})")

    plot_rft_curves(stats_list, baseline_acc, FIGURE_PATH)

    # Assertions: improvement or no collapse (tolerance for stochasticity).
    final_acc = stats_list[-1].accuracy
    best_acc = max(s.accuracy for s in stats_list)
    assert final_acc >= baseline_acc - 0.15, \
        f"accuracy collapsed: {final_acc:.3f} < baseline {baseline_acc:.3f} - 0.15"
    assert all(s.accept_rate > 0 for s in stats_list), "accept-rate collapsed to 0"
    assert all(s.accuracy > 0 for s in stats_list), "accuracy collapsed to 0"
    assert best_acc >= baseline_acc - 0.05, \
        f"no round reached baseline accuracy: best={best_acc:.3f} baseline={baseline_acc:.3f}"
    print(f"[demo] ASSERT OK: final_acc={final_acc:.3f} >= baseline {baseline_acc:.3f} - 0.15; "
          f"best={best_acc:.3f}")

    return {"baseline_acc": baseline_acc, "final_acc": final_acc,
            "best_acc": best_acc, "stats": stats_list}

# ============================ Main ============================

def main() -> None:
    set_seed(42)
    print("=" * 70)
    print("Card 06 — Rejection Sampling Fine-Tuning (RFT / STaR)")
    print("=" * 70)
    run_tests()
    print("\n--- edge cases ---")
    test_edge_cases()
    print("\n--- demo ---")
    demo()
    print(f"\n[main] done: tests passed, demo ran, figure saved to {FIGURE_PATH}")

if __name__ == "__main__":
    main()

# ============================ Exercises ============================
# 1. Replace the exact-match verifier with a "reward model" that gives partial
#    credit (e.g. 1.0 for exact match, 0.5 if the last digit is off by 1). Keep
#    only rollouts whose score exceeds a threshold (e.g. 0.5). How does the
#    accept-rate curve change versus strict exact-match?
#    Hint: add score_response(response, reference) -> float; filter on threshold.
#
# 2. Add a diversity guard against mode collapse: for each prompt, keep at most 2
#    DISTINCT accepted rationales (by exact string). This stops the policy from
#    imitating a single repetitive trace when k is large and confidence is high.
#    Hint: dedupe the accepted list per prompt before extending accepted_pairs.
#
# 3. Implement ReST-style catastrophic-forgetting control: after each RFT round,
#    mix a fraction (e.g. 30%) of the ORIGINAL SFT warm-up data into the
#    accepted_pairs before fine-tuning. Compare held-out accuracy with and
#    without the mix.
#    Hint: concat a random subsample of pre_pairs into accepted_pairs.
