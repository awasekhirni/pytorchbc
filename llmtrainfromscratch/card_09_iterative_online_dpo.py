"""Card 09 — Iterative / Online Direct Preference Optimization (Iterative DPO / Online DPO)

Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

ELI5:
Instead of one DPO pass on a fixed dataset, you keep asking the model for new
answers, labeling them, and re-running DPO — so the data keeps up with the model.
Static DPO is like studying from a fixed textbook; iterative DPO is like taking
new quizzes every week, grading them, and studying your own mistakes — the
material keeps pace with you.

Abbreviations expanded:
- DPO  : Direct Preference Optimization — tune a policy directly on
        chosen/rejected pairs via a contrastive logistic loss against a frozen
        reference policy; no separate reward model is trained.
- SPIN : Self-Play Fine-Tuning — an iterative self-play method where the model's
        own outputs become the "rejected" class against a (synthetic or real)
        target distribution; a close cousin of iterative DPO.
- RM   : Reward Model — a scalar scorer over (prompt, response) used to rank or
        label rollouts; in this card a verifiable-task scorer can play this role.

Purpose / Outcome / Input dataset:
Close the gap between offline preference learning and full online RL by
alternating (a) generate responses with the current policy, (b) score/label them
with a verifier or RM, (c) run another DPO update. Outcome: a checkpoint that
improves across iterations beyond single-pass DPO, with freshness of preference
data tracked per iteration. Input: a small seed preference set plus online
rollouts of the current policy scored by a verifier/RM.

Assumptions:
- Python 3.10+, torch + numpy + matplotlib, CPU only, < 60 s end-to-end.
- Data is SYNTHETIC and toy-sized: a char-level decoder-only Transformer
  (2 layers, d_model=64, 4 heads, vocab=12) on a synthetic single-digit
  addition task. No network, no model downloads, no external datasets.

Source datasets:
The card references UltraFeedback (real, open, ~64k preference pairs; origin:
HuggingFace OpenAssistant / LMSYS; license: ODC-BY / Apache-2.0; schema:
prompt, chosen_response, rejected_response, ...). This module does NOT download
it; instead it uses a SYNTHETIC seed preference set generated with a fixed seed
in code (``SeedPreferenceSet.make``) and an exact-match arithmetic verifier over
current-policy rollouts.

Expected outcomes:
- DPO loss is finite and decreases within an update.
- At each iteration >= 1 preference pair is produced from rollouts.
- The chosen-vs-rejected log-prob gap is POSITIVE after the final iteration.
- The frozen reference model is byte-for-byte unchanged across the whole loop.

Required packages: torch numpy matplotlib (stdlib only otherwise).
"""
from __future__ import annotations

import os
import copy
import random
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------- Reproducibility ----------------

def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy and PyTorch (CPU) for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------- Dataclasses ----------------

@dataclass
class PolicyConfig:
    """Hyperparameters for the tiny decoder-only Transformer policy."""
    vocab_size: int = 12
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    max_len: int = 32
    seed: int = 42


@dataclass
class DPOConfig:
    """Hyperparameters for DPO updates and the iterative online loop."""
    beta: float = 0.5
    lr: float = 2e-3
    steps: int = 12
    n_iters: int = 3
    rollouts_per_prompt: int = 4
    temperature: float = 1.5
    max_new_tokens: int = 2
    warm_start_steps: int = 12


@dataclass
class PreferencePair:
    """A single preference pair: chosen vs rejected completion for a prompt."""
    prompt: str
    chosen: str
    rejected: str


@dataclass
class SeedPreferenceSet:
    """Small fixed preference set used to warm-start the policy before the loop."""
    pairs: List[PreferencePair] = field(default_factory=list)
    seed: int = 42

    @classmethod
    def make(cls, n: int = 8, seed: int = 42) -> "SeedPreferenceSet":
        """Generate `n` objective (prompt, correct, wrong) pairs with a fixed rng."""
        rng = random.Random(seed)
        pairs: List[PreferencePair] = []
        for _ in range(n):
            a, b = rng.randint(0, 9), rng.randint(0, 9)
            correct = str(a + b)
            wrong_val = (a + b + rng.randint(1, 9)) % 19
            if str(wrong_val) == correct:
                wrong_val = (wrong_val + 1) % 19
            pairs.append(PreferencePair(f"{a}+{b}=", correct, str(wrong_val)))
        return cls(pairs=pairs, seed=seed)


@dataclass
class IterMetric:
    """Metrics recorded for one iteration of the online DPO loop."""
    iteration: int
    n_pairs: int        # rollout-derived pairs this iteration
    win_rate: float     # fraction of rollouts that exactly match the verifier
    gap_before: float   # mean log P(chosen) - log P(rejected) before update
    gap_after: float    # mean log P(chosen) - log P(rejected) after update
    loss: float         # final DPO loss of this iteration's update


# ---------------- Char-level tokenizer ----------------

class CharTokenizer:
    """Tiny char-level tokenizer for the synthetic arithmetic task (vocab = 12)."""

    def __init__(self) -> None:
        chars = "0123456789+="  # 10 digits, plus, equals
        self.chars = chars
        self.stoi = {c: i for i, c in enumerate(chars)}
        self.itos = {i: c for i, c in enumerate(chars)}

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, s: str) -> List[int]:
        return [self.stoi[c] for c in s]

    def decode(self, ids) -> str:
        return "".join(self.itos[int(i)] for i in ids)


# ---------------- Tiny from-scratch decoder-only Transformer ----------------

class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention implemented from scratch."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)              # each (B, T, nh, hd)
        q = q.transpose(1, 2)                    # (B, nh, T, hd)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
        scores = scores.masked_fill(~mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, T, C)
        return self.proj(out)


class TransformerBlock(nn.Module):
    """Pre-norm Transformer block: causal attention + MLP."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


class TinyDecoderTransformer(nn.Module):
    """Tiny decoder-only Transformer policy (from scratch, char-level)."""

    def __init__(self, vocab_size: int, d_model: int = 64, n_heads: int = 4,
                 n_layers: int = 2, max_len: int = 32) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """idx: (batch, seq) of token ids -> logits (batch, seq, vocab)."""
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device).unsqueeze(0)
        x = self.token_embed(idx) + self.pos_embed(pos)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        return self.head(x)


# ---------------- DPO building blocks ----------------

def seq_logprob(model: nn.Module, prompt_ids: torch.Tensor,
                response_ids: torch.Tensor) -> torch.Tensor:
    """Sum of log P(response_t | prompt, response_<t) under `model`.
    Differentiable wrt `model` parameters. prompt_ids / response_ids are 1-D."""
    full = torch.cat([prompt_ids, response_ids])
    logits = model(full.unsqueeze(0))[0]            # (seq, vocab)
    log_probs = F.log_softmax(logits, dim=-1)
    p = len(prompt_ids)
    # logits[i] predicts token at position i+1; response[0] (pos p) uses logits[p-1]
    selected = log_probs[p - 1: p - 1 + len(response_ids)]
    return selected.gather(1, response_ids.unsqueeze(1)).squeeze(1).sum()


def dpo_loss(policy: nn.Module, ref: nn.Module,
             pairs: List[PreferencePair], beta: float,
             tokenizer: CharTokenizer) -> torch.Tensor:
    """Standard DPO loss: -log sigmoid(beta * ((logpi_c - logref_c) - (logpi_r - logref_r)))."""
    if not pairs:
        raise ValueError("dpo_loss: no preference pairs provided")
    losses = []
    for pair in pairs:
        p_ids = torch.tensor(tokenizer.encode(pair.prompt), dtype=torch.long)
        c_ids = torch.tensor(tokenizer.encode(pair.chosen), dtype=torch.long)
        r_ids = torch.tensor(tokenizer.encode(pair.rejected), dtype=torch.long)
        pi_c = seq_logprob(policy, p_ids, c_ids)
        pi_r = seq_logprob(policy, p_ids, r_ids)
        with torch.no_grad():                       # ref is frozen
            ref_c = seq_logprob(ref, p_ids, c_ids)
            ref_r = seq_logprob(ref, p_ids, r_ids)
        log_ratio = beta * ((pi_c - ref_c) - (pi_r - ref_r))
        losses.append(-F.logsigmoid(log_ratio))
    return torch.stack(losses).mean()


def dpo_update(policy: nn.Module, ref: nn.Module, pairs: List[PreferencePair],
               beta: float, lr: float, steps: int,
               tokenizer: CharTokenizer) -> float:
    """Run `steps` DPO gradient steps on `pairs`; returns final loss (float)."""
    if not pairs:
        raise ValueError("dpo_update: no preference pairs provided")
    policy.train()
    opt = torch.optim.AdamW(policy.parameters(), lr=lr)
    last = float("nan")
    for _ in range(steps):
        opt.zero_grad()
        loss = dpo_loss(policy, ref, pairs, beta, tokenizer)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        last = float(loss.detach())
    return last


# ---------------- Rollouts ----------------

@torch.no_grad()
def generate_rollouts(policy: nn.Module, prompts: List[str], k: int,
                      temperature: float, tokenizer: CharTokenizer,
                      max_new_tokens: int = 2) -> List[Tuple[str, List[str]]]:
    """For each prompt, sample `k` completions from the current policy.
    Returns a list of (prompt, [completion_1, ..., completion_k])."""
    policy.eval()
    out: List[Tuple[str, List[str]]] = []
    temp = max(float(temperature), 1e-3)
    for prompt in prompts:
        comp_list: List[str] = []
        for _ in range(k):
            ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long)  # (1, T)
            for _ in range(max_new_tokens):
                logits = policy(ids)[:, -1, :] / temp
                probs = F.softmax(logits, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1)
                ids = torch.cat([ids, nxt], dim=1)
            new_ids = ids[0, len(prompt):].tolist()
            comp_list.append(tokenizer.decode(new_ids))
        out.append((prompt, comp_list))
    return out


# ---------------- Verifier and Reward Model labelers ----------------

def parse_arith(prompt: str) -> Tuple[int, int]:
    """Parse an 'a+b=' prompt into (a, b). Raises ValueError on malformed input."""
    s = prompt.strip().rstrip("=")
    if "+" not in s:
        raise ValueError(f"parse_arith: no '+' in {prompt!r}")
    a_str, b_str = s.split("+")
    return int(a_str), int(b_str)


def arithmetic_verifier(prompt: str, completion: str) -> float:
    """Objective verifier for 'a+b=' prompts. Returns a real-valued score:
    exact match -> 10.0; otherwise partial-credit char overlap in [0, 1]."""
    try:
        a, b = parse_arith(prompt)
    except (ValueError, TypeError):
        return 0.0
    correct = str(a + b)
    comp = completion.strip()
    if comp == correct:
        return 10.0
    n = max(len(comp), len(correct))
    if n == 0:
        return 0.0
    matched = sum(1 for c1, c2 in zip(comp, correct) if c1 == c2)
    return matched / n


def _label(rollouts, scores_per_prompt) -> List[PreferencePair]:
    """Shared helper: pick chosen=max, rejected=min per prompt; skip ties."""
    pairs: List[PreferencePair] = []
    for (prompt, completions), scores in zip(rollouts, scores_per_prompt):
        if len(completions) < 2:
            continue
        i_max = max(range(len(completions)), key=lambda i: scores[i])
        i_min = min(range(len(completions)), key=lambda i: scores[i])
        if abs(scores[i_max] - scores[i_min]) < 1e-9:
            continue
        pairs.append(PreferencePair(prompt, completions[i_max], completions[i_min]))
    return pairs


def label_with_verifier(rollouts: List[Tuple[str, List[str]]],
                        verifier: Callable[[str, str], float]
                        ) -> List[PreferencePair]:
    """Build chosen/rejected pairs from per-prompt rollouts using a verifier."""
    scores_per_prompt = [
        [verifier(prompt, c) for c in completions] for prompt, completions in rollouts
    ]
    return _label(rollouts, scores_per_prompt)


class RewardModel(nn.Module):
    """Tiny reward model: mean-pooled token embedding -> scalar reward.
    Holds a tokenizer reference so ``label_with_rm(rollouts, rm)`` needs no extra arg."""

    def __init__(self, vocab_size: int, tokenizer: CharTokenizer,
                 embed_dim: int = 16, seed: int = 42) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.tokenizer = tokenizer
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.head = nn.Linear(embed_dim, 1)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        if token_ids.dim() == 1:
            token_ids = token_ids.unsqueeze(0)
        e = self.embed(token_ids).mean(dim=1)       # (batch, embed_dim)
        return self.head(e).squeeze(-1)             # (batch,)

    def score(self, prompt: str, completion: str) -> float:
        ids = torch.tensor(self.tokenizer.encode(prompt + completion), dtype=torch.long)
        with torch.no_grad():
            return float(self.forward(ids))


def label_with_rm(rollouts: List[Tuple[str, List[str]]], rm: "RewardModel"
                  ) -> List[PreferencePair]:
    """Build chosen/rejected pairs from rollouts using a learned RewardModel."""
    scores_per_prompt = [
        [rm.score(prompt, c) for c in completions]
        for prompt, completions in rollouts
    ]
    return _label(rollouts, scores_per_prompt)


# ---------------- Iterative / Online DPO loop ----------------

def compute_gap(policy: nn.Module, pairs: List[PreferencePair],
                tokenizer: CharTokenizer) -> float:
    """Mean (log P_policy(chosen) - log P_policy(rejected)) over pairs; no grad."""
    if not pairs:
        return 0.0
    gaps: List[float] = []
    with torch.no_grad():
        for pair in pairs:
            p_ids = torch.tensor(tokenizer.encode(pair.prompt), dtype=torch.long)
            c_ids = torch.tensor(tokenizer.encode(pair.chosen), dtype=torch.long)
            r_ids = torch.tensor(tokenizer.encode(pair.rejected), dtype=torch.long)
            gaps.append(float(seq_logprob(policy, p_ids, c_ids) - seq_logprob(policy, p_ids, r_ids)))
    return float(np.mean(gaps))


def iterative_dpo(policy: nn.Module, ref: nn.Module, prompts: List[str],
                  verifier: Callable[[str, str], float], tokenizer: CharTokenizer,
                  cfg: DPOConfig,
                  seed_pairs: Optional[List[PreferencePair]] = None,
                  labeler: str = "verifier",
                  rm: Optional[RewardModel] = None) -> List[IterMetric]:
    """Orchestrate generate -> label -> dpo_update for cfg.n_iters iterations.
    Tracks per-iter: number of pairs, exact-match win rate, chosen-vs-rejected
    logprob gap before/after update, and final DPO loss."""
    metrics: List[IterMetric] = []
    for it in range(cfg.n_iters):
        # (a) generate rollouts with the current policy
        rollouts = generate_rollouts(policy, prompts, cfg.rollouts_per_prompt,
                                     cfg.temperature, tokenizer,
                                     max_new_tokens=cfg.max_new_tokens)
        # (b) label with verifier (objective) or RM (learned)
        if labeler == "rm" and rm is not None:
            rollout_pairs = label_with_rm(rollouts, rm)
        else:
            rollout_pairs = label_with_verifier(rollouts, verifier)
        # at each iteration >= 1 pair must be produced
        assert len(rollout_pairs) >= 1, f"iter {it}: no rollout pairs produced"
        # win rate = fraction of rollouts that exactly match
        n_correct = sum(1 for p, cs in rollouts for c in cs if verifier(p, c) >= 10.0)
        n_total = sum(len(cs) for _, cs in rollouts)
        win_rate = n_correct / max(n_total, 1)
        # gap before update
        gap_before = compute_gap(policy, rollout_pairs, tokenizer)
        # (c) DPO update — combine fresh rollout pairs with seed replay for stability
        all_pairs = rollout_pairs + (seed_pairs or [])
        loss = dpo_update(policy, ref, all_pairs, cfg.beta, cfg.lr, cfg.steps, tokenizer)
        assert torch.isfinite(torch.tensor(loss)), f"iter {it}: loss not finite"
        # gap after update
        gap_after = compute_gap(policy, rollout_pairs, tokenizer)
        metrics.append(IterMetric(iteration=it, n_pairs=len(rollout_pairs),
                                  win_rate=win_rate, gap_before=gap_before,
                                  gap_after=gap_after, loss=loss))
        print(f"  [iter {it}] pairs={len(rollout_pairs)} win_rate={win_rate:.3f} "
              f"gap {gap_before:+.3f} -> {gap_after:+.3f} loss={loss:.4f}")
    return metrics


# ---------------- Edge cases ----------------

def test_edge_cases() -> None:
    """Exercise missing values, empty input, wrong types, extreme values."""
    tok = CharTokenizer()
    pcfg = PolicyConfig()
    pol = TinyDecoderTransformer(tok.vocab_size, pcfg.d_model, pcfg.n_heads,
                                 pcfg.n_layers, pcfg.max_len)
    ref = copy.deepcopy(pol)
    for p in ref.parameters():
        p.requires_grad_(False)
    # empty prompts -> empty rollouts
    assert generate_rollouts(pol, [], k=2, temperature=1.0, tokenizer=tok) == []
    # empty rollouts -> empty pairs
    assert label_with_verifier([], arithmetic_verifier) == []
    # empty pairs -> ValueError
    try:
        dpo_update(pol, ref, [], beta=0.5, lr=1e-3, steps=1, tokenizer=tok)
        raise AssertionError("expected ValueError for empty pairs")
    except ValueError:
        pass
    # malformed prompt -> verifier returns 0.0 (no crash); correct answer -> 10.0
    assert arithmetic_verifier("garbage", "1") == 0.0
    assert arithmetic_verifier("3+5=", "8") == 10.0
    # single rollout per prompt -> no pair (need >= 2)
    ro = generate_rollouts(pol, ["3+5="], k=1, temperature=1.0, tokenizer=tok, max_new_tokens=2)
    assert label_with_verifier(ro, arithmetic_verifier) == []
    # extreme beta -> loss still finite (sigmoid saturates, not inf)
    pair = [PreferencePair("3+5=", "8", "9")]
    loss = dpo_loss(pol, ref, pair, beta=1e6, tokenizer=tok)
    assert torch.isfinite(loss), "extreme beta should still give finite loss"
    print("[PASS] edge cases handled")


# ---------------- Demo ----------------

def demo() -> dict:
    """Run iterative / online DPO end-to-end on synthetic arithmetic."""
    print("=== Card 09 demo: Iterative / Online DPO ===")
    set_seed(42)
    tok = CharTokenizer()
    pcfg = PolicyConfig()
    cfg = DPOConfig()
    policy = TinyDecoderTransformer(tok.vocab_size, pcfg.d_model, pcfg.n_heads,
                                    pcfg.n_layers, pcfg.max_len)
    # frozen reference (snapshot for byte-for-byte check)
    ref = copy.deepcopy(policy)
    for p in ref.parameters():
        p.requires_grad_(False)
    ref.eval()
    ref_before = copy.deepcopy(ref.state_dict())
    # seed preference set + warm-start single-pass DPO
    seed = SeedPreferenceSet.make(n=8, seed=42)
    print(f"Seed preference set: {len(seed.pairs)} pairs; examples:")
    for pair in seed.pairs[:3]:
        print(f"  {pair.prompt} chosen={pair.chosen!r} rejected={pair.rejected!r}")
    print("Warm-start: single-pass DPO on seed set...")
    ws_loss = dpo_update(policy, ref, seed.pairs, cfg.beta, cfg.lr,
                         cfg.warm_start_steps, tok)
    print(f"  warm-start final loss = {ws_loss:.4f}")
    # online prompts for the iterative loop
    prompts = [f"{a}+{b}=" for a, b in
               [(2, 3), (4, 5), (1, 7), (6, 2), (3, 3), (8, 1), (5, 5), (0, 9)]]
    print(f"Iterative DPO: {cfg.n_iters} iterations, k={cfg.rollouts_per_prompt}, "
          f"beta={cfg.beta}, lr={cfg.lr}, steps={cfg.steps}")
    metrics = iterative_dpo(policy, ref, prompts, arithmetic_verifier, tok, cfg,
                            seed_pairs=seed.pairs, labeler="verifier")
    # exercise the RM labeler path on a small batch (sanity)
    rm = RewardModel(tok.vocab_size, tokenizer=tok, embed_dim=16, seed=42)
    ro = generate_rollouts(policy, prompts[:2], k=3, temperature=1.2,
                           tokenizer=tok, max_new_tokens=cfg.max_new_tokens)
    rm_pairs = label_with_rm(ro, rm)
    print(f"RM-labeler sanity: produced {len(rm_pairs)} pairs from 2 prompts")
    # final-iteration gap must be positive
    final_gap = metrics[-1].gap_after
    assert final_gap > 0, f"final gap must be positive, got {final_gap}"
    # reference must be byte-for-byte unchanged
    ref_after = ref.state_dict()
    for k, v in ref_before.items():
        assert torch.equal(v, ref_after[k]), f"ref changed at {k}"
    print(f"Final gap = {final_gap:+.4f} (positive: PASS)")
    print("Reference model byte-for-byte unchanged: PASS")
    return {"metrics": metrics, "final_gap": final_gap, "rm_pairs": len(rm_pairs)}


# ---------------- Visualization ----------------

def plot_iterative_dpo(metrics: List[IterMetric], save_path: str) -> None:
    """Save per-iteration chosen-vs-rejected gap & win-rate / pair-count figure."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    iters = [m.iteration for m in metrics]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    ax1.plot(iters, [m.gap_before for m in metrics], "o-", label="gap before update")
    ax1.plot(iters, [m.gap_after for m in metrics], "s--", label="gap after update")
    ax1.axhline(0, color="black", linewidth=0.5)
    ax1.set_xlabel("Iteration")
    ax1.set_ylabel("log P(chosen) - log P(rejected)")
    ax1.set_title("Chosen-vs-Rejected logprob gap")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax2.plot(iters, [m.win_rate for m in metrics], "o-", color="green",
             label="exact-match win rate")
    ax2.plot(iters, [m.n_pairs for m in metrics], "s--", color="purple",
             label="# pairs")
    ax2.set_xlabel("Iteration")
    ax2.set_ylabel("win rate / pair count")
    ax2.set_title("Win rate & pairs per iteration")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    fig.savefig(save_path, dpi=100)
    plt.close(fig)
    print(f"Saved figure: {save_path}")


# ---------------- Tests ----------------

def run_tests() -> None:
    """Asserts: shapes, finite values, loss decrease, sanity invariants."""
    set_seed(42)
    tok = CharTokenizer()
    pcfg = PolicyConfig()
    cfg = DPOConfig()
    pol = TinyDecoderTransformer(tok.vocab_size, pcfg.d_model, pcfg.n_heads,
                                 pcfg.n_layers, pcfg.max_len)
    ref = copy.deepcopy(pol)
    for p in ref.parameters():
        p.requires_grad_(False)
    # forward shape
    x = torch.tensor([tok.encode("3+5=")], dtype=torch.long)
    out = pol(x)
    assert out.shape == (1, 4, tok.vocab_size), f"shape {out.shape}"
    print(f"[PASS] forward shape {tuple(out.shape)} == (1, 4, {tok.vocab_size})")
    # tokenizer round-trip
    assert tok.decode(tok.encode("3+5=8")) == "3+5=8"
    print("[PASS] tokenizer round-trip")
    # DPO loss finite
    pair = [PreferencePair("3+5=", "8", "9")]
    loss = dpo_loss(pol, ref, pair, beta=0.5, tokenizer=tok)
    assert torch.isfinite(loss), "loss not finite"
    print(f"[PASS] DPO loss finite: {float(loss.detach()):.4f}")
    # loss decreases over steps; ref must stay unchanged
    ref_before = copy.deepcopy(ref.state_dict())
    batch = [PreferencePair("3+5=", "8", "9"),
             PreferencePair("2+3=", "5", "6"),
             PreferencePair("4+5=", "9", "8")]
    l0 = float(dpo_loss(pol, ref, batch, beta=0.5, tokenizer=tok))
    last = dpo_update(pol, ref, batch, beta=0.5, lr=1e-2, steps=20, tokenizer=tok)
    assert last < l0, f"loss did not decrease: {l0:.4f} -> {last:.4f}"
    print(f"[PASS] loss decreased: {l0:.4f} -> {last:.4f}")
    ref_unchanged = all(torch.equal(v, ref.state_dict()[k]) for k, v in ref_before.items())
    assert ref_unchanged, "ref changed during dpo_update"
    print("[PASS] ref unchanged during dpo_update")
    # edge cases
    test_edge_cases()
    # EXPECTED vs ACTUAL summary
    print("\n--- EXPECTED vs ACTUAL ---")
    print(f"  forward shape:   expected (1, 4, {tok.vocab_size})  actual {tuple(out.shape)}")
    print(f"  DPO loss finite: expected True                 actual {bool(torch.isfinite(loss))}")
    print(f"  loss decreased:  expected True                 actual {bool(last < l0)}")
    print(f"  ref unchanged:   expected True                 actual {ref_unchanged}")


# ---------------- Exercises (hints, not solutions) ----------------
# 1. Replace the exact-match verifier with a length-aware one that also penalizes
#    overly long answers. How does win-rate evolve across iterations?
# 2. Add a KL(pi || ref) regularizer to the DPO loss and observe how it changes
#    the gap-vs-iteration curve and the win-rate trajectory.
# 3. Swap labeler="verifier" for labeler="rm" in iterative_dpo after training the
#    RewardModel on the seed preference set first. Does the final gap stay positive?


def main() -> None:
    """Entry point: seed, run tests, run demo, save figure, print summary."""
    set_seed(42)
    run_tests()
    print()
    result = demo()
    fig_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
    fig_path = os.path.join(fig_dir, "card_09_iterative_dpo.png")
    plot_iterative_dpo(result["metrics"], fig_path)
    print(f"\nDone. Final gap={result['final_gap']:+.4f}; figure saved to {fig_path}")


if __name__ == "__main__":
    main()
