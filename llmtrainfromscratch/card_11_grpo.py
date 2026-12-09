"""Card 11 — Group Relative Policy Optimization (GRPO)


Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

ELI5
----
You let the model try several answers to the same question, compare them
against each other, and reinforce the ones that did better than the group
average — no separate reward model needed. It is like a teacher who, instead of
grading every paper on an absolute scale, ranks the papers in one pile and
praises the students who beat the pile's average; the worst papers in the pile
get gently discouraged.

Abbreviations expanded
----------------------
- GRPO : Group Relative Policy Optimization — an RL method that computes
         per-rollout advantages by normalizing rewards within a group of G
         rollouts sampled for the SAME prompt (A_i = (r_i - mean) / std),
         removing the need for a learned value/critic network.
- RLVR : Reinforcement Learning with Verifiable Rewards — RL training where the
         reward comes from a verifier (exact-match, unit tests, proof checkers)
         rather than a learned reward model.
- RLOO : ReinfoRcement Learning with Leave-One-Out baseline — advantage
         estimator that uses the mean of the other G-1 rollouts as the baseline
         for each rollout (A_i = r_i - mean(r_{j!=i})).
- ReMax: Reward-maximization baseline — advantage estimator that uses a
         max-reward (greedy-like) rollout as the baseline (A_i = r_i - max).
         Production ReMax uses a single greedy decode; here we use the group max
         as the baseline so it fits the same group-rollout API.

Purpose / Outcome / Input dataset
---------------------------------
Purpose: optimize the policy using group-relative advantages computed from
multiple rollouts per prompt, removing the learned reward model when a verifier
is available.
Outcome: a reasoning model with improved verifiable-task accuracy and reduced
reward-model dependence.
Input dataset: RL prompts with gold answers (GSM8K, arithmetic) for verifiable
reward, or a reward model for non-verifiable tasks (we use the verifier path).

Assumptions
-----------
- Environment: plain CPU Linux sandbox, Python 3.10+, torch/numpy/matplotlib.
  No GPU, no network, no model downloads, no huggingface/trl/datasets/vllm.
- Data is SYNTHETIC and toy-sized (single-digit addition "a+b=", a,b in [1,4],
  16-prompt pool) so the whole GRPO loop runs on CPU in < 60 s.
- A tiny from-scratch decoder-only Transformer (2 layers, d_model=64, n_heads=4,
  char-level tokenizer, vocab<20) is the policy. There is NO value/critic head
  (asserted) — advantages come purely from group reward normalization.
- A frozen copy of the initial policy acts as the KL reference.
- The verifier is rule-based (exact-match on the leading digit run) with a SMALL
  partial-credit tie-breaker (<=0.3) so groups are not all-zero, which would
  zero the GRPO gradient (a documented pitfall in the card).
- All numbers/losses printed are computed by the code, not invented.

Source datasets
---------------
- GSM8K: ~7.5k grade-school math word problems (OpenAI, MIT license, exact-match
  final-answer verifier). The canonical RLVR benchmark referenced by the card.
  NOT downloaded here. The code generates a small SYNTHETIC arithmetic dataset
  with a fixed seed in `make_arithmetic_dataset` (problems like "3+4=" / "7").

Expected outcomes
-----------------
- GRPO group advantages have mean ~= 0 (exactly 0 by construction).
- RLOO group advantages have mean ~= 0 (exactly 0 by construction).
- ReMax group advantages are all <= 0 (baseline = group max).
- GRPO PPO-style updates produce finite loss and finite gradients.
- Mean verifier reward does not collapse over ~20 iterations
  (final >= initial - 0.1; typically improves as the policy learns addition).
- The policy has NO value/critic head (asserted via attribute + param-name check).

Required packages
-----------------
torch numpy matplotlib (plus Python stdlib: os, random, dataclasses, typing).
"""
from __future__ import annotations

import os
import math
import random
from dataclasses import dataclass
from typing import Callable, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Figure path is resolved relative to THIS file so it works from any CWD.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FIGURE_PATH = os.path.join(SCRIPT_DIR, "figures", "card_11_grpo.png")

# ============================ Reproducibility ============================

def set_seed(seed: int = 42) -> None:
    """Seed Python / numpy / torch (CPU) for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)          # also seeds the CPU generator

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

    def encode(self, s: str, add_bos: bool = False) -> List[int]:
        if not isinstance(s, str):
            raise TypeError("prompt must be a str")
        if not s:
            raise ValueError("prompt must be non-empty")
        ids: List[int] = [self.bos_id] if add_bos else []
        try:
            ids.extend(self.stoi[c] for c in s)
        except KeyError as e:
            raise ValueError(f"char not in tokenizer vocab: {e}") from e
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        """Decode ids to a string, stopping at the first EOS, dropping PAD/BOS."""
        out: List[str] = []
        for i in ids:
            i = int(i)
            if i == self.eos_id:
                break
            if i in (self.pad_id, self.bos_id):
                continue
            out.append(self.itos[i])
        return "".join(out)

# ============================ Dataclasses ============================

@dataclass
class ModelConfig:
    """Tiny decoder-only Transformer config (the policy LM, NO value head)."""
    vocab_size: int = 16
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    max_len: int = 32
    pad_id: int = 0

@dataclass
class GRPOConfig:
    """GRPO / RLOO / ReMax training hyperparameters."""
    group_size: int = 8          # G rollouts per prompt
    n_iters: int = 20            # RL iterations (outer loop)
    ppo_epochs: int = 4          # clipped update epochs per rollout collection
    batch_prompts: int = 8       # prompts per iteration
    max_new: int = 3             # generated tokens per rollout
    lr: float = 1e-3
    clip: float = 0.2            # PPO clip range epsilon
    beta: float = 0.0            # KL coefficient vs reference (0 = off)
    temperature: float = 1.0
    max_grad_norm: float = 1.0
    eps: float = 1e-8            # advantage normalization epsilon
    pool_size: int = 16          # synthetic prompt pool size
    seed: int = 42

@dataclass
class Sample:
    """One synthetic arithmetic example."""
    prompt: str       # e.g. "3+4="
    reference: str    # e.g. "7"

@dataclass
class Rollout:
    """One sampled continuation for a prompt."""
    gen_ids: torch.Tensor        # [T_g]
    old_logp: torch.Tensor       # [T_g] log-probs under the behaviour policy
    reward: float
    gen_str: str

@dataclass
class Group:
    """A prompt plus its G rollouts and scalar rewards."""
    prompt: str
    target: str
    prompt_ids: List[int]
    rollouts: List[Rollout]
    rewards: np.ndarray          # [G]

# ============================ Decoder-only Transformer (policy, NO value head) ============================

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

class TransformerPolicy(nn.Module):
    """Minimal decoder-only LM policy. GRPO uses NO value/critic head, so this
    module exposes ONLY an LM head (logits over the vocabulary)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_len, cfg.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying
        # NOTE: deliberately NO self.value_head / self.critic — GRPO has no critic.
        self.apply(self._init_weights)               # GPT-2-style small init

    def _init_weights(self, module: nn.Module) -> None:
        """Small N(0, 0.02) init for embeddings and linears.

        Essential here because nn.Embedding defaults to N(0, 1); with weight
        tying that makes the output logits explode (~50) and the policy
        collapses onto a single token, zeroing every group's advantages. Small
        init keeps the initial logits near-uniform so rollouts are diverse and
        GRPO actually has a non-zero gradient to learn from."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """idx: [B, T] -> logits [B, T, V]."""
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
        return self.lm_head(x)

# ============================ Batched generation + per-token log-probs ============================

@torch.no_grad()
def generate_group(policy: TransformerPolicy, prompt_ids: List[int],
                   group_size: int, max_new: int, temperature: float = 1.0,
                   device: str = "cpu") -> torch.Tensor:
    """Sample G continuations of the same prompt. Returns [G, max_new].

    Batching the group into one forward pass keeps rollout cost low (the card
    notes rollout cost scales with G; batching amortises the prompt prefix)."""
    if group_size < 1:
        raise ValueError("group_size must be >= 1")
    if max_new < 1:
        raise ValueError("max_new must be >= 1")
    policy.eval()
    T_p = len(prompt_ids)
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device).repeat(group_size, 1)
    temperature = max(float(temperature), 1e-2)
    for _ in range(max_new):
        logits = policy(idx)[:, -1, :] / temperature
        probs = F.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs, num_samples=1)     # [G, 1]
        idx = torch.cat([idx, nxt], dim=1)
    return idx[:, T_p:]                                    # [G, max_new]

def token_logprobs_batch(policy: TransformerPolicy, prompt_ids: List[int],
                         gen_batch: torch.Tensor) -> torch.Tensor:
    """Per-token log-prob of each generated token under `policy`.
    prompt_ids: list len T_p, gen_batch: [G, T_g] -> [G, T_g].

    We feed prompt+gen through the policy and read off the log-prob the policy
    assigned to each generated token at the position that predicted it."""
    G, T_g = gen_batch.shape
    T_p = len(prompt_ids)
    prompt = torch.tensor(prompt_ids, dtype=torch.long,
                          device=gen_batch.device).unsqueeze(0).expand(G, -1)
    full = torch.cat([prompt, gen_batch], dim=1)          # [G, T_p + T_g]
    logits = policy(full[:, :-1])                         # [G, T_p+T_g-1, V]
    logp = F.log_softmax(logits, dim=-1)
    pos = torch.arange(T_p - 1, T_p - 1 + T_g, device=gen_batch.device)
    sel = logp[:, pos, :]                                 # [G, T_g, V]
    return sel.gather(2, gen_batch.unsqueeze(-1)).squeeze(-1)   # [G, T_g]

# ============================ Synthetic task + verifier (NO learned reward model) ============================

def make_arithmetic_dataset(n: int, max_digit: int = 4, seed: int = 0) -> List[Sample]:
    """Generate n synthetic single-digit addition problems a+b=c (no carry)."""
    rng = random.Random(seed)
    out: List[Sample] = []
    for _ in range(n):
        a = rng.randint(1, max_digit)
        b = rng.randint(1, max_digit)
        out.append(Sample(prompt=f"{a}+{b}=", reference=str(a + b)))
    return out

def extract_answer(gen_str: str) -> str:
    """Take the leading run of digits as the model's answer."""
    out: List[str] = []
    for c in gen_str:
        if c.isdigit():
            out.append(c)
        else:
            break
    return "".join(out)

def verifier_reward(gen_str: str, target: str) -> float:
    """Verifiable reward: 1.0 for exact match, plus a SMALL partial-credit
    tie-breaker (<=0.3) proportional to the longest common prefix with the
    target, so groups are not all-zero (which would zero the GRPO gradient).
    No learned reward model is used — this is a pure rule-based verifier."""
    if not isinstance(gen_str, str) or not isinstance(target, str):
        raise TypeError("gen_str and target must be strings")
    ext = extract_answer(gen_str)
    if ext == target:
        return 1.0
    if not ext or not target:
        return 0.0
    lcp = 0
    for x, y in zip(ext, target):
        if x == y:
            lcp += 1
        else:
            break
    return 0.3 * lcp / len(target)

# ============================ Advantage estimators ============================

def _as_reward_array(rewards: Sequence[float]) -> np.ndarray:
    r = np.asarray(rewards, dtype=np.float64)
    if r.ndim != 1:
        raise ValueError(f"rewards must be 1-D, got shape {r.shape}")
    if r.size == 0:
        raise ValueError("rewards must be non-empty")
    if not np.isfinite(r).all():
        raise ValueError("rewards must be finite")
    return r

def grpo_advantages(rewards: Sequence[float], eps: float = 1e-8) -> np.ndarray:
    """GRPO: A_i = (r_i - mean(group)) / (std(group) + eps). Mean(A) == 0."""
    r = _as_reward_array(rewards)
    return (r - r.mean()) / (r.std() + eps)

def rloo_advantages(rewards: Sequence[float], eps: float = 1e-8) -> np.ndarray:
    """RLOO: A_i = r_i - mean(r_{j != i}). Mean(A) == 0 (for G >= 2)."""
    r = _as_reward_array(rewards)
    G = r.size
    if G < 2:                       # cannot leave one out -> neutral fallback
        return np.zeros_like(r)
    loo = (r.sum() - r) / (G - 1)
    return r - loo

def remax_advantages(rewards: Sequence[float], eps: float = 1e-8) -> np.ndarray:
    """ReMax (group-max baseline): A_i = r_i - max(r_group). All A_i <= 0."""
    r = _as_reward_array(rewards)
    return r - r.max()

# ============================ Rollout collection + PPO-style clipped update ============================

@torch.no_grad()
def collect_group(policy: TransformerPolicy, prompt_ids: List[int], target: str,
                  tok: CharTokenizer, cfg: GRPOConfig) -> Group:
    """Generate G rollouts for one prompt and score them with the verifier.
    Stores old_logp (log-probs under the behaviour policy) for the PPO ratio."""
    gen_batch = generate_group(policy, prompt_ids, cfg.group_size,
                               cfg.max_new, cfg.temperature)        # [G, T_g]
    old_logp = token_logprobs_batch(policy, prompt_ids, gen_batch)  # [G, T_g]
    rollouts: List[Rollout] = []
    rewards = np.zeros(cfg.group_size, dtype=np.float64)
    for i in range(cfg.group_size):
        gs = tok.decode(gen_batch[i].tolist())
        r = verifier_reward(gs, target)
        rewards[i] = r
        rollouts.append(Rollout(gen_ids=gen_batch[i].clone(),
                                old_logp=old_logp[i].clone(),
                                reward=r, gen_str=gs))
    return Group(prompt=tok.decode(prompt_ids), target=target,
                 prompt_ids=prompt_ids, rollouts=rollouts, rewards=rewards)

def ppo_update(policy: TransformerPolicy, ref_policy: TransformerPolicy,
               groups: List[Group], cfg: GRPOConfig,
               advantage_fn: Callable[[Sequence[float]], np.ndarray]) -> torch.Tensor:
    """One PPO-style clipped policy-gradient step over all groups.

    L = -E[min(ratio*A, clip(ratio)*A)] + beta * KL(policy || ref)
    where ratio = exp(logp_new - logp_old) is computed per token and the
    group-relative advantage A is broadcast across the tokens of each rollout."""
    policy.train()
    total_loss = torch.zeros((), device=policy.lm_head.weight.device)
    for g in groups:
        A = advantage_fn(g.rewards)                            # [G]
        adv = torch.tensor(A, dtype=torch.float32, device=total_loss.device)
        gen_batch = torch.stack([r.gen_ids for r in g.rollouts])   # [G, T_g]
        old_logp = torch.stack([r.old_logp for r in g.rollouts])   # [G, T_g]
        new_logp = token_logprobs_batch(policy, g.prompt_ids, gen_batch)
        ratio = (new_logp - old_logp).exp()                   # [G, T_g]
        adv_b = adv.unsqueeze(1)                              # [G, 1]
        surr1 = ratio * adv_b
        surr2 = ratio.clamp(1.0 - cfg.clip, 1.0 + cfg.clip) * adv_b
        loss = -torch.min(surr1, surr2).sum() / gen_batch.numel()
        if cfg.beta > 0 and ref_policy is not None:
            with torch.no_grad():
                ref_logp = token_logprobs_batch(ref_policy, g.prompt_ids, gen_batch)
            # single-sample estimator of KL(policy || ref) per token
            loss = loss + cfg.beta * (new_logp - ref_logp).mean()
        total_loss = total_loss + loss
    return total_loss / max(len(groups), 1)

def train_loop(policy: TransformerPolicy, ref_policy: TransformerPolicy,
               batch_seq: List[List[Sample]], tok: CharTokenizer, cfg: GRPOConfig,
               advantage_fn: Callable[[Sequence[float]], np.ndarray]
               ) -> Tuple[List[float], List[float]]:
    """Run the GRPO loop for cfg.n_iters. Returns (reward_history, loss_history).

    Each iteration: collect G rollouts per prompt (old_logp fixed), then run
    cfg.ppo_epochs clipped updates so the PPO ratio actually departs from 1
    in epochs > 1 (otherwise clipping never activates)."""
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
    reward_hist: List[float] = []
    loss_hist: List[float] = []
    for it in range(cfg.n_iters):
        batch = batch_seq[it % len(batch_seq)]
        groups: List[Group] = []
        for s in batch:
            pid = tok.encode(s.prompt, add_bos=True)
            groups.append(collect_group(policy, pid, s.reference, tok, cfg))
        mean_r = float(np.mean([g.rewards.mean() for g in groups]))
        last_loss = 0.0
        for _ in range(cfg.ppo_epochs):
            opt.zero_grad()
            loss = ppo_update(policy, ref_policy, groups, cfg, advantage_fn)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
            opt.step()
            last_loss = float(loss.item())
        reward_hist.append(mean_r)
        loss_hist.append(last_loss)
    return reward_hist, loss_hist

# ============================ Visualization ============================

def plot_reward_curves(curves: dict, path: str) -> None:
    """Save mean-verifier-reward per iteration for GRPO/RLOO/ReMax to a PNG."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for name, rh in curves.items():
        ax.plot(range(len(rh)), rh, marker="o", ms=3, label=name)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Mean verifier reward (per group)")
    ax.set_title("Card 11 — GRPO vs RLOO vs ReMax: reward per iteration")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"[FIG] saved {path}")

# ============================ Edge cases ============================

def test_edge_cases() -> None:
    """Exercise empty input, wrong types, extreme values; each raises or
    returns a documented fallback."""
    chars = "0123456789+= "
    tok = CharTokenizer(chars)
    mc = ModelConfig(vocab_size=tok.vocab_size, pad_id=tok.pad_id)
    policy = TransformerPolicy(mc)

    # empty / wrong-type prompt -> ValueError / TypeError
    for bad in ("", None, 123):
        try:
            tok.encode(bad)  # type: ignore[arg-type]
            raise AssertionError("expected ValueError/TypeError for bad prompt")
        except (ValueError, TypeError):
            pass
    print("[PASS] empty / wrong-type prompt raises")

    # char outside vocab -> ValueError
    try:
        tok.encode("a/b=")
        raise AssertionError("expected ValueError for unknown char")
    except ValueError:
        pass
    print("[PASS] unknown char raises ValueError")

    # bad group_size / max_new -> ValueError
    for bad in (0, -1):
        try:
            generate_group(policy, tok.encode("1+1="), bad, 3)
            raise AssertionError("expected ValueError")
        except ValueError:
            pass
    print("[PASS] group_size/max_new < 1 raise ValueError")

    # empty / non-finite rewards -> ValueError for every advantage estimator
    for fn in (grpo_advantages, rloo_advantages, remax_advantages):
        try:
            fn([])
            raise AssertionError("expected ValueError for empty rewards")
        except ValueError:
            pass
        try:
            fn([float("nan"), 0.0])
            raise AssertionError("expected ValueError for non-finite rewards")
        except ValueError:
            pass
    print("[PASS] empty / non-finite rewards raise ValueError")

    # group_size 1 -> std 0 -> GRPO returns 0 (fallback, no NaN)
    a = grpo_advantages([1.0])
    assert a.shape == (1,) and np.allclose(a, 0.0) and np.isfinite(a).all()
    # all-equal rewards -> zero advantages (no div-by-zero)
    a = grpo_advantages([0.5, 0.5, 0.5, 0.5])
    assert np.allclose(a, 0.0) and np.isfinite(a).all()
    # mixed rewards still exactly centered
    a = grpo_advantages([-1.0, 0.0, 1.0])
    assert abs(a.mean()) < 1e-9
    print("[PASS] degenerate groups handled (zero advantages, no NaN)")

    # RLOO with G=1 returns zeros (cannot leave one out)
    assert np.allclose(rloo_advantages([2.0]), 0.0)
    # ReMax advantages all <= 0, the max one == 0
    a = remax_advantages([0.1, 0.5, 0.3])
    assert np.all(a <= 1e-9) and abs(a[1]) < 1e-9
    print("[PASS] RLOO(G=1) and ReMax baselines behave as documented")

# ============================ Tests ============================

def run_tests() -> None:
    """Structural asserts: no value head, advantage centering, shapes,
    finite updates, KL estimator, reward no-collapse."""
    chars = "0123456789+= "
    tok = CharTokenizer(chars)
    mc = ModelConfig(vocab_size=tok.vocab_size, d_model=64, n_heads=4,
                     n_layers=2, max_len=32, pad_id=tok.pad_id)
    cfg = GRPOConfig()
    policy = TransformerPolicy(mc)
    ref = TransformerPolicy(mc)
    ref.load_state_dict(policy.state_dict())
    for p in ref.parameters():
        p.requires_grad_(False)

    # 1. NO value/critic head (the defining GRPO property)
    assert not hasattr(policy, "value_head") and not hasattr(policy, "critic"), \
        "GRPO policy must NOT have a value/critic head"
    named = [n for n, _ in policy.named_parameters()]
    assert not any("value" in n.lower() or "critic" in n.lower() for n in named), \
        f"found value/critic parameter: {[n for n in named if 'value' in n.lower() or 'critic' in n.lower()]}"
    print(f"[PASS] policy has NO value/critic head (params: {len(named)})")

    # 2. GRPO advantages centered (mean ~= 0, exactly by construction)
    rw = [0.0, 0.3, 1.0, 0.0, 0.1, 0.3, 0.0, 0.3]
    A = grpo_advantages(rw)
    assert abs(A.mean()) < 1e-9, f"mean(A)={A.mean()}"
    assert np.isfinite(A).all()
    print(f"[PASS] GRPO mean advantage ~= 0 (got {A.mean():.2e})")

    # 3. RLOO centered; ReMax all <= 0
    assert abs(rloo_advantages(rw).mean()) < 1e-9
    rm = remax_advantages(rw)
    assert np.all(rm <= 1e-9) and abs(rm.max()) < 1e-9
    print("[PASS] RLOO mean ~= 0; ReMax all <= 0 (max == 0)")

    # 4. generation + logprob shapes
    pid = tok.encode("2+3=", add_bos=True)
    gen = generate_group(policy, pid, cfg.group_size, cfg.max_new)
    assert gen.shape == (cfg.group_size, cfg.max_new)
    lp = token_logprobs_batch(policy, pid, gen)
    assert lp.shape == (cfg.group_size, cfg.max_new)
    assert torch.isfinite(lp).all()
    print(f"[PASS] shapes: gen {tuple(gen.shape)}, logp {tuple(lp.shape)} (finite)")

    # 5. one PPO step -> finite loss & finite grads
    g = collect_group(policy, pid, "5", tok, cfg)
    loss = ppo_update(policy, ref, [g], cfg, grpo_advantages)
    loss.backward()
    assert math.isfinite(loss.item()), "loss not finite"
    ngrad = 0
    for p in policy.parameters():
        if p.grad is not None:
            ngrad += 1
            assert torch.isfinite(p.grad).all(), "non-finite grad"
    assert ngrad > 0, "no gradients computed"
    print(f"[PASS] finite loss ({loss.item():.4f}) and finite grads ({ngrad} tensors)")

    # 6. KL estimator: policy==ref -> ~0; vs a DIFFERENT policy -> clearly nonzero.
    #    (The single-sample estimator mean(logp_p - logp_q) over tokens sampled
    #    from p has expectation KL(p||q) >= 0; for two genuinely different policies
    #    its magnitude is well above numerical noise.)
    with torch.no_grad():
        kl0 = (token_logprobs_batch(policy, pid, gen) -
               token_logprobs_batch(ref, pid, gen)).mean().item()
    assert abs(kl0) < 1e-4, f"KL!=0 when identical: {kl0}"
    other = TransformerPolicy(mc)               # fresh random init -> different policy
    with torch.no_grad():
        kl_diff = (token_logprobs_batch(policy, pid, gen) -
                   token_logprobs_batch(other, pid, gen)).mean().item()
    assert abs(kl_diff) > 1e-3, f"KL vs different policy too small: {kl_diff}"
    print(f"[PASS] KL ~0 when identical ({kl0:.2e}); clearly nonzero vs a "
          f"different policy ({kl_diff:.2e})")

    print("\n--- EXPECTED vs ACTUAL ---")
    print("EXPECTED: no value head       | ACTUAL: no value_head/critic attr or param")
    print("EXPECTED: GRPO mean(A) ~= 0   | ACTUAL: exactly 0 by construction")
    print("EXPECTED: RLOO mean(A) ~= 0   | ACTUAL: exactly 0 for G>=2")
    print("EXPECTED: ReMax A <= 0        | ACTUAL: max(A) == 0, rest negative")
    print("EXPECTED: finite PPO update   | ACTUAL: finite loss + finite grads")
    print("EXPECTED: KL ~0 if identical  | ACTUAL: < 1e-4 vs ref, clearly nonzero vs different policy")

# ============================ Demo ============================

def build_batch_seq(cfg: GRPOConfig) -> List[List[Sample]]:
    """Pre-build the deterministic sequence of prompt batches used by every
    algorithm so GRPO/RLOO/ReMax see identical data."""
    pool = make_arithmetic_dataset(cfg.pool_size, max_digit=4, seed=cfg.seed)
    seq: List[List[Sample]] = []
    for it in range(cfg.n_iters):
        batch = [pool[(it * cfg.batch_prompts + k) % cfg.pool_size]
                 for k in range(cfg.batch_prompts)]
        seq.append(batch)
    return seq

def run_one(name: str, fn: Callable[[Sequence[float]], np.ndarray],
            batches: List[List[Sample]], tok: CharTokenizer,
            mc: ModelConfig, cfg: GRPOConfig) -> Tuple[List[float], List[float]]:
    """Train one fresh policy with the given advantage estimator."""
    set_seed(cfg.seed)                          # identical init + identical rollouts
    policy = TransformerPolicy(mc)
    ref = TransformerPolicy(mc)
    ref.load_state_dict(policy.state_dict())
    for p in ref.parameters():
        p.requires_grad_(False)
    rh, lh = train_loop(policy, ref, batches, tok, cfg, fn)
    print(f"[{name}] reward init={rh[0]:.3f} final={rh[-1]:.3f} best={max(rh):.3f} "
          f"| loss init={lh[0]:.3f} final={lh[-1]:.3f}")
    return rh, lh

def demo() -> dict:
    """Run GRPO vs RLOO vs ReMax on synthetic arithmetic; assert key invariants."""
    chars = "0123456789+= "
    tok = CharTokenizer(chars)
    mc = ModelConfig(vocab_size=tok.vocab_size, d_model=64, n_heads=4,
                     n_layers=2, max_len=32, pad_id=tok.pad_id)
    cfg = GRPOConfig()
    batches = build_batch_seq(cfg)
    print(f"[demo] {cfg.pool_size} synthetic addition prompts, G={cfg.group_size}, "
          f"{cfg.n_iters} iters x {cfg.ppo_epochs} PPO epochs, beta={cfg.beta}")

    curves: dict = {}
    rh_grpo, lh_grpo = run_one("GRPO", grpo_advantages, batches, tok, mc, cfg)
    rh_rloo, _ = run_one("RLOO", rloo_advantages, batches, tok, mc, cfg)
    rh_remax, _ = run_one("ReMax", remax_advantages, batches, tok, mc, cfg)
    curves["GRPO"] = rh_grpo
    curves["RLOO"] = rh_rloo
    curves["ReMax"] = rh_remax

    # Invariants the task requires.
    assert math.isfinite(np.mean(rh_grpo)), "GRPO reward not finite"
    assert rh_grpo[-1] >= rh_grpo[0] - 0.1, \
        f"GRPO reward collapsed: {rh_grpo[0]:.3f} -> {rh_grpo[-1]:.3f}"
    print(f"[demo] GRPO reward change: {rh_grpo[0]:.3f} -> {rh_grpo[-1]:.3f} "
          f"(delta={rh_grpo[-1]-rh_grpo[0]:+.3f})")

    plot_reward_curves(curves, FIGURE_PATH)
    return {"curves": curves, "loss": lh_grpo}

# ============================ Main ============================

def main() -> None:
    set_seed(42)
    print("=" * 70)
    print("Card 11 — Group Relative Policy Optimization (GRPO)")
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
# 1. Replace the verifier reward with a pure binary exact-match (1.0 / 0.0) and
#    rerun. Watch how often a group becomes all-zero (zero gradient) for small G
#    and how the partial-credit tie-breaker in this file avoids that pitfall.
#    Hint: add a `binary=True` flag to verifier_reward; log the fraction of
#    groups whose rewards are all equal.
#
# 2. Turn on the KL penalty (cfg.beta = 0.05) and compare the GRPO reward curve
#    with and without KL. Does the reference anchor prevent reward collapse, or
#    does it just slow learning? Also print the KL estimate per iteration.
#    Hint: collect (new_logp - ref_logp).mean() inside ppo_update and return it.
#
# 3. Implement a DAPO-style variant: do NOT clip the ratio on POSITIVE advantages
#    (only clamp the lower bound). Compare reward curves with GRPO on the same
#    prompts. (Hint: use torch.clamp(ratio, min=1-clip) when adv>0, else the
#    symmetric clamp.)
