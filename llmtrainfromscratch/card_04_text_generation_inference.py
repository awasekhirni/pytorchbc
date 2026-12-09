"""Card 04 — Text Generation (Base-Model Inference)

Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

ELI5
----
You ask the base model to continue a prompt so you can see whether pretraining
worked. Generation is autocomplete at scale: the model reads what exists so far,
picks the single most-likely next token, appends it, and repeats — exactly like
your phone finishing your sentence, just bigger. We run this right after
pretraining as a qualitative + latency sanity check before spending money on
post-training, and we measure how fast tokens actually come out.

Abbreviations expanded
----------------------
- TTFT     : Time To First Token — wall-clock latency from receiving the prompt
             to emitting the first generated token (dominated by the prefill
             pass over the whole prompt).
- KV-cache : Key/Value cache — the attention layer stores the per-layer K and V
             tensors for every past token so that, at decode step t, we only
             recompute K/V for the *new* token instead of all t tokens. This
             turns autoregressive generation from O(T^2) into roughly O(T).
- RMSNorm  : Root-Mean-Square Normalization (optional here; we use LayerNorm).
- LM head  : the final linear projection from hidden dim back to vocab logits.

Purpose / Outcome / Input dataset
---------------------------------
Purpose: generate text from the trained base checkpoint as a qualitative plus
latency sanity check before post-training.

Outcome: a generated continuation of the prompt, plus TTFT and tokens/sec
throughput measured against both a recompute (no-cache) and a KV-cached path.

Input dataset (per card): a text prompt and the trained base checkpoint. The
code below uses a tiny from-scratch decoder-only Transformer (2 layers,
d_model=64) defined IN this file, briefly trained on a SYNTHETIC char-level
corpus, and a char-level tokenizer built from that same corpus.

Assumptions
-----------
- Environment: plain CPU Linux sandbox, Python 3.10+, torch/numpy/matplotlib.
  No GPU, no network, no model downloads, no huggingface/trl/vllm/sglang.
- The model is toy-sized (2 layers, d_model=64, vocab ~50-90) so the whole
  script runs on CPU in < 60 s. The *concept* (decoding strategies + KV-cache
  correctness + latency) is the focus, not output quality.
- Data is SYNTHETIC and toy-sized (~3 KB) generated in-process with a fixed
  seed; a real run would load a base checkpoint from Step 3 (Pretraining).
- float32 throughout; production serving uses bf16/FP8 + paged attention via
  vLLM/SGLang/TensorRT-LLM with continuous batching (not exercised here).

Source datasets
---------------
- The card references a generic "text prompt + trained base checkpoint" and
  `scripts/generate_text.py`. Real pretraining corpora behind such a checkpoint
  include The Pile (825 GB, MIT/AI2 mixed license) and TinyStories (~500 MB,
  CC-BY-4.0); neither is downloaded here.
- Instead the code synthesizes a tiny corpus in-process via `build_corpus`:
  templated park sentences across years plus a few weather lines, giving a
  char vocabulary of a few dozen printable ASCII characters.

Expected outcomes
-----------------
- Training loss on the toy corpus decreases from ~ln(vocab) over ~100 steps.
- `forward_no_cache` and `forward_with_kv_cache` produce IDENTICAL logits for
  the same prefix within atol=1e-5 (asserted; they are mathematically the same
  computation split across calls, modulo float rounding).
- Greedy decoding is deterministic; seeded sampling (temp/top-k/top-p) is
  reproducible across repeated calls with the same seed.
- KV-cached generation avoids O(T^2) recompute: per-token decode latency stays
  roughly flat with context, while no-cache latency grows with context length.
  On this tiny model the absolute wall-clock gap is small but measurable.
- TTFT is reported once per generate() call (the prefill cost).

Required packages
-----------------
torch numpy matplotlib (+ Python standard library).
"""
from __future__ import annotations

import math
import os
import random
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Figure path is relative to THIS file's directory: <here>/figures/card_04_*.png
HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")
FIG_PATH = os.path.join(FIG_DIR, "card_04_generation.png")


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy and PyTorch (CPU) for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Dataclasses for stateful concepts
# ---------------------------------------------------------------------------
@dataclass
class GenerationConfig:
    """Decoding configuration for autoregressive generation.

    `temperature == 0` OR `do_sample == False`  => greedy argmax decoding
    (top-k / top-p are then ignored). `top_k == 0` disables top-k filtering;
    `top_p == 1.0` disables nucleus filtering; `repetition_penalty == 1.0`
    applies no penalty.
    """

    max_new_tokens: int = 40
    temperature: float = 1.0
    top_k: int = 0  # 0 => disabled
    top_p: float = 1.0  # 1.0 => keep all (disabled)
    repetition_penalty: float = 1.0  # 1.0 => no penalty
    do_sample: bool = False
    seed: Optional[int] = 42


@dataclass
class GenerationStats:
    """Latency / throughput metrics measured during one generate() call."""

    ttft: float = 0.0  # seconds to first new token (prefill cost)
    tokens_per_sec: float = 0.0  # new tokens / total wall time
    per_token_latency: list = field(default_factory=list)  # s per decode step
    total_time: float = 0.0  # seconds
    n_new_tokens: int = 0


@dataclass
class TrainConfig:
    """Tiny pretraining hyperparams so the base checkpoint is non-random."""

    steps: int = 100
    seq_len: int = 48
    batch: int = 8
    lr: float = 1e-3


# ---------------------------------------------------------------------------
# Char-level tokenizer (vocab built from a synthetic corpus)
# ---------------------------------------------------------------------------
class CharTokenizer:
    """Minimal character-level tokenizer.

    Reserves ids 0..2 for <pad>/<bos>/<eos>; real characters follow in sorted
    order. `encode` silently skips characters not in the corpus vocabulary.
    """

    PAD, BOS, EOS = 0, 1, 2
    SPECIALS = ["<pad>", "<bos>", "<eos>"]

    def __init__(self, corpus: str) -> None:
        chars = sorted(set(corpus))
        self.itos: list[str] = self.SPECIALS + chars
        self.stoi: dict[str, int] = {ch: i for i, ch in enumerate(self.itos)}
        self.vocab_size = len(self.itos)

    def encode(self, text: str, add_bos: bool = False) -> torch.Tensor:
        """Encode a string to a 1-D long tensor of token ids."""
        ids = [self.stoi[c] for c in text if c in self.stoi]
        if add_bos:
            ids = [self.BOS] + ids
        return torch.tensor(ids, dtype=torch.long)

    def decode(self, ids) -> str:
        """Decode token ids back to a string, stopping at EOS."""
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        out: list[str] = []
        for i in ids:
            if i in (self.PAD, self.BOS):
                continue
            if i == self.EOS:
                break
            if 0 <= i < len(self.itos):
                out.append(self.itos[i])
        return "".join(out)


def build_corpus(seed: int = 42) -> str:
    """Synthetic toy corpus: templated park sentences + a few weather lines.

    Repetitive structure (year + adjective + noun + verb + adverb) lets the
    tiny char model learn bigram-level regularities in a few hundred steps; the
    weather lines widen the char vocabulary with digits and punctuation.
    """
    rng = random.Random(seed)
    adjs = ["quiet", "loud", "green", "empty", "busy", "calm", "wild", "bright"]
    nouns = ["trees", "birds", "river", "wind", "paths", "clouds", "stones"]
    verbs = ["grew", "sang", "flowed", "blew", "wound", "drifted", "shone"]
    advs = ["tall", "soft", "clear", "gentle", "deep", "slow", "warm"]
    parts: list[str] = []
    for y in range(1978, 2005):
        parts.append(
            f"In {y}, the Park was {rng.choice(adjs)}! "
            f"The {rng.choice(nouns)} {rng.choice(verbs)} {rng.choice(advs)}.\n"
        )
    for city in ["Athens", "Berlin", "Cairo", "Delhi", "Edinburgh"]:
        parts.append(f"{city}: 7-9C, rain? yes/no. Cost: $12.50 @ noon.\n")
    return "".join(parts) * 3


# ---------------------------------------------------------------------------
# From-scratch decoder-only Transformer with KV-cache support
# ---------------------------------------------------------------------------
class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with an optional KV-cache.

    `past_kv` is a tuple (past_k, past_v), each [B, H, T_past, head_dim].
    Returns (projected_output, new_kv) where new_kv = (k_full, v_full) with
    the past concatenated in front of the newly computed k/v.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, past_kv=None):
        B, T, C = x.shape
        H, hd = self.n_heads, self.head_dim
        q, k, v = self.qkv(x).split(C, dim=-1)
        q = q.view(B, T, H, hd).transpose(1, 2)  # [B, H, T, hd]
        k = k.view(B, T, H, hd).transpose(1, 2)
        v = v.view(B, T, H, hd).transpose(1, 2)

        T_past = 0
        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)  # [B, H, T_past+T, hd]
            v = torch.cat([past_v, v], dim=2)
            T_past = past_k.shape[2]
        T_full = k.shape[2]
        new_kv = (k, v)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(hd)
        # Causal mask: query i is the i-th NEW token at absolute position
        # (T_past + i); it may attend to key j iff j <= T_past + i, i.e. the
        # lower-triangular mask with diagonal = T_past over [T, T_full].
        causal = torch.tril(
            torch.ones(T, T_full, device=x.device, dtype=torch.bool),
            diagonal=T_past,
        )
        scores = scores.masked_fill(~causal, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(out), new_kv


class Block(nn.Module):
    """Pre-norm Transformer decoder block (attention + MLP, both residual)."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, past_kv=None):
        a, new_kv = self.attn(self.ln1(x), past_kv)
        x = x + self.drop(a)
        x = x + self.drop(self.ff(self.ln2(x)))
        return x, new_kv


class TinyTransformer(nn.Module):
    """From-scratch decoder-only Transformer (2 layers, d_model=64).

    Exposes two forward paths:
      * `forward_no_cache(idx)`         -> logits [B, T, V]   (full recompute)
      * `forward_with_kv_cache(idx, kv)`-> (logits, new_kv)   (incremental)
    Both share `_forward`; the only difference is whether the KV cache is
    threaded through and returned. In eval mode (dropout off) they produce
    identical logits for the same prefix.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        max_len: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_len = max_len
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [Block(d_model, n_heads, dropout) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        # Untied LM head (matches the toy-card convention): a fresh small-init
        # Linear keeps the initial logits near-uniform so the first cross-entropy
        # loss is ~ln(vocab), giving a clean loss-decrease signal to audit.
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)

    def _forward(self, idx: torch.Tensor, past_kv=None, return_cache: bool = False):
        B, T = idx.shape
        past_len = 0
        if past_kv is not None:
            past_len = past_kv[0][0].shape[2]  # cached length of first block
        pos = torch.arange(past_len, past_len + T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos).unsqueeze(0)
        x = self.drop(x)
        new_kvs: list = []
        for i, blk in enumerate(self.blocks):
            past = past_kv[i] if past_kv is not None else None
            x, new_kv = blk(x, past)
            new_kvs.append(new_kv)
        x = self.ln_f(x)
        logits = self.head(x)  # [B, T, V]
        if return_cache:
            return logits, new_kvs
        return logits

    def forward_no_cache(self, idx: torch.Tensor) -> torch.Tensor:
        """Full recompute from scratch; returns logits [B, T, V]."""
        return self._forward(idx, past_kv=None, return_cache=False)

    def forward_with_kv_cache(self, idx: torch.Tensor, past_kv=None):
        """Incremental forward; returns (logits, new_kv)."""
        return self._forward(idx, past_kv=past_kv, return_cache=True)

    # ---------------- decoding helpers ----------------
    def _assert_eval_mode(self) -> None:
        """Enforce eval mode (dropout off) before generating."""
        assert not self.training, "generate() requires self.eval() (dropout off)"
        for m in self.modules():
            if isinstance(m, nn.Dropout):
                assert not m.training, "a Dropout layer is still in train mode"

    def _sample(
        self,
        logits: torch.Tensor,
        generated: torch.Tensor,
        config: GenerationConfig,
    ) -> torch.Tensor:
        """Apply repetition penalty, temperature, top-k, top-p; sample/greedy.

        logits: [B, V] for the next position; generated: [B, T] (seen tokens,
        used for repetition penalty). Returns next-token ids of shape [B].
        """
        # Repetition penalty (HF-style): penalize logits of already-seen tokens.
        if config.repetition_penalty != 1.0 and generated.shape[1] > 0:
            score = torch.gather(logits, 1, generated)  # [B, T]
            p = config.repetition_penalty
            score = torch.where(score < 0, score * p, score / p)
            logits = logits.scatter(1, generated, score)
        # Greedy path: temperature 0 or sampling disabled.
        if (not config.do_sample) or config.temperature == 0.0:
            return logits.argmax(dim=-1)  # [B]
        logits = logits / config.temperature
        # Top-k: keep only the k highest-logit tokens.
        if config.top_k and config.top_k > 0:
            k = min(config.top_k, logits.shape[-1])  # clamp to vocab size
            topk_vals, _ = logits.topk(k, dim=-1)
            thresh = topk_vals[:, -1:]
            logits = logits.masked_fill(logits < thresh, float("-inf"))
        # Top-p (nucleus): keep the smallest set whose cumulative prob >= top_p.
        if 0.0 < config.top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
            cum = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
            keep = cum <= config.top_p
            keep[:, 0] = True  # always keep at least the most-likely token
            sorted_logits = sorted_logits.masked_fill(~keep, float("-inf"))
            logits = logits.scatter(1, sorted_idx, sorted_logits)
        probs = torch.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1).squeeze(-1)  # [B]

    def generate(
        self,
        prompt_ids: torch.Tensor,
        config: GenerationConfig,
        bos_id: int = 1,
        use_cache: bool = True,
    ):
        """Autoregressively generate `config.max_new_tokens` tokens.

        Enforces `model.eval()` (asserted) and runs all forward passes inside
        `torch.no_grad()`. Measures TTFT (prefill) and per-token decode latency
        with `time.perf_counter`. Returns (generated_ids, GenerationStats).
        """
        self._assert_eval_mode()
        if config.seed is not None:
            torch.manual_seed(config.seed)  # reproducible sampling
        if prompt_ids.dim() == 1:
            prompt_ids = prompt_ids.unsqueeze(0)

        # Reserve room for new tokens within the context window and truncate an
        # over-long prompt to its most recent `max_prompt` tokens.
        max_prompt = max(1, self.max_len - config.max_new_tokens)
        if prompt_ids.shape[1] > max_prompt:
            prompt_ids = prompt_ids[:, -max_prompt:]
        # Empty prompt -> seed generation with the BOS token.
        if prompt_ids.shape[1] == 0:
            prompt_ids = torch.tensor([[bos_id]], dtype=torch.long)

        n_new = config.max_new_tokens
        per_tok: list[float] = []
        with torch.no_grad():
            generated = prompt_ids.clone()
            t0 = time.perf_counter()
            if use_cache:
                logits, kv = self.forward_with_kv_cache(prompt_ids)
            else:
                logits = self.forward_no_cache(prompt_ids)
            nxt = self._sample(logits[:, -1, :], generated, config)
            generated = torch.cat([generated, nxt.unsqueeze(1)], dim=1)
            ttft = time.perf_counter() - t0
            for _ in range(n_new - 1):
                ts = time.perf_counter()
                if use_cache:
                    logits, kv = self.forward_with_kv_cache(
                        nxt.unsqueeze(1), past_kv=kv
                    )
                else:
                    logits = self.forward_no_cache(generated)
                nxt = self._sample(logits[:, -1, :], generated, config)
                generated = torch.cat([generated, nxt.unsqueeze(1)], dim=1)
                per_tok.append(time.perf_counter() - ts)
        total = ttft + sum(per_tok)
        stats = GenerationStats(
            ttft=ttft,
            tokens_per_sec=(n_new / total) if total > 0 else float("inf"),
            per_token_latency=per_tok,
            total_time=total,
            n_new_tokens=n_new,
        )
        return generated, stats


# ---------------------------------------------------------------------------
# Tiny pretraining so the base checkpoint is non-random
# ---------------------------------------------------------------------------
def train_tiny(
    model: TinyTransformer, tok: CharTokenizer, corpus: str, cfg: TrainConfig
) -> list:
    """Brief next-token training on the synthetic corpus; returns per-step losses."""
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    data = tok.encode(corpus)
    n = data.shape[0]
    losses: list[float] = []
    for _ in range(cfg.steps):
        ix = torch.randint(0, n - cfg.seq_len - 1, (cfg.batch,))
        x = torch.stack([data[i : i + cfg.seq_len] for i in ix])
        y = torch.stack([data[i + 1 : i + cfg.seq_len + 1] for i in ix])
        logits = model.forward_no_cache(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------
def test_edge_cases(model: TinyTransformer, tok: CharTokenizer) -> None:
    """Exercise empty prompt, over-context prompt, temperature=0, top_k>vocab."""
    cfg = GenerationConfig(max_new_tokens=5, do_sample=False)

    # 1) Empty prompt -> seeded with BOS, still generates.
    out, _ = model.generate(tok.encode(""), cfg, bos_id=tok.BOS)
    assert out.shape[1] >= 1, "empty prompt should seed BOS and generate"
    print("[PASS] edge: empty prompt -> BOS seed")

    # 2) Prompt longer than context -> truncated, no crash, fits in context.
    long_ids = tok.encode("e" * 400)
    out2, _ = model.generate(long_ids, cfg)
    assert out2.shape[1] <= model.max_len, f"{out2.shape[1]} > {model.max_len}"
    print("[PASS] edge: prompt > context truncated to fit")

    # 3) temperature == 0 (even with do_sample=True) behaves exactly as greedy.
    cfg0 = GenerationConfig(max_new_tokens=5, do_sample=True, temperature=0.0)
    cfg_g = GenerationConfig(max_new_tokens=5, do_sample=False)
    a, _ = model.generate(tok.encode("the Park"), cfg0)
    b, _ = model.generate(tok.encode("the Park"), cfg_g)
    assert torch.equal(a, b), "temperature=0 must equal greedy"
    print("[PASS] edge: temperature=0 equals greedy")

    # 4) top_k larger than vocab -> clamped, no crash, produces tokens.
    cfgk = GenerationConfig(
        max_new_tokens=5, do_sample=True, temperature=1.0, top_k=99999, seed=7
    )
    outk, _ = model.generate(tok.encode("the Park"), cfgk)
    # "the Park" is 8 chars => 8 prompt tokens + max_new_tokens new ones.
    assert outk.shape[1] == len("the Park") + cfgk.max_new_tokens, outk.shape
    print("[PASS] edge: top_k > vocab clamped to vocab size")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def run_tests() -> None:
    """Assert shapes, cache/no-cache equivalence, determinism, loss decrease."""
    set_seed(42)
    corpus = build_corpus()
    tok = CharTokenizer(corpus)
    model = TinyTransformer(
        tok.vocab_size, d_model=64, n_heads=4, n_layers=2, max_len=256, dropout=0.1
    )
    losses = train_tiny(model, tok, corpus, TrainConfig(steps=60))
    model.eval()

    # 1) forward shape
    ids = tok.encode("In 1978, the Park").unsqueeze(0)
    lg = model.forward_no_cache(ids)
    assert lg.shape == (1, ids.shape[1], tok.vocab_size), tuple(lg.shape)
    print(f"[PASS] forward_no_cache shape {tuple(lg.shape)}")

    # 2) KV-cache logits == no-cache logits for the same prefix
    with torch.no_grad():
        full = model.forward_no_cache(ids)
        _, kv = model.forward_with_kv_cache(ids[:, :6])
        hi, _ = model.forward_with_kv_cache(ids[:, 6:], past_kv=kv)
        diff = (hi - full[:, 6:, :]).abs().max().item()
        assert diff < 1e-5, f"cache/no-cache logit diff {diff}"
    print(f"[PASS] KV-cache logits match no-cache (max diff {diff:.2e})")

    # 3) greedy deterministic
    cfg = GenerationConfig(max_new_tokens=10, do_sample=False)
    a, _ = model.generate(tok.encode("the Park was"), cfg)
    b, _ = model.generate(tok.encode("the Park was"), cfg)
    assert torch.equal(a, b), "greedy decoding must be deterministic"
    print("[PASS] greedy decoding deterministic")

    # 4) seeded sampling reproducible
    cfgs = GenerationConfig(
        max_new_tokens=10, do_sample=True, temperature=0.8, top_k=10, seed=123
    )
    a, _ = model.generate(tok.encode("the Park was"), cfgs)
    b, _ = model.generate(tok.encode("the Park was"), cfgs)
    assert torch.equal(a, b), "same seed must reproduce samples"
    print("[PASS] seeded sampling reproducible")

    # 5) loss decreased during the brief pretrain
    assert losses[-1] < losses[0], f"loss {losses[0]} -> {losses[-1]}"
    print(f"[PASS] loss decreased {losses[0]:.3f} -> {losses[-1]:.3f}")

    # 6) edge cases
    test_edge_cases(model, tok)

    print(
        f"\nEXPECTED: start loss ~ln(V)={math.log(tok.vocab_size):.2f}, decreasing; "
        f"cache==no-cache<1e-5; greedy deterministic. "
        f"ACTUAL: start {losses[0]:.3f}, end {losses[-1]:.3f}, cache diff {diff:.2e}."
    )


# ---------------------------------------------------------------------------
# Happy-path demo
# ---------------------------------------------------------------------------
def demo():
    """Run the concept end-to-end: train, generate with each strategy, benchmark."""
    set_seed(42)
    corpus = build_corpus()
    tok = CharTokenizer(corpus)
    print(f"[demo] corpus={len(corpus)} chars, vocab={tok.vocab_size}")
    model = TinyTransformer(
        tok.vocab_size, d_model=64, n_heads=4, n_layers=2, max_len=256, dropout=0.1
    )
    losses = train_tiny(model, tok, corpus, TrainConfig(steps=100))
    model.eval()
    print(f"[demo] trained 100 steps: loss {losses[0]:.3f} -> {losses[-1]:.3f}")

    prompt = "In 1978, the Park"
    pids = tok.encode(prompt).unsqueeze(0)

    out_g, _ = model.generate(pids, GenerationConfig(max_new_tokens=40, do_sample=False))
    print(f"[demo] greedy       : {prompt!r} -> {tok.decode(out_g[0])!r}")

    out_t, _ = model.generate(
        pids, GenerationConfig(40, temperature=0.8, top_k=10, do_sample=True, seed=1)
    )
    print(f"[demo] temp=0.8 k=10 : {tok.decode(out_t[0])!r}")

    out_p, _ = model.generate(
        pids, GenerationConfig(40, temperature=0.9, top_p=0.9, do_sample=True, seed=2)
    )
    print(f"[demo] nucleus p=0.9 : {tok.decode(out_p[0])!r}")

    out_r, _ = model.generate(
        pids,
        GenerationConfig(
            40, temperature=0.8, top_k=10, repetition_penalty=1.3, do_sample=True, seed=3
        ),
    )
    print(f"[demo] rep_pen=1.3   : {tok.decode(out_r[0])!r}")

    # Benchmark: KV-cache vs no-cache, greedy so both emit identical tokens
    # (fair, pure-compute comparison) over a longer horizon.
    bcfg = GenerationConfig(max_new_tokens=80, do_sample=False)
    _, sc = model.generate(pids, bcfg, use_cache=True)
    _, snc = model.generate(pids, bcfg, use_cache=False)
    print(
        f"[demo] KV-cache : {sc.tokens_per_sec:7.1f} tok/s | "
        f"TTFT {sc.ttft * 1000:6.2f} ms | "
        f"avg {np.mean(sc.per_token_latency) * 1000:6.3f} ms/tok"
    )
    print(
        f"[demo] no-cache : {snc.tokens_per_sec:7.1f} tok/s | "
        f"TTFT {snc.ttft * 1000:6.2f} ms | "
        f"avg {np.mean(snc.per_token_latency) * 1000:6.3f} ms/tok"
    )
    speedup = sc.tokens_per_sec / snc.tokens_per_sec if snc.tokens_per_sec > 0 else 0.0
    print(f"[demo] throughput speedup (cache / no-cache): {speedup:.2f}x")
    return sc, snc


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------
def plot_cache_benchmark(
    sc: GenerationStats, snc: GenerationStats, out_path: str
) -> None:
    """Bar chart: tokens/sec and per-token latency, KV-cache vs no-cache."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    labels = ["KV-cache", "No cache"]
    colors = ["#2a9d8f", "#e76f51"]

    tps = [sc.tokens_per_sec, snc.tokens_per_sec]
    axes[0].bar(labels, tps, color=colors)
    axes[0].set_ylabel("tokens / sec")
    axes[0].set_title("Generation throughput (higher = better)")
    for i, v in enumerate(tps):
        axes[0].text(i, v, f"{v:.1f}", ha="center", va="bottom")

    lat = [
        float(np.mean(sc.per_token_latency)) * 1000.0,
        float(np.mean(snc.per_token_latency)) * 1000.0,
    ]
    axes[1].bar(labels, lat, color=colors)
    axes[1].set_ylabel("ms / token")
    axes[1].set_title("Avg per-token decode latency (lower = better)")
    for i, v in enumerate(lat):
        axes[1].text(i, v, f"{v:.2f}", ha="center", va="bottom")

    fig.suptitle("Card 04 — KV-cache vs full recompute (greedy, max_new=80)")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Exercises (hints only — not solutions)
# ---------------------------------------------------------------------------
# 1. Add beam search of width B: keep the top-B partial sequences by cumulative
#    log-prob, expand each by one step, re-rank, prune. Hint: store
#    (tokens[T], score); at each step expand all B*V children and keep top B.
# 2. Implement speculative decoding: a tiny "draft" model proposes k tokens in
#    one pass; the main model verifies them with a single cached forward over
#    all k; accept the longest prefix whose argmax matches. Hint: compare the
#    main model's argmax at the proposed positions.
# 3. Track the KV-cache memory footprint (sum of .element_size()*.nelement() over
#    every cached k,v tensor) as generation proceeds, and find the context
#    length at which the cache memory exceeds the parameter memory.


def main() -> None:
    """Entry point: seed, test, demo, make the figure, print a one-line summary."""
    set_seed(42)
    run_tests()
    print()
    sc, snc = demo()
    plot_cache_benchmark(sc, snc, FIG_PATH)
    print(f"\n[main] figure saved: {FIG_PATH}")
    print("[main] Card 04 — Text Generation (Base-Model Inference) done.")


if __name__ == "__main__":
    main()
