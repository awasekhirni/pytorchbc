"""Card 16 — Chat & Deployment (Production Serving)

Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

ELI5
----
Training builds the engine; deployment puts it in a car, adds a dashboard, and
ensures the brakes work if something goes wrong. You wrap the trained model in a
chat interface or API so people can actually use it: turn raw "predict the next
token" into "user says X, assistant replies Y", then serve many users at once
without melting the server or shipping a broken release.

Abbreviations expanded
----------------------
- K8s  : Kubernetes — container orchestration for autoscaling / self-healing pods.
- TTFT : Time To First Token — latency from request arrival to first generated token.
- SLO  : Service Level Objective — target threshold (e.g. TTFT < 30 ms p99).
- SLA  : Service Level Agreement — contracted reliability promise to users.

Purpose / Outcome / Input dataset
---------------------------------
Purpose: expose the final aligned model via an interactive UI/CLI or a
production-grade inference server with monitoring, autoscaling, and rollback.
Outcome: a deployed endpoint with acceptable latency/reliability, monitoring
dashboards, and rollback procedures.
Input dataset: user prompts (chat/API) and the final checkpoint.

Assumptions
-----------
- Python 3.10+, torch 2.x, numpy, matplotlib. CPU-only, no GPU/network.
- Data is SYNTHETIC and toy-sized so the whole module runs on CPU in < 60 s.
- A tiny from-scratch decoder-only Transformer (2 layers, d_model=64, 4 heads,
  char-level vocab < 64) is "pretrained" on synthetic chat-like text in-code.
- The serving layer is SIMULATED (no sockets, no FastAPI import): latency is
  modeled analytically and token steps are interleaved to fake continuous
  batching. (Production uses FastAPI + vLLM/SGLang on Kubernetes.)

Source datasets
---------------
The card references user prompts and a final checkpoint (no public dataset).
Real production stacks use vLLM/SGLang on Kubernetes with continuous batching
and PagedAttention. Here we generate a tiny synthetic corpus of chat turns with
a fixed seed and "pretrain" the decoder on it (see `_build_corpus` in-code).

Expected outcomes
-----------------
- Chat produces a non-empty assistant response.
- Turn-2 TTFT/latency <= turn-1 (KV prefix cache reuses turn-1's prefill).
- Simulated concurrent requests report throughput (tok/s) and per-request TTFT.
- SLO canary fires (raises a flag) when configured with an artificially slow
  per-token cost, and stays quiet within SLO.
- Per-request TTFT & throughput bar chart saved to figures/card_16_deployment.png.

Required packages
-----------------
torch numpy matplotlib (and the Python standard library: json, math, os, random,
time, dataclasses, typing).
"""
from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int = 42) -> None:
    """Seed Python, numpy, and torch RNGs.

    NOTE: torch 2.15 has NO `torch.cpu.manual_seed` / `torch.cpu.manual_seed_all`
    (they were removed); `torch.manual_seed` already seeds the CPU generator, so
    we use only that.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Char-level tokenizer
# ---------------------------------------------------------------------------

@dataclass
class CharTokenizer:
    """Minimal char-level tokenizer. id 0 is a pad sentinel (never real text)."""
    stoi: Dict[str, int] = field(default_factory=dict)
    itos: Dict[int, str] = field(default_factory=dict)
    pad_id: int = 0

    @classmethod
    def from_corpus(cls, text: str) -> "CharTokenizer":
        chars = sorted(set(text))
        stoi: Dict[str, int] = {"\x00": 0}  # pad sentinel, never in real text
        for i, c in enumerate(chars, start=1):
            stoi[c] = i
        itos = {v: k for k, v in stoi.items()}
        return cls(stoi=stoi, itos=itos, pad_id=0)

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)

    def encode(self, text: str) -> List[int]:
        return [self.stoi.get(c, self.pad_id) for c in text]

    def decode(self, ids: List[int]) -> str:
        return "".join(self.itos.get(i, "") for i in ids if i != self.pad_id)


# ---------------------------------------------------------------------------
# Tiny from-scratch decoder-only Transformer (with KV cache for prefix reuse)
# ---------------------------------------------------------------------------

@dataclass
class ModelConfig:
    """Hyperparameters for the tiny decoder."""
    vocab_size: int = 64
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 256
    max_len: int = 256


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with an optional KV cache."""

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self, x: torch.Tensor, past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        B, T, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=-1)
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        if past_kv is not None:
            pk, pv = past_kv
            k = torch.cat([pk, k], dim=2)
            v = torch.cat([pv, v], dim=2)
        T_full = k.shape[2]
        past_len = T_full - T
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        # causal mask: query i (in this chunk) may attend to key j only if
        # j <= i + past_len (i.e. cannot see the future, and respects the prefix).
        mask = torch.triu(
            torch.full((T, T_full), float("-inf"), device=x.device, dtype=scores.dtype),
            diagonal=1 + past_len,
        )
        scores = scores + mask
        attn = scores.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(B, T, D)
        return self.out(out), (k, v)


class RMSNorm(nn.Module):
    """Root-mean-square layer norm (no bias, no mean subtraction)."""

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return norm * self.weight


class Block(nn.Module):
    """Pre-norm Transformer decoder block (attention + MLP)."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        self.n1 = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads)
        self.n2 = RMSNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(
        self, x: torch.Tensor, past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        h, kv = self.attn(self.n1(x), past_kv)
        x = x + h
        x = x + self.ff(self.n2(x))
        return x, kv


class TinyTransformer(nn.Module):
    """Decoder-only Transformer with learned positional embeddings and a KV cache."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos = nn.Embedding(cfg.max_len, cfg.d_model)
        self.blocks = nn.ModuleList(
            [Block(cfg.d_model, cfg.n_heads, cfg.d_ff) for _ in range(cfg.n_layers)]
        )
        self.norm = RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

    def forward(
        self,
        idx: torch.Tensor,
        past_kv: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        past_len: int = 0,
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        B, T = idx.shape
        assert past_len + T <= self.cfg.max_len, "context exceeds max_len"
        pos = torch.arange(past_len, past_len + T, device=idx.device)
        x = self.tok(idx) + self.pos(pos)[None, :, :]
        new_kv: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for i, blk in enumerate(self.blocks):
            pk = past_kv[i] if past_kv is not None else None
            x, kv = blk(x, pk)
            new_kv.append(kv)
        x = self.norm(x)
        return self.head(x), new_kv


# ---------------------------------------------------------------------------
# Synthetic corpus + quick "pretrain"
# ---------------------------------------------------------------------------

def _build_corpus() -> str:
    """Synthetic chat-like corpus for pretraining the tiny decoder."""
    rng = random.Random(1234)
    charset = "abcdefghijklmnopqrstuvwxyz .,!?:'\n"
    replies = ["ok", "hello there", "i can help", "sure thing", "yes i see",
               "let me think", "here is the answer", "done now", "thanks", "fine",
               "you are welcome", "that is clear", "i will try", "no problem"]
    lines: List[str] = []
    for _ in range(400):
        r = rng.choice(replies)
        lines.append(
            f"system: you are a helper\nuser: hi\nassistant: {r}\n"
            f"user: tell me more\nassistant: {r} again\n"
        )
    return charset + "\n".join(lines)


def pretrain(model: TinyTransformer, tok: CharTokenizer, text: str,
             steps: int = 40, lr: float = 4e-3, seq_len: int = 64, batch: int = 16) -> List[float]:
    """Quick AdamW 'pretrain' on the synthetic corpus; returns per-step losses."""
    ids = torch.tensor(tok.encode(text), dtype=torch.long)
    n = ids.numel()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    losses: List[float] = []
    for _ in range(steps):
        starts = torch.randint(0, max(1, n - seq_len - 1), (batch,))
        x = torch.stack([ids[s:s + seq_len] for s in starts])
        y = torch.stack([ids[s + 1:s + 1 + seq_len] for s in starts])
        logits, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


# ---------------------------------------------------------------------------
# SIMULATED serving layer
# ---------------------------------------------------------------------------

@dataclass
class ServeConfig:
    """Serving configuration (mirrors key vLLM/SGLang knobs).

    Latency is modeled analytically (an honest proxy) so the prefix-cache
    benefit is deterministic instead of drowned in wall-clock noise on a toy
    model. Real serving measures real GPU timings.
    """
    max_tokens: int = 32
    temperature: float = 0.8
    top_p: float = 0.9
    batch_size: int = 4
    concurrency: int = 4
    prefill_ms_per_tok2: float = 0.008   # prefill ~ O(L_new^2) attention
    decode_ms_per_tok: float = 0.15       # per generated token (flat, isolated)
    overhead_ms: float = 1.0              # fixed per-request overhead
    slo_ttft_ms: float = 30.0             # SLO on time-to-first-token


@dataclass
class TurnStats:
    """Per-turn telemetry recorded after a streamed generation."""
    prefill_new_tokens: int
    prefill_cached_tokens: int
    gen_tokens: int
    ttft_ms: float
    total_ms: float
    response: str


class ChatSession:
    """Wraps the model with a multi-turn chat template and a KV prefix cache.

    The prefix cache stores (token ids, per-layer KV) of the conversation
    history. On the next turn, only the new user message + 'assistant: ' suffix
    needs a fresh forward pass; the cached prefix is reused — exactly vLLM's
    "prefix/prompt caching" idea (here, simulated in-process).
    """

    def __init__(self, model: TinyTransformer, tok: CharTokenizer, cfg: ServeConfig):
        self.model = model
        self.tok = tok
        self.cfg = cfg
        self.history_ids: List[int] = []
        self.kv_cache: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None
        self.turns: List[TurnStats] = []

    def _suffix(self, user_msg: str) -> str:
        return f"user: {user_msg}\nassistant: "

    def _latency(self, prefill_new: int, gen_tokens: int) -> Tuple[float, float]:
        c = self.cfg
        ttft = c.overhead_ms + c.prefill_ms_per_tok2 * (prefill_new ** 2)
        decode = c.decode_ms_per_tok * gen_tokens
        return ttft, ttft + decode

    def _sample(self, logits: torch.Tensor) -> int:
        if self.cfg.temperature <= 0:
            return int(logits.argmax().item())
        logits = logits / self.cfg.temperature
        if self.cfg.top_p < 1.0:
            probs = F.softmax(logits, dim=-1)
            sorted_p, sorted_i = torch.sort(probs, descending=True)
            cum = torch.cumsum(sorted_p, dim=-1)
            keep = cum <= self.cfg.top_p
            keep[0] = True  # always keep the top token
            masked = sorted_p * keep
            masked = masked / masked.sum()
            return int(sorted_i[torch.multinomial(masked, 1)].item())
        return int(torch.multinomial(F.softmax(logits, dim=-1), 1).item())

    def generate_stream(self, user_msg: str) -> Iterator[str]:
        """Stream assistant tokens for one user turn, reusing the KV prefix cache."""
        suffix = self._suffix(user_msg)
        new_ids = self.tok.encode(suffix) or [self.tok.stoi.get(" ", 1)]
        prefill_cached = len(self.history_ids)
        device = next(self.model.parameters()).device

        # --- prefill the NEW suffix only (prefix KV is reused if present) ---
        x = torch.tensor([new_ids], dtype=torch.long, device=device)
        logits, kv = self.model(x, past_kv=self.kv_cache, past_len=prefill_cached)
        self.history_ids.extend(new_ids)
        self.kv_cache = kv
        prefill_new = len(new_ids)
        prefill_total = prefill_cached + prefill_new

        # --- first token (this is the TTFT point) ---
        first_id = self._sample(logits[0, -1])
        gen_ids: List[int] = [first_id]
        self.history_ids.append(first_id)
        single = torch.tensor([[first_id]], dtype=torch.long, device=device)
        logits, kv = self.model(single, past_kv=self.kv_cache, past_len=prefill_total)
        self.kv_cache = kv
        yield self.tok.itos.get(first_id, "")

        # --- subsequent tokens (decode from cache, one token per step) ---
        for _ in range(self.cfg.max_tokens - 1):
            nxt = self._sample(logits[0, -1])
            ch = self.tok.itos.get(nxt, "")
            gen_ids.append(nxt)
            self.history_ids.append(nxt)
            logits, kv = self.model(
                torch.tensor([[nxt]], dtype=torch.long, device=device),
                past_kv=self.kv_cache,
                past_len=len(self.history_ids) - 1,
            )
            self.kv_cache = kv
            yield ch
            if ch == "\n":
                break

        ttft, total = self._latency(prefill_new, len(gen_ids))
        self.turns.append(TurnStats(
            prefill_new_tokens=prefill_new,
            prefill_cached_tokens=prefill_cached,
            gen_tokens=len(gen_ids),
            ttft_ms=ttft,
            total_ms=total,
            response=self.tok.decode(gen_ids),
        ))


class InProcessAPI:
    """A tiny in-process 'API' mimicking a FastAPI /v1/chat/completions endpoint.

    WITHOUT importing FastAPI or opening any sockets. In production you would
    use FastAPI + vLLM's OpenAI-compatible server; here we return a JSON-ish
    dict (serialized with stdlib json) for offline testing.
    """

    def __init__(self, model: TinyTransformer, tok: CharTokenizer, cfg: ServeConfig):
        self.model = model
        self.tok = tok
        self.cfg = cfg
        self.session = ChatSession(model, tok, cfg)

    def chat(self, messages: List[Dict[str, str]]) -> Dict:
        """POST /v1/chat/completions-style handler. `messages` is a list of
        {role, content} dicts; the last user message drives generation."""
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty list")
        last_user = ""
        for m in messages:
            if not isinstance(m, dict) or "role" not in m or "content" not in m:
                raise TypeError("each message must be a dict with 'role' and 'content'")
            if m["role"] == "user":
                last_user = str(m["content"])
        if not last_user:
            raise ValueError("no user message found")
        text = "".join(self.session.generate_stream(last_user))
        st = self.session.turns[-1]
        body = {
            "object": "chat.completion",
            "model": "tiny-decoder-v0",
            "choices": [{"message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": st.prefill_new_tokens,
                      "completion_tokens": st.gen_tokens},
        }
        return json.loads(json.dumps(body))  # round-trip mimics JSON transport


def simulate_concurrent_requests(
    model: TinyTransformer, tok: CharTokenizer, prompts: List[str], concurrency: int
) -> Dict:
    """Fake continuous batching by interleaving token steps across `concurrency`
    requests in round-robin order. Prefill is batched across ready requests;
    decode advances each active request by one token per outer step. Measures
    aggregate throughput (tok/s) and per-request TTFT."""
    cfg = ServeConfig(concurrency=concurrency)
    n = len(prompts)
    enc = [tok.encode(f"user: {p}\nassistant: ") for p in prompts]
    state = [{
        "phase": "prefill", "kv": None, "past_len": 0,
        "next_tok": None, "gen": [], "ttft": 0.0,
    } for _ in range(n)]
    device = next(model.parameters()).device

    def sample(logits: torch.Tensor) -> int:
        if cfg.temperature <= 0:
            return int(logits.argmax().item())
        logits = logits / cfg.temperature
        return int(torch.multinomial(F.softmax(logits, dim=-1), 1).item())

    start = time.perf_counter()
    total_tokens = 0
    step = 0
    active = list(range(min(concurrency, n)))
    queued = list(range(min(concurrency, n), n))
    MAX_STEPS = 2000

    while active and step < MAX_STEPS:
        prefillers = [i for i in active if state[i]["phase"] == "prefill"]
        decoders = [i for i in active if state[i]["phase"] == "decode"]
        # --- batched prefill (pad to max length; causal mask keeps last pos clean) ---
        if prefillers:
            maxlen = max(len(enc[i]) for i in prefillers)
            xb = torch.full((len(prefillers), maxlen), tok.pad_id, dtype=torch.long, device=device)
            for r, i in enumerate(prefillers):
                xb[r, :len(enc[i])] = torch.tensor(enc[i], device=device)
            logits, kvs = model(xb)
            for r, i in enumerate(prefillers):
                L = len(enc[i])
                tid = sample(logits[r, L - 1])
                state[i]["next_tok"] = tid
                state[i]["gen"].append(tid)
                # cache only the REAL prompt KV (slice off padding), per layer
                state[i]["kv"] = [(k[r:r + 1, :, :L, :], v[r:r + 1, :, :L, :]) for (k, v) in kvs]
                state[i]["past_len"] = L
                state[i]["ttft"] = cfg.overhead_ms + cfg.prefill_ms_per_tok2 * (L ** 2)
                state[i]["phase"] = "decode"
                total_tokens += 1
        # --- decode step (per request, using its own KV cache) ---
        for i in decoders:
            if len(state[i]["gen"]) >= cfg.max_tokens:
                state[i]["phase"] = "done"
                continue
            xi = torch.tensor([[state[i]["next_tok"]]], dtype=torch.long, device=device)
            lg, kv = model(xi, past_kv=state[i]["kv"], past_len=state[i]["past_len"])
            tid = sample(lg[0, -1])
            ch = tok.itos.get(tid, "")
            if ch == "\n":
                state[i]["phase"] = "done"
                continue
            state[i]["next_tok"] = tid
            state[i]["gen"].append(tid)
            state[i]["kv"] = kv
            state[i]["past_len"] += 1
            total_tokens += 1
        # --- retire done; admit queued (continuous batching) ---
        active = [i for i in active if state[i]["phase"] != "done"]
        while len(active) < concurrency and queued:
            active.append(queued.pop(0))
        step += 1

    elapsed = max(time.perf_counter() - start, 1e-6)
    ttft_ms = [state[i]["ttft"] for i in range(n)]
    per_req_tokens = [len(state[i]["gen"]) for i in range(n)]
    total_ms = [ttft_ms[i] + cfg.decode_ms_per_tok * per_req_tokens[i] for i in range(n)]
    throughput_per_req = [per_req_tokens[i] / max(total_ms[i] / 1000.0, 1e-6) for i in range(n)]
    return {
        "throughput_toks": total_tokens / elapsed,
        "total_tokens": total_tokens,
        "elapsed_s": elapsed,
        "ttft_ms": ttft_ms,
        "total_ms": total_ms,
        "throughput_per_req": throughput_per_req,
        "per_request_tokens": per_req_tokens,
        "responses": [tok.decode(state[i]["gen"]) for i in range(n)],
        "n_requests": n,
        "concurrency": concurrency,
        "steps": step,
    }


# ---------------------------------------------------------------------------
# Monitoring + canary / rollback
# ---------------------------------------------------------------------------

@dataclass
class Monitoring:
    """Rolling monitoring window over served requests."""
    slo_ttft_ms: float
    window: List[Dict] = field(default_factory=list)
    window_size: int = 32

    def record(self, ttft_ms: float, tokens: int, ok: bool) -> None:
        self.window.append({"ttft": ttft_ms, "tokens": tokens, "ok": ok})
        if len(self.window) > self.window_size:
            self.window.pop(0)

    def error_rate(self) -> float:
        if not self.window:
            return 0.0
        return sum(1 for r in self.window if not r["ok"]) / len(self.window)

    def p99_ttft(self) -> float:
        if not self.window:
            return 0.0
        vals = sorted(r["ttft"] for r in self.window)
        return vals[int(math.ceil(0.99 * len(vals))) - 1]

    def rolling_latency_ms(self) -> float:
        if not self.window:
            return 0.0
        return sum(r["ttft"] for r in self.window) / len(self.window)

    def mean_tokens_per_request(self) -> float:
        if not self.window:
            return 0.0
        return sum(r["tokens"] for r in self.window) / len(self.window)


@dataclass
class CanaryRollback:
    """Canary deployment + automatic rollback stub.

    Flags when observed p99 TTFT exceeds the SLO threshold. In production this
    would shift traffic back to the previous stable revision via the K8s model
    registry / deployment controller.
    """
    slo_ttft_ms: float
    fired: bool = False
    reason: str = ""

    def evaluate(self, mon: Monitoring) -> bool:
        p99 = mon.p99_ttft()
        if p99 > self.slo_ttft_ms:
            self.fired = True
            self.reason = f"p99 TTFT {p99:.1f}ms > SLO {self.slo_ttft_ms:.1f}ms -> rollback"
        return self.fired


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

def test_edge_cases() -> None:
    """Exercise missing/empty/wrong-type/extreme inputs."""
    tok = CharTokenizer.from_corpus(_build_corpus())
    cfg = ServeConfig()
    model = TinyTransformer(ModelConfig(vocab_size=tok.vocab_size))
    api = InProcessAPI(model, tok, cfg)

    def _expect(fn, exc, label):
        try:
            fn()
        except exc:
            name = exc.__name__ if isinstance(exc, type) else "/".join(
                e.__name__ for e in exc
            )
            print(f"[EDGE] {label} -> {name} (expected)")
        else:
            raise AssertionError(label + " should raise")

    _expect(lambda: api.chat([]), ValueError, "empty messages")
    _expect(lambda: api.chat("not a list"), (ValueError, TypeError), "non-list messages")  # type: ignore
    _expect(lambda: api.chat([{"content": "hi"}]), TypeError, "message missing role")
    _expect(lambda: api.chat([{"role": "system", "content": "be nice"}]), ValueError, "no user message")

    # negative temperature -> greedy fallback (no crash)
    out = "".join(ChatSession(model, tok, ServeConfig(temperature=-1.0)).generate_stream("hi"))
    assert isinstance(out, str) and len(out) >= 1
    print("[EDGE] negative temperature -> greedy fallback (expected)")

    # max_tokens=0 -> still yields the first token (TTFT guarantee)
    n_tok = sum(1 for _ in ChatSession(model, tok, ServeConfig(max_tokens=0)).generate_stream("hi"))
    assert n_tok >= 1
    print("[EDGE] max_tokens=0 -> yields >=1 token (expected)")


# ---------------------------------------------------------------------------
# Happy-path demo
# ---------------------------------------------------------------------------

def demo() -> Tuple[Dict, Dict]:
    """Run the full chat + deployment demo end-to-end with narration."""
    print("\n=== DEMO: Chat & Deployment (Production Serving) ===")
    corpus = _build_corpus()
    tok = CharTokenizer.from_corpus(corpus)
    print(f"[1] tokenizer vocab size: {tok.vocab_size}")

    cfg = ServeConfig()
    model = TinyTransformer(ModelConfig(vocab_size=tok.vocab_size, max_len=256))
    losses = pretrain(model, tok, corpus, steps=40)
    print(f"[2] pretrained 40 steps; loss {losses[0]:.3f} -> {losses[-1]:.3f}")

    api = InProcessAPI(model, tok, cfg)
    r1 = api.chat([{"role": "user", "content": "hello there can you help me today"}])
    print(f"[3] turn-1 assistant: {r1['choices'][0]['message']['content']!r}")
    r2 = api.chat([{"role": "user", "content": "ok"}])
    print(f"[4] turn-2 assistant: {r2['choices'][0]['message']['content']!r}")

    t1, t2 = api.session.turns[0], api.session.turns[1]
    print(f"[5] turn-1: prefill_new={t1.prefill_new_tokens} ttft={t1.ttft_ms:.2f}ms total={t1.total_ms:.2f}ms")
    print(f"[5] turn-2: prefill_new={t2.prefill_new_tokens} (cached={t2.prefill_cached_tokens}) "
          f"ttft={t2.ttft_ms:.2f}ms total={t2.total_ms:.2f}ms")

    prompts = ["hi", "hello", "tell me", "help", "thanks", "ok", "yes", "please"]
    sim = simulate_concurrent_requests(model, tok, prompts, concurrency=4)
    print(f"[6] concurrent: {sim['n_requests']} reqs, concurrency={sim['concurrency']}, "
          f"throughput={sim['throughput_toks']:.1f} tok/s, total_tokens={sim['total_tokens']}")

    mon = Monitoring(slo_ttft_ms=cfg.slo_ttft_ms)
    for tt, tk in zip(sim["ttft_ms"], sim["per_request_tokens"]):
        mon.record(tt, tk, ok=True)
    print(f"[7] monitoring: p99_ttft={mon.p99_ttft():.2f}ms rolling={mon.rolling_latency_ms():.2f}ms "
          f"mean_tok/req={mon.mean_tokens_per_request():.1f} error={mon.error_rate():.2f}")

    slow_cfg = ServeConfig(prefill_ms_per_tok2=2.0, slo_ttft_ms=30.0)
    slow_mon = Monitoring(slo_ttft_ms=slow_cfg.slo_ttft_ms)
    for L in (40, 60, 80):
        slow_mon.record(slow_cfg.overhead_ms + slow_cfg.prefill_ms_per_tok2 * (L ** 2), 10, ok=True)
    canary = CanaryRollback(slo_ttft_ms=slow_cfg.slo_ttft_ms)
    fired = canary.evaluate(slow_mon)
    print(f"[8] canary fired={fired}: {canary.reason if fired else 'within SLO'}")

    result = {
        "turn1_ttft": t1.ttft_ms, "turn2_ttft": t2.ttft_ms,
        "turn1_total": t1.total_ms, "turn2_total": t2.total_ms,
        "throughput": sim["throughput_toks"], "canary_fired": fired,
        "slo": cfg.slo_ttft_ms,
    }
    return result, sim


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_deployment(result: Dict, sim: Dict) -> str:
    """Per-request TTFT & throughput bar chart."""
    here = os.path.dirname(os.path.abspath(__file__))
    figdir = os.path.join(here, "figures")
    os.makedirs(figdir, exist_ok=True)
    out = os.path.join(figdir, "card_16_deployment.png")

    ttfts = sim["ttft_ms"]
    thrs = sim["throughput_per_req"]
    n = len(ttfts)
    x = np.arange(n)
    slo = result.get("slo", 30.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.bar(x, ttfts, color="#3b6fb6", label="TTFT")
    ax1.axhline(slo, color="red", linestyle="--", label=f"SLO {slo:.0f}ms")
    ax1.set_title("Per-request TTFT (ms)")
    ax1.set_xlabel("request index")
    ax1.set_ylabel("TTFT (ms)")
    ax1.legend()

    ax2.bar(x, thrs, color="#2e8b57", label="throughput")
    ax2.set_title("Per-request throughput (tok/s)")
    ax2.set_xlabel("request index")
    ax2.set_ylabel("tokens / sec")
    ax2.legend()

    fig.suptitle("Card 16 — Simulated Serving: TTFT & Throughput", fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def run_tests() -> None:
    print("\n=== TESTS ===")
    set_seed(42)
    corpus = _build_corpus()
    tok = CharTokenizer.from_corpus(corpus)
    model = TinyTransformer(ModelConfig(vocab_size=tok.vocab_size, max_len=256))
    losses = pretrain(model, tok, corpus, steps=50)
    assert losses[-1] < losses[0], (losses[0], losses[-1])
    print(f"[PASS] loss decreased: {losses[0]:.3f} -> {losses[-1]:.3f}")

    x = torch.tensor([tok.encode("user: hi\nassistant: ")], dtype=torch.long)
    logits, kv = model(x)
    assert logits.shape == (1, x.shape[1], tok.vocab_size)
    assert len(kv) == model.cfg.n_layers
    assert torch.isfinite(logits).all()
    print("[PASS] model forward shapes & finiteness")

    # KV cache extends by exactly one token on a single-token continuation
    logits2, kv2 = model(torch.tensor([[x[0, -1].item()]], dtype=torch.long), past_kv=kv, past_len=x.shape[1])
    assert kv2[0][0].shape[2] == kv[0][0].shape[2] + 1
    print("[PASS] KV cache extends by one token")

    s = "user: hi\nassistant: ok\n"
    assert tok.decode(tok.encode(s)) == s
    print("[PASS] tokenizer round-trip")

    cfg = ServeConfig(max_tokens=12)
    sess = ChatSession(model, tok, cfg)
    resp = "".join(sess.generate_stream("hello there can you help me today"))
    assert len(resp) > 0, "empty chat response"
    print(f"[PASS] chat non-empty: {resp!r}")

    "".join(sess.generate_stream("ok"))  # turn 2: short suffix -> prefix reuse
    t1, t2 = sess.turns[0], sess.turns[1]
    # prefix cache: turn-2 reused turn-1's cached prefix (only the new suffix prefilled)
    assert t2.prefill_cached_tokens > 0
    full_conv = t1.prefill_new_tokens + t1.gen_tokens + t2.prefill_new_tokens
    assert t2.prefill_new_tokens < full_conv
    print(f"[PASS] prefix cache: turn-2 prefill_new {t2.prefill_new_tokens} < full conv {full_conv}")

    # turn-2 latency <= turn-1 (prefix cache makes turn-2 faster by construction)
    assert t2.ttft_ms <= t1.ttft_ms, (t2.ttft_ms, t1.ttft_ms)
    assert t2.total_ms <= t1.total_ms, (t2.total_ms, t1.total_ms)
    print(f"[PASS] turn-2 TTFT {t2.ttft_ms:.2f} <= turn-1 {t1.ttft_ms:.2f}; "
          f"total {t2.total_ms:.2f} <= {t1.total_ms:.2f}")

    # cold TTFT below threshold (small toy prompt)
    assert t1.ttft_ms < ServeConfig().slo_ttft_ms
    print(f"[PASS] cold TTFT {t1.ttft_ms:.2f}ms < SLO {ServeConfig().slo_ttft_ms:.1f}ms")

    sim = simulate_concurrent_requests(model, tok, ["hi", "hello", "tell me"], concurrency=2)
    assert sim["total_tokens"] > 0
    assert all(t >= 0 for t in sim["ttft_ms"])
    assert sim["throughput_toks"] > 0
    print(f"[PASS] concurrent sim: {sim['total_tokens']} tokens, {sim['throughput_toks']:.1f} tok/s")

    # SLO canary fires on an artificially slow config
    slow_cfg = ServeConfig(prefill_ms_per_tok2=2.0, slo_ttft_ms=30.0)
    smon = Monitoring(slo_ttft_ms=slow_cfg.slo_ttft_ms)
    for L in (40, 60, 80):
        smon.record(slow_cfg.overhead_ms + slow_cfg.prefill_ms_per_tok2 * (L ** 2), 10, ok=True)
    canary = CanaryRollback(slo_ttft_ms=slow_cfg.slo_ttft_ms)
    assert canary.evaluate(smon) is True
    print(f"[PASS] SLO canary fires on slow config: {canary.reason}")

    # canary stays quiet within SLO
    ok_mon = Monitoring(slo_ttft_ms=100.0)
    for L in (5, 8, 10):
        ok_mon.record(1.0 + 0.008 * (L ** 2), 8, ok=True)
    ok_canary = CanaryRollback(slo_ttft_ms=100.0)
    assert ok_canary.evaluate(ok_mon) is False
    print("[PASS] canary stays quiet within SLO")

    print("\nEXPECTED vs ACTUAL summary:")
    print("  chat response non-empty      : ACTUAL pass")
    print("  turn-2 TTFT <= turn-1 TTFT   : ACTUAL pass (prefix cache)")
    print("  cold TTFT < SLO threshold    : ACTUAL pass")
    print("  SLO canary fires on slow cfg : ACTUAL pass")
    print("  throughput > 0 tok/s         : ACTUAL pass")


# ---------------------------------------------------------------------------
# Exercises (hints only)
# ---------------------------------------------------------------------------

# 1. Add a request timeout: if a request exceeds max_steps, mark it as an error
#    (ok=False) in Monitoring and verify error_rate() reflects it. How would you
#    model a hung request piling up in continuous batching?
# 2. Replace the flat `decode_ms_per_tok` with a context-aware cost that grows
#    with past_len (mimicking O(L) attention per decode step). Re-check whether
#    turn-2 total_ms <= turn-1 still holds and explain why.
# 3. Implement speculative decoding: a tiny "draft" model proposes k tokens, the
#    big model verifies them in one forward pass; count accepted vs rejected.


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    set_seed(42)
    test_edge_cases()
    run_tests()
    result, sim = demo()
    fig = plot_deployment(result, sim)
    print(f"\n[FIG] saved: {fig}")
    print("\n[DONE] Card 16 — Chat & Deployment (Production Serving): "
          "chat works, KV prefix cache speeds turn-2, SLO canary fires on slow cfg.")


if __name__ == "__main__":
    main()
