"""
Card 01 — Data Preparation, Tokenization & Provenance

Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

ELI5:
You turn raw text into numbers the model can read (tokenization), and you record
where every number came from so later results can be trusted (provenance).
Think of tokenization as chopping text into LEGO bricks the model can stack.
Provenance is the receipt that says which LEGO set each brick came from —
without it, you cannot reproduce a build or prove you had the right to use the
bricks.

Abbreviations expanded:
- BPE   : Byte-Pair Encoding — iteratively merge the most frequent adjacent
          symbol pair to grow a subword vocabulary.
- HDF5  : Hierarchical Data Format v5 — binary, chunked array store used in
          production for packed token shards.
- JSONL : JSON Lines — one JSON object per line; the standard schema for SFT,
          preference, and RL-prompt datasets.
- PII   : Personally Identifiable Information — emails, phone numbers, card
          numbers, etc. that must be scrubbed before training.
- DVC   : Data Version Control — git-like versioning for data artifacts so a
          shard manifest can be pinned and reproduced.

Purpose / Outcome / Input dataset:
Build tokenized datasets for pretraining and structured datasets for every
post-training stage, while capturing provenance, licensing, and contamination
metadata required for production-grade reproducibility. Outcome: tokenized
shards and structured JSONL datasets with attached metadata (source, license,
checksum, dedup ratio, contamination report). Input dataset (per card): raw
text (The Pile) for pretraining; instruction data (Alpaca, Dolly, GSM8K) for
SFT; preference pairs (HH-RLHF, UltraFeedback) for RM / preference
optimization; RL prompts (GSM8K, arithmetic) for PPO/GRPO/RLVR; TinyStories
for the laptop track.

Assumptions:
- Python 3.10+, torch / numpy / matplotlib on CPU. No network, no model
  downloads, no large data. Everything is SYNTHETIC and toy-sized so the whole
  module runs in well under 60 s on a laptop CPU.
- The BPE tokenizer is trained on a tiny synthetic corpus with a fixed seed;
  production uses tiktoken / SentencePiece on billions of tokens.
- We pack fixed-length sequences into numpy `.npz` "shards" instead of real
  HDF5 to keep dependencies minimal. The packing logic is identical to a real
  pretraining shard builder; production swaps `.npz` for `h5py` and streams
  chunks. The function is named `tokenize_to_npz_shards` to make this swap
  explicit and is documented inline.

Source datasets (referenced by the card; we do NOT download them):
- The Pile        : ~825 GB pretraining text mix; uncopyrighted subset on HF; mixed per-doc license.
- TinyStories     : synthetic children's stories, small vocab (arXiv 2305.07759); laptop track.
- Alpaca / Dolly  : instruction JSONL (52k / 15k); fields instruction, input, output.
- HH-RLHF         : Anthropic preference pairs; fields prompt, chosen, rejected.
- GSM8K           : grade-school math, 8.5k train; SFT + RL prompts + held-out contamination probe.
The code below uses a small SYNTHETIC corpus generated with a fixed seed
(`build_synthetic_corpus`) so runs are deterministic and fit in memory.

Expected outcomes:
- BPE round-trip is lossless: decode(encode(s)) == s for any str s.
- More merges => fewer tokens per char: compression ratio (chars/token) rises and
  token fertility (tokens/char) falls, monotonically on the training set.
- PII scrub rewrites emails / phone-like / card-like patterns to placeholders and reports counts.
- Exact dedup removes injected exact duplicates; near-dup (Jaccard on k-shingles
  >= threshold) removes paraphrase-grade dups.
- Provenance carries a 64-char SHA-256 checksum, source, license, dedup ratio, contamination flag.
- A contamination gate flags any held-out benchmark doc near-duplicated in the training set.

Required packages: torch numpy matplotlib (and the Python standard library).
"""
from __future__ import annotations

import os
import re
import json
import random
import hashlib
from dataclasses import dataclass, field, asdict
from typing import Any, Iterable, Sequence

import numpy as np

# torch is required by the shared SPEC. This card has no neural model, but we
# import torch so set_seed() is consistent with the rest of the pipeline.
import torch

import matplotlib
matplotlib.use("Agg")  # headless backend so the script runs without a display
import matplotlib.pyplot as plt


SEED = 42


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def set_seed(seed: int = SEED) -> None:
    """Seed Python's `random`, NumPy and (CPU) torch for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)  # tiny CPU run; no perf cost


# ---------------------------------------------------------------------------
# Dataclasses (every stateful concept)
# ---------------------------------------------------------------------------
@dataclass
class BPEConfig:
    """Hyperparameters for the toy byte-level BPE tokenizer.

    `num_merges` is the number of merge rules learned during `train`. The
    resulting vocab size is `256 + len(special_tokens) + num_merges`; the
    card's "Vocabulary size" hyperparameter is this resulting number, exposed
    as `BPETokenizer.vocab_size`.
    """
    num_merges: int = 64
    special_tokens: tuple[str, ...] = ("<pad>", "<bos>", "<eos>", "<unk>")


@dataclass
class Provenance:
    """Where a dataset came from and how it has been processed.

    Mirrors the card's outcome: "metadata (source, license, checksum, dedup
    ratio, contamination report)". `checksum` is a SHA-256 hex digest of the
    raw bytes the record describes.
    """
    source: str
    license: str
    checksum: str
    dedup_ratio: float
    contamination_flag: bool
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class InstructionSample:
    """Alpaca/Dolly-style instruction record (SFT schema)."""
    instruction: str
    input: str = ""
    output: str = ""


@dataclass
class PreferenceSample:
    """HH-RLHF/UltraFeedback-style preference pair (RM / DPO schema)."""
    prompt: str
    chosen: str
    rejected: str


@dataclass
class ShardManifest:
    """Manifest describing one packed shard (one row in a shard index)."""
    path: str
    num_sequences: int
    seq_len: int
    checksum: str
    provenance: Provenance


# ---------------------------------------------------------------------------
# Synthetic corpus (fixed seed)
# ---------------------------------------------------------------------------
def build_synthetic_corpus(n_docs: int = 200, seed: int = SEED) -> list[str]:
    """Deterministic tiny English corpus (~a few thousand tokens).

    Each doc is a pseudo-sentence of words drawn from a small vocabulary, so
    BPE has clear high-frequency adjacent pairs to discover. Small enough to
    fit in memory and train BPE on instantly.
    """
    rng = random.Random(seed)
    words = ["the", "queen", "loved", "apples", "and", "ran", "fast",
             "small", "big", "dragon", "flew", "over", "hills", "moon",
             "stars", "shone", "bright", "she", "smiled"]
    docs: list[str] = []
    for _ in range(n_docs):
        n = rng.randint(8, 24)
        docs.append(" ".join(rng.choice(words) for _ in range(n)) + ".")
    return docs


# ---------------------------------------------------------------------------
# Byte-level BPE tokenizer (pure Python + numpy)
# ---------------------------------------------------------------------------
class BPETokenizer:
    """Toy byte-level Byte-Pair Encoding tokenizer.

    Train: text -> UTF-8 bytes (base vocab ids 0..255) -> repeatedly merge the
    most frequent adjacent id pair into a new id, recording the rule. Encode
    applies the learned merges in id (learn) order. Decode concatenates the
    bytes of each id and UTF-8-decodes. Round-trip is lossless for any str.

    Production note: real pipelines use tiktoken / SentencePiece trained on
    billions of tokens with regex pre-tokenization and caching; this toy
    version omits those for clarity.
    """

    def __init__(self, cfg: BPEConfig | None = None) -> None:
        self.cfg = cfg or BPEConfig()
        # id -> bytes; base vocab is the 256 single bytes
        self.id2bytes: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.merges: dict[tuple[int, int], int] = {}     # (a, b) -> new_id
        self.id2special: dict[int, str] = {}
        self.special2id: dict[str, int] = {}
        self._next_id = 256
        for tok in self.cfg.special_tokens:
            self.special2id[tok] = self._next_id
            self.id2special[self._next_id] = tok
            self._next_id += 1

    # -- training -------------------------------------------------------
    def train(self, corpus: Sequence[str]) -> None:
        """Learn up to `num_merges` merge rules from `corpus`."""
        if not isinstance(corpus, (list, tuple)):
            raise TypeError("corpus must be a sequence of str")
        seqs: list[list[int]] = []
        for doc in corpus:
            if not isinstance(doc, str):
                raise TypeError("corpus elements must be str")
            seqs.append(list(doc.encode("utf-8")))
        for _ in range(self.cfg.num_merges):
            pair_counts: dict[tuple[int, int], int] = {}
            for seq in seqs:
                for a, b in zip(seq, seq[1:]):
                    pair_counts[(a, b)] = pair_counts.get((a, b), 0) + 1
            if not pair_counts:
                break
            # Deterministic tie-break: highest count wins; on ties, the
            # lexicographically smallest pair wins (so re-runs are identical).
            best_pair = max(pair_counts,
                            key=lambda p: (pair_counts[p], -p[0], -p[1]))
            new_id = self._next_id
            self.merges[best_pair] = new_id
            self.id2bytes[new_id] = (self.id2bytes[best_pair[0]]
                                     + self.id2bytes[best_pair[1]])
            self._next_id += 1
            seqs = [self._apply_merge(seq, best_pair, new_id) for seq in seqs]

    @staticmethod
    def _apply_merge(seq: list[int], pair: tuple[int, int],
                     new_id: int) -> list[int]:
        """Replace every non-overlapping occurrence of `pair` with `new_id`."""
        out: list[int] = []
        i = 0
        n = len(seq)
        while i < n:
            if i + 1 < n and seq[i] == pair[0] and seq[i + 1] == pair[1]:
                out.append(new_id)
                i += 2
            else:
                out.append(seq[i])
                i += 1
        return out

    # -- encode / decode -----------------------------------------------
    def encode(self, text: str) -> list[int]:
        """Encode a string to a list of token ids.

        Merges are applied in id (learn) order, which is equivalent to the
        canonical "lowest-rank pair present" loop because a merge rule for a
        pair (a, b) can only have been learned after a and b both exist.
        """
        if not isinstance(text, str):
            raise TypeError("text must be str")
        seq = list(text.encode("utf-8"))
        for pair, new_id in sorted(self.merges.items(), key=lambda kv: kv[1]):
            seq = self._apply_merge(seq, pair, new_id)
        return seq

    def decode(self, ids: Sequence[int]) -> str:
        """Decode token ids back to the original string (lossless inverse)."""
        parts: list[bytes] = []
        for i in ids:
            if i in self.id2special:
                parts.append(self.id2special[i].encode("utf-8"))
            elif i in self.id2bytes:
                parts.append(self.id2bytes[i])
            else:
                raise ValueError(f"unknown token id {i}")
        return b"".join(parts).decode("utf-8", errors="replace")

    @property
    def vocab_size(self) -> int:
        """Current vocabulary size (base + specials + merges)."""
        return self._next_id

    def fertility(self, text: str) -> float:
        """Tokens per character (lower means better compression)."""
        if not text:
            return 0.0
        return len(self.encode(text)) / len(text)


# ---------------------------------------------------------------------------
# PII scrubbing (regex)
# ---------------------------------------------------------------------------
# Order matters: run the MORE specific patterns first so the greedy PHONE
# class (which allows whitespace) does not eat a card number's digit groups.
PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")),
    # Card-like: 13..16 digits optionally separated by spaces or dashes.
    ("CARD", re.compile(r"\b(?:\d[ -]?){13,16}\b")),
    # Phone-like: a leading + or digit, then 8+ digits/separators, ending in a
    # digit. Catches 123-456-7890, +1 234 567 8900 (no parentheses, by design).
    ("PHONE", re.compile(r"(?:\+?\d[\d\s\-.]{8,}\d)")),
]


def scrub_pii(text: str) -> tuple[str, dict[str, int]]:
    """Replace emails/phones/cards with placeholders; return replacement counts."""
    if not isinstance(text, str):
        raise TypeError("text must be str")
    counts: dict[str, int] = {}
    out = text
    for name, pat in PII_PATTERNS:
        out, n = pat.subn(f"<{name}>", out)
        counts[name] = n
    return out, counts


# ---------------------------------------------------------------------------
# Dedup: exact + near-dup (k-shingle / Jaccard)
# ---------------------------------------------------------------------------
def _shingles(text: str, k: int = 4) -> set[str]:
    """Word-level k-shingles of `text` (falls back to words if too short)."""
    tokens = text.split()
    if len(tokens) < k:
        return set(tokens) or {text}
    return {" ".join(tokens[i:i + k]) for i in range(len(tokens) - k + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    """Jaccard similarity of two shingle sets; 1.0 if both empty."""
    if not a and not b:
        return 1.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def dedup_exact(texts: Sequence[str]) -> list[str]:
    """Drop exact duplicate strings, preserving first-seen order."""
    seen: set[str] = set()
    out: list[str] = []
    for t in texts:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def dedup_near(texts: Sequence[str], threshold: float = 0.9,
               k: int = 4) -> list[str]:
    """Greedy near-dup removal: keep a doc only if its max Jaccard similarity
    to any already-kept doc is < `threshold`. O(n^2) — fine for toy sizes."""
    kept: list[str] = []
    kept_shingles: list[set[str]] = []
    for t in texts:
        s = _shingles(t, k)
        if not any(jaccard(s, ks) >= threshold for ks in kept_shingles):
            kept.append(t)
            kept_shingles.append(s)
    return kept


# ---------------------------------------------------------------------------
# Checksum helpers (hashlib)
# ---------------------------------------------------------------------------
def sha256_bytes(data: bytes) -> str:
    """SHA-256 hex digest of a bytes blob."""
    return hashlib.sha256(data).hexdigest()


def sha256_of_file(path: str) -> str:
    """SHA-256 hex digest of a file (streamed in 8 KiB chunks)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Packing into fixed-length shards (.npz; production uses HDF5)
# ---------------------------------------------------------------------------
def tokenize_to_npz_shards(
    texts: Sequence[str],
    tokenizer: BPETokenizer,
    seq_len: int = 64,
    out_dir: str = "shards",
    shard_size: int = 256,
) -> list[ShardManifest]:
    """Tokenize `texts`, pack into fixed-length `seq_len` sequences, write
    `.npz` shards, and return a manifest per shard.

    NOTE: this emulates the production `tokenize_to_hdf5_shards` step. Real
    pipelines use `h5py` / HDF5 for chunked, streamed reads and on-the-fly
    loading; here we use numpy `.npz` to keep dependencies to torch/numpy/
    matplotlib + stdlib. The packing logic (concatenate all token ids, cut
    into contiguous `seq_len` blocks, drop the partial tail) is identical to
    a real pretraining shard builder and avoids wasted padding compute.
    """
    if not isinstance(tokenizer, BPETokenizer):
        raise TypeError("tokenizer must be a BPETokenizer instance")
    if seq_len <= 0:
        raise ValueError("seq_len must be positive")
    os.makedirs(out_dir, exist_ok=True)
    ids: list[int] = []
    for t in texts:
        ids.extend(tokenizer.encode(t))
    n_full = len(ids) // seq_len
    usable = n_full * seq_len
    arr = np.array(ids[:usable], dtype=np.int32).reshape(n_full, seq_len)
    manifests: list[ShardManifest] = []
    n_shards = max(1, (n_full + shard_size - 1) // shard_size)
    for si in range(n_shards):
        chunk = arr[si * shard_size:(si + 1) * shard_size]
        if chunk.shape[0] == 0:
            continue
        path = os.path.join(out_dir, f"shard_{si:04d}.npz")
        np.savez(path, ids=chunk)
        checksum = sha256_of_file(path)
        manifests.append(ShardManifest(
            path=path,
            num_sequences=int(chunk.shape[0]),
            seq_len=seq_len,
            checksum=checksum,
            provenance=Provenance(
                source="synthetic/tinystories-like",
                license="MIT",
                checksum=checksum,
                dedup_ratio=0.0,
                contamination_flag=False,
            ),
        ))
    return manifests


def load_npz_shard(path: str) -> np.ndarray:
    """Load a shard written by `tokenize_to_npz_shards` -> (N, seq_len) int32."""
    with np.load(path) as f:
        return np.array(f["ids"])


# ---------------------------------------------------------------------------
# JSONL writer / reader (instruction & preference schemas; stdlib json)
# ---------------------------------------------------------------------------
def write_jsonl(records: Iterable[Any], path: str) -> None:
    """Write dataclass records as one JSON object per line (UTF-8)."""
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            obj = asdict(rec) if hasattr(rec, "__dataclass_fields__") else rec
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def read_jsonl(path: str) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of dicts (skips blank lines)."""
    out: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def contamination_check(texts: Sequence[str], held_out: Sequence[str],
                        k: int = 8, threshold: float = 0.9) -> bool:
    """Return True if any held-out benchmark doc appears near-duplicated
    (Jaccard >= threshold) in `texts`. Toy version of a benchmark-
    contamination gate run before SFT / eval."""
    held = [_shingles(t, k) for t in held_out]
    for t in texts:
        s = _shingles(t, k)
        if any(jaccard(s, hs) >= threshold for hs in held):
            return True
    return False


# ---------------------------------------------------------------------------
# Input validation & edge cases
# ---------------------------------------------------------------------------
def test_edge_cases() -> None:
    """Exercise empty input, wrong types, unknown ids, unicode, mixed
    tokenizers, and bad params. Each expected failure is wrapped in
    try/except and asserted."""
    tok = BPETokenizer(BPEConfig(num_merges=16))
    tok.train(build_synthetic_corpus(50))

    # 1) empty text round-trips to empty
    assert tok.encode("") == [], "empty encode"
    assert tok.decode([]) == "", "empty decode"

    # 2) wrong type on encode -> TypeError
    try:
        tok.encode(123)  # type: ignore[arg-type]
        raise AssertionError("expected TypeError for non-str encode")
    except TypeError:
        pass

    # 3) decode of unknown id -> ValueError
    try:
        tok.decode([10 ** 9])
        raise AssertionError("expected ValueError for unknown id")
    except ValueError:
        pass

    # 4) PII scrub on empty -> empty string, zero counts
    clean, counts = scrub_pii("")
    assert clean == "" and sum(counts.values()) == 0

    # 5) wrong type to scrub_pii -> TypeError
    try:
        scrub_pii(None)  # type: ignore[arg-type]
        raise AssertionError("expected TypeError for non-str scrub_pii")
    except TypeError:
        pass

    # 6) dedup on empty list -> []
    assert dedup_exact([]) == []
    assert dedup_near([]) == []

    # 7) unicode (emoji + accented) round-trips losslessly
    weird = "hello 🐍 world café — naïve"
    assert tok.decode(tok.encode(weird)) == weird, "unicode round-trip"

    # 8) packing with seq_len <= 0 -> ValueError
    try:
        tokenize_to_npz_shards(["a b c"], tok, seq_len=0)
        raise AssertionError("expected ValueError for seq_len<=0")
    except ValueError:
        pass

    # 9) packing with a non-BPETokenizer -> TypeError
    try:
        tokenize_to_npz_shards(["a b c"], "not-a-tokenizer")  # type: ignore
        raise AssertionError("expected TypeError for wrong tokenizer type")
    except TypeError:
        pass

    # 10) mixed tokenizers: different merge counts give different vocab sizes,
    #     so the same token id means different things under each tokenizer —
    #     the classic "mixing tokenizers breaks token IDs" pitfall from the
    #     card. (Both are trained on the same seeded corpus, so tok2's 8 merges
    #     are exactly the first 8 of tok's 16; tok.vocab_size is strictly larger.)
    tok2 = BPETokenizer(BPEConfig(num_merges=8))
    tok2.train(build_synthetic_corpus(50))
    assert tok.vocab_size > tok2.vocab_size, \
        "different merge counts must give different vocab sizes"
    print("    edge cases: ok")


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------
def plot_tokenization(merges_grid: list[int], ratios: list[float],
                      fertilities: list[float], out_path: str) -> None:
    """Save compression-ratio and token-fertility vs number of merges."""
    fig, ax1 = plt.subplots(figsize=(7, 4.2))
    ax1.plot(merges_grid, ratios, "o-", color="tab:blue",
             label="compression ratio (chars/token)")
    ax1.set_xlabel("number of BPE merges")
    ax1.set_ylabel("compression ratio  (chars / token)", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(merges_grid, fertilities, "s--", color="tab:orange",
             label="token fertility (tokens/char)")
    ax2.set_ylabel("token fertility  (tokens / char)", color="tab:orange")
    ax2.tick_params(axis="y", labelcolor="tab:orange")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="center right", fontsize=8)
    plt.title("Card 01 — BPE compression vs merges\n"
              "(synthetic TinyStories-like corpus, fixed seed)")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def run_tests() -> None:
    """Asserts on round-trip, compression, vocab growth, PII, dedup, JSONL,
    provenance checksum, and edge cases. Prints '[PASS] <check>' per check."""
    set_seed()
    corpus = build_synthetic_corpus(120)
    tok = BPETokenizer(BPEConfig(num_merges=48))
    tok.train(corpus)

    s = "the queen loved apples and the dragon flew over hills."
    enc = tok.encode(s)
    assert tok.decode(enc) == s, "round-trip failed"
    print(f"[PASS] BPE round-trip ({len(enc)} tokens for {len(s)} chars)")

    assert len(enc) < len(s.encode("utf-8")), "compression failed"
    print(f"[PASS] compression: {len(enc)} < {len(s.encode('utf-8'))} bytes")

    expected_vocab = 256 + len(tok.cfg.special_tokens) + len(tok.merges)
    assert tok.vocab_size == expected_vocab, "vocab size mismatch"
    print(f"[PASS] vocab_size = {tok.vocab_size}")

    pii = "contact alice@example.com or 555-123-4567 or 4111 1111 1111 1111"
    clean, counts = scrub_pii(pii)
    assert counts["EMAIL"] >= 1 and counts["PHONE"] >= 1 and counts["CARD"] >= 1
    assert "@" not in clean and "alice@example.com" not in clean
    print(f"[PASS] PII scrub: {counts}")

    dup = corpus + corpus[:20]                  # inject 20 exact dups
    after_exact = dedup_exact(dup)
    assert len(after_exact) == len(corpus), "exact dedup failed"
    pair = ["the queen loved apples.", "the queen loved apples and ran."]
    kept_near = dedup_near(pair + pair, threshold=0.7, k=2)
    assert len(kept_near) <= 2, "near-dedup failed"
    print(f"[PASS] dedup: exact {len(dup)}->{len(after_exact)}, "
          f"near {2 * len(pair)}->{len(kept_near)}")

    instr = [InstructionSample("Summarize", input="x", output="y")]
    write_jsonl(instr, "/tmp/_card01_test_instr.jsonl")
    back = read_jsonl("/tmp/_card01_test_instr.jsonl")
    assert back[0]["instruction"] == "Summarize", "JSONL round-trip failed"
    print("[PASS] JSONL instruction round-trip")

    prov = Provenance("synthetic", "MIT", sha256_bytes(b"hello"), 0.5, False)
    assert len(prov.checksum) == 64 and all(c in "0123456789abcdef"
                                            for c in prov.checksum)
    print(f"[PASS] provenance checksum len={len(prov.checksum)}")

    # contamination gate fires when a held-out doc is present
    leak = "the queen loved apples and ran fast over hills."
    assert contamination_check([leak], [leak]) is True, "contam missed"
    assert contamination_check(["totally unrelated text here now"],
                               [leak]) is False, "contam false positive"
    print("[PASS] contamination gate true-positive and true-negative")

    test_edge_cases()
    print("[PASS] edge cases")


# ---------------------------------------------------------------------------
# Happy-path demo
# ---------------------------------------------------------------------------
def demo() -> dict[str, Any]:
    """End-to-end: build corpus -> train BPE -> scrub PII -> dedup -> pack
    shards -> write JSONL -> contamination gate -> provenance -> compression
    curve. Prints narrated steps and returns the key results."""
    print("\n=== Card 01 demo ===")
    corpus = build_synthetic_corpus(200)
    print(f"[1] synthetic corpus: {len(corpus)} docs, "
          f"{sum(len(d) for d in corpus)} chars")

    # Inject a deliberate leak from the (toy) held-out benchmark to show the
    # contamination gate actually fires later, plus 20 exact duplicates so the
    # dedup step has something to remove (a clean corpus would show ratio 0).
    leaked = "the queen loved apples and the dragon flew over hills."
    held_out = [leaked]
    corpus_with_leak = corpus + corpus[:20] + [leaked]

    # PII scrub on a dirty doc
    dirty = "email support@acme.io or call 555-010-1234; card 4111 1111 1111 1111"
    clean, counts = scrub_pii(dirty)
    print(f"[2] PII scrub: {counts}  ->  '{clean}'")

    # Dedup (exact then near)
    exact = dedup_exact(corpus_with_leak)
    near = dedup_near(exact, threshold=0.95, k=4)
    dedup_ratio = 1.0 - len(near) / len(corpus_with_leak)
    print(f"[3] dedup: {len(corpus_with_leak)} -> {len(exact)} exact -> "
          f"{len(near)} near (dedup_ratio={dedup_ratio:.3f})")

    # Train BPE on the deduped corpus (leak still inside — realistic)
    tok = BPETokenizer(BPEConfig(num_merges=64))
    tok.train(near)
    sample = "the queen loved apples and ran fast over hills."
    enc = tok.encode(sample)
    assert tok.decode(enc) == sample
    print(f"[4] BPE: vocab={tok.vocab_size}, '{sample}' -> {len(enc)} tokens "
          f"(fertility={tok.fertility(sample):.3f})")

    # Contamination gate against the held-out benchmark
    contam = contamination_check(near, held_out)
    print(f"[5] contamination check vs held-out: "
          f"{'LEAK DETECTED' if contam else 'clean'}")

    # Pack fixed-length shards (.npz standing in for HDF5)
    shard_dir = "/tmp/_card01_shards"
    manifests = tokenize_to_npz_shards(near, tok, seq_len=32,
                                       out_dir=shard_dir, shard_size=128)
    total_seqs = sum(m.num_sequences for m in manifests)
    print(f"[6] shards: {len(manifests)} .npz files, {total_seqs} packed "
          f"sequences (seq_len=32)  [production uses HDF5]")

    # JSONL schemas (instruction + preference)
    write_jsonl([
        InstructionSample("Translate to French", input="hello", output="bonjour"),
        InstructionSample("Add two numbers", input="2+2", output="4"),
    ], "/tmp/_card01_demo_instr.jsonl")
    write_jsonl([
        PreferenceSample(prompt="Is sushi healthy?",
                         chosen="Sushi can be healthy in moderation.",
                         rejected="Sushi is always bad for you."),
    ], "/tmp/_card01_demo_pref.jsonl")
    instr_back = read_jsonl("/tmp/_card01_demo_instr.jsonl")
    pref_back = read_jsonl("/tmp/_card01_demo_pref.jsonl")
    print(f"[7] JSONL: {len(instr_back)} instruction + "
          f"{len(pref_back)} preference records written and read back")

    # Provenance record
    prov = Provenance(
        source="synthetic/tinystories-like",
        license="MIT",
        checksum=sha256_bytes("\n".join(near).encode("utf-8")),
        dedup_ratio=dedup_ratio,
        contamination_flag=contam,
        extra={"num_shards": len(manifests), "total_seqs": total_seqs,
               "vocab_size": tok.vocab_size},
    )
    print(f"[8] provenance: source={prov.source} license={prov.license} "
          f"checksum={prov.checksum[:12]}... dedup_ratio={prov.dedup_ratio:.3f} "
          f"contamination={prov.contamination_flag}")

    # Compression curve vs merges (drives the figure)
    merges_grid = [0, 8, 16, 32, 64, 96, 128]
    ratios: list[float] = []
    fertilities: list[float] = []
    bench = " ".join(corpus[:40])
    for nm in merges_grid:
        t = BPETokenizer(BPEConfig(num_merges=nm))
        t.train(near)
        ids = t.encode(bench)
        ratios.append(len(bench) / max(1, len(ids)))
        fertilities.append(len(ids) / max(1, len(bench)))
    print(f"[9] compression curve (chars/token): "
          + ", ".join(f"{m}={r:.2f}" for m, r in zip(merges_grid, ratios)))

    return {"vocab_size": tok.vocab_size, "dedup_ratio": dedup_ratio,
            "num_shards": len(manifests), "total_seqs": total_seqs,
            "contamination": contam, "merges_grid": merges_grid,
            "ratios": ratios, "fertilities": fertilities, "provenance": prov}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    set_seed()
    run_tests()
    result = demo()

    here = os.path.dirname(os.path.abspath(__file__))
    fig_path = os.path.join(here, "figures", "card_01_tokenization.png")
    plot_tokenization(result["merges_grid"], result["ratios"],
                      result["fertilities"], fig_path)
    print(f"\nfigure saved: {fig_path}")

    print("\n=== Card 01 summary ===")
    print(f"vocab_size={result['vocab_size']} "
          f"dedup_ratio={result['dedup_ratio']:.3f} "
          f"shards={result['num_shards']} "
          f"contamination={result['contamination']}")
    print("Card 01 done.")


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# Exercises (hints only — implement these to deepen your understanding)
# ---------------------------------------------------------------------------
# 1) Pre-tokenization: real BPE splits text on a regex (e.g. \p{L}+|\d+|\s+) so
#    merges never cross word/whitespace boundaries. Add a `pretokenize` step to
#    `train` and `encode`, and measure how it changes fertility vs the current
#    byte-only version.
# 2) MinHash dedup: replace the O(n^2) near-dup with MinHash signatures (hash
#    each k-shingle, keep the m smallest per doc) and banding to find candidate
#    pairs in roughly O(n). Compare removed-pair counts to the brute Jaccard.
# 3) Production HDF5 path: implement `tokenize_to_hdf5_shards` using h5py with
#    the SAME ShardManifest interface, streaming chunks of `seq_len` rows
#    without loading the whole shard into RAM. Add a round-trip test that reads
#    a shard back and decodes its ids to text.
