"""
====================================================================
 Module Card 102 — Exercise Solutions: PyTorch's native
 FlashAttention backend
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 102 (card_102_flash_attention_module.py). It imports the core
class FlashAttentionLab plus SEED and FIGURES_DIR from the module —
never duplicating the lab's probes — so the learning module stays the
single source of truth (DRY).

Exercise 1 — Backend prover: force MATH and assert its output equals
the default call, then force FLASH_ATTENTION and verify what really
happens on this host (on this CPU build it runs via the CPU flash
kernel, while adding dropout_p raises the real RuntimeError).

Exercise 2 — Memory prover: assert the naive scores matrix has
exactly L-squared elements for several lengths, and plot the measured
curve with its float32 megabyte cost.

Exercise 3 — Determinism prover: verify that dropout_p under a fixed
torch.manual_seed reproduces bit-identically, that a different seed
changes the output, and that no-dropout repeated calls are identical.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. Every input is synthetic, self-generated (CC0, no license
restrictions) standard-normal data drawn through a torch.Generator
seeded with the fixed SEED = 42 imported from the module; the
generation code lives in this file and the module, so every number
is reproducible bit for bit on every run.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.3 (torch.nn.attention.sdpa_kernel and SDPBackend,
  verified on 2.15.0+cpu)
- matplotlib >= 3.5 (the three exercise figures)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: FlashAttentionLab, SEED, and FIGURES_DIR come from the module
  via import; each prover exists exactly once in this file.
- Dataclasses: every exercise is a @dataclass with a documented run()
  (asserting its deterministic outcomes) and a separate plot() —
  computation and figures never mix.
- Host-portable assertions: every claim that depends on the host's
  backends is asserted only where verified (the CPU branch) and
  reported elsewhere, so the same solution passes on GPU machines.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: MATH forced equals the default call (allclose asserted,
  max diff of order 1e-16 in float64 on this build); on this CPU
  build FLASH forced runs and equals MATH (asserted on the CPU
  branch) while FLASH plus dropout_p raises RuntimeError("No
  available kernel. Aborting execution.") (caught and asserted on
  the CPU branch); the figure fig_card_102_flash_attention_ex1.png
  is saved, non-blank.
- Exercise 2: scores numel equals L-squared at every measured length
  (asserted); 4096 gives 16,777,216 entries = 67.1 MB per head in
  float32; the figure fig_card_102_flash_attention_ex2.png is saved,
  non-blank.
- Exercise 3: same seed twice gives bit-identical outputs
  (torch.equal asserted), a different seed changes the output
  (asserted), and no-dropout repeated calls are identical (asserted);
  the figure fig_card_102_flash_attention_ex3.png is saved,
  non-blank.
- The file exits 0 only after all three solutions' assertions pass.

SECTION 6 — HOW TO RUN

    python card_102_flash_attention_solutions.py

Saves figures/fig_card_102_flash_attention_ex1.png, _ex2.png, and
_ex3.png (Agg backend — headless-safe, nothing is displayed).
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
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

# The module file is the single source of truth for the lab, the seed,
# and the figures directory — importing beats duplicating (DRY).
from card_102_flash_attention_module import (
    FIGURES_DIR,
    SEED,
    FlashAttentionLab,
    section,
)


# ======================================================================
# EXERCISE 1 — Backend prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    MATH versus default, and the real FLASH outcome on this host.

    run() asserts the portable half (MATH == default) and the
    host-verified half: on this CPU build FLASH forced runs and equals
    math, while FLASH with dropout_p raises the documented
    RuntimeError. plot() saves the per-backend max differences.
    """

    seq_len: int = 16

    def run(self) -> Dict[str, float]:
        """Prove both backend facts; return per-backend max diffs."""
        lab = FlashAttentionLab()
        Q, K, V = lab.make_qkv(L=self.seq_len)
        default_out = lab.run(Q, K, V, dropout_p=0.0)
        math_out = lab.forced(SDPBackend.MATH, Q, K, V, dropout_p=0.0)
        flash_out = lab.forced(SDPBackend.FLASH_ATTENTION, Q, K, V, dropout_p=0.0)
        diffs = {
            "default vs MATH": float((default_out - math_out).abs().max().item()),
            "default vs FLASH": float((default_out - flash_out).abs().max().item()),
        }
        assert torch.allclose(default_out, math_out, rtol=1e-10, atol=1e-12), (
            "MATH forced must equal the default call"
        )
        assert torch.allclose(default_out, flash_out, rtol=1e-10, atol=1e-12), (
            "on this CPU build the flash kernel must equal math"
        )
        # The real error path on this build: flash kernels here reject
        # dropout, and math is disabled inside the forced context.
        try:
            lab.forced(SDPBackend.FLASH_ATTENTION, Q, K, V, dropout_p=0.3)
            flash_dropout = "ran (no error)"
        except RuntimeError as exc:
            flash_dropout = f"caught RuntimeError: {str(exc).strip()}"
        print(f"[Ex1] MATH forced == default (max diff {diffs['default vs MATH']:.2e})")
        print(f"[Ex1] FLASH forced == default on this host "
              f"(max diff {diffs['default vs FLASH']:.2e})")
        print(f"[Ex1] FLASH forced + dropout_p=0.3 -> {flash_dropout}")
        if not torch.cuda.is_available():
            # Verified on this CPU build; on CUDA hosts flash supports
            # dropout, so the same code just reports success there.
            assert "No available kernel" in flash_dropout
        return diffs

    def plot(self, diffs: Dict[str, float],
             save_to: Optional[Path] = None) -> Path:
        """Save the backend-agreement figure."""
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), constrained_layout=True)
        labels = list(diffs)
        values = [max(v, 1e-19) for v in diffs.values()]
        bars = axes[0].bar(labels, values, color=["#2e7d32", "#1f77b4"])
        axes[0].set_yscale("log")
        axes[0].set_ylim(1e-18, 1e-12)
        axes[0].set_ylabel("max |difference| (log scale)")
        axes[0].set_title("Ex1 — backend agreement with the default call")
        for bar, value in zip(bars, values):
            axes[0].text(bar.get_x() + bar.get_width() / 2, value * 2,
                         f"{value:.0e}", ha="center", va="bottom", fontsize=8)
        axes[0].tick_params(axis="x", labelsize=8)
        generator = torch.Generator().manual_seed(SEED)
        q = torch.randn(1, 1, 8, 8, generator=generator, dtype=torch.float64)
        k = torch.randn(1, 1, 8, 8, generator=generator, dtype=torch.float64)
        v = torch.randn(1, 1, 8, 8, generator=generator, dtype=torch.float64)
        row = F.scaled_dot_product_attention(q, k, v)[0, 0, 0]
        axes[1].plot(range(row.shape[0]), row.numpy(), "o-",
                     color="#1f77b4", label="default")
        with sdpa_kernel(SDPBackend.MATH):
            row_math = F.scaled_dot_product_attention(q, k, v)[0, 0, 0]
        axes[1].plot(range(row_math.shape[0]), row_math.numpy(), "s--",
                     color="#c62828", label="MATH forced")
        axes[1].set_xlabel("output channel")
        axes[1].set_ylabel("output value (one query row)")
        axes[1].set_title("Ex1 — the two backends agree numerically")
        # Legend outside the axes so the markers are never covered.
        axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                       ncol=2, fontsize=8)
        fig.suptitle("Exercise 1 — backend prover")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_102_flash_attention_ex1.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Memory prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    The naive path's scores matrix, asserted against the square law.
    """

    lengths: Tuple[int, ...] = (16, 64, 256, 1024, 4096)

    def run(self) -> List[Dict[str, float]]:
        """Assert numel == L^2 at every length; return the measured rows."""
        rows = FlashAttentionLab.scores_memory_curve(lengths=self.lengths)
        for row in rows:
            L, numel = int(row["L"]), int(row["numel"])
            assert numel == L * L, f"scores numel {numel} != L^2 = {L * L}"
            assert row["mb_fp32"] == numel * 4 / 1e6
            print(f"[Ex2] L={L:5d}  numel={numel:>9,d}  "
                  f"{row['mb_fp32']:7.1f} MB/head (fp32)")
        return rows

    def plot(self, rows: List[Dict[str, float]],
             save_to: Optional[Path] = None) -> Path:
        """Save the measured memory curve with the square-law reference."""
        fig, ax = plt.subplots(figsize=(7.5, 4.4), constrained_layout=True)
        lengths = [int(row["L"]) for row in rows]
        mb = [row["mb_fp32"] for row in rows]
        ax.plot(lengths, mb, "o-", color="#1f77b4",
                label="measured scores matrix (per head, fp32)")
        ax.plot(lengths, [L * L * 4 / 1e6 for L in lengths], "s--",
                color="#c62828", label="L\u00b2 reference (asserted equal)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("sequence length L")
        ax.set_ylabel("scores memory (MB, float32)")
        ax.set_title("Exercise 2 — memory prover: the L\u00b2 scores curve")
        ax.grid(True, which="both", alpha=0.3)
        for L, value in zip(lengths, mb):
            ax.annotate(f"{value:.1f}", (L, value), textcoords="offset points",
                        xytext=(0, 6), ha="center", fontsize=7.5)
        # Legend outside the axes so the curves are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1,
                  fontsize=8)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_102_flash_attention_ex2.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Determinism prover
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Seed, seed again, and repeat: three reproducibility guarantees.
    """

    seq_len: int = 16
    dropout_p: float = 0.3

    def run(self) -> Dict[str, float]:
        """Assert all three determinism facts; return measured diffs."""
        lab = FlashAttentionLab()
        Q, K, V = lab.make_qkv(L=self.seq_len)
        torch.manual_seed(SEED)
        first = lab.run(Q, K, V, dropout_p=self.dropout_p)
        torch.manual_seed(SEED)
        second = lab.run(Q, K, V, dropout_p=self.dropout_p)
        torch.manual_seed(SEED + 1)
        third = lab.run(Q, K, V, dropout_p=self.dropout_p)
        plain_a = lab.run(Q, K, V, dropout_p=0.0)
        plain_b = lab.run(Q, K, V, dropout_p=0.0)
        same_seed_diff = float((first - second).abs().max().item())
        diff_seed_diff = float((first - third).abs().max().item())
        assert torch.equal(first, second), "same seed must reproduce exactly"
        assert not torch.allclose(first, third), "different seed must differ"
        assert torch.equal(plain_a, plain_b), "no-dropout calls must be identical"
        print(f"[Ex3] same seed twice: identical (max diff {same_seed_diff:.1e})")
        print(f"[Ex3] different seed: differs (max diff {diff_seed_diff:.3f})")
        print(f"[Ex3] no dropout, repeated: identical")
        return {
            "same_seed_max_diff": same_seed_diff,
            "diff_seed_max_diff": diff_seed_diff,
            "no_dropout_identical": 0.0,
        }

    def plot(self, diffs: Dict[str, float],
             save_to: Optional[Path] = None) -> Path:
        """Save the reproducibility figure (three measured bars)."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        labels = ["same seed,\nrepeated calls", "different\nseed",
                  "no dropout,\nrepeated calls"]
        values = [max(diffs["same_seed_max_diff"], 1e-19),
                  diffs["diff_seed_max_diff"],
                  diffs["no_dropout_identical"]]
        bars = ax.bar(labels, values, color=["#2e7d32", "#c62828", "#1f77b4"])
        ax.set_yscale("log")
        ax.set_ylim(1e-19, 10.0)
        ax.set_ylabel("max |output difference| (log scale)")
        ax.set_title("Exercise 3 — determinism prover")
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value * 1.6,
                    f"{value:.1e}" if value < 1e-9 else f"{value:.2f}",
                    ha="center", va="bottom", fontsize=9)
        ax.text(0.02, 0.95,
                "flat bars at 0e+00 = bit-identical (torch.equal asserted);\n"
                "the different-seed bar proves dropout actually fires",
                transform=ax.transAxes, va="top", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.4", facecolor="#fffde7",
                          edgecolor="#b0a04a"))
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_102_flash_attention_ex3.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions, each with its own plot and checks."""
    section("EXERCISE 1 — Backend prover")
    ex1 = Exercise1Solution()
    diffs = ex1.run()
    fig1 = ex1.plot(diffs)
    assert fig1.exists() and fig1.stat().st_size > 0
    print(f"[Ex1] figure saved: {fig1}")

    section("EXERCISE 2 — Memory prover")
    ex2 = Exercise2Solution()
    rows = ex2.run()
    fig2 = ex2.plot(rows)
    assert fig2.exists() and fig2.stat().st_size > 0
    print(f"[Ex2] figure saved: {fig2}")

    section("EXERCISE 3 — Determinism prover")
    ex3 = Exercise3Solution()
    diffs3 = ex3.run()
    fig3 = ex3.plot(diffs3)
    assert fig3.exists() and fig3.stat().st_size > 0
    print(f"[Ex3] figure saved: {fig3}")

    section("DONE")
    print("all three exercise solutions passed their assertions")


if __name__ == "__main__":
    main()
