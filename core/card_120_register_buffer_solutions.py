"""
====================================================================
 Module Card 120 — Exercise Solutions: Registering non-trainable
 state with register_buffer
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 120 (card_120_register_buffer_module.py). It imports the core
class BufferRegistrationLab and SEED from the module — never
copy-pasting them — so the learning module stays the single source of
truth (DRY).

Exercise 1 — taxonomy prover: build the demo module and assert the
state contract — every buffer is absent from parameters(), present in
named_buffers(), requires_grad False, and (for persistent ones) a
state_dict key, while every parameter is in parameters() with
requires_grad True.

Exercise 2 — persistence prover: assert the persistence split — the
persistent buffers appear in state_dict(), the non-persistent cache
does not, and named_buffers() still lists all three either way.

Exercise 3 — round-trip prover: mutate the persistent table and the
non-persistent cache, save with torch.save, load into a fresh module,
and assert with torch.equal that the table's mutated value round-trips
while the cache keeps its constructor value.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: fully synthetic, self-generated values
(CC0 — no license restrictions). The demo module's tensors are
deterministic constants (linspace ramp, tril mask, zero cache); the
BatchNorm demo batches come from a torch.Generator seeded with
SEED = 42. No external dataset name, URL, or license is claimed,
because none is used.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10 (validated on 3.12)
- torch >= 2.0 — the card mandates PyTorch (validated on 2.15.0+cpu)
- matplotlib >= 3.5 — the Exercise 3 figure
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the lab, the demo module, and section() come from the module
  via import; the exercises add only what is new.
- Dataclasses: every exercise is a @dataclass, trivially instantiable
  with its own configuration.
- Sets over eyeballs: every taxonomy assertion compares name sets
  built from the module's own walks, not hand-copied lists.
- Determinism first: the round-trip and BN values are seeded constants,
  so every assertion is exact (torch.equal, not tolerance).

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: the demo module reports 2 parameters (20 values) with
  requires_grad True, and 3 buffers (pos_table, mask, cache) with
  requires_grad False, none of them in parameters().
- Exercise 2: the persistent set derived from state_dict keys is
  exactly {pos_table, mask}; the cache is the one buffer name in the
  named_buffers() difference; named_buffers() lists all three.
- Exercise 3: after scaling pos_table by 10 and filling the cache with
  5s, torch.save + load into a fresh module restores pos_table
  bit-identically (torch.equal True) while the cache reads all zeros —
  its constructor value, because the checkpoint never carried it.
  Figure figures/fig_card_120_register_buffer_ex3.png shows both.
- The file exits 0 only after every exercise's assertions pass.

SECTION 6 — HOW TO RUN

    python card_120_register_buffer_solutions.py

Writes figures/fig_card_120_register_buffer_ex3.png (Agg backend —
headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never screen
import matplotlib.pyplot as plt
import torch

# The module file is the single source of truth for the core class, the
# seed, and the section() helper.
from card_120_register_buffer_module import (
    FIGURES_DIR,
    SEED,
    BufferRegistrationLab,
    section,
)


# ======================================================================
# EXERCISE 1 — taxonomy prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """Proves the state contract with set comparisons, not eyeballs."""

    def run(self) -> Dict[str, Set[str]]:
        """Walk parameters and buffers as sets and assert the contract."""
        lab = BufferRegistrationLab()
        module = lab.build_module()
        rows = lab.taxonomy(module)

        param_names = {r["name"] for r in rows if r["kind"] == "parameter"}
        buffer_names = {r["name"] for r in rows if r["kind"].startswith("buffer")}
        assert param_names == {"proj.weight", "proj.bias"}
        assert buffer_names == {"pos_table", "mask", "cache"}

        # Buffers: absent from parameters(), present in named_buffers(),
        # requires_grad False.
        assert buffer_names.isdisjoint(
            {n for n, _ in module.named_parameters()}
        ), "buffers must never appear in parameters()"
        assert buffer_names == {n for n, _ in module.named_buffers()}
        for name, buf in module.named_buffers():
            assert buf.requires_grad is False, (
                f"buffer {name} must not require grad"
            )
        # Parameters: in parameters(), requires_grad True.
        for name, p in module.named_parameters():
            assert p.requires_grad is True, (
                f"parameter {name} must require grad"
            )
        assert param_names == {n for n, _ in module.named_parameters()}

        print(f"[Ex1] parameters {sorted(param_names)} (requires_grad True)")
        print(f"[Ex1] buffers     {sorted(buffer_names)} "
              "(requires_grad False, never in parameters())")
        return {"parameters": param_names, "buffers": buffer_names}


# ======================================================================
# EXERCISE 2 — persistence prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """Proves the persistent split by DERIVING it from state_dict."""

    def run(self) -> Dict[str, Set[str]]:
        """Derive the persistent set from state_dict keys and assert."""
        lab = BufferRegistrationLab()
        module = lab.build_module()
        state_keys = set(module.state_dict().keys())
        buffer_names = {n for n, _ in module.named_buffers()}

        # The derived definition: persistent = buffer names that are
        # state_dict keys (never trust the registration call itself).
        persistent = buffer_names & state_keys
        non_persistent = buffer_names - state_keys

        assert persistent == {"pos_table", "mask"}, "persistent split"
        assert non_persistent == {"cache"}, "the cache must be the excluded one"
        assert len(buffer_names) == 3, "named_buffers still lists all three"
        # The parameters are state_dict keys too — only the cache is absent.
        assert {"proj.weight", "proj.bias"}.issubset(state_keys)

        print(f"[Ex2] state_dict keys: {sorted(state_keys)}")
        print(f"[Ex2] derived persistent buffers: {sorted(persistent)}")
        print(f"[Ex2] derived non-persistent: {sorted(non_persistent)} "
              "(named_buffers still sees it)")
        return {"persistent": persistent, "non_persistent": non_persistent}


# ======================================================================
# EXERCISE 3 — round-trip prover
# ======================================================================

@dataclass
class Exercise3Solution:
    """Proves the round-trip with torch.equal, before printing anything."""

    def run(self) -> Dict[str, object]:
        """Mutate, save, load into a fresh module, assert both behaviors."""
        lab = BufferRegistrationLab()
        module = lab.build_module()
        original_table = module.pos_table.clone()

        module.pos_table.mul_(10.0)   # mutate PERSISTENT state
        module.cache.fill_(5.0)       # mutate TRANSIENT state
        trip = lab.round_trip(module)
        fresh = trip["fresh"]

        # The mutated table round-trips bit for bit.
        assert trip["table_round_trips"], "pos_table must round-trip"
        assert torch.equal(fresh.pos_table, module.pos_table)
        assert not torch.equal(fresh.pos_table, original_table), (
            "the MUTATED value must round-trip, not the constructor value"
        )
        # The cache keeps its constructor value: not carried, not restored.
        assert torch.equal(fresh.cache, torch.zeros_like(fresh.cache)), (
            "the fresh module's cache must keep its constructor zeros"
        )
        assert "cache" not in trip["checkpoint_keys"]

        print(f"[Ex3] checkpoint keys: {trip['checkpoint_keys']}")
        print(f"[Ex3] pos_table x10 round-trips (torch.equal): "
              f"{trip['table_round_trips']}")
        print(f"[Ex3] cache after load: all zeros (constructor value) — "
              "the checkpoint never carried it")
        return {
            "trip": trip,
            "original_table": original_table,
            "mutated_table": module.pos_table.clone(),
        }

    def plot(
        self, run_data: Dict[str, object], save_to: Optional[Path] = None
    ) -> Path:
        """Bar charts: the table round-trips, the cache resets;
        returns the saved path."""
        trip = run_data["trip"]
        fresh = trip["fresh"]
        module_table = run_data["mutated_table"]
        seq_len = fresh.pos_table.shape[0]
        positions = torch.arange(seq_len)

        fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2),
                                 constrained_layout=True)
        axes[0].plot(positions, run_data["original_table"][:, 0].numpy(),
                    color="#90a4ae", marker="o", markersize=4,
                    label="constructor value")
        axes[0].plot(positions, module_table[:, 0].numpy(),
                     color="#ef6c00", marker="s", markersize=4,
                     label="mutated (x10)")
        axes[0].plot(positions, fresh.pos_table[:, 0].numpy(),
                     color="#1565c0", linestyle=":", marker="^",
                     markersize=5, label="fresh module after load")
        axes[0].set_xlabel("sequence position")
        axes[0].set_ylabel("pos_table column 0")
        axes[0].set_title("persistent: the mutated value round-trips")
        axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                       ncol=3, fontsize=7.5)

        cache_before = torch.full((seq_len,), 5.0)
        axes[1].bar(positions - 0.2, cache_before.numpy(), width=0.4,
                    color="#ef6c00", label="mutated cache (5s)")
        axes[1].bar(positions + 0.2, fresh.cache[:, 0].numpy(), width=0.4,
                    color="#1565c0", label="fresh module after load")
        axes[1].set_xlabel("sequence position")
        axes[1].set_ylabel("cache column 0")
        axes[1].set_title("non-persistent: resets to constructor zeros")
        axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                       ncol=2, fontsize=7.5)
        fig.suptitle("Exercise 3 — the state_dict round-trip contract")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_120_register_buffer_ex3.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — taxonomy prover")
    Exercise1Solution().run()

    section("EXERCISE 2 — persistence prover")
    Exercise2Solution().run()

    section("EXERCISE 3 — round-trip prover")
    ex3 = Exercise3Solution()
    run_data = ex3.run()
    fig_path = ex3.plot(run_data)
    print(f"[Ex3] figure saved: {fig_path}")

    section("DONE")
    print("figures/fig_card_120_register_buffer_ex3.png written")


if __name__ == "__main__":
    main()
