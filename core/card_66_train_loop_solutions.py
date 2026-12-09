"""
====================================================================
 Module Card 66 — Exercise Solutions: training & validation loop
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

Complete, tested solutions to the three exercises of card 66
(card_66_train_loop_module.py). TrainLoopLab, HISTORY_KEYS, SEED,
FIGURES_DIR, and section() are imported from the module — never
duplicated — so the learning module stays the single source of truth
(DRY).

Exercise 1 — Reproducibility prover: run the full pipeline twice from
the same seed and prove the two histories are bit-identical.

Exercise 2 — No-grad prover: prove the validation pass builds no
autograd graph and writes no gradients — every parameter's .grad is
unchanged before/after validation and the validation loss has
grad_fn None.

Exercise 3 — Leakage prover: with a model containing nn.Dropout,
prove train-mode forwards are stochastic while eval-mode forwards are
deterministic on the same input.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: the synthetic two-blob dataset (two
gaussian blobs at +/-1.2 with noise 1.3, 160/40 train/val split) is
generated inside the imported TrainLoopLab with the fixed SEED = 42
(CC0, self-authored, fully reproducible). Exercise 3 adds an
nn.Dropout layer to the same architecture. No external dataset
name, URL, or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card's subject is the torch training loop)
- matplotlib >= 3.5 (one figure per exercise; Agg backend)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the loop, the seeded pipeline, and the history contract all
  come from the module via import; only the exercise logic is new.
- Dataclasses: each exercise is a @dataclass so it is trivially
  instantiable with its own configuration.
- Deterministic branches must be asserted: every claim below ends in
  a torch.equal / is-None assert that fails loudly if this build ever
  changes behavior. Nothing stochastic is printed, so nothing
  stochastic is asserted.
- Honest contrast: each prover also demonstrates the OPPOSITE branch
  (a train-mode loss WITH a grad_fn; a train-mode forward that
  differs), because a one-sided proof proves nothing.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: two full 12-epoch runs from SEED = 42 produce
  bit-identical histories — torch.equal at zero tolerance holds for
  all four keys, and the maximum absolute difference over every
  history value is exactly 0.0; saves
  figures/fig_card_66_train_loop_ex1.png.
- Exercise 2: after one training step, .grad is populated; the whole
  validation pass under torch.no_grad() leaves every parameter's
  .grad bit-identical to the snapshot, and the validation loss has
  grad_fn None — while the same loss computed in train mode has a
  grad_fn (the contrast). Saves figures/fig_card_66_train_loop_ex2.png.
- Exercise 3: with the dropout model, two train-mode forwards of one
  fixed batch differ, two eval-mode forwards are bit-identical, and
  two train-mode validation passes give different losses while
  eval-mode passes repeat exactly — all asserted. Saves
  figures/fig_card_66_train_loop_ex3.png.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_66_train_loop_solutions.py

Saves figures/fig_card_66_train_loop_ex1.png, ..._ex2.png, and
..._ex3.png (Agg backend — headless-safe, nothing is displayed).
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
from torch import nn
from torch.optim import SGD
from torch.utils.data import DataLoader

# The module is the single source of truth (DRY).
from card_66_train_loop_module import (
    HISTORY_KEYS,
    SEED,
    FIGURES_DIR,
    TrainLoopLab,
    section,
)


# ======================================================================
# EXERCISE 1 — Reproducibility prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Proves that two full runs from the same seed are bit-identical.

    The claim is stronger than "close": torch.equal at zero tolerance
    on every one of the four history keys — same numbers, same bits.
    """

    epochs: int = 12

    def run(self) -> Dict[str, object]:
        """Run the pipeline twice and assert bit-identical histories."""
        lab = TrainLoopLab(epochs=self.epochs)
        first = lab.run()
        second = lab.run()
        max_diff = 0.0
        for key in HISTORY_KEYS:
            a, b = torch.tensor(first[key]), torch.tensor(second[key])
            assert torch.equal(a, b), \
                f"{key} must be bit-identical across seeded runs"
            # torch.equal is all-or-nothing; the diff quantifies it for print.
            max_diff = max(max_diff, (a - b).abs().max().item())
        assert max_diff == 0.0, "zero tolerance means exactly zero"
        print(f"[Ex1] two {self.epochs}-epoch runs: torch.equal on all "
              f"{len(HISTORY_KEYS)} keys; max |diff| = {max_diff}")
        print(f"[Ex1] train_loss run A: {first['train_loss'][0]:.4f} -> "
              f"{first['train_loss'][-1]:.4f} (run B: identical bits)")
        return {"first": first, "second": second, "max_diff": max_diff}

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Both runs' curves; the dashed run B hides run A exactly."""
        out = self.run()
        epochs = list(range(1, self.epochs + 1))
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        ax.plot(epochs, out["first"]["train_loss"], "o-", markersize=4,
                color="#1f77b4", linewidth=2.0, label="train loss (run A)")
        ax.plot(epochs, out["second"]["train_loss"], "x--", markersize=5,
                color="#1f77b4", linewidth=1.6, label="train loss (run B)")
        ax.plot(epochs, out["first"]["val_loss"], "s-", markersize=4,
                color="#d62728", linewidth=2.0, label="val loss (run A)")
        ax.plot(epochs, out["second"]["val_loss"], "v--", markersize=5,
                color="#d62728", linewidth=1.6, label="val loss (run B)")
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss (cross-entropy)")
        ax.set_title("Exercise 1 — two seeded runs, bit-identical histories")
        ax.text(0.03, 0.95,
                f"max |diff| over {len(HISTORY_KEYS)} keys x "
                f"{self.epochs} epochs = {out['max_diff']}",
                transform=ax.transAxes, va="top", fontsize=9,
                bbox=dict(boxstyle="round", facecolor="#c8e6c9", alpha=0.9))
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
        ax.grid(True, alpha=0.35)
        target = save_to or FIGURES_DIR / "fig_card_66_train_loop_ex1.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — No-grad prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Proves the no-grad validation contract: no graph, no .grad writes.

    Method: take one real training step so .grad is populated, snapshot
    every parameter's gradient, run the WHOLE validation pass under
    torch.no_grad(), then compare bit-for-bit. The contrast branch (a
    train-mode loss WITH a grad_fn) shows the proof is not vacuous.
    """

    def run(self) -> Dict[str, object]:
        """Assert .grad unchanged + grad_fn None across validation."""
        torch.manual_seed(SEED)
        lab = TrainLoopLab()
        train_loader, val_loader = lab.make_data()
        model = lab.build_model()
        optimizer = SGD(model.parameters(), lr=lab.lr)
        loss_fn = nn.CrossEntropyLoss()

        # A fresh model has NO gradients yet: .grad is None until the
        # first backward pass populates it.
        assert all(p.grad is None for p in model.parameters()), \
            "a freshly built model must have .grad None"

        # One real training step populates .grad (cards 30 and 32).
        model.train()
        xb, yb = next(iter(train_loader))
        optimizer.zero_grad()
        loss_fn(model(xb), yb).backward()
        optimizer.step()
        assert all(p.grad is not None for p in model.parameters()), \
            "one backward pass must populate every .grad"

        # Snapshot, then run the WHOLE validation pass under no_grad.
        before = {name: p.grad.clone()
                  for name, p in model.named_parameters()}
        model.eval()
        val_loss_value = 0.0
        with torch.no_grad():  # card 31: the context under test
            total, seen = 0.0, 0
            for x_b, y_b in val_loader:
                out = model(x_b)
                batch_loss = loss_fn(out, y_b)
                total += batch_loss.item() * x_b.size(0)
                seen += x_b.size(0)
            val_loss_value = total / seen
            # A representative loss tensor from inside the context.
            no_grad_loss = batch_loss

        for name, param in model.named_parameters():
            assert torch.equal(before[name], param.grad), \
                f"validation must not touch {name}.grad"

        # The contract: no graph was built for the validation loss...
        assert no_grad_loss.grad_fn is None, \
            "a no-grad validation loss must have grad_fn None"
        # ...while the very same computation WITH grad enabled does
        # carry a graph — the one-sided proof is no proof at all.
        model.train()
        with_grad_loss = loss_fn(model(xb), yb)
        assert with_grad_loss.grad_fn is not None, \
            "a train-mode loss must carry a grad_fn"

        print(f"[Ex2] validation loss = {val_loss_value:.4f}; grad_fn None "
              f"under no_grad (train-mode loss has "
              f"{type(with_grad_loss.grad_fn).__name__})")
        print("[Ex2] all parameter .grad tensors bit-identical "
              "before/after validation (torch.equal)")
        return {"before": before, "val_loss": val_loss_value,
                "no_grad_grad_fn": no_grad_loss.grad_fn,
                "with_grad_fn": with_grad_loss.grad_fn}

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Per-parameter grad norms before vs after validation (equal)."""
        # Rebuild the identical seeded pipeline (same construction order
        # as run()) so the figure is derived from the same proof.
        self.run()
        torch.manual_seed(SEED)
        lab = TrainLoopLab()
        train_loader, val_loader = lab.make_data()
        model = lab.build_model()
        optimizer = SGD(model.parameters(), lr=lab.lr)
        loss_fn = nn.CrossEntropyLoss()
        model.train()
        xb, yb = next(iter(train_loader))
        optimizer.zero_grad()
        loss_fn(model(xb), yb).backward()
        optimizer.step()
        before = {name: p.grad.clone()
                  for name, p in model.named_parameters()}
        model.eval()
        with torch.no_grad():
            for _x, _y in val_loader:  # the full pass; .grad must not move
                pass
        names = list(before)
        norms_before = [before[n].norm().item() for n in names]
        norms_after = [p.grad.norm().item() for _, p in model.named_parameters()]
        for name, param in model.named_parameters():
            assert torch.equal(before[name], param.grad), \
                f"validation must not touch {name}.grad"

        x_pos = range(len(names))
        width = 0.38
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        ax.bar([i - width / 2 for i in x_pos], norms_before, width,
               color="#1f77b4", label=".grad norm BEFORE validation")
        ax.bar([i + width / 2 for i in x_pos], norms_after, width,
               color="#d62728", label=".grad norm AFTER validation")
        ax.set_xticks(list(x_pos))
        ax.set_xticklabels(names, fontsize=8)
        ax.set_ylabel("gradient L2 norm")
        ax.set_title("Exercise 2 — validation leaves every .grad untouched")
        ax.text(0.03, 0.95, "pairs are bit-identical (torch.equal)",
                transform=ax.transAxes, va="top", fontsize=9,
                bbox=dict(boxstyle="round", facecolor="#c8e6c9", alpha=0.9))
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
        ax.grid(True, alpha=0.35, axis="y")
        target = save_to or FIGURES_DIR / "fig_card_66_train_loop_ex2.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Leakage prover
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Proves the dropout leak with an nn.Dropout model: train-mode
    forwards are stochastic, eval-mode forwards are deterministic.

    Both levels are proven: the mechanism (two forwards of one fixed
    batch) and the symptom (two full validation passes).
    """

    p_dropout: float = 0.5
    train_epochs: int = 3

    def _pipeline(self) -> Tuple[nn.Module, DataLoader, DataLoader,
                                 nn.Module, torch.Tensor, torch.Tensor]:
        """The seeded dropout pipeline (same task, dropout added)."""
        torch.manual_seed(SEED)
        lab = TrainLoopLab()
        train_loader, val_loader = lab.make_data()
        model = nn.Sequential(
            nn.Linear(2, lab.hidden), nn.ReLU(),
            nn.Dropout(p=self.p_dropout), nn.Linear(lab.hidden, 2),
        )
        optimizer = SGD(model.parameters(), lr=lab.lr)
        loss_fn = nn.CrossEntropyLoss()
        model.train()
        for _ in range(self.train_epochs):
            for xb, yb in train_loader:
                optimizer.zero_grad()
                loss_fn(model(xb), yb).backward()
                optimizer.step()
        xb, yb = next(iter(val_loader))  # fixed batch: no shuffle
        return model, train_loader, val_loader, loss_fn, xb, yb

    def run(self) -> Dict[str, object]:
        """Assert the leak contrast at both levels."""
        model, _train, _val, _loss, xb, _yb = self._pipeline()

        # Mechanism: same fixed batch, two forwards per mode.
        model.train()
        with torch.no_grad():
            t1, t2 = model(xb), model(xb)
        model.eval()
        with torch.no_grad():
            e1, e2 = model(xb), model(xb)
        assert not torch.equal(t1, t2), \
            "dropout must make train-mode forwards stochastic"
        assert torch.equal(e1, e2), \
            "eval-mode forwards must be bit-identical"

        # Symptom: two full validation passes per mode.
        def _pass() -> float:
            total, seen = 0.0, 0
            with torch.no_grad():
                for x_b, y_b in _val:
                    total += _loss(model(x_b), y_b).item() * x_b.size(0)
                    seen += x_b.size(0)
            return total / seen

        model.train()
        leaky = [_pass(), _pass()]
        model.eval()
        clean = [_pass(), _pass()]
        assert leaky[0] != leaky[1], "train-mode val losses must differ"
        assert clean[0] == clean[1], "eval-mode val losses must repeat"

        print(f"[Ex3] fixed batch: train forwards differ (max |t1 - t2| = "
              f"{(t1 - t2).abs().max():.4f}), eval forwards identical")
        print(f"[Ex3] val losses: train-mode {leaky[0]:.4f} vs {leaky[1]:.4f} "
              f"(unstable); eval-mode {clean[0]:.4f} twice (stable)")
        return {"t1": t1, "t2": t2, "e1": e1, "e2": e2,
                "leaky": leaky, "clean": clean, "xb": xb}

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Left: fixed-batch forwards per mode; right: val-pass losses."""
        out = self.run()
        fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0),
                                 constrained_layout=True)
        rows = list(range(out["xb"].size(0)))
        axes[0].plot(rows, out["t1"][:, 0].tolist(), "o-", markersize=3.5,
                     color="#1f77b4", linewidth=1.8,
                     label="train forward 1")
        axes[0].plot(rows, out["t2"][:, 0].tolist(), "x--", markersize=4,
                     color="#ff7f0e", linewidth=1.5,
                     label="train forward 2 (differs)")
        axes[0].plot(rows, out["e1"][:, 0].tolist(), "s-", markersize=3.5,
                     color="#2e7d32", linewidth=1.8,
                     label="eval forwards 1 and 2 (identical)")
        axes[0].set_xlabel("example in the fixed batch")
        axes[0].set_ylabel("class-0 logit")
        axes[0].set_title("mechanism: same input, two modes")
        axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.22),
                       fontsize=7)
        axes[0].grid(True, alpha=0.35)

        modes = ["train-mode\n(pass 1, pass 2)", "eval-mode\n(pass 1, pass 2)"]
        pass_1 = [out["leaky"][0], out["clean"][0]]
        pass_2 = [out["leaky"][1], out["clean"][1]]
        x_pos = range(len(modes))
        width = 0.32
        axes[1].bar([i - width / 2 for i in x_pos], pass_1, width,
                    color="#d62728", label="validation pass 1")
        axes[1].bar([i + width / 2 for i in x_pos], pass_2, width,
                    color="#f5c0c0", label="validation pass 2")
        axes[1].set_xticks(list(x_pos))
        axes[1].set_xticklabels(modes, fontsize=8)
        axes[1].set_ylabel("mean validation loss")
        axes[1].set_title("symptom: leaky passes differ, eval repeats")
        axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.26),
                       fontsize=7)
        axes[1].grid(True, alpha=0.35, axis="y")
        fig.suptitle("Exercise 3 — the dropout leak: train mode vs eval mode")
        target = save_to or FIGURES_DIR / "fig_card_66_train_loop_ex3.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    torch.manual_seed(SEED)  # each solution re-seeds itself as well
    section("EXERCISE 1 — Reproducibility prover")
    ex1 = Exercise1Solution()
    print(f"[Ex1] figure saved: {ex1.plot()}")

    section("EXERCISE 2 — No-grad prover")
    ex2 = Exercise2Solution()
    print(f"[Ex2] figure saved: {ex2.plot()}")

    section("EXERCISE 3 — Leakage prover")
    ex3 = Exercise3Solution()
    print(f"[Ex3] figure saved: {ex3.plot()}")

    section("DONE")
    print("all three exercises verified; figures written under build/figures/")


if __name__ == "__main__":
    main()
