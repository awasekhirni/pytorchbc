"""
====================================================================
 Module Card 85 — Exercise Solutions: Saving full training
 checkpoints (model + optimizer + epoch)
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 85 (card_85_checkpoints_module.py). It imports CheckpointManager,
SEED, FIGURES_DIR, _temp_dir and section() from the module — never
copy-pasting them — so the learning module stays the single source of
truth (DRY).

Exercise 1 — Save/load prover: save a checkpoint after a few epochs,
load it with torch.load, and assert both the key set and that the
weights inside match the model bit-for-bit (torch.equal).

Exercise 2 — Resume prover: train N epochs, checkpoint, continue from
it, and compare the continued run's losses against an uninterrupted
run's — plus chained save/crash/resume cycles with a StepLR scheduler.

Exercise 3 — Best-checkpoint prover: run the keep-best policy on a
seeded overfitting task and assert the saved epoch equals argmin of
the validation losses.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. All inputs are self-generated synthetic values (CC0) pinned by
fixed seeds — the resume proofs reuse CheckpointManager's own seeded
builders (model 3->8->1, 16x3 regression tensors), and the keep-best
proof builds its own independent seeded task (teacher seed 200, data
seed 52, noise seed 44, student seed 301, batch stream base 950) on
the same construction pattern. No dataset name, URL, or license is
claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch)
- matplotlib >= 3.5 (one figure per exercise)
- Standard library otherwise: dataclasses, pathlib, tempfile, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the save/load/resume trio, the seeded builders and the
  temp-directory helper come from the module via import; each solution
  proves the exercise's claim instead of re-implementing the protocol.
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own configuration.
- Assert, then report: each run() ends in assertions over the exact
  deterministic outcomes, so a regression in the module's save/load
  chain fails loudly here too.
- No file left behind: every checkpoint lives inside a temporary
  directory removed before the method returns.
- Honest limits: the bit-exact resume claim is asserted because it was
  verified empirically on this CPU build; the GPU caveat is stated
  textually wherever the claim is made.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: after 4 seeded epochs the checkpoint holds exactly the
  keys {'epoch', 'loss', 'model_state', 'optimizer_state', 'rng_state'};
  every one of the 4 model tensors is bit-equal after torch.load
  (torch.equal); the file's rng_state equals the RNG state captured
  right before the save; Adam's per-parameter moments round-trip into a
  fresh optimizer bit-equal; a second save with a StepLR adds exactly
  'scheduler_state' (6 keys) equal to the live scheduler's
  state_dict. Byte accounting (printed, relative facts asserted): raw
  parameter bytes 164, raw optimizer-moment bytes >= 2x that, and the
  full checkpoint file is larger than a model-only file. Saves
  figures/fig_card_85_checkpoints_ex1.png, non-blank.
- Exercise 2: with 7 epochs and a checkpoint after 4, the continued
  run's per-epoch losses equal the uninterrupted run's bit-for-bit
  (max abs diff 0.0, asserted exact on this CPU build); 8 chained
  save/crash/resume cycles with StepLR(step_size=2, gamma=0.5) produce
  epoch marks 1..8 with no gaps, losses identical to an uninterrupted
  reference, and learning rates exactly [0.005, 0.0025, 0.0025, 0.00125,
  0.00125, 0.000625, 0.000625, 0.0003125]. On GPU or other builds
  kernel nondeterminism can break exact equality — the weaker honest
  claim (losses continue smoothly) is what transfers. Saves
  figures/fig_card_85_checkpoints_ex2.png.
- Exercise 3: the independent seeded task overfits — its clean
  validation loss bottoms out at epoch 13 of 26 (~0.0960) and ends at
  ~0.1034, so keep-last would have kept the wrong weights; the policy's
  saved epoch equals curve.index(min(curve)) exactly, and the reloaded
  best checkpoint reproduces the best validation loss. Saves
  figures/fig_card_85_checkpoints_ex3.png.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_85_checkpoints_solutions.py

Saves figures/fig_card_85_checkpoints_ex1.png, _ex2.png and _ex3.png
(Agg backend — headless-safe, nothing is displayed). Checkpoint files
live in temporary directories removed before exit.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

# The module file is the single source of truth for the core class, the
# seed, the figures directory, the temp-directory helper and the
# section printer.
from card_85_checkpoints_module import (
    FIGURES_DIR,
    SEED,
    CheckpointManager,
    _temp_dir,
    section,
)

# The keep-best exercise's own fixed seeds — deliberately different
# from the module's, so this prover is an independent re-proof of the
# policy rather than a re-run of the module's demo.
EX3_TEACHER_SEED = 200  # the true function behind the task
EX3_DATA_SEED = 52  # the 288x6 input cloud
EX3_NOISE_SEED = 44  # label noise on the 24-sample training split
EX3_STUDENT_SEED = 301  # the student's initial weights
EX3_BATCH_SEED = 950  # per-epoch permutation stream base
EX3_NOISE_STD = 0.7  # label noise scale (drives the overfitting)
EX3_LR = 0.06  # SGD learning rate for the overfitting student


# ======================================================================
# EXERCISE 1 — SAVE/LOAD PROVER
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Prove the bookmark is lossless: save after a few seeded epochs,
    load with a plain torch.load, and assert the key set plus every
    tensor bit-for-bit.
    """

    n_epochs: int = 4

    def run(self) -> Dict[str, object]:
        """Assert the key set and the bit-exact contents; return evidence."""
        manager = CheckpointManager()
        # The manager inherits the module's pinned seed — the whole
        # proof stands on that single fixed constant.
        assert manager.seed == SEED
        model = manager.build_model()
        optimizer = manager.build_optimizer(model)
        x, y = manager.make_data()
        losses = [
            manager.train_epoch(model, optimizer, epoch, x, y)
            for epoch in range(self.n_epochs)
        ]
        snap = optimizer.state_dict()  # the trained optimizer's snapshot
        # Nothing between this read and the save consumes RNG, so the
        # file must carry exactly this state (verified on this build).
        rng_before = torch.get_rng_state()

        with _temp_dir("card85_ex1_") as td:
            path = td / "checkpoint.pth"
            keys = manager.save_checkpoint(
                model, optimizer, self.n_epochs, path, loss=losses[-1]
            )
            loaded = torch.load(path)  # the exercise: a plain torch.load

            # (a) The key set is exactly the five mandatory fields.
            keys_equal = [
                torch.equal(loaded["model_state"][k], model.state_dict()[k])
                for k in model.state_dict()
            ]
            rng_captured = torch.equal(loaded["rng_state"], rng_before)
            epoch_ok = loaded["epoch"] == self.n_epochs
            loss_ok = loaded["loss"] == losses[-1]

            # (b) Adam's moments must survive too: pour the file's
            # optimizer state into a FRESH optimizer and compare.
            fresh_optimizer = manager.build_optimizer(model)
            fresh_optimizer.load_state_dict(loaded["optimizer_state"])
            fresh_snap = fresh_optimizer.state_dict()
            moments_equal = all(
                torch.equal(fresh_snap["state"][i][k], snap["state"][i][k])
                for i in snap["state"]
                for k in ("step", "exp_avg", "exp_avg_sq")
            )
            lr_preserved = (
                fresh_snap["param_groups"][0]["lr"]
                == snap["param_groups"][0]["lr"]
            )

            # (c) The optional scheduler field rides along when given: a
            # short scheduled season (train then step, the documented
            # order), then a second save with the scheduler attached.
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer, step_size=2, gamma=0.5
            )
            for epoch in range(self.n_epochs):
                manager.train_epoch(model, optimizer, epoch, x, y)
                scheduler.step()
            sched_path = td / "checkpoint_sched.pth"
            sched_keys = manager.save_checkpoint(
                model, optimizer, self.n_epochs, sched_path,
                scheduler=scheduler, loss=losses[-1],
            )
            sched_loaded = torch.load(sched_path)
            scheduler_state_equal = (
                sched_loaded["scheduler_state"] == scheduler.state_dict()
            )

            # (d) Honest byte accounting (the card's first benchmark
            # metric): raw parameter bytes vs the optimizer's moment
            # bytes vs the two on-disk files.
            model_only = td / "model_only.pth"
            torch.save(model.state_dict(), model_only)
            byte_report = {
                "param_raw": sum(
                    p.numel() * p.element_size() for p in model.parameters()
                ),
                "optimizer_raw": sum(
                    t.numel() * t.element_size()
                    for state in snap["state"].values()
                    for t in state.values() if torch.is_tensor(t)
                ),
                "model_file": model_only.stat().st_size,
                "checkpoint_file": path.stat().st_size,
            }

        all_equal = all(keys_equal)
        print(f"[Ex1] saved keys -> loaded keys: {sorted(keys)}")
        print(f"[Ex1] model tensors bit-equal after round trip: "
              f"{sum(keys_equal)}/{len(keys_equal)}")
        print(f"[Ex1] epoch/loss/rng state survived: {epoch_ok}/"
              f"{loss_ok}/{rng_captured}")
        print(f"[Ex1] Adam moments round-trip into a fresh optimizer: "
              f"{moments_equal} (lr preserved: {lr_preserved})")
        print(f"[Ex1] scheduler rides along as 'scheduler_state': "
              f"{len(sched_keys)} keys, state equal: {scheduler_state_equal}")
        print(f"[Ex1] bytes: {byte_report} — the moments alone are "
              f"2x the parameter bytes")

        assert sorted(keys) == ["epoch", "loss", "model_state",
                                "optimizer_state", "rng_state"]
        assert all_equal, "round trip changed at least one tensor"
        assert rng_captured, "the RNG state at save time was not captured"
        assert epoch_ok and loss_ok, "epoch/loss metadata changed"
        assert moments_equal, "Adam moments did not survive the round trip"
        assert lr_preserved, "the learning rate did not survive"
        assert sorted(sched_keys) == ["epoch", "loss", "model_state",
                                      "optimizer_state", "rng_state",
                                      "scheduler_state"]
        assert scheduler_state_equal, "scheduler state changed"
        assert byte_report["checkpoint_file"] > byte_report["model_file"]
        assert (byte_report["optimizer_raw"]
                >= 2 * byte_report["param_raw"])
        return {
            "keys": sorted(keys),
            "n_model_tensors": len(keys_equal),
            "all_equal": all_equal,
            "rng_captured": rng_captured,
            "moments_equal": moments_equal,
            "lr_preserved": lr_preserved,
            "scheduler_state_equal": scheduler_state_equal,
            "bytes": byte_report,
        }

    def plot(self, evidence: Dict[str, object],
             save_to: Optional[Path] = None) -> Path:
        """Bar chart of the byte accounting on a log scale."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        byte_report = evidence["bytes"]  # type: ignore[index]
        labels = ["raw parameter\nbytes",
                  "raw optimizer\nmoment bytes",
                  "model-only\nfile bytes",
                  "full checkpoint\nfile bytes"]
        values = [byte_report["param_raw"], byte_report["optimizer_raw"],  # type: ignore[index]
                  byte_report["model_file"], byte_report["checkpoint_file"]]  # type: ignore[index]
        colors = ["#1565c0", "#ef6c00", "#90caf9", "#c62828"]
        bars = ax.bar(labels, values, color=colors)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:,}",
                    ha="center", va="bottom", fontsize=9)
        ax.set_ylabel("bytes (log scale)")
        ax.set_yscale("log")
        ax.set_ylim(64, max(values) * 4)
        n_tensors = evidence["n_model_tensors"]  # type: ignore[arg-type]
        ax.set_title(
            f"Exercise 1 — lossless round trip: {n_tensors}/{n_tensors} "
            "model tensors bit-equal;\nAdam moments are 2x the "
            "parameter bytes (the checkpoint's extra weight)"
        )
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_85_checkpoints_ex1.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — RESUME PROVER
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Prove the resume really continues the run: a continued run vs an
    uninterrupted run, then chained save/crash/resume cycles with a
    StepLR scheduler riding along.

    On this CPU build equality is BIT-EXACT (max abs diff 0.0, verified
    empirically), so it is asserted exactly. On GPU or other builds,
    kernel nondeterminism can break bit-exactness — the weaker honest
    claim (the loss continues smoothly) is what transfers.
    """

    epochs: int = 7
    resume_at: int = 4
    ladder_cycles: int = 8
    step_size: int = 2
    gamma: float = 0.5

    def run(self) -> Dict[str, object]:
        """Assert bit-exact resumes; return the evidence."""
        manager = CheckpointManager()
        x, y = manager.make_data()
        rng_keep = torch.get_rng_state()  # hygiene: restore afterwards

        # --- (a) single interrupted run vs uninterrupted run ---------
        model = manager.build_model()
        optimizer = manager.build_optimizer(model)
        uninterrupted = [
            manager.train_epoch(model, optimizer, epoch, x, y)
            for epoch in range(self.epochs)
        ]

        model = manager.build_model()
        optimizer = manager.build_optimizer(model)
        continued = [
            manager.train_epoch(model, optimizer, epoch, x, y)
            for epoch in range(self.resume_at)
        ]
        with _temp_dir("card85_ex2_") as td:
            path = td / "resume.pth"
            manager.save_checkpoint(
                model, optimizer, self.resume_at, path, loss=continued[-1]
            )
            # A "fresh process": rebuild everything, then pour back —
            # model AND optimizer AND RNG, before the first batch.
            model = manager.build_model()
            optimizer = manager.build_optimizer(model)
            resumed_at = manager.resume(model, optimizer, path)
            for epoch in range(resumed_at, self.epochs):
                continued.append(
                    manager.train_epoch(model, optimizer, epoch, x, y)
                )
        max_abs_diff = max(
            abs(a - b) for a, b in zip(uninterrupted, continued)
        )
        single_bit_exact = continued == uninterrupted

        # --- (b) chained save/crash/resume cycles with a StepLR -------
        model = manager.build_model()
        optimizer = manager.build_optimizer(model)
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=self.step_size, gamma=self.gamma
        )
        ref_losses, ref_lrs = [], []
        for epoch in range(self.ladder_cycles):
            ref_losses.append(
                manager.train_epoch(model, optimizer, epoch, x, y)
            )
            scheduler.step()
            ref_lrs.append(optimizer.param_groups[0]["lr"])

        model = manager.build_model()
        optimizer = manager.build_optimizer(model)
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=self.step_size, gamma=self.gamma
        )
        chained_losses, chained_lrs, epoch_marks = [], [], []
        with _temp_dir("card85_ex2_chain_") as td:
            for epoch in range(self.ladder_cycles):
                chained_losses.append(
                    manager.train_epoch(model, optimizer, epoch, x, y)
                )
                scheduler.step()
                chained_lrs.append(optimizer.param_groups[0]["lr"])
                path = td / "chain.pth"
                manager.save_checkpoint(
                    model, optimizer, epoch + 1, path,
                    scheduler=scheduler, loss=chained_losses[-1],
                )
                # Simulated crash: rebuild EVERY object from its class
                # definition, then pour the bookmark back.
                checkpoint = manager.load_checkpoint(path)
                model = manager.build_model()
                model.load_state_dict(checkpoint["model_state"])
                optimizer = manager.build_optimizer(model)
                optimizer.load_state_dict(checkpoint["optimizer_state"])
                scheduler = torch.optim.lr_scheduler.StepLR(
                    optimizer, step_size=self.step_size, gamma=self.gamma
                )
                scheduler.load_state_dict(checkpoint["scheduler_state"])
                torch.set_rng_state(checkpoint["rng_state"])  # type: ignore[arg-type]
                epoch_marks.append(int(checkpoint["epoch"]))

        torch.set_rng_state(rng_keep)  # leave the global RNG as found

        losses_exact = chained_losses == ref_losses
        lrs_exact = chained_lrs == ref_lrs
        counter_continuous = epoch_marks == list(
            range(1, self.ladder_cycles + 1)
        )
        print(f"[Ex2] uninterrupted: "
              f"{[f'{v:.5f}' for v in uninterrupted]}")
        print(f"[Ex2] continued    : "
              f"{[f'{v:.5f}' for v in continued]}")
        print(f"[Ex2] single resume: bit-exact {single_bit_exact} "
              f"(max abs diff {max_abs_diff})")
        print(f"[Ex2] {self.ladder_cycles}x chained save/crash/resume: "
              f"marks {epoch_marks}")
        print(f"[Ex2] chained losses bit-exact {losses_exact}, "
              f"lrs exact {lrs_exact}: {chained_lrs}")
        print("[Ex2] bit-exact on this CPU build — on GPU or other "
              "builds kernel nondeterminism can break exact equality; "
              "the weaker honest claim (losses continue smoothly) is "
              "what transfers")

        assert resumed_at == self.resume_at, "resume returned the wrong epoch"
        assert single_bit_exact, "single resume was not bit-exact"
        assert max_abs_diff == 0.0, f"max abs diff {max_abs_diff} != 0.0"
        assert counter_continuous, "epoch counter has gaps or repeats"
        assert losses_exact, "chained season diverged from the reference"
        assert lrs_exact, "chained learning rates diverged"
        # StepLR(step_size=2, gamma=0.5) from the manager's lr 5e-3:
        # the lr halves at every second epoch boundary (verified).
        assert ref_lrs == [0.005, 0.0025, 0.0025, 0.00125, 0.00125,
                           0.000625, 0.000625, 0.0003125], ref_lrs
        return {
            "single": {
                "uninterrupted": uninterrupted,
                "continued": continued,
                "bit_exact": single_bit_exact,
                "max_abs_diff": max_abs_diff,
                "resumed_at": resumed_at,
            },
            "chained": {
                "losses_uninterrupted": ref_losses,
                "losses_chained": chained_losses,
                "lrs_uninterrupted": ref_lrs,
                "lrs_chained": chained_lrs,
                "epoch_marks": epoch_marks,
                "losses_exact": losses_exact,
                "lrs_exact": lrs_exact,
                "counter_continuous": counter_continuous,
            },
        }

    def plot(self, evidence: Dict[str, object],
             save_to: Optional[Path] = None) -> Path:
        """Two panels: the single resume and the chained ladder."""
        fig, (ax_left, ax_right) = plt.subplots(
            1, 2, figsize=(10.5, 4.2), constrained_layout=True
        )
        single = evidence["single"]  # type: ignore[index]
        epochs = list(range(len(single["uninterrupted"])))  # type: ignore[arg-type]
        ax_left.plot(epochs, single["uninterrupted"], marker="o",  # type: ignore[arg-type]
                     color="#1565c0", label="uninterrupted")
        ax_left.plot(epochs, single["continued"], marker="x",  # type: ignore[arg-type]
                     linestyle="--", markersize=9, color="#c62828",
                     label="continued from checkpoint")
        ax_left.axvline(self.resume_at - 0.5, color="#6a1b9a",
                        linestyle=":", linewidth=1.6,
                        label=f"checkpoint after {self.resume_at} epochs")
        ax_left.set_xlabel("epoch")
        ax_left.set_ylabel("training loss")
        ax_left.set_title(
            f"(a) single resume: max |diff| = "
            f"{single['max_abs_diff']:.1f} (bit-exact)"  # type: ignore[index]
        )
        ax_left.text(
            0.03, 0.95,
            "asserted exact on this CPU build;\non GPU, kernel "
            "nondeterminism may break equality",
            transform=ax_left.transAxes, va="top", fontsize=7.5,
            style="italic",
        )
        ax_left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                       fontsize=8)

        chained = evidence["chained"]  # type: ignore[index]
        ladder_epochs = list(
            range(len(chained["losses_uninterrupted"]))  # type: ignore[arg-type]
        )
        ax_right.plot(ladder_epochs, chained["losses_uninterrupted"],  # type: ignore[arg-type]
                      marker="o", color="#1565c0", label="uninterrupted")
        ax_right.plot(ladder_epochs, chained["losses_chained"],  # type: ignore[arg-type]
                      marker="x", linestyle="--", markersize=9,
                      color="#c62828",
                      label=f"{self.ladder_cycles}x save/crash/resume")
        ax_right.set_xlabel("epoch")
        ax_right.set_ylabel("training loss")
        ax_right.set_title("(b) chained resumes with StepLR — exact")
        lr_axis = ax_right.twinx()
        lr_axis.plot(ladder_epochs, chained["lrs_chained"],  # type: ignore[arg-type]
                     color="#2e7d32", linewidth=1.8, drawstyle="steps-post",
                     label="learning rate (StepLR)")
        lr_axis.set_ylabel("learning rate", color="#2e7d32")
        lr_axis.tick_params(axis="y", labelcolor="#2e7d32")
        handles_left, labels_left = ax_right.get_legend_handles_labels()
        handles_right, labels_right = lr_axis.get_legend_handles_labels()
        ax_right.legend(handles_left + handles_right,
                       labels_left + labels_right,
                       loc="upper center", bbox_to_anchor=(0.5, -0.18),
                       ncol=3, fontsize=8)

        fig.suptitle("Exercise 2 — resume fidelity: continued vs "
                     "uninterrupted runs")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_85_checkpoints_ex2.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — BEST-CHECKPOINT PROVER
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Prove the keep-best policy keeps the right bookmark: watch the
    clean validation loss of a deliberately overfitting run, save only
    on strict improvement, and assert the saved epoch equals
    argmin of the curve.
    """

    epochs: int = 26

    def build_task(self):
        """
        The exercise's own seeded overfitting task (independent seeds).

        A teacher network defines a clean function; a 24-sample noisy
        training split drives a small student to overfit while a clean
        128-sample validation split watches the damage.
        """
        torch.manual_seed(EX3_TEACHER_SEED)
        teacher = nn.Sequential(
            nn.Linear(6, 16), nn.Tanh(), nn.Linear(16, 3)
        )
        generator = torch.Generator().manual_seed(EX3_DATA_SEED)
        x_all = torch.randn(288, 6, generator=generator)
        with torch.no_grad():
            y_clean = teacher(x_all)
        x_train = x_all[:24]
        y_train = y_clean[:24] + EX3_NOISE_STD * torch.randn(
            24, 3, generator=torch.Generator().manual_seed(EX3_NOISE_SEED)
        )
        x_val, y_val = x_all[160:], y_clean[160:]
        # The student's initial weights are pinned by their own seed.
        torch.manual_seed(EX3_STUDENT_SEED)
        student = nn.Sequential(
            nn.Linear(6, 16), nn.Tanh(), nn.Linear(16, 3)
        )
        return x_train, y_train, x_val, y_val, student

    def run(self) -> Dict[str, object]:
        """Assert saved epoch == argmin(val); return the evidence."""
        manager = CheckpointManager()
        x_train, y_train, x_val, y_val, model = self.build_task()
        optimizer = torch.optim.SGD(model.parameters(), lr=EX3_LR)
        val_curve: List[float] = []
        saved_epoch: Optional[int] = None
        saved_loss: Optional[float] = None
        with _temp_dir("card85_ex3_") as td:
            path = td / "best.pth"
            for epoch in range(self.epochs):
                # Three deterministic batches of eight per epoch — the
                # per-epoch seeded permutation keeps the run resumable.
                perm = torch.randperm(
                    24,
                    generator=torch.Generator().manual_seed(
                        EX3_BATCH_SEED + epoch
                    ),
                )
                for i in range(3):
                    idx = perm[i * 8:(i + 1) * 8]
                    optimizer.zero_grad()  # card 32: reset before the step
                    ((model(x_train[idx]) - y_train[idx]) ** 2).mean().backward()
                    optimizer.step()
                with torch.no_grad():
                    val_loss = ((model(x_val) - y_val) ** 2).mean().item()
                val_curve.append(val_loss)
                # Keep-best: save ONLY on strict improvement — ties keep
                # the earlier bookmark, which is exactly argmin semantics.
                if saved_loss is None or val_loss < saved_loss:
                    saved_epoch, saved_loss = epoch, val_loss
                    manager.save_checkpoint(
                        model, optimizer, epoch, path, loss=val_loss
                    )
            # Reload the kept-best bookmark and prove it is the best.
            checkpoint = manager.load_checkpoint(path)
            fresh = nn.Sequential(
                nn.Linear(6, 16), nn.Tanh(), nn.Linear(16, 3)
            )
            fresh.load_state_dict(checkpoint["model_state"])
            with torch.no_grad():
                reloaded_loss = ((fresh(x_val) - y_val) ** 2).mean().item()

        best_epoch = val_curve.index(min(val_curve))
        best_loss = val_curve[best_epoch]
        last_loss = val_curve[-1]
        print(f"[Ex3] validation curve: {self.epochs} epochs, best "
              f"{best_loss:.5f} @ epoch {best_epoch}, last {last_loss:.5f} "
              f"— keep-last would have kept the wrong weights")
        print(f"[Ex3] saved epoch {saved_epoch} == curve.index(min(curve)) "
              f"= {best_epoch}: {saved_epoch == best_epoch}")
        print(f"[Ex3] reloaded best checkpoint reproduces the best loss: "
              f"{reloaded_loss:.5f} "
              f"(diff {abs(reloaded_loss - best_loss):.1e})")

        assert saved_epoch == best_epoch, (
            f"saved epoch {saved_epoch} != argmin {best_epoch}"
        )
        assert checkpoint["epoch"] == best_epoch  # type: ignore[index]
        assert checkpoint["loss"] == best_loss  # type: ignore[index]
        assert best_epoch < len(val_curve) - 1, (
            "task no longer overfits — keep-best == keep-last"
        )
        assert last_loss > best_loss, "best epoch is not better than last"
        assert abs(reloaded_loss - best_loss) < 1e-9, (
            "the reloaded best checkpoint does not reproduce the best loss"
        )
        return {
            "val_curve": val_curve,
            "best_epoch": best_epoch,
            "best_loss": best_loss,
            "last_loss": last_loss,
            "saved_epoch": saved_epoch,
            "saved_loss": saved_loss,
            "reloaded_loss": reloaded_loss,
            "saved_is_best": saved_epoch == best_epoch,
        }

    def plot(self, evidence: Dict[str, object],
             save_to: Optional[Path] = None) -> Path:
        """The validation curve with the best epoch starred."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        curve = evidence["val_curve"]  # type: ignore[arg-type]
        epochs = list(range(len(curve)))
        best_epoch = evidence["best_epoch"]  # type: ignore[arg-type]
        best_loss = evidence["best_loss"]  # type: ignore[arg-type]
        last_loss = evidence["last_loss"]  # type: ignore[arg-type]
        # Shade the overfit region: everything after the best epoch.
        ax.fill_between(
            epochs[best_epoch:], curve[best_epoch:],  # type: ignore[index]
            color="#ffcdd2", alpha=0.6, zorder=1,
            label="overfitting region (val drifts up)",
        )
        ax.plot(epochs, curve, marker="o", color="#1565c0", zorder=3,
                label="clean validation loss")
        ax.scatter([best_epoch], [best_loss], marker="*", s=300,
                   color="#c62828", zorder=4,
                   label=f"best = saved epoch {best_epoch} "
                         f"(argmin), loss {best_loss:.4f}")
        ax.scatter([epochs[-1]], [last_loss], marker="s", s=70,
                   color="#ef6c00", zorder=4,
                   label=f"last epoch {epochs[-1]}, loss {last_loss:.4f}")
        ax.set_xlabel("epoch")
        ax.set_ylabel("validation loss (clean split)")
        ax.set_title(
            f"Exercise 3 — keep-best: saved epoch == argmin(val) == "
            f"{best_epoch} of {len(curve)}"
        )
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                  ncol=2, fontsize=8)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_85_checkpoints_ex3.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers and self-checks."""
    section("EXERCISE 1 — SAVE/LOAD PROVER")
    ex1 = Exercise1Solution()
    evidence1 = ex1.run()
    fig1 = ex1.plot(evidence1)
    print(f"[Ex1] figure saved: {fig1}")
    assert fig1.exists() and fig1.stat().st_size > 0

    section("EXERCISE 2 — RESUME PROVER")
    ex2 = Exercise2Solution()
    evidence2 = ex2.run()
    fig2 = ex2.plot(evidence2)
    print(f"[Ex2] figure saved: {fig2}")
    assert fig2.exists() and fig2.stat().st_size > 0

    section("EXERCISE 3 — BEST-CHECKPOINT PROVER")
    ex3 = Exercise3Solution()
    evidence3 = ex3.run()
    fig3 = ex3.plot(evidence3)
    print(f"[Ex3] figure saved: {fig3}")
    assert fig3.exists() and fig3.stat().st_size > 0

    section("SOLUTION SELF-CHECKS")
    # Every headline claim of the three exercises, re-checked in one place.
    assert evidence1["all_equal"] is True and evidence1["moments_equal"] is True
    assert evidence1["rng_captured"] is True
    assert evidence1["scheduler_state_equal"] is True
    assert evidence2["single"]["bit_exact"] is True  # type: ignore[index]
    assert evidence2["single"]["max_abs_diff"] == 0.0  # type: ignore[index]
    assert evidence2["chained"]["losses_exact"] is True  # type: ignore[index]
    assert evidence2["chained"]["lrs_exact"] is True  # type: ignore[index]
    assert evidence2["chained"]["counter_continuous"] is True  # type: ignore[index]
    assert evidence3["saved_is_best"] is True
    assert evidence3["best_loss"] < evidence3["last_loss"]  # type: ignore[typeddict-item]
    assert abs(evidence3["reloaded_loss"]  # type: ignore[index]
               - evidence3["best_loss"]) < 1e-9  # type: ignore[index]

    section("DONE")
    print("figures/fig_card_85_checkpoints_ex1.png, _ex2.png, _ex3.png written")


if __name__ == "__main__":
    main()
