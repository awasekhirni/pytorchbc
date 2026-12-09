"""
====================================================================
 Module Card 87 — Exercise Solutions: Logging metrics and images to
 TensorBoard
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 87 (card_87_tensorboard_logging_module.py). It imports the
core class TensorBoardLogger, SEED, FIGURES_DIR, section() and the
public helpers run_logged_training / make_demo_image from the module
— never copy-pasting them — so the learning module stays the single
source of truth (DRY).

Exercise 1 — Scalar prover: write a handful of scalars with known
values and steps, close the writer, and assert the read-back
(step, value) pairs equal what was written exactly.

Exercise 2 — Curve prover: run a short seeded training loop that logs
per-epoch train and val losses, then assert the read-back curves
match the training loop's computed losses.

Exercise 3 — Image prover: log a synthetic CHW image and a HWC uint8
image, read both back, and assert the decoded shapes and dtype.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. The Exercise 1 (step, value) pairs and the Exercise 3 uint8
HWC image are deterministic synthetic constants in this file (CC0),
the latter built from a torch.Generator pinned to SEED = 42;
Exercise 2 reuses the module's own synthetic regression task (sine
plus seeded noise, 60/40 split, generated in the module under
SEED = 42). No dataset name, URL, or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch; Exercise 2 trains a model,
  Exercise 3 builds the uint8 image tensor)
- tensorboard >= 2.0 — the EventAccumulator reader of Exercise 1's
  raw read path (verified import on this build)
- numpy >= 1.20 (float32 conversions, image comparison), matplotlib
  >= 3.5 (three exercise figures; Agg backend, headless-safe)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: TensorBoardLogger, run_logged_training and make_demo_image
  come from the module; every proof re-uses the same write->close->
  read-back protocol instead of re-implementing it.
- Dataclasses: each exercise is a @dataclass with its configuration
  as fields, so the proofs read as data and the assertions read as
  the specification.
- Determinism where possible: every asserted number is pure
  arithmetic or a seeded run; nothing stochastic is ever asserted.
- Honesty about storage: scalars are stored as float32 (verified on
  this build), so exact equality is asserted against
  float(numpy.float32(written)) — the same rule the module applies.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: the pairs [(0, 0.5), (1, 0.25), (7, -2.75),
  (10, 0.123456789)] read back exactly as
  [(0, 0.5), (1, 0.25), (7, -2.75), (10, 0.12345679104328156)] — in
  write order, via BOTH the raw EventAccumulator path and the
  module's read_scalars helper. 0.5, 0.25 and -2.75 are float32-exact
  and compare equal to their originals; 0.123456789 does not, which
  is what makes the storage rule visible. Figure
  fig_card_87_tensorboard_logging_ex1.png shows the written vs
  read-back points and the deviation bars.
- Exercise 2: the 40-epoch seeded loop's logged train/loss and
  val/loss curves read back matching the in-memory computed losses
  key by key under the float32 rule (verified: train loss decreases
  from 1.025438 to 0.212815, val from 1.0329 to 0.3073 on this
  build). Figure fig_card_87_tensorboard_logging_ex2.png re-plots
  both curves straight from the event file.
- Exercise 3: the (3, 16, 24) float CHW image decodes back to a
  (16, 24, 3) uint8 array; the (16, 24, 3) uint8 HWC image, logged
  with dataformats="HWC", decodes back pixel-exactly (np.array_equal)
  with the same shape and dtype. Figure
  fig_card_87_tensorboard_logging_ex3.png shows both decoded images.
- Every event directory is module-managed temp space, removed in
  cleanup(); nothing is ever written under build/ or runs/.
- The file exits 0 only after all three solutions' self-checks pass.

SECTION 6 — HOW TO RUN

    python card_87_tensorboard_logging_solutions.py

Saves figures/fig_card_87_tensorboard_logging_ex1.png,
figures/fig_card_87_tensorboard_logging_ex2.png and
figures/fig_card_87_tensorboard_logging_ex3.png (Agg backend —
headless-safe, nothing is displayed). Deterministic under SEED = 42.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files
import matplotlib.pyplot as plt

import numpy as np
import torch

# The module file is the single source of truth for the core class,
# the seed, the figures directory, the seeded training loop and the
# synthetic CHW image — importing beats duplicating (DRY).
from card_87_tensorboard_logging_module import (
    FIGURES_DIR,
    SEED,
    TensorBoardLogger,
    make_demo_image,
    run_logged_training,
    section,
)

# The raw reader half of the card, verified on this build before use
# (the module's Section 3 documents the same import).
from tensorboard.backend.event_processing.event_accumulator import \
    EventAccumulator


def stored(value: float) -> float:
    """The value exactly as the event file stores it (verified float32)."""
    return float(np.float32(value))


# ======================================================================
# EXERCISE 1 — Scalar prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Write a handful of scalars with known values and steps, close the
    writer, and assert the read-back (step, value) pairs equal what
    was written exactly — under the verified float32 storage rule.

    Attributes
    ----------
    pairs : list of (int, float)
        The (step, value) pages taped into the binder. 0.5, 0.25 and
        -2.75 are float32-exact; 0.123456789 is NOT, and its read-back
        (0.12345679104328156) is what exposes the float32 storage.
    """

    pairs: List[Tuple[int, float]] = field(
        default_factory=lambda: [(0, 0.5), (1, 0.25),
                                 (7, -2.75), (10, 0.123456789)])

    def run(self) -> Dict[str, object]:
        """Write, close, read back both ways, and assert exact equality."""
        logger = TensorBoardLogger(flush_secs=1)
        for step, value in self.pairs:
            logger.log_scalar("proof", value, step)
        logger.close()  # graceful close: every page lands in the file

        # The exercise hint's raw path: EventAccumulator(logdir).Reload().
        raw = EventAccumulator(str(logger.dir))
        raw.Reload()
        raw_pairs = [(event.step, event.value)
                     for event in raw.Scalars("proof")]
        # The module's reader helper — both paths must agree exactly.
        helper_pairs = logger.read_scalars("proof", flush=False)
        expected = [(step, stored(value)) for step, value in self.pairs]
        assert raw_pairs == expected, "raw reader round-trip mismatch"
        assert helper_pairs == expected, "helper reader round-trip mismatch"

        # The storage rule made visible: which originals survive as-is?
        exact = [v for _, v in self.pairs if stored(v) == v]
        inexact = [(v, stored(v)) for _, v in self.pairs if stored(v) != v]
        print(f"[Ex1] written   {self.pairs}")
        print(f"[Ex1] read back {raw_pairs} (write order preserved)")
        print(f"[Ex1] float32-exact originals, equal as-is: {exact}")
        print(f"[Ex1] {inexact[0][0]!r} is stored as {inexact[0][1]!r} — "
              f"the verified float32 storage rule")
        self.plot(raw_pairs)
        logger.cleanup()  # removes the managed temp logdir
        assert not logger.dir.exists(), "managed logdir left behind"
        return {"exact_count": len(exact),
                "inexact_example": f"{inexact[0][0]!r} -> {inexact[0][1]!r}"}

    def plot(self, read_back: List[Tuple[int, float]],
             save_to: Optional[Path] = None) -> Path:
        """Panel (a) written vs read-back points; (b) deviation bars."""
        fig, (ax_pairs, ax_dev) = plt.subplots(
            1, 2, figsize=(9.5, 4.4), constrained_layout=True)
        steps = [step for step, _ in self.pairs]
        values = [value for _, value in self.pairs]
        read_values = [value for _, value in read_back]
        # (a) the proof picture: written and read-back coincide exactly.
        ax_pairs.plot(steps, values, "o", color="#1f77b4", markersize=7,
                      label="written (float64 originals)")
        ax_pairs.plot(steps, read_values, "x", color="#c62828",
                      markersize=9, markeredgewidth=1.8, linestyle="none",
                      label="read back from the event file")
        ax_pairs.set_xlabel("step")
        ax_pairs.set_ylabel("value")
        ax_pairs.set_title("(a) written vs read-back (step, value) pairs")
        ax_pairs.grid(True, alpha=0.35)
        ax_pairs.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                        fontsize=8)
        # (b) the deviation that names the storage format.
        from32 = [abs(r - stored(v)) for r, v in zip(read_values, values)]
        from64 = [abs(r - v) for r, v in zip(read_values, values)]
        xs = np.arange(len(steps))
        ax_dev.bar(xs - 0.18, from32, width=0.36, color="#2e7d32",
                   label="|read - float32(written)|")
        ax_dev.bar(xs + 0.18, from64, width=0.36, color="#c62828",
                   label="|read - float64(written)|")
        for x, d32, d64 in zip(xs, from32, from64):
            ax_dev.text(x - 0.18, d32, "0", ha="center", va="bottom",
                        fontsize=7, color="#2e7d32")
            ax_dev.text(x + 0.18, d64, "0" if d64 == 0 else f"{d64:.1e}",
                        ha="center", va="bottom", fontsize=7, color="#c62828")
        ax_dev.set_xticks(xs)
        ax_dev.set_xlabel("written point (index)")
        ax_dev.set_ylabel("absolute deviation")
        ax_dev.set_title("(b) exact vs float32 storage (deviation from written)")
        ax_dev.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                       fontsize=7.5)
        fig.suptitle("Exercise 1 — scalar prover: read-back equals "
                     "float32(written), exactly")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_87_tensorboard_logging_ex1.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        assert target.exists() and target.stat().st_size > 0
        print(f"[Ex1] figure saved: {target}")
        return target


# ======================================================================
# EXERCISE 2 — Curve prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Run the module's short seeded training loop (which logs per-epoch
    train and val losses and keeps the computed losses in memory),
    then assert the read-back curves match the computed losses key by
    key under the float32 rule.
    """

    def run(self) -> Dict[str, object]:
        """Train, close, read back both curves, assert key-by-key."""
        logger = TensorBoardLogger(flush_secs=1)
        history = run_logged_training(logger)  # logs AND records losses
        logger.close()

        train_back = logger.read_scalars("train/loss", flush=False)
        val_back = logger.read_scalars("val/loss", flush=False)
        expected_train = [(step, stored(v)) for step, v
                          in enumerate(history["train/loss"])]
        expected_val = [(step, stored(v)) for step, v
                        in enumerate(history["val/loss"])]
        assert train_back == expected_train, "train/loss round-trip mismatch"
        assert val_back == expected_val, "val/loss round-trip mismatch"
        assert len(train_back) == len(val_back) == len(history["train/loss"])
        # The logged curves are a real training curve, not a flat line.
        assert history["train/loss"][-1] < history["train/loss"][0], \
            "train loss did not decrease"
        print(f"[Ex2] {len(train_back)} epochs logged and read back")
        print(f"[Ex2] train loss {history['train/loss'][0]:.6f} -> "
              f"{history['train/loss'][-1]:.6f}; val loss "
              f"{history['val/loss'][0]:.6f} -> "
              f"{history['val/loss'][-1]:.6f}")
        print(f"[Ex2] every read-back (step, value) equals "
              f"float32(computed loss) — key by key, tag by tag")
        self.plot({"train/loss": train_back, "val/loss": val_back})
        logger.cleanup()
        assert not logger.dir.exists(), "managed logdir left behind"
        return {"epochs": len(train_back),
                "train_first": history["train/loss"][0],
                "train_last": history["train/loss"][-1],
                "val_first": history["val/loss"][0],
                "val_last": history["val/loss"][-1]}

    def plot(self, curves: Dict[str, List[Tuple[int, float]]],
             save_to: Optional[Path] = None) -> Path:
        """Both curves re-plotted straight from the event file."""
        fig, ax = plt.subplots(figsize=(8.5, 4.4), constrained_layout=True)
        for tag, series in curves.items():
            steps = [step for step, _ in series]
            values = [value for _, value in series]
            ax.plot(steps, values, "o-", markersize=3, linewidth=1.8,
                    label=f"{tag} (read back from the event file)")
        ax.set_xlabel("step (epoch)")
        ax.set_ylabel("loss")
        ax.set_title("Exercise 2 — curve prover: logged curves equal "
                     "the loop's computed losses")
        ax.grid(True, alpha=0.35)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_87_tensorboard_logging_ex2.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        assert target.exists() and target.stat().st_size > 0
        print(f"[Ex2] figure saved: {target}")
        return target


# ======================================================================
# EXERCISE 3 — Image prover
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Log a synthetic CHW float image and a HWC uint8 image, read both
    back, and assert the decoded shapes and dtype — plus pixel-exact
    equality for the uint8 case (verified on this build).
    """

    height: int = 16
    width: int = 24

    def run(self) -> Dict[str, object]:
        """Log both formats, close, decode back, assert shape/dtype/exact."""
        chw = make_demo_image()  # the module's (3, 16, 24) float image
        generator = torch.Generator().manual_seed(SEED)
        hwc = torch.randint(0, 256, (self.height, self.width, 3),
                            dtype=torch.uint8, generator=generator)
        logger = TensorBoardLogger(flush_secs=1)
        logger.log_image("proof/chw", chw, 0)  # CHW is the default
        logger.log_image("proof/hwc", hwc, 0, dataformats="HWC")
        logger.close()

        decoded_chw = logger.read_image("proof/chw", flush=False)
        decoded_hwc = logger.read_image("proof/hwc", flush=False)
        # The verified format facts, asserted end to end.
        assert decoded_chw.shape == (self.height, self.width, 3)
        assert decoded_chw.dtype == np.uint8
        assert decoded_hwc.shape == (self.height, self.width, 3)
        assert decoded_hwc.dtype == np.uint8
        # An already-quantized uint8 image round-trips pixel-exactly:
        # PNG-encoding it loses nothing.
        assert np.array_equal(decoded_hwc, hwc.numpy()), \
            "HWC uint8 image did not round-trip pixel-exactly"
        print(f"[Ex3] CHW float  (3, {self.height}, {self.width}) -> decoded "
              f"{decoded_chw.shape} {decoded_chw.dtype}")
        print(f"[Ex3] HWC uint8 {tuple(hwc.shape)} -> decoded "
              f"{decoded_hwc.shape} {decoded_hwc.dtype}, pixel-exact: "
              f"{np.array_equal(decoded_hwc, hwc.numpy())}")
        self.plot(decoded_chw, decoded_hwc)
        logger.cleanup()
        assert not logger.dir.exists(), "managed logdir left behind"
        return {"chw_shape": tuple(decoded_chw.shape),
                "chw_dtype": str(decoded_chw.dtype),
                "hwc_shape": tuple(decoded_hwc.shape),
                "hwc_dtype": str(decoded_hwc.dtype),
                "hwc_pixel_exact": True}

    def plot(self, decoded_chw: np.ndarray, decoded_hwc: np.ndarray,
             save_to: Optional[Path] = None) -> Path:
        """Both decoded images side by side, straight from the file."""
        fig, (ax_a, ax_b) = plt.subplots(
            1, 2, figsize=(9.0, 4.2), constrained_layout=True)
        ax_a.imshow(decoded_chw)
        ax_a.set_title(f"(a) CHW float log -> decoded "
                       f"{decoded_chw.shape} {decoded_chw.dtype}")
        ax_a.axis("off")
        ax_b.imshow(decoded_hwc)
        ax_b.set_title(f"(b) HWC uint8 log -> decoded "
                       f"{decoded_hwc.shape} {decoded_hwc.dtype} "
                       f"(pixel-exact)")
        ax_b.axis("off")
        fig.suptitle("Exercise 3 — image prover: both formats decode "
                     "to (H, W, 3) uint8")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_87_tensorboard_logging_ex3.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        assert target.exists() and target.stat().st_size > 0
        print(f"[Ex3] figure saved: {target}")
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions, then a final self-check block."""
    torch.manual_seed(SEED)  # formality: every stochastic source is seeded

    section("EXERCISE 1 — Scalar prover")
    ex1 = Exercise1Solution().run()

    section("EXERCISE 2 — Curve prover")
    ex2 = Exercise2Solution().run()

    section("EXERCISE 3 — Image prover")
    ex3 = Exercise3Solution().run()

    section("SOLUTION SELF-CHECKS")
    # The provers' deterministic outcomes, asserted one final time.
    assert ex1["exact_count"] == 3  # 0.5, 0.25, -2.75 survive float32
    assert ex1["inexact_example"] == "0.123456789 -> 0.12345679104328156"
    assert ex2["epochs"] == 40 and ex2["train_last"] < ex2["train_first"]
    assert ex3["chw_shape"] == ex3["hwc_shape"] == (16, 24, 3)
    assert ex3["chw_dtype"] == ex3["hwc_dtype"] == "uint8"
    assert ex3["hwc_pixel_exact"] is True
    # All three figures exist and are non-empty.
    for name in ("fig_card_87_tensorboard_logging_ex1.png",
                 "fig_card_87_tensorboard_logging_ex2.png",
                 "fig_card_87_tensorboard_logging_ex3.png"):
        path = FIGURES_DIR / name
        assert path.exists() and path.stat().st_size > 0, f"{name} missing"
        print(f"[ok ] {path} ({path.stat().st_size} bytes)")

    section("DONE")
    print("figures/fig_card_87_tensorboard_logging_ex1.png, "
          "fig_card_87_tensorboard_logging_ex2.png and "
          "fig_card_87_tensorboard_logging_ex3.png written")


if __name__ == "__main__":
    main()
