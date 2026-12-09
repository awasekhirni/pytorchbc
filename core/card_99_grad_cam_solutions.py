"""
====================================================================
 Module Card 99 — Exercise Solutions: Implementing Class Activation
 Maps (Grad-CAM)
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 99 (card_99_grad_cam_module.py). It imports the core class
GradCAMLab, SEED, FIGURES_DIR, LAST_CONV_INDEX, and section() from
the module — never duplicating the core implementation — so the
learning module stays the single source of truth (DRY).

Exercise 1 — Size prover: for at least three different image sizes
(12, 16, 24 — one lab and CNN per size), assert upsample(cam, size)
returns exactly (size, size) for every size, and also check that the
raw CAM tracks the last conv map size (size // 2 after one MaxPool).

Exercise 2 — Localization prover: for every class and every
distractor quadrant, assert the upsampled CAM's argmax lands in the
bar's quadrant and within 3.0 pixels of the bar center, and that the
true class's pattern-region mean beats the wrong class's by at least
0.10.

Exercise 3 — Equivalence prover: compute G with
torch.autograd.grad(logits[0, cls], captured_activations) AND with a
full backward hook on the same forward (retain_graph=True so both
can run), then assert the two gradients agree with torch.allclose
and report whether they agree bit-for-bit; on this CPU build the
gradients come out torch.equal.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. Everything is synthetic and self-generated (CC0 — no license
restrictions), fixed by SEED = 42 wherever randomness appears.
Exercise 2 and Exercise 3 reuse the module's own builders
exclusively: make_pattern_image() for the class images and train()
on its seeded dataset. Exercise 1 proves a structural size contract,
and the lab's pattern builder only places its distractor bump for
image sizes >= 16 (the quadrant origins are module constants pinned
to the 16x16 design), so each size lab is probed with two inputs
built here: a deterministic bright-quadrant image (no randomness at
all) and one seeded Gaussian-noise image per size — the size
contract is structural and holds for any valid input. The CNNs are
the module's own build_model() output, fresh per size. No dataset
name, URL, or license is claimed beyond that, because nothing else
is used.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10 (validated on 3.12).
- torch >= 2.0 — the card mandates PyTorch; register_forward_hook,
  register_full_backward_hook, torch.autograd.grad and
  F.interpolate are the subject matter.
- matplotlib >= 3.5 — the three exercise figures (Agg backend).
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: GradCAMLab, SEED, FIGURES_DIR, LAST_CONV_INDEX and section()
  come from the module via import; no core logic is duplicated here.
- Dataclasses: every exercise is a @dataclass, trivially
  instantiable with its own configuration (sizes, margins, quadrant).
- Assertion over print: each run() asserts its deterministic
  outcomes; the plots are evidence, not the proof.
- Hook hygiene: every registration is balanced by a remove() in a
  finally block (card 98's lesson), and the equivalence prover
  additionally asserts the hook fired exactly once per backward.
- Determinism with margins: every number is fixed by SEED = 42; the
  localization margins (3.0 px, 0.10) carry slack over the observed
  extremes (2.24 px, 0.152) so they stay stable on other hosts.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: for sizes 12, 16 and 24, two probe inputs per size and
  all four target classes, the raw CAM is exactly (size // 2,
  size // 2) — (6, 6), (8, 8), (12, 12) — and upsample(cam, size) is
  exactly (size, size); saves figures/fig_card_99_grad_cam_ex1.png
  with one upsampled-CAM panel per size.
- Exercise 2: the brief training reaches train accuracy 1.0
  (asserted >= 0.99); all 12 (class, distractor) combinations keep
  the CAM argmax inside the bar's quadrant, within 3.0 px of the bar
  center (observed worst 2.24 px) and with specificity at least 0.10
  (observed worst 0.152); saves figures/fig_card_99_grad_cam_ex2.png
  (distance and specificity bars with the asserted limits).
- Exercise 3: for all four classes the torch.autograd.grad gradient
  and the full-backward-hook gradient of the same forward agree with
  torch.allclose AND torch.equal on this CPU build (max |difference|
  0.0, shape (1, 16, 8, 8)); the hook fires exactly once per
  backward; saves figures/fig_card_99_grad_cam_ex3.png (both
  gradient maps plus the zero difference map).
- The file exits 0 only after the final self-check block passes
  (every record and every figure verified once more).

SECTION 6 — HOW TO RUN

    python card_99_grad_cam_solutions.py

Saves figures/fig_card_99_grad_cam_ex1.png, _ex2.png and _ex3.png
(Agg backend — headless-safe, nothing is displayed).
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
import torch.nn as nn

# The module file is the single source of truth for the core class, the
# seed, and the figures directory — importing beats duplicating (DRY).
from card_99_grad_cam_module import (
    FIGURES_DIR,
    LAST_CONV_INDEX,
    SEED,
    GradCAMLab,
    section,
)


def _bright_quadrant_image(size: int) -> torch.Tensor:
    """
    A deterministic probe image: black canvas, bright top-left quadrant.

    The lab's own make_pattern_image is pinned to 16x16 images (its
    distractor-quadrant origins are module constants), so Exercise 1
    probes each size lab with this builder instead. Zero randomness:
    the size contract under proof is structural and holds for any
    valid input, which is exactly what the prover should demonstrate.
    """
    image = torch.zeros(1, 1, size, size)
    half = size // 2
    image[..., :half, :half] = 1.0
    return image


@dataclass
class Exercise1Solution:
    """
    Size prover: the upsampled CAM always matches the input size, and
    the raw CAM always tracks the last conv map size (S // 2).

    Attributes
    ----------
    sizes : tuple of int
        The image sizes to prove the contract on (the module's hint
        names 12, 16, 24).
    """

    sizes: Tuple[int, ...] = (12, 16, 24)

    def run(self) -> List[Dict[str, object]]:
        """
        Prove the size contract for every size, input and target class.

        Per size: one fresh lab + CNN (the exercise statement asks to
        build a lab and CNN per size — the shape contract is structural
        and needs no training), two probe inputs (a deterministic
        bright-quadrant image and a seeded noise image, so the proof is
        not input-specific) and all four target classes.

        Returns one record per size with the raw and upsampled shapes
        plus the predicted class's normalized upsampled CAM for the
        figure (the canonical "explain the prediction" display).
        """
        records: List[Dict[str, object]] = []
        for size in self.sizes:
            lab = GradCAMLab(image_size=size)
            model = lab.build_model()
            generator = torch.Generator().manual_seed(SEED)
            inputs = [
                ("bright quadrant", _bright_quadrant_image(size)),
                ("seeded noise", torch.randn(1, 1, size, size,
                                             generator=generator)),
            ]
            predicted: Optional[int] = None
            for _name, image in inputs:
                assert tuple(image.shape[-2:]) == (size, size), (
                    f"probe image is {tuple(image.shape[-2:])}, expected "
                    f"{(size, size)}"
                )
                for class_idx in range(lab.num_classes):
                    result = lab.explain(model, image, class_idx)
                    raw_shape = tuple(result["cam"].shape)
                    # the last conv map: one MaxPool halves the image size
                    assert raw_shape == (size // 2, size // 2), (
                        f"raw CAM is {raw_shape}, expected "
                        f"{(size // 2, size // 2)} at image size {size}"
                    )
                    up = lab.upsample(result["cam"], size)
                    # the contract under proof: upsampled size == input size
                    assert tuple(up.shape) == (size, size), (
                        f"upsampled CAM is {tuple(up.shape)}, expected "
                        f"{(size, size)}"
                    )
                    if predicted is None:
                        predicted = result["predicted"]
            display = lab.explain(model, inputs[0][1], predicted)
            cam_up = lab.normalize(lab.upsample(display["cam"], size))
            record = {
                "size": size,
                "raw_shape": tuple(display["cam"].shape),
                "up_shape": tuple(cam_up.shape),
                "cam_up": cam_up,
            }
            records.append(record)
            print(f"[Ex1] S={size}: raw CAM {record['raw_shape']} -> "
                  f"upsampled {record['up_shape']} (2 inputs x "
                  f"{lab.num_classes} classes, all asserted)")
        return records

    def plot(
        self, records: List[Dict[str, object]], save_to: Optional[Path] = None
    ) -> Path:
        """One panel per size: the predicted class's upsampled CAM."""
        fig, axes = plt.subplots(
            1, len(records), figsize=(12.5, 4.2), constrained_layout=True,
            squeeze=False,
        )
        for index, (ax, record) in enumerate(zip(axes[0], records)):
            heat = ax.imshow(record["cam_up"].numpy(), cmap="viridis",
                             vmin=0.0, vmax=1.0, interpolation="bilinear")
            fig.colorbar(heat, ax=ax, fraction=0.046, label="normalized CAM")
            ax.set_title(f"({'abc'[index]}) S={record['size']}: raw "
                         f"{record['raw_shape']} -> up {record['up_shape']}")
            ax.set_xlabel("column")
            ax.set_ylabel("row")
        fig.suptitle("Exercise 1 — the upsampled CAM always matches the "
                     "input size")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_99_grad_cam_ex1.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


@dataclass
class Exercise2Solution:
    """
    Localization prover: over all 12 (class, distractor) combinations
    the CAM argmax lands in the bar's quadrant near the bar center,
    and the true class beats the wrong class on the bar region.
    """

    max_distance: float = 3.0     # pixels from the bar center (observed 2.24)
    min_specificity: float = 0.10  # true-vs-wrong margin (observed 0.152)

    def run(self) -> List[Dict[str, object]]:
        """
        Train the lab's CNN, sweep the 12 combinations, assert with margin.

        Mirrors the module's own self-check: the localization claims are
        about a TRAINED net, so the brief training runs first and its
        convergence is asserted (>= 0.99) before any evidence is read.
        """
        lab = GradCAMLab()
        model = lab.build_model()
        history = lab.train(model)
        assert history["train_accuracy"] >= 0.99, (
            f"brief training failed: accuracy {history['train_accuracy']:.2f}"
        )
        records: List[Dict[str, object]] = []
        worst_distance = 0.0
        worst_specificity = float("inf")
        for class_idx in range(lab.num_classes):
            for quadrant in (1, 2, 3):
                image = lab.make_pattern_image(class_idx, quadrant)
                evidence = lab.localization_evidence(
                    model, image, class_idx, quadrant
                )
                assert evidence["in_pattern_quadrant"] is True, (
                    f"class {class_idx}, distractor {quadrant}: argmax "
                    f"{evidence['argmax']} left the bar quadrant"
                )
                assert evidence["distance_to_center"] <= self.max_distance, (
                    f"class {class_idx}, distractor {quadrant}: distance "
                    f"{evidence['distance_to_center']:.2f} px exceeds "
                    f"{self.max_distance}"
                )
                assert evidence["specificity"] >= self.min_specificity, (
                    f"class {class_idx}, distractor {quadrant}: specificity "
                    f"{evidence['specificity']:.3f} below {self.min_specificity}"
                )
                worst_distance = max(
                    worst_distance, evidence["distance_to_center"]
                )
                worst_specificity = min(
                    worst_specificity, evidence["specificity"]
                )
                records.append({
                    "class_idx": class_idx,
                    "quadrant": quadrant,
                    "argmax": evidence["argmax"],
                    "distance": evidence["distance_to_center"],
                    "specificity": evidence["specificity"],
                })
                print(f"[Ex2] class {class_idx}, distractor q{quadrant}: "
                      f"argmax {evidence['argmax']}, distance "
                      f"{evidence['distance_to_center']:.2f} px, specificity "
                      f"{evidence['specificity']:.3f}")
        print(f"[Ex2] 12/12 combinations hold (worst distance "
              f"{worst_distance:.2f} px <= {self.max_distance}, worst "
              f"specificity {worst_specificity:.3f} >= "
              f"{self.min_specificity})")
        return records

    def plot(
        self, records: List[Dict[str, object]], save_to: Optional[Path] = None
    ) -> Path:
        """Distance and specificity per combination, with the asserted limits."""
        labels = [f"c{r['class_idx']}q{r['quadrant']}" for r in records]
        positions = list(range(len(records)))
        fig, axes = plt.subplots(2, 1, figsize=(12.5, 6.8),
                                 constrained_layout=True)
        bars_distance = axes[0].bar(
            positions, [r["distance"] for r in records], color="#1f77b4"
        )
        limit_distance = axes[0].axhline(
            self.max_distance, color="#c62828", linestyle="--", linewidth=1.6
        )
        axes[0].set_xticks(positions)
        axes[0].set_xticklabels(labels, fontsize=8)
        axes[0].set_ylabel("distance (pixels)")
        axes[0].set_title("(a) argmax distance to the bar center, 12 "
                          "class x distractor combinations")
        axes[1].bar(positions, [r["specificity"] for r in records],
                    color="#2e7d32")
        axes[1].axhline(self.min_specificity, color="#c62828",
                        linestyle="--", linewidth=1.6)
        axes[1].set_xticks(positions)
        axes[1].set_xticklabels(labels, fontsize=8)
        axes[1].set_ylabel("specificity (true - wrong class)")
        axes[1].set_title("(b) class specificity over the bar quadrant")
        # one legend for both panels, outside the plot area (style guide);
        # "outside" locations reserve space under constrained_layout
        fig.legend(
            [bars_distance[0], limit_distance],
            ["observed value (bars)", "asserted limit (3.0 px / 0.10)"],
            loc="outside lower center", ncols=2, fontsize=9,
        )
        fig.suptitle("Exercise 2 — localization evidence over all 12 "
                     "combinations")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_99_grad_cam_ex2.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


@dataclass
class Exercise3Solution:
    """
    Equivalence prover: the backward-hook gradient G equals the
    torch.autograd.grad gradient of the same forward, class by class.
    """

    distractor_quadrant: int = 3  # where the demo image's distractor sits

    def run(self) -> List[Dict[str, object]]:
        """
        Prove the equivalence for all four classes, each on a fresh graph.

        The functional gradient runs FIRST with retain_graph=True so the
        backward-hook path can traverse the SAME forward afterwards (the
        card 33 trap: .backward() without retain_graph frees the graph).
        A fresh forward per class gives every class its own graph, so no
        class ever backwards twice through one graph.
        """
        lab = GradCAMLab()
        model = lab.build_model()
        history = lab.train(model)
        assert history["train_accuracy"] >= 0.99, (
            f"brief training failed: accuracy {history['train_accuracy']:.2f}"
        )
        image = lab.make_pattern_image(0, self.distractor_quadrant)

        captured: Dict[str, torch.Tensor] = {}
        fires: List[torch.Tensor] = []

        def _forward(
            _module: nn.Module, _inputs: tuple, output: torch.Tensor
        ) -> None:
            captured["activations"] = output

        def _backward(
            _module: nn.Module, _grad_input: tuple, grad_output: tuple
        ) -> None:
            fires.append(grad_output[0])

        records: List[Dict[str, object]] = []
        handle_forward = model[LAST_CONV_INDEX].register_forward_hook(_forward)
        handle_backward = model[LAST_CONV_INDEX].register_full_backward_hook(
            _backward
        )
        was_training = model.training
        model.eval()  # inspect the trained net, not training-mode noise
        try:
            for class_idx in range(lab.num_classes):
                logits = model(image)  # fresh forward: a fresh graph
                activations = captured["activations"]
                # path 1: the functional gradient (graph retained for path 2)
                g_functional = torch.autograd.grad(
                    logits[0, class_idx], activations, retain_graph=True
                )[0]
                # path 2: the full backward hook fires during .backward()
                logits[0, class_idx].backward()
                g_hook = fires[class_idx]
                close = torch.allclose(g_functional, g_hook)
                equal = torch.equal(g_functional, g_hook)
                max_diff = (g_functional - g_hook).abs().max().item()
                assert close, (
                    f"class {class_idx}: autograd.grad and backward-hook "
                    f"gradients disagree (max |diff| {max_diff:.3e})"
                )
                # verified on this CPU build (module Section 3): bit-for-bit
                assert equal, (
                    f"class {class_idx}: gradients agree only numerically, "
                    f"not bit-for-bit (max |diff| {max_diff:.3e})"
                )
                # the hook fired exactly once per backward — no leak, no
                # double-fire (card 98's counted-fire lesson)
                assert len(fires) == class_idx + 1, (
                    f"class {class_idx}: hook fired {len(fires)} times, "
                    "expected one per backward pass"
                )
                records.append({
                    "class_idx": class_idx,
                    "shape": tuple(g_functional.shape),
                    "allclose": close,
                    "equal": equal,
                    "max_diff": max_diff,
                    "g_functional": g_functional.detach(),
                    "g_hook": g_hook.detach(),
                })
                print(f"[Ex3] class {class_idx}: shape "
                      f"{tuple(g_functional.shape)}, allclose={close}, "
                      f"torch.equal={equal} (max |diff| {max_diff:.1e})")
        finally:
            handle_forward.remove()
            handle_backward.remove()
            model.train(was_training)
        return records

    def plot(
        self, records: List[Dict[str, object]], save_to: Optional[Path] = None
    ) -> Path:
        """Both gradient paths side by side, plus the zero difference map."""
        record = records[0]
        # display the strongest channel so the maps are clearly readable
        channel = int(record["g_functional"].abs()
                       .amax(dim=(0, 2, 3)).argmax().item())
        g_functional = record["g_functional"][0, channel]
        g_hook = record["g_hook"][0, channel]
        difference = (g_functional - g_hook).abs()
        symmetric = float(g_functional.abs().max())
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2),
                                 constrained_layout=True)
        heat_a = axes[0].imshow(g_functional.numpy(), cmap="RdBu_r",
                                vmin=-symmetric, vmax=symmetric,
                                interpolation="nearest")
        fig.colorbar(heat_a, ax=axes[0], fraction=0.046)
        axes[0].set_title("(a) G via torch.autograd.grad")
        heat_b = axes[1].imshow(g_hook.numpy(), cmap="RdBu_r",
                                vmin=-symmetric, vmax=symmetric,
                                interpolation="nearest")
        fig.colorbar(heat_b, ax=axes[1], fraction=0.046)
        axes[1].set_title("(b) G via full backward hook")
        heat_c = axes[2].imshow(difference.numpy(), cmap="magma", vmin=0.0,
                                vmax=max(symmetric, 1e-12),
                                interpolation="nearest")
        fig.colorbar(heat_c, ax=axes[2], fraction=0.046)
        axes[2].set_title(f"(c) |difference|, max = {difference.max().item():.1e}")
        for ax in axes:
            ax.set_xlabel("column")
            ax.set_ylabel("row")
        fig.suptitle(f"Exercise 3 — autograd.grad vs backward hook, class "
                     f"{record['class_idx']}, channel {channel} "
                     f"(torch.equal: {record['equal']})")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_99_grad_cam_ex3.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions, then a final self-check block."""
    section("EXERCISE 1 — Size prover (upsampled CAM == input size)")
    exercise1 = Exercise1Solution()
    records1 = exercise1.run()
    fig1 = exercise1.plot(records1)
    print(f"[Ex1] figure saved: {fig1}")

    section("EXERCISE 2 — Localization prover (12 class x distractor combos)")
    exercise2 = Exercise2Solution()
    records2 = exercise2.run()
    fig2 = exercise2.plot(records2)
    print(f"[Ex2] figure saved: {fig2}")

    section("EXERCISE 3 — Equivalence prover (autograd.grad vs backward hook)")
    exercise3 = Exercise3Solution()
    records3 = exercise3.run()
    fig3 = exercise3.plot(records3)
    print(f"[Ex3] figure saved: {fig3}")

    section("DONE")
    # final self-check: every record and every figure, verified once more
    assert [r["size"] for r in records1] == list(exercise1.sizes)
    assert all(r["up_shape"] == (r["size"], r["size"]) for r in records1)
    assert all(r["raw_shape"] == (r["size"] // 2, r["size"] // 2)
               for r in records1)
    assert len(records2) == 12
    assert all(r["distance"] <= exercise2.max_distance for r in records2)
    assert all(r["specificity"] >= exercise2.min_specificity
               for r in records2)
    assert len(records3) == 4
    assert all(r["allclose"] and r["equal"] for r in records3)
    assert all(r["max_diff"] == 0.0 for r in records3)
    for fig_path in (fig1, fig2, fig3):
        assert Path(fig_path).exists() and Path(fig_path).stat().st_size > 0
    print("figures/fig_card_99_grad_cam_ex1.png, _ex2.png, _ex3.png written")


if __name__ == "__main__":
    main()
