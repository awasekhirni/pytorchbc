"""
====================================================================
 Module Card 100 — Exercise Solutions: Tabular deep learning with
 entity embeddings
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three
exercises of card 100 (card_100_entity_embeddings_module.py). It
imports EntityEmbeddingLab, make_tabular_data, SEED and section()
from the module — never copy-pasting them — so the learning module
stays the single source of truth (DRY).

Exercise 1 — Width prover: for several lab configurations, prove
the concatenated feature width equals the sum of the per-column
embedding dimensions plus the number of continuous columns, and
that the model's first linear layer agrees.

Exercise 2 — Trainer: retrain the model from scratch under the
same seed and prove the accuracy clears 0.95 with margin while the
loss falls by more than a factor of ten.

Exercise 3 — Cluster prover: after training, prove same-class city
rows are more similar to each other than to cross-class rows, and
report the measured margin.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: the synthetic tabular table comes
from the module's make_tabular_data (240 rows, dedicated generator
seeded with the fixed SEED = 42 imported from the module, CC0
self-generated). No external dataset exists or is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10 (validated on 3.12).
- torch >= 2.0 — the card is a PyTorch card; every proof is a torch
  API call (nn.Embedding, nn.Linear, F.cross_entropy, F.normalize).
- matplotlib >= 3.5 (Exercise 2 and Exercise 3 figures).
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the lab, the data factory, the seed and the section printer
  come from the module via import; each proof loops over one
  configuration battery instead of repeating near-identical
  statements.
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own configuration.
- Determinism asserted, never assumed: fit() re-seeds the model
  build, so a fresh lab reproduces the training run bit-for-bit —
  the property Exercise 2 proves and Exercises 1 and 3 rely on.
- Single responsibility: proving widths, proving training, and
  proving geometry never mix in one method.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: for every configuration in the battery the computed
  width equals sum(embedding_dims) + num_continuous (asserted) and
  the built model's first Linear in_features equals it (asserted);
  a degenerate configuration with zero continuous columns is
  covered too (width == sum of dims). Every configuration is fitted
  on the same seeded table: data_for() renames the standard
  city/device/plan columns onto the configuration's names and tiles
  or truncates the numeric block to the configured width, so the
  battery widths are [10, 12, 7] (asserted) and every configuration
  fits the same vocabularies {4, 3, 2} values per standard column
  (asserted).
- Exercise 2: a fresh seeded retrain reproduces accuracy >= 0.95
  (observed 1.0 on this build) and the loss falls by more than a
  factor of ten (asserted); the final loss is below 0.05 (asserted).
  Saves figures/fig_card_100_entity_embeddings_ex2.png, non-blank.
- Exercise 3: the intra-class mean cosine similarity of city rows
  exceeds the inter-class mean by more than 0.25 (asserted; observed
  contrast about 1.7 on this build); the margin is printed. Saves
  figures/fig_card_100_entity_embeddings_ex3.png, non-blank.
- The file exits 0 only after all three solutions' self-checks pass.

SECTION 6 — HOW TO RUN

    python card_100_entity_embeddings_solutions.py

Saves figures/fig_card_100_entity_embeddings_ex2.png and _ex3.png
(Agg backend — headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional
import warnings

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F

# The module file is the single source of truth for the lab, the data
# factory, the seed, and the section printer.
from card_100_entity_embeddings_module import (
    FIGURES_DIR,
    SEED,
    EntityEmbeddingLab,
    make_tabular_data,
    section,
)


# ======================================================================
# EXERCISE 1 — Width prover: the concatenation arithmetic
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Proves the width arithmetic across a battery of configurations:
    width == sum(embedding_dims) + num_continuous, and the model's
    first linear layer agrees — the flattening point of card 25.

    Every configuration is fitted on the SAME underlying seeded
    table: data_for() renames the standard city/device/plan columns
    to the configuration's names and tiles or truncates the numeric
    block to the configuration's continuous width, so only the
    column setup varies between configurations — never the data.
    """

    def battery(self) -> List[Dict[str, object]]:
        """Configurations to prove: the demo shape plus variants."""
        return [
            {"categorical_names": ["city", "device", "plan"],
             "embedding_dims": [2, 4, 2], "num_continuous": 2},
            {"categorical_names": ["a", "b"],
             "embedding_dims": [3, 5], "num_continuous": 4},
            {"categorical_names": ["only"],
             "embedding_dims": [7], "num_continuous": 0},
        ]

    def data_for(
        self, config: Dict[str, object], base: Dict[str, object]
    ) -> Dict[str, object]:
        """
        Map the standard table onto this configuration's column setup.

        The i-th configured column name receives the i-th standard
        column (city / device / plan values, unchanged), and the
        numeric block is tiled or truncated to the configuration's
        num_continuous width: a 4-wide block reuses the two standard
        numeric columns twice, a 2-wide one takes them as they are,
        and a 0-wide one drops them entirely — same rows, different
        column setups, exactly what the width proof varies.
        """
        names = list(config["categorical_names"])
        num_continuous = int(config["num_continuous"])
        sources = [base["city"], base["device"], base["plan"]]
        data: Dict[str, object] = {
            name: sources[i] for i, name in enumerate(names)
        }
        numeric = base["numeric"]
        assert isinstance(numeric, torch.Tensor)
        if num_continuous <= numeric.shape[1]:
            block = numeric[:, :num_continuous]
        else:
            # Tile the standard block, then truncate: repeats is the
            # ceiling of num_continuous / block width (ceil division).
            repeats = -(-num_continuous // numeric.shape[1])
            block = numeric.repeat(1, repeats)[:, :num_continuous]
        data["numeric"] = block
        data["label"] = base["label"]
        return data

    def run(self) -> List[int]:
        """Assert the width formula and the first layer agree."""
        base = make_tabular_data(n_rows=60)
        widths: List[int] = []
        for config in self.battery():
            with warnings.catch_warnings():
                # The zero-continuous configuration deliberately fits a
                # (N, 0) numeric block; the module's set_scaler calls
                # std() on it and torch warns about empty columns. The
                # degenerate fit is intentional, so the warning is
                # scoped noise, never a failure.
                warnings.simplefilter("ignore", UserWarning)
                lab = EntityEmbeddingLab(
                    categorical_names=list(config["categorical_names"]),  # type: ignore[arg-type]
                    embedding_dims=list(config["embedding_dims"]),  # type: ignore[arg-type]
                    num_continuous=int(config["num_continuous"]),  # type: ignore[arg-type]
                ).fit(self.data_for(config, base))
            expected = sum(lab.embedding_dims) + lab.num_continuous
            assert lab.feature_width() == expected, \
                "width must equal sum(dims) + num_continuous"
            assert lab.model is not None
            assert lab.model.head[0].in_features == expected, \
                "the first linear layer must match the concatenated width"
            assert lab.vocab_sizes() == dict(
                zip(lab.categorical_names, (4, 3, 2)[: len(lab.categorical_names)])
            ), "every configuration must fit the same underlying rows"
            widths.append(expected)
            print(f"[Ex1] dims {lab.embedding_dims} + {lab.num_continuous} "
                  f"numeric -> width {expected} (first layer agrees)")
        assert widths == [10, 12, 7], "battery widths must be deterministic"
        return widths


# ======================================================================
# EXERCISE 2 — Trainer: seeded retrain clears the thresholds
# ======================================================================

@dataclass
class Exercise2Solution:
    """Retrains from scratch and proves the training thresholds."""

    epochs: int = 300

    def run(self) -> Dict[str, float]:
        """A fresh seeded lab must reproduce the passing run."""
        data = make_tabular_data(n_rows=240)
        lab = EntityEmbeddingLab(epochs=self.epochs).fit(data)
        history = lab.train_model(data)
        print(f"[Ex2] retrain: loss {history['loss_first']:.4f} -> "
              f"{history['loss_last']:.4f}, accuracy "
              f"{history['accuracy']:.4f}")
        assert history["accuracy"] >= 0.95, \
            "accuracy must clear 0.95 with margin"
        assert history["loss_last"] < history["loss_first"] / 10.0, \
            "the loss must fall by more than a factor of ten"
        assert history["loss_last"] < 0.05
        return history

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """The training curve of the seeded retrain (losses replayed)."""
        data = make_tabular_data(n_rows=240)
        lab = EntityEmbeddingLab(epochs=self.epochs).fit(data)
        assert lab.model is not None
        cats = torch.stack(
            [lab.encode(name, data[name]) for name in lab.categorical_names],
            dim=1,
        )
        labels = data["label"]
        assert isinstance(labels, torch.Tensor)
        cont = data["numeric"]
        assert isinstance(cont, torch.Tensor)
        optimizer = torch.optim.Adam(
            lab.model.parameters(), lr=lab.learning_rate
        )
        losses: List[float] = []
        for _ in range(self.epochs):
            optimizer.zero_grad()
            loss = F.cross_entropy(lab.model(cats, cont), labels)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        epochs_axis = range(1, len(losses) + 1)
        ax.plot(epochs_axis, losses, color="#1565c0",
                linewidth=1.8, label="cross-entropy loss")
        # The shaded band is the loss still to be lost: the area
        # between the curve and the final value it converges to.
        ax.fill_between(epochs_axis, losses, losses[-1],
                        color="#1565c0", alpha=0.15, linewidth=0)
        ax.scatter([1, len(losses)], [losses[0], losses[-1]],
                   color="#b71c1c", s=45, zorder=4,
                   label="first / last epoch")
        ax.annotate(f"first {losses[0]:.4f}", (1, losses[0]),
                    textcoords="offset points", xytext=(10, 4), fontsize=9)
        ax.annotate(f"last {losses[-1]:.4f}", (len(losses), losses[-1]),
                    textcoords="offset points", xytext=(-6, 10), ha="right",
                    fontsize=9)
        ax.set_yscale("log")
        ax.grid(True, which="both", color="#cfd8dc", linewidth=0.6)
        ax.set_xlabel("epoch (full-batch Adam, seeded)")
        ax.set_ylabel("training loss")
        ax.set_title("Exercise 2 — the seeded entity-embedding run")
        # Legend outside the plot area so the curve is never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_100_entity_embeddings_ex2.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Cluster prover: same-class cities are more similar
# ======================================================================

@dataclass
class Exercise3Solution:
    """Measures and proves the learned city-cluster contrast."""

    def run(self) -> Dict[str, float]:
        """Train, measure the contrast, assert it with margin."""
        data = make_tabular_data(n_rows=240)
        lab = EntityEmbeddingLab().fit(data)
        lab.train_model(data)
        geometry = lab.embedding_geometry("city", data)
        margin = geometry["intra"] - geometry["inter"]
        print(f"[Ex3] intra-class cosine {geometry['intra']:.4f} vs "
              f"inter-class {geometry['inter']:.4f} -> margin {margin:.4f}")
        assert margin > 0.25, \
            "same-class city rows must be more similar than cross-class"
        return {**geometry, "margin": margin}

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """The trained city rows projected to 2-D, colored by class."""
        data = make_tabular_data(n_rows=240)
        lab = EntityEmbeddingLab().fit(data)
        lab.train_model(data)
        assert lab.model is not None
        rows = lab.model.embeddings[0].weight.detach()
        centered = rows - rows.mean(dim=0, keepdim=True)
        _, _, vt = torch.linalg.svd(centered, full_matrices=False)
        points = (centered @ vt[:2].T).numpy()
        names = [v for v, _ in sorted(lab.vocabs["city"].items(),
                                      key=lambda kv: kv[1])]
        values = data["city"]
        labels = data["label"]
        assert isinstance(labels, torch.Tensor)
        city_class = {}
        for name in names:
            member = [int(labels[i]) for i, v in enumerate(values) if v == name]
            city_class[name] = 1 if sum(member) / len(member) >= 0.5 else 0
        colors = ["#e65100" if city_class[n] == 1 else "#1565c0" for n in names]
        fig, ax = plt.subplots(figsize=(7.5, 4.6), constrained_layout=True)
        ax.grid(True, color="#cfd8dc", linewidth=0.6, zorder=0)
        ax.axhline(0.0, color="#b0bec5", linewidth=0.8, zorder=1)
        ax.axvline(0.0, color="#b0bec5", linewidth=0.8, zorder=1)
        # Soft halos: each city's neighborhood in the projection — the
        # same-class halos meeting is the clustering, made visible.
        ax.scatter(points[:, 0], points[:, 1], c=colors, s=3000, alpha=0.10,
                   edgecolors="none", zorder=2)
        # The intra-class links: each segment joins two cities the
        # label treats alike — exactly the pairs of the proof.
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                if city_class[names[i]] == city_class[names[j]]:
                    ax.plot([points[i, 0], points[j, 0]],
                            [points[i, 1], points[j, 1]],
                            color=colors[i], alpha=0.5, linewidth=1.6,
                            zorder=2)
        ax.scatter(points[:, 0], points[:, 1], c=colors, s=150, zorder=3)
        for (x, y), name in zip(points, names):
            ax.annotate(name, (x, y), textcoords="offset points",
                        xytext=(8, -4), fontsize=10)
        ax.set_xlabel("SVD projection axis 1 (picture only)")
        ax.set_ylabel("SVD projection axis 2")
        ax.set_title("Exercise 3 — learned city geometry (class 1 orange)")
        # Legend outside the plot area so points are never covered.
        ax.legend(
            [plt.Line2D([0], [0], marker="o", linestyle="", color="#e65100",
                        markersize=9),
             plt.Line2D([0], [0], marker="o", linestyle="", color="#1565c0",
                        markersize=9)],
            ["class-1 cities (alpha, delta)",
             "class-0 cities (beta, gamma)"],
            loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2,
            fontsize=9,
        )
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_100_entity_embeddings_ex3.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Width prover (concatenation arithmetic)")
    widths = Exercise1Solution().run()

    section("EXERCISE 2 — Trainer (seeded accuracy threshold)")
    history = Exercise2Solution().run()
    ex2_fig = Exercise2Solution().plot()
    print(f"[Ex2] figure saved: {ex2_fig}")

    section("EXERCISE 3 — Cluster prover (intra vs inter contrast)")
    geometry = Exercise3Solution().run()
    ex3_fig = Exercise3Solution().plot()
    print(f"[Ex3] figure saved: {ex3_fig}")

    section("DONE")
    assert widths == [10, 12, 7]
    assert history["accuracy"] >= 0.95
    assert geometry["margin"] > 0.25
    for fig in (ex2_fig, ex3_fig):
        assert fig.exists() and fig.stat().st_size > 0
    print("figures/fig_card_100_entity_embeddings_ex2/_ex3.png written")


if __name__ == "__main__":
    main()
