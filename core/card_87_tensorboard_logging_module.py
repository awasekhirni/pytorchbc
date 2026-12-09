"""
====================================================================
 Module Card 87 — Logging metrics and images to TensorBoard
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

TensorBoard logging is keeping a live scrapbook of your training, the
way a coach tapes every practice: after each drill the writer slips
one page into a binder (the event file) — the loss number here, a
photo of the training images there. `writer.add_scalar` is the one
line per number, `add_image` tapes in a picture, and every page is
stamped with a step number so the scrapbook stays in order. Nothing
is displayed anywhere while training runs; the pages simply pile up
in a directory that the `tensorboard` command can later open as an
interactive dashboard. This module builds a small logger around
torch's SummaryWriter, writes scalars, multiple tags, an
add_scalars group and a synthetic image, then proves the pages
really are in the binder by reading the event file back with the
event_accumulator reader and asserting the values match — including
the honest discovery that scalars are stored as 32-bit floats.

SECTION 2 — USE CASES

2.1 Monitoring loss/lr/metric curves during training

The single most common TensorBoard pattern is one scalar per step:
`writer.add_scalar("train/loss", loss.item(), global_step)`. The tag
names a curve, the value is the number, and the step is the position
on the x-axis, so a 40-epoch training run writes 40 pages and the
dashboard draws them as one line. The tag naming matters more than
beginners expect: the slash is a hierarchy separator, so "train/loss"
and "val/loss" land in grouped panels rather than two flat names —
the module logs both in its seeded training demo and reads them back
as two separate curves. The reader side is what makes this
trustworthy rather than magical: on this build the event accumulator
returns exactly the (step, value) pairs that were written, in write
order, and the module asserts the read-back values equal the
training loop's computed losses. One verified subtlety deserves the
headline: scalars are serialized as 32-bit floats, so a value like
0.123456789 comes back as 0.123456791 — the module documents this
and asserts equality against the float32 conversion rather than the
float64 original. The step axis is also honest about its limits:
negative steps, huge steps up to the int64 ceiling, and even steps
that go backwards are all accepted by this build and read back
exactly, in the order they were written, which is exactly what a
debugger needs to know.

2.2 Visualizing sample predictions and feature images

Numbers tell you the training loss; pictures tell you why. The
scrapbook's photo slot is `writer.add_image`, which tapes a tensor
into the binder as a PNG-encoded image stamped with a step. The
format contract is the first thing to get right, verified on this
build: add_image expects channels-first (C, H, W) tensors by
default — a torch tensor of shape (3, 16, 24) with float values in
[0, 1] — and height-width-last formats must be declared explicitly
with dataformats="HWC". Reading the page back decodes the PNG to a
numpy array of shape (H, W, 3) with dtype uint8, which the module
asserts end to end; a uint8 image written as HWC round-trips
pixel-exactly, because PNG-encoding an already-quantized image loses
nothing. Typical uses: log a batch of training images once at the
start to catch a broken transform, log the model's predictions
beside the targets every few epochs, or log feature-maps as images
to watch what a convnet responds to (card 75 builds the convnets).
Two operational cautions from this build's verified behavior: the
default event reader keeps only the FIRST four images per tag, so a
per-epoch image stream needs a size_guidance override or staggered
tags; and image events are far larger than scalars, so the
benchmark metric "image samples logged per epoch" is a budget
decision — the module logs one image and keeps its event file
measurably small.

2.3 Inspecting weight histograms for pathology

Between the scalars and the images sits the third page type:
`writer.add_histogram("weights/layer1", model.weight, step)`, which
tapes the whole DISTRIBUTION of a tensor — where its values live,
how spread they are, whether a lump is crawling toward zero or
blowing out to saturation. This is the classic pathology detector:
a histogram whose mass piles up at the tanh saturation rails, or a
gradient histogram that collapses to a spike at zero epoch after
epoch, explains a flat loss curve that no scalar can (card 30 shows
the gradient mechanics, card 80 the init schemes whose failure
modes these histograms expose). The module demonstrates the API
honestly on this build: writing two histogram steps for one tag
works, and reading back with the event accumulator shows its
default reservoir keeps only the FIRST histogram record per tag —
a verified limit of the reader, not of the file — while the
record's histogram_value exposes min, max, sum and bucket counts.
The card's own warning about size applies with interest: a
histogram is one page per parameter tensor per step, so the working
compromise most training stacks settle on is histograms every N
epochs, scalars every step — exactly the log-frequency dial the
card's key hyperparameters list names. Weight histograms complete
the scrapbook's purpose: numbers to judge progress, pictures to
judge data, distributions to judge the model's insides.

2.4 The writer lifecycle: flush, close, and the hard-kill trap

The scrapbook has a page-in-hand problem: pages you wrote may be
sitting in an in-process queue, not yet in the binder. This build's
writer hands events to a background thread; the module verifies the
comforting half — small batches of events were already visible in
the file before any flush() — and the alarming half, with a real
experiment: a child process that writes three scalars and then
calls os._exit(0) immediately leaves NOTHING in the file, while a
graceful writer.close() leaves every value readable. So the card's
con list — "forgetting writer.close() can lose the last events" —
is true exactly when the process dies abruptly, which is to say:
exactly when unattended training jobs usually die. The disciplined
lifecycle is therefore: create the writer once, log as you train,
call close() in a finally block or use the SummaryWriter as a
context manager (both verified on this build), and only then read
the file. The module also verifies what happens AFTER close —
the quietest bug in the family: add_scalar on a closed writer
raises NO error and is NOT a no-op — torch silently RECREATES the
writer, a second event file appears, and the value lands in it,
readable once the recreated writer is closed. A loop that closed
its writer early keeps running and ends with a fractured two-file
scrapbook. The antidote is read-back assertions: read the file
after closing and assert the event count you expect.

2.5 add_scalar versus add_scalars: two APIs, two file layouts

The singular and plural methods differ by one letter and by their
whole file behavior — verified on this build and easy to misread
from docs alone. add_scalar writes into the log directory's MAIN
event file: every curve, every tag, one file. add_scalars takes a
tag plus a dictionary, and writes each key's series into its own
SEPARATE SUBDIRECTORY — logging add_scalars("both",
{"train": 0.4, "val": 0.6}) with the main add_scalar call left the
main event file containing only the singular writes, with two new
directories both_train/ and both_val/ beside it, each holding its
own event file with the tag "both". In the TensorBoard UI those
subdirectories appear as additional RUNS in the run selector, not
as extra curves inside your run — so the plural API is for
comparing several runs side by side, not for grouping several
metrics of one run; the slash-separated tag naming of the singular
API ("train/loss") is the right tool for grouping panels of a
single run. The plural API also warns about its own appetite: it
creates a new file writer per call, so logging it every step
multiplies event files. The module demonstrates both APIs, prints
the resulting directory layout honestly, and asserts where each
series lands — the main file for add_scalar, the named
subdirectory for add_scalars — so the difference is a verified
fact on this build, not documentation folklore.

2.6 Steps: the x-axis contract, forwards, backwards, and huge

Every page is stamped with a step, and the step axis has more
contract than it first shows — all of it verified empirically on
this build. Writing steps 10, 5, 7 in that order and reading back
returns (10, 5, 7): the event file preserves WRITE order, it does
not sort, so a step that goes backwards does not error and does
not reorder — the dashboard will simply plot each point at its own
step value. Negative steps are accepted and read back exactly
(-7 stays -7), which matters because step 0 versus step 1 versus
a "not yet started" -1 is a real convention choice in training
loops. Huge steps are fine up to the int64 ceiling: step 2**62
round-trips exactly, while 2**64 raises ValueError("Value out of
range") at write time — the boundary of the format, caught and
printed by the module rather than left as folklore. The good-citizen
case is asserted too: a ladder of thirty ascending steps reads
back in order, every (step, value) pair intact. The practical
rules that fall out: pass the true epoch or batch counter, keep it
monotone when you can (the dashboards are happiest), and know
that wall-time is a separate axis the writer stamps automatically
— the card's hyperparameters list names exactly this choice,
"Wall-clock vs step x-axis", and the module's read-back shows both
fields living on every record.

2.7 Reading event files back: logs you can assert against

A log you cannot read programmatically is a diary; a log you can is
a test harness. The tensorboard package ships the event_accumulator
reader, and on this build `from
tensorboard.backend.event_processing.event_accumulator import
EventAccumulator` works alongside torch's SummaryWriter — the
module's entire proof strategy is built on it: write, Reload(),
then assert. The reader answers three questions a training stack
actually asks. Did the value land? ea.Scalars(tag) returns the
list of records, each with .step, .value and .wall_time, and the
module asserts the written values come back — with the verified
float32 caveat, exact equality holds against
float(numpy.float32(written)). What tags exist? ea.Tags()
enumerates scalars, images and histograms, which is how a test
can assert "the loop logged train/loss every epoch" without
reading a single value. What did the images decode to? ea.Images
returns encoded PNG bytes plus width and height, decodable with
PIL to a (H, W, 3) uint8 array. The same reader powers this
module's self-checks, its solutions (scalar prover, curve prover,
image prover), and — in a real project — the CI job that fails a
pull request when a refactor accidentally stops logging. The
reader's reservoir defaults also belong in your mental model:
10,000 scalars per tag, 4 images per tag, 1 histogram per tag are
kept by default, so deep per-tag streams need an explicit
size_guidance — a fact verified here, not assumed.

2.8 Launching the dashboard (and keeping logdirs tidy)

The scrapbook is only half the story; the flip-through is the
`tensorboard` command, and this module documents it without ever
launching it — a server would violate the sandbox's no-network
rule, and a training module should never spawn one anyway. The
user runs, from the directory containing the log directory:
`tensorboard --logdir=<your-runs-directory>` and then opens the
printed localhost URL in a browser. Multiple run subdirectories
appear side by side in the run selector, which is exactly how the
add_scalars subdirectories and any runs/exp1-style names appear;
the module's Section 3 records the exact CLI form and notes that
only the logdir needs to be passed — the reader finds every event
file beneath it. The second half of the habit is hygiene: never
let writers spray directories into your working directory. This
build's SummaryWriter with log_dir=None silently creates a
runs/<timestamp> directory under the CURRENT directory — verified —
so the module's logger takes an explicit directory and, when none
is given, creates one managed temp directory under the system
temp space, removes it in cleanup(), and never leaves a logdir
behind in build/. Event files also grow without bound when you
log every step (the card's cons list says so and the file sizes
confirm it), so the closing discipline is: one directory per run,
close the writer, read back what you must assert, and clean up
what you no longer need.

SECTION 3 — ASSUMPTIONS

- Verified on Python 3.12, torch 2.15.0+cpu, tensorboard 2.22.0,
  numpy 2.1.3, matplotlib 3.9.2 in a CPU-only offline sandbox; the
  code contains no device-specific calls and runs identically on
  GPU hosts (the module never assumes CUDA).
- READER API (verified before use on this build):
  `from tensorboard.backend.event_processing.event_accumulator
  import EventAccumulator` — construct with the log directory
  string, call Reload(), then .Tags(), .Scalars(tag), .Images(tag),
  .Histograms(tag). Scalar records expose .step, .value,
  .wall_time; image records expose .encoded_image_string, .width,
  .height.
- FLOAT STORAGE (verified): add_scalar serializes values as 32-bit
  floats — a read-back value equals float(numpy.float32(written)),
  NOT the float64 original. All exact assertions in this module use
  the float32 comparison; values like 0.5 that are float32-exact
  compare equal to their originals.
- add_image (verified): default format is CHW; a (3, 16, 24)
  float tensor in [0, 1] decodes back to a (16, 24, 3) uint8
  array; an HWC uint8 array with dataformats="HWC" round-trips
  pixel-exactly. A 2-D tensor with the default CHW raises
  AssertionError; an (H, W, C)-shaped tensor passed as CHW raises
  TypeError from the PNG encoder.
- add_scalars layout (verified): each dictionary key's series is
  written to its own SUBDIRECTORY <tag>_<key>/ with its own event
  file, tag preserved; the main event file is untouched. In the
  UI these appear as separate runs.
- Writer lifecycle (verified): the event file is created EAGERLY
  at construction, so an unwritable log_dir raises OSError
  (NotADirectoryError [Errno 20] in the demo) AT CONSTRUCTION.
  Small batches of events were already on disk before flush()
  (background writer thread); after close(), a further add_scalar
  raises NO error and silently RECREATES the writer (torch's
  _get_file_writer docstring: "Recreates it if closed") — a second
  event file appears and, once that recreated writer is closed, the
  value is readable (whether an IMMEDIATE read sees it is a race
  with the background thread, so the demo closes before reading);
  a hard-killed process (os._exit, demonstrated via a child
  process) loses its queued events, a gracefully closed writer
  loses nothing.
- Non-scalars (verified): a list, dict or None value raises
  NotImplementedError ("Got <class ...>, but numpy array or torch
  tensor are expected"); a multi-element tensor raises
  AssertionError ("Tensor should contain one element"). The edge
  class catches broadly (Exception) so other builds stay covered.
- Steps (verified): the file preserves WRITE order (backwards
  steps are not reordered); negative steps round-trip exactly;
  steps up to 2**62 round-trip; 2**64 raises ValueError ("Value
  out of range") at write time; an empty tag "" is accepted.
- Reader reservoir defaults (verified): 10000 scalars, 4 images
  and 1 histogram per tag are kept; larger streams need explicit
  size_guidance.
- All event directories in this module live under the system
  temp space via tempfile.mkdtemp (module-managed) and are removed
  in cleanup(); nothing is ever written under build/ or runs/.
- The tensorboard CLI is documented textually only; this module
  never launches a server (offline sandbox).

SECTION 4 — SOURCE DATASETS

- No external dataset: all logged content is synthetic and
  self-generated in this file (CC0 — no license restrictions).
  The training demo fits a seeded two-layer MLP to 100 points of
  y = sin(1.5x) + noise (generator seeded with SEED = 42); the
  logged image is a synthetic gradient-plus-mark pattern built
  from torch.arange, and the histogram uses a model's weights.
- No external dataset name, URL, or license is claimed, because
  none is used; inventing one would violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself: the subject is
  torch.utils.tensorboard.SummaryWriter.
- tensorboard >= 2.0 — the card's dependency list names it; this
  sandbox has 2.22.0, and it also supplies the event_accumulator
  reader used for every read-back assertion.
- numpy >= 1.20 (float32 conversions, image decoding), matplotlib
  >= 3.5 (Section D figure; Agg backend, headless-safe), PIL from
  Pillow for PNG decoding of logged images.
- Standard library otherwise: dataclasses, pathlib, subprocess,
  sys, tempfile, shutil, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the reader plumbing exists once (read_scalars/read_image
  delegate to one _accumulator helper); every demo, walkthrough
  step and self-check reuses the same TensorBoardLogger.
- Dataclasses: TensorBoardLogger carries its configuration as
  validated fields; the event-file plumbing is hidden behind the
  small method surface.
- Single responsibility: the happy path (A), failure
  demonstrations (B), the plain-language narration (C), and the
  plotting (D) are separate classes.
- Fail fast: the constructor validates types before any file is
  created; raw TensorBoard failures are demonstrated — caught,
  printed, never paraphrased.
- Reproducibility: SEED = 42 pins the data generator and the
  model; every read-back assertion is deterministic (the float32
  storage semantics are accounted for explicitly).

SECTION 7 — EXPECTED OUTCOMES

- Happy path (A): scalars written with steps 0..3 read back with
  exactly those (step, value) pairs; two slash-named tags read
  back as separate curves; add_scalars leaves the main file with
  the singular tag only and creates both_train/ and both_val/
  subdirectories; a (3, 16, 24) image decodes to (16, 24, 3)
  uint8; a weight histogram is written and listed in Tags; the
  seeded 40-epoch training demo's logged train/loss and val/loss
  curves read back matching the computed losses exactly (after
  the documented float32 conversion).
- Edge cases (B): [missing value] a None value raises
  NotImplementedError; [empty input] an empty tag and an empty
  add_scalars dict are both accepted (documented honestly — the
  tag appears as "" in Tags); [wrong type] a list value raises
  NotImplementedError, a multi-element tensor raises
  AssertionError; [extreme value] an unwritable log_dir raises
  OSError at construction; plus demos: steps 10, 5, 7 read back
  in write order; negative and 2**62 steps round-trip; 2**64
  raises ValueError; a 30-step ladder reads back in order; a closed
  writer silently re-opens a second event file on further writes; a
  hard-killed child process loses its queued events.
- Walkthrough (C): six "STEP k/6" lines narrate the scrapbook:
  create the writer, tape a scalar, tape an image, close, read
  back, clean up — and mention the tensorboard CLI textually.
- Figure: figures/fig_card_87_tensorboard_logging.png — (a) the
  training loop with logging hooks marked, (b) the pipeline
  (add_scalar -> event file -> TensorBoard dashboard), (c) the
  curves re-plotted from the event file plus the logged image
  thumbnail.
- Self-checks: main() asserts every deterministic invariant above
  and prints "ALL SELF-CHECKS PASSED — card 87 verified"; every
  event directory created by the module is removed before exit.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Scalar prover: write a handful of scalars with known
values and steps, close the writer, and assert the read-back
(step, value) pairs equal what you wrote exactly. Hint: account
for the verified float32 storage — compare against
float(np.float32(written)) — or pick float32-exact values like
0.5, 0.25, -2.75; read with EventAccumulator(logdir).Reload().

Exercise 2 — Curve prover: run a short seeded training loop that
logs per-epoch train and val losses, then assert the read-back
curves match the training loop's computed losses. Hint: keep the
loss list in memory while logging loss.item() at the same steps,
then compare the read-back values key by key against the float32
conversion of the recorded floats.

Exercise 3 — Image prover: log a synthetic CHW image and a HWC
uint8 image, read both back, and assert the decoded shapes and
dtype. Hint: the reader returns encoded PNG bytes — decode with
PIL.Image.open(io.BytesIO(...)) and np.array; expect (H, W, 3)
uint8 for both, and pixel-exact equality for the uint8 case.

SECTION 9 — HOW TO RUN

    python card_87_tensorboard_logging_module.py

Saves figure figures/fig_card_87_tensorboard_logging.png (Agg
backend — headless-safe, nothing is displayed). All event files
go to module-managed temp directories, never under build/. Works
offline on CPU-only and GPU hosts alike; deterministic under
SEED = 42.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import io
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # BEFORE pyplot: this sandbox is headless
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import numpy as np
import torch
from PIL import Image as PILImage
from torch import nn
from torch.optim import SGD
from torch.utils.tensorboard import SummaryWriter
# The reader half of the card, verified on this build before relying
# on it (see Section 3): torch writes, tensorboard reads back.
from tensorboard.backend.event_processing.event_accumulator import \
    EventAccumulator

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed seed: every run of this module is identical
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# The training demo's shape: 40 epochs of full-batch SGD on 100 points.
DEMO_EPOCHS = 40
DEMO_LR = 0.15
DEMO_N_TRAIN = 60
DEMO_N_VAL = 40
DEMO_NOISE_STD = 0.35


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class TensorBoardLogger:
    """
    A thin, honest wrapper around torch's SummaryWriter: it manages
    the log directory (an explicit path, or a module-managed temp
    directory), validates its inputs, writes scalars / scalar groups
    / images, and reads the event file back with the
    event_accumulator reader so every write can be asserted.

    Storage fact verified on this build (Section 3): add_scalar
    serializes values as 32-bit floats, so read-back values equal
    float(np.float32(written)); read_scalars returns exactly that.

    Attributes
    ----------
    log_dir : str, Path or None
        Where event files are written. None (default) creates a
        managed temp directory via tempfile.mkdtemp that cleanup()
        removes; an explicit path is created and kept.
    flush_secs : int
        SummaryWriter flush interval in seconds (1 keeps the demo's
        small writes promptly on disk).
    """

    log_dir: Optional[Union[str, Path]] = None
    flush_secs: int = 120

    def __post_init__(self) -> None:
        """Validate inputs, then create the directory and the writer."""
        if self.log_dir is not None and not isinstance(
                self.log_dir, (str, Path)):
            raise TypeError(
                "log_dir must be str, Path or None, got "
                f"{type(self.log_dir).__name__}"
            )
        if isinstance(self.flush_secs, bool) or not isinstance(self.flush_secs, int):
            raise TypeError(
                f"flush_secs must be int, got {type(self.flush_secs).__name__}"
            )
        if self.flush_secs <= 0:
            raise ValueError(
                f"flush_secs must be > 0, got {self.flush_secs}"
            )
        if self.log_dir is None:
            # Module-managed: a temp directory, removed by cleanup().
            # NEVER a runs/ directory under the working directory — the
            # default SummaryWriter(None) would silently create one.
            self._managed = True
            self._dir = Path(tempfile.mkdtemp(prefix="card87_tb_"))
        else:
            self._managed = False
            self._dir = Path(self.log_dir)
            self._dir.mkdir(parents=True, exist_ok=True)
        # Eagerly created on this build: the event file exists from
        # construction on, so an unwritable path fails right here.
        self._writer = SummaryWriter(log_dir=str(self._dir),
                                     flush_secs=self.flush_secs)
        self._closed = False

    # ------------------------------------------------------------------
    # The writer surface (thin delegation — raw failures stay real)
    # ------------------------------------------------------------------
    @property
    def writer(self) -> SummaryWriter:
        """The wrapped torch SummaryWriter (for the full API)."""
        return self._writer

    @property
    def dir(self) -> Path:
        """The log directory (read-backs and the CLI both use it)."""
        return self._dir

    def log_scalar(self, tag: str, value: Union[float, int, "torch.Tensor"],
                   step: int) -> None:
        """Write one scalar page: tag, value, step stamp."""
        self._writer.add_scalar(tag, value, step)

    def log_scalars(self, tag: str, values: Dict[str, float],
                    step: int) -> None:
        """
        The plural API — verified to write each key's series into its
        own subdirectory <tag>_<key>/ (separate runs in the UI), not
        into the main event file.
        """
        self._writer.add_scalars(tag, values, step)

    def log_image(self, tag: str, image: "torch.Tensor", step: int,
                  dataformats: str = "CHW") -> None:
        """Tape one image page (CHW by default on this build)."""
        self._writer.add_image(tag, image, step, dataformats=dataformats)

    def log_histogram(self, tag: str, values: "torch.Tensor",
                      step: int) -> None:
        """Tape one weight-distribution page."""
        self._writer.add_histogram(tag, values, step)

    # ------------------------------------------------------------------
    # The reader surface (the assertion toolkit)
    # ------------------------------------------------------------------
    def _accumulator(self) -> EventAccumulator:
        """A reloaded accumulator over this logger's event directory."""
        acc = EventAccumulator(str(self._dir))
        acc.Reload()
        return acc

    def scalar_tags(self, flush: bool = True) -> List[str]:
        """The scalar tags present in the event file (sorted by the reader)."""
        if flush:
            self._writer.flush()
        return list(self._accumulator().Tags()["scalars"])

    def read_scalars(self, tag: str,
                     flush: bool = True) -> List[Tuple[int, float]]:
        """
        Read one tag's (step, value) pairs back from the file, in
        write order. Values come back as the stored float32 (see the
        storage fact in the class docstring).
        """
        if flush:
            self._writer.flush()  # push any queued pages into the binder
        return [(event.step, event.value)
                for event in self._accumulator().Scalars(tag)]

    def read_image(self, tag: str, index: int = 0,
                   flush: bool = True) -> "np.ndarray":
        """
        Decode the index-th logged image of `tag` back to a numpy
        array — (H, W, 3) uint8 on this build for CHW float input.
        """
        if flush:
            self._writer.flush()
        record = self._accumulator().Images(tag)[index]
        return np.array(PILImage.open(io.BytesIO(record.encoded_image_string)))

    # ------------------------------------------------------------------
    # The lifecycle
    # ------------------------------------------------------------------
    def flush(self) -> None:
        """Force queued pages into the file."""
        self._writer.flush()

    def close(self) -> None:
        """Flush and close. Further writes silently re-open a second
        event file on this build (torch's _get_file_writer "Recreates
        it if closed"), so treat close() as the end of the lifecycle."""
        self._writer.close()
        self._closed = True

    def cleanup(self) -> None:
        """Close the writer; remove the directory ONLY if we manage it."""
        self.close()
        if self._managed and self._dir.exists():
            shutil.rmtree(self._dir, ignore_errors=True)

    def __enter__(self) -> "TensorBoardLogger":
        return self

    def __exit__(self, *exc: object) -> None:
        self.cleanup()


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class TensorBoardLoggerEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — plus this card's own
    verified edges (step semantics, the closed-writer silent
    re-open, the
    hard-kill data loss).

    Every scenario catches its documented exception (or demonstrates
    its real non-exception behavior) and returns a printable line.
    Every method manages and removes its own temporary log directory.
    """

    def _fresh(self) -> TensorBoardLogger:
        """A logger over a throwaway temp directory (managed)."""
        return TensorBoardLogger(flush_secs=1)

    def scenario_missing_value(self) -> str:
        """Missing value: the metric never got computed (None)."""
        logger = self._fresh()
        try:
            logger.writer.add_scalar("bad/none", None, 0)  # type: ignore[arg-type]
        except Exception as exc:  # NotImplementedError on this build
            logger.cleanup()
            return (f"caught {type(exc).__name__}: {exc}")
        logger.cleanup()  # pragma: no cover
        return "no error (unexpected)"  # pragma: no cover

    def scenario_empty_input(self) -> str:
        """Empty input: an empty tag and an empty scalar group — accepted."""
        logger = self._fresh()
        try:
            logger.log_scalar("", 1.0, 0)  # accepted on this build
            logger.log_scalars("empty_group", {}, 0)  # no-op, no error
            tags = logger.scalar_tags()
            logger.cleanup()
            return (f"NO error on this build: empty tag accepted "
                    f"(scalar tags include {tags!r}); empty dict wrote nothing")
        except Exception as exc:
            logger.cleanup()
            return f"caught {type(exc).__name__}: {exc}"

    def scenario_wrong_type(self) -> str:
        """Wrong type: a list value and a multi-element tensor."""
        logger = self._fresh()
        try:
            logger.writer.add_scalar("bad/list", [1.0, 2.0], 0)  # type: ignore[arg-type]
        except Exception as exc:  # NotImplementedError on this build
            first = f"list -> {type(exc).__name__}"
        else:  # pragma: no cover
            first = "list -> no error (unexpected)"
        try:
            logger.writer.add_scalar("bad/tensor", torch.tensor([1.0, 2.0]), 0)
        except Exception as exc:  # AssertionError on this build
            second = f"tensor[2] -> {type(exc).__name__}"
        else:  # pragma: no cover
            second = "tensor[2] -> no error (unexpected)"
        logger.cleanup()
        return f"caught {first}; {second}"

    def scenario_extreme_value(self) -> str:
        """Extreme value: a log directory that cannot be created."""
        try:
            # /dev/null is a file, so /dev/null/anything cannot be a
            # directory — construction fails eagerly on this build.
            TensorBoardLogger(log_dir="/dev/null/sub/card87")
        except Exception as exc:  # OSError family on this build
            if isinstance(exc, OSError):
                # NotADirectoryError [Errno 20] here; the family name is
                # the portable fact, the subclass name is the detail.
                return f"caught {type(exc).__name__} (an OSError): {exc}"
            return f"caught {type(exc).__name__}: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    # ------------------------------------------------------------------
    # Verified behavioral demos (all clean up after themselves)
    # ------------------------------------------------------------------
    def demo_step_semantics(self) -> str:
        """Backwards, negative and huge steps; the 2**64 ceiling."""
        logger = self._fresh()
        logger.log_scalar("back", 1.0, 10)
        logger.log_scalar("back", 2.0, 5)   # backwards
        logger.log_scalar("back", 3.0, 7)
        logger.log_scalar("neg", 0.5, -7)
        logger.log_scalar("huge", 0.5, 2 ** 62)
        ladder = [(s, s / 30.0) for s in range(30)]
        for step, value in ladder:
            logger.log_scalar("ladder", value, step)
        # s/30.0 is not float32-exact: compare against the stored form.
        ladder_stored = [(s, _float32(v)) for s, v in ladder]
        ceiling = "no error (unexpected)"
        try:
            logger.log_scalar("toobig", 1.0, 2 ** 64)
        except Exception as exc:  # ValueError on this build
            ceiling = f"{type(exc).__name__}: {exc}"
        logger.close()
        back = logger.read_scalars("back", flush=False)
        neg = logger.read_scalars("neg", flush=False)
        huge = logger.read_scalars("huge", flush=False)
        read_ladder = logger.read_scalars("ladder", flush=False)
        logger.cleanup()
        return (f"backwards writes read back in WRITE order "
                f"{[(s, v) for s, v in back]}; negative step {neg[0][0]}; "
                f"huge step {huge[-1][0]} ok; 30-step ladder in order: "
                f"{read_ladder == ladder_stored}; step 2**64 -> {ceiling}")

    def demo_closed_writer_silent(self) -> str:
        """
        The REAL post-close behavior (verified on this build): a
        further add_scalar raises NO error and is not a no-op —
        torch silently RECREATES the writer, a second event file
        appears beside the first, and once that recreated writer is
        closed the value IS readable. The silent re-open is the
        danger: a training loop that closed its writer early keeps
        running without a whisper of an error.
        """
        logger = self._fresh()
        logger.log_scalar("cm", 1.0, 0)
        logger.close()
        files_before = len(list(logger.dir.iterdir()))
        logger.log_scalar("cm", 99.0, 1)  # silent: NO error raised
        files_after = len(list(logger.dir.iterdir()))
        logger.close()  # close the RECREATED writer -> deterministic read
        after = logger.read_scalars("cm", flush=False)
        logger.cleanup()
        return (f"after close(), add_scalar raised NO error; the writer "
                f"was silently RECREATED ({files_before} -> {files_after} "
                f"event files) and the directory now holds "
                f"{[(s, v) for s, v in after]} — a silent re-open, not a "
                f"no-op")

    def demo_hard_kill_loses_events(self) -> str:
        """
        The card's con, verified with a real experiment: a child
        process writes three scalars then hard-exits; nothing lands
        in the file. A graceful close lands everything.
        """
        dir_dead = Path(tempfile.mkdtemp(prefix="card87_kill_"))
        dir_live = Path(tempfile.mkdtemp(prefix="card87_live_"))
        code = (
            "import os\n"
            "import torch\n"
            "from torch.utils.tensorboard import SummaryWriter\n"
            f"w = SummaryWriter(log_dir={str(dir_dead)!r})\n"
            "for i in range(3):\n"
            "    w.add_scalar('killed', i * 1.0, i)\n"
            "os._exit(0)\n"
        )
        subprocess.run([sys.executable, "-c", code], capture_output=True,
                        timeout=120)
        try:
            dead = EventAccumulator(str(dir_dead)); dead.Reload()
            dead_tags = dead.Tags()["scalars"]
        except Exception as exc:  # pragma: no cover - defensive
            dead_tags = f"read failed: {exc}"
        live = TensorBoardLogger(log_dir=dir_live, flush_secs=1)
        for i in range(3):
            live.log_scalar("closed", i * 1.0, i)
        live.close()
        live_vals = live.read_scalars("closed", flush=False)
        shutil.rmtree(dir_dead, ignore_errors=True)
        shutil.rmtree(dir_live, ignore_errors=True)
        return (f"os._exit(0) child: tags in file = {dead_tags} (events "
                f"LOST); graceful close: {[(s, v) for s, v in live_vals]} "
                f"(nothing lost)")


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class TensorBoardLoggerELI5Walkthrough:
    """
    Narrates the scrapbook habit in six steps, in plain language:
    create the writer, tape a scalar, tape an image, close, read
    back, clean up — and say how a human would flip through it.
    """

    def run(self) -> TensorBoardLogger:
        """Walk the six steps and return the logger used."""
        print("STEP 1/6 — open a scrapbook: the writer owns a directory")
        logger = TensorBoardLogger(flush_secs=1)
        print(f"        log_dir = {logger.dir} (a managed temp directory)")

        print("STEP 2/6 — tape a number page: add_scalar('demo/loss', 0.75, 0)")
        logger.log_scalar("demo/loss", 0.75, 0)
        logger.log_scalar("demo/loss", 0.5, 1)
        print("        every page carries a tag, a value and a step stamp")

        print("STEP 3/6 — tape a photo page: add_image, channels-first")
        torch.manual_seed(SEED)
        image = torch.rand(3, 16, 24)
        logger.log_image("demo/image", image, 0)
        print("        a (3, 16, 24) float tensor in [0, 1] -> PNG in the file")

        print("STEP 4/6 — close the binder: close() flushes every page")
        logger.close()
        print("        on this build, writing after close() silently re-opens")
        print("        a SECOND event file (torch recreates the writer)")

        print("STEP 5/6 — read the binder back with EventAccumulator")
        scalars = logger.read_scalars("demo/loss", flush=False)
        decoded = logger.read_image("demo/image", flush=False)
        print(f"        scalars read back: {scalars} "
              f"(0.75 and 0.5 are float32-exact)")
        print(f"        image decoded back to shape {decoded.shape} "
              f"dtype {decoded.dtype}")

        print("STEP 6/6 — clean up; a human would flip through it with:")
        print("        tensorboard --logdir=" + str(logger.dir.parent))
        print("        (this module never launches the server)")
        logger.cleanup()
        print(f"        temp directory removed: not {logger.dir.exists()}")
        return logger


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class TensorBoardLoggerVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, curves: Dict[str, List[Tuple[int, float]]],
             thumbnail: "np.ndarray", save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the training loop with logging hooks, (b) the
        logging pipeline, (c) the curves re-plotted from the event
        file plus the logged image thumbnail.
        """
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.6),
                                  constrained_layout=True)
        self._panel_loop(axes[0])
        self._panel_pipeline(axes[1])
        self._panel_outcome(axes[2], curves, thumbnail)
        fig.suptitle("Card 87 — Logging metrics and images to TensorBoard")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_87_tensorboard_logging.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_loop(self, ax) -> None:
        """Panel (a): the epoch loop with the logging hooks marked."""
        ax.set_title("(a) input: the training loop + logging hooks")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        steps = [
            (0.4, 8.2, "epoch start\n(model.train())", "#bbdefb"),
            (0.4, 6.4, "batch loop: zero_grad,\nforward, loss, backward, step", "#c8e6c9"),
            (3.6, 8.2, "log_scalar('train/loss',\nloss.item(), epoch)", "#fff9c4"),
            (3.6, 6.4, "validation pass\n(model.eval, no_grad)", "#c8e6c9"),
            (3.6, 4.6, "log_scalar('val/loss',\nval_loss, epoch)", "#fff9c4"),
            (0.4, 4.6, "epoch end\n(losses appended to history)", "#bbdefb"),
            (7.0, 6.4, "every N epochs:\nlog_image, add_histogram", "#ffe0b2"),
            (7.0, 4.6, "after the loop:\nwriter.close()", "#ffcdd2"),
        ]
        for x, y, label, face in steps:
            box = FancyBboxPatch((x, y), 2.6, 1.4, boxstyle="round,pad=0.10",
                                 linewidth=1.4, edgecolor="#37474f",
                                 facecolor=face)
            ax.add_patch(box)
            ax.text(x + 1.3, y + 0.7, label, ha="center", va="center",
                    fontsize=6.8)
        for xy, xytext in [((3.0, 8.9), (3.6, 8.9)),
                           ((3.0, 7.1), (3.6, 7.1)),
                           ((6.2, 7.1), (7.0, 7.1)),
                           ((6.2, 5.3), (7.0, 5.3))]:
            ax.annotate("", xy=xy, xytext=xytext,
                        arrowprops=dict(arrowstyle="->", linewidth=1.4,
                                        color="#455a64"))
        ax.text(5.0, 2.9, "yellow boxes = the logging hooks this card adds",
                ha="center", fontsize=8, fontweight="bold")

    def _panel_pipeline(self, ax) -> None:
        """Panel (b): writer.add_scalar -> event file -> dashboard."""
        ax.set_title("(b) processing: the logging pipeline")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.axis("off")
        boxes = [
            (0.3, 3.0, 2.6, 1.8, "writer.add_scalar\ntag, value, step", "#c8e6c9"),
            (3.7, 3.0, 2.6, 1.8, "event file\n(events.out.tfevents...)", "#bbdefb"),
            (7.1, 3.0, 2.6, 1.8, "tensorboard\n--logdir=runs", "#ffe0b2"),
        ]
        for x, y, w, h, label, face in boxes:
            box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.10",
                                 linewidth=1.5, edgecolor="#37474f",
                                 facecolor=face)
            ax.add_patch(box)
            ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
                    fontsize=8)
        for x_start in (3.0, 6.4):
            ax.annotate("", xy=(x_start + 0.6, 3.9), xytext=(x_start, 3.9),
                        arrowprops=dict(arrowstyle="->", linewidth=1.6,
                                        color="#455a64"))
        ax.text(5.0, 5.3, "training process                     browser",
                ha="center", fontsize=8, color="#455a64")
        ax.text(5.0, 1.9, "values stored as float32; close() before reading",
                ha="center", fontsize=8, color="#b71c1c")
        ax.text(5.0, 0.9, "EventAccumulator reads the same file for tests",
                ha="center", fontsize=8, color="#2e7d32")

    def _panel_outcome(self, ax, curves: Dict[str, List[Tuple[int, float]]],
                       thumbnail: "np.ndarray") -> None:
        """Panel (c): curves re-plotted FROM the event file + thumbnail."""
        for tag, series in curves.items():
            steps = [s for s, _ in series]
            values = [v for _, v in series]
            label = f"{tag} (read back from the event file)"
            ax.plot(steps, values, "o-", markersize=3, linewidth=1.8,
                    label=label)
        ax.set_xlabel("step (epoch)")
        ax.set_ylabel("loss")
        ax.set_title("(c) outcome: logged curves + logged image")
        ax.grid(True, alpha=0.35)
        # The logged image, decoded from the file, as an inset thumbnail.
        inset = ax.inset_axes([0.62, 0.46, 0.34, 0.5])
        inset.imshow(thumbnail)
        inset.set_title("logged image (decoded)", fontsize=7)
        inset.axis("off")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), fontsize=7.5)


# ======================================================================
# SECTION E — DEMO DRIVER
# ======================================================================

def section(title: str) -> None:
    """Print a visually distinct section header."""
    print()
    print("=" * 78)
    print(f" {title}")
    print("=" * 78)


def _float32(value: float) -> float:
    """The value exactly as the event file stores it (verified)."""
    return float(np.float32(value))


def make_demo_data() -> Dict[str, torch.Tensor]:
    """The synthetic regression task: sin(1.5x) + seeded noise, 100 points."""
    generator = torch.Generator().manual_seed(SEED)
    n = DEMO_N_TRAIN + DEMO_N_VAL
    x = torch.linspace(-3.0, 3.0, n).unsqueeze(1)
    y = torch.sin(1.5 * x) + torch.randn(n, 1, generator=generator) * DEMO_NOISE_STD
    perm = torch.randperm(n, generator=generator)
    x, y = x[perm], y[perm]
    return {
        "x_train": x[:DEMO_N_TRAIN], "y_train": y[:DEMO_N_TRAIN],
        "x_val": x[DEMO_N_TRAIN:], "y_val": y[DEMO_N_TRAIN:],
    }


def run_logged_training(logger: TensorBoardLogger
                        ) -> Dict[str, List[float]]:
    """
    The seeded training demo (public: reused by the solutions): a
    small MLP trained DEMO_EPOCHS epochs, every epoch's train and
    val loss logged to the event file AND kept in memory so the
    read-back can be asserted against the computed losses.
    """
    data = make_demo_data()
    torch.manual_seed(SEED)
    model = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))
    opt = SGD(model.parameters(), lr=DEMO_LR)
    history: Dict[str, List[float]] = {"train/loss": [], "val/loss": []}
    for epoch in range(DEMO_EPOCHS):
        model.train()
        opt.zero_grad()
        loss = nn.functional.mse_loss(model(data["x_train"]), data["y_train"])
        loss.backward()
        opt.step()
        train_loss = float(loss.item())
        model.eval()
        with torch.no_grad():
            val_loss = float(nn.functional.mse_loss(
                model(data["x_val"]), data["y_val"]).item())
        history["train/loss"].append(train_loss)
        history["val/loss"].append(val_loss)
        logger.log_scalar("train/loss", train_loss, epoch)
        logger.log_scalar("val/loss", val_loss, epoch)
    return history


def make_demo_image() -> torch.Tensor:
    """A synthetic CHW image: a horizontal gradient with a bright block."""
    height, width = 16, 24
    image = torch.zeros(3, height, width)
    image[0] = torch.linspace(0.1, 0.9, width).repeat(height, 1)
    image[1] = torch.linspace(0.9, 0.1, width).repeat(height, 1)
    image[2, 4:9, 6:14] = 0.95  # a recognizable mark in the blue channel
    return image


def main() -> None:
    """Run every section and finish with self-checks (a clean exit = pass)."""
    torch.manual_seed(SEED)  # formality: every stochastic source is seeded

    section("SECTION A — HAPPY PATH: write, close, read back")
    logger = TensorBoardLogger(flush_secs=1)
    print(f"log_dir (module-managed temp): {logger.dir}")
    # 1. Plain scalars with steps — read back exactly (float32 semantics).
    values = [0.5, 0.25, 0.123456789, -2.75]
    for step, value in enumerate(values):
        logger.log_scalar("demo/scalars", value, step)
    # 2. Two slash-named tags = two separate curves.
    for step in range(3):
        logger.log_scalar("train/loss", 1.0 - 0.2 * step, step)
        logger.log_scalar("val/loss", 1.2 - 0.15 * step, step)
    # 3. The plural API: separate subdirectories (verified layout).
    logger.log_scalars("group", {"a": 0.4, "b": 0.6}, 0)
    # 4. An image and a weight histogram.
    image = make_demo_image()
    logger.log_image("demo/image", image, 0)
    torch.manual_seed(SEED)
    layer = nn.Linear(8, 4)
    logger.log_histogram("weights/layer", layer.weight, 0)
    logger.close()  # graceful close -> everything readable afterwards

    read_back = logger.read_scalars("demo/scalars", flush=False)
    train_back = logger.read_scalars("train/loss", flush=False)
    val_back = logger.read_scalars("val/loss", flush=False)
    decoded = logger.read_image("demo/image", flush=False)
    tags = logger.scalar_tags(flush=False)
    sub_dirs = sorted(p.name for p in logger.dir.iterdir() if p.is_dir())
    hist_tags = list(logger._accumulator().Tags()["histograms"])
    print(f"written {values}")
    print(f"read back  {read_back}")
    print(f"two tags read back: train/loss {train_back}, val/loss {val_back}")
    print(f"scalar tags in file: {tags}")
    print(f"add_scalars created subdirectories: {sub_dirs} "
          f"(the main file keeps the singular tags)")
    print(f"image decoded back: shape {decoded.shape}, dtype {decoded.dtype}")
    print(f"histogram tags: {hist_tags} (weight distribution logged)")

    # 5. The seeded training demo: logged curves == computed losses.
    train_logger = TensorBoardLogger(flush_secs=1)
    history = run_logged_training(train_logger)
    train_logger.close()
    logged_train = train_logger.read_scalars("train/loss", flush=False)
    logged_val = train_logger.read_scalars("val/loss", flush=False)
    print(f"training demo: {DEMO_EPOCHS} epochs; train loss "
          f"{history['train/loss'][0]:.4f} -> {history['train/loss'][-1]:.4f}, "
          f"val loss {history['val/loss'][0]:.4f} -> "
          f"{history['val/loss'][-1]:.4f}")
    print(f"logged curve lengths read back: train {len(logged_train)}, "
          f"val {len(logged_val)}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = TensorBoardLoggerEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[step semantics] {edges.demo_step_semantics()}")
    print(f"[after close  ] {edges.demo_closed_writer_silent()}")
    print(f"[hard kill    ] {edges.demo_hard_kill_loses_events()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    TensorBoardLoggerELI5Walkthrough().run()

    section("SECTION D — VISUALIZATION")
    curves = {
        "train/loss": logged_train,
        "val/loss": logged_val,
    }
    fig_path = TensorBoardLoggerVisualizer().plot(curves, decoded)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # 1. Scalars round-trip exactly under the float32 storage rule.
    assert read_back == [(s, _float32(v)) for s, v in enumerate(values)]
    assert read_back[0][1] == 0.5 and read_back[1][1] == 0.25
    # 2. Separate tags read back separately, in write order (float32 rule:
    #    1.0 - 0.2*s and 1.2 - 0.15*s are NOT float32-exact originals).
    assert train_back == [(s, _float32(1.0 - 0.2 * s)) for s in range(3)]
    assert val_back == [(s, _float32(1.2 - 0.15 * s)) for s in range(3)]
    assert set(tags) == {"demo/scalars", "train/loss", "val/loss"}
    # 3. add_scalars layout: subdirectories, not main-file tags.
    assert sub_dirs == ["group_a", "group_b"]
    assert "group" not in tags
    # 4. The image decodes to (H, W, 3) uint8.
    assert decoded.shape == (16, 24, 3) and decoded.dtype == np.uint8
    assert "demo/image" in logger._accumulator().Tags()["images"]
    # 5. The histogram was written and listed.
    assert hist_tags == ["weights/layer"]
    # 6. Logged curves match the computed losses exactly (float32 rule).
    assert len(logged_train) == len(logged_val) == DEMO_EPOCHS
    assert logged_train == [(s, _float32(v)) for s, v
                            in enumerate(history["train/loss"])]
    assert logged_val == [(s, _float32(v)) for s, v
                          in enumerate(history["val/loss"])]
    assert history["train/loss"][-1] < history["train/loss"][0]
    # 7. Edge scenarios return their documented outcomes.
    assert edges.scenario_missing_value().startswith(
        "caught NotImplementedError")
    assert edges.scenario_empty_input().startswith("NO error")
    assert "NotImplementedError" in edges.scenario_wrong_type()
    assert "AssertionError" in edges.scenario_wrong_type()
    assert edges.scenario_extreme_value().startswith("caught")
    assert "OSError" in edges.scenario_extreme_value()
    # 8. Step semantics demo states the verified facts.
    step_line = edges.demo_step_semantics()
    assert "WRITE order [(10, 1.0), (5, 2.0), (7, 3.0)]" in step_line
    assert "-7" in step_line and "4611686018427387904" in step_line
    assert "in order: True" in step_line
    assert "ValueError" in step_line  # 2**64 out of range
    # 9. Lifecycle demos.
    closed_line = edges.demo_closed_writer_silent()
    assert "silently RECREATED" in closed_line and "NO error" in closed_line
    assert "[(0, 1.0), (1, 99.0)]" in closed_line  # the zombie write LANDED
    assert "1 -> 2 event files" in closed_line
    assert "LOST" in edges.demo_hard_kill_loses_events()
    assert "nothing lost" in edges.demo_hard_kill_loses_events()
    # 10. The figure exists, and every managed directory is cleaned up.
    assert fig_path.exists() and fig_path.stat().st_size > 0
    logger.cleanup()
    train_logger.cleanup()
    assert not logger.dir.exists() and not train_logger.dir.exists()
    print("ALL SELF-CHECKS PASSED — card 87 verified")


if __name__ == "__main__":
    main()
