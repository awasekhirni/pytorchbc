"""
====================================================================
 Module Card 38 — Saving and loading single tensors
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Packing a lunchbox is the card's own picture: torch.save puts a
tensor into a file, and torch.load takes it out again later — same
shape, same dtype, same values, nothing spilled. The lunchbox is
really a small zip bag with labelled compartments: one holds the raw
bytes of the numbers, another a note describing the tensor, and a few
small labels carry housekeeping such as the format version. Two
latches keep the unpacking safe and predictable: map_location
decides which table the lunch is unpacked onto (this module always
picks the CPU table), and weights_only refuses to unpack anything
that is not plain data, because a stranger's lunchbox could hide more
than food. This module packs a tensor, lists the compartments,
unpacks it, and compares every attribute before and after — then
shows what really happens when the file is missing, empty, torn, or
holds something torch was never meant to swallow.

SECTION 2 — USE CASES

2.1 Caching a preprocessed dataset tensor to disk

Raw data usually arrives in slow formats: CSV, JSON, or a folder of
small images that every experiment re-parses from scratch. Once
preprocessing is stable, the smart move is to parse once and cache
the result as a tensor: convert the whole dataset to one torch.Tensor,
call torch.save(tensor, "cache.pt"), and every later run starts with
torch.load("cache.pt") instead of re-reading thousands of small
files. The round trip preserves everything a tensor is: the values,
obviously, but also the shape, the dtype, the element count, and the
layout — even a non-contiguous transposed view saves and reloads
with its exact strides intact, as this module demonstrates
empirically. The card's first benchmark metric, file size versus
element count times dtype bytes, tells you what the cache really
costs: torch.save writes a zip container holding the raw byte payload
plus a few small bookkeeping entries, so the file is only slightly
larger than the raw bytes themselves. The pattern pays off most in
data loading: one sequential read of a single large file beats
opening a hundred thousand small ones by an order of magnitude on
most filesystems, and the loaded tensor lands in memory ready for
slicing with no parsing code in between. The module's
TensorSerializer.round_trip() is exactly this use case in miniature:
save, load, and a printed report comparing every attribute before and
after, asserted equal with torch.equal.

2.2 Saving a trained model's weights for deployment

A trained model is valuable precisely because it took time and
compute to build, and torch.save is the standard way to keep that
value. The professional pattern is to save the state_dict — an
ordered mapping from parameter names to tensors — rather than the
whole model object: a state_dict is just tensors and names, so it
loads into a freshly constructed model of the same architecture
without pickling the original class definition, which keeps
checkpoints portable across code refactors. A typical checkpoint is
a dictionary like one holding weights and bias tensors, saved with a
single torch.save call and restored with a single torch.load call;
this module demonstrates that dict-of-tensors round trip and asserts
every part survives. Deployment adds the card's map_location rule:
always load with map_location="cpu" (or the target device), because a
checkpoint saved on a GPU host otherwise asks the loading machine
for a CUDA device it may not have. The card's security note matters
even more in deployment: weights shipped to customers or pulled from
a shared bucket should always be loaded with weights_only=True,
which refuses to unpickle anything that is not plain data, closing
the arbitrary-code-execution hole of the legacy pickle path. The
module's happy path demonstrates both — the dict pattern loaded with
weights_only=True and map_location="cpu" — as the default shape of a
deployable checkpoint.

2.3 Storing intermediate features for an offline pipeline

Deep pipelines are full of expensive intermediate results: a frozen
encoder's output features for a whole corpus, embeddings computed per
batch, or a preprocessing chain whose output feeds several
downstream experiments. Recomputing those numbers for every
downstream run wastes exactly the same compute every time, so
pipelines cache them: the producer stage writes features.pt once
with torch.save, and every consumer stage loads it with torch.load.
The cache is transparent to the math because the round trip is exact
— torch.equal on the original and reloaded tensor holds with no
tolerance needed, and dtype, shape, and element count all survive,
which this module asserts attribute by attribute. Pipelines get an
extra benefit from the format: torch.save accepts any picklable
object, so a producer can store one dictionary with features, labels,
and a split name in a single file instead of three aligned files that
can drift out of sync. Versioning belongs in the same dictionary:
adding a metadata key with the pipeline version and a timestamp lets
a consumer detect a stale cache before quietly training on
mismatched features. The card's outcome field promises exactly this
— a file on disk and a restored tensor with the same shape and dtype
— and the module's round-trip report is the checklist a pipeline
author should print once before trusting a cache that hundreds of
later jobs will silently depend on.

2.4 One-file checkpoints: dictionaries of tensors and metadata

Real checkpoints are rarely a single tensor: a model has weights and
biases, an optimizer has momentum buffers, and training bookkeeping
needs an epoch counter and a learning rate. torch.save serializes
any picklable object, so the standard shape is one dictionary
holding everything: weights, bias, and a metadata dict such as
{"epoch": 3}. This module demonstrates that exact dictionary, and
the demonstration carries a security lesson: loading it with
weights_only=True — the safe form for any file you did not write
yourself — succeeds on this build, because plain tensors, strings,
ints, and nested dicts of them are on the allowlist; the epoch
counter costs nothing in safety. The same rule defines the boundary:
a custom class instance or a lambda is not on the allowlist, and
attempting to load one with weights_only=True fails with an
UnpicklingError explaining that the file can still be loaded with
weights_only=False, but only if you trust the source. That error
message, verified empirically in this module, is the visible edge of
the pickle risk the card lists among its cons: a .pt file is a
pickle stream inside a zip container, and unpickling untrusted data
can execute code. The professional habit follows directly: write
checkpoints as plain tensors and primitives inside dictionaries,
load them with weights_only=True and map_location set, and treat any
checkpoint that fails that load as untrusted until inspected.

2.5 map_location: loading GPU checkpoints on any host

The card lists the default device on load among its cons with good
reason: the surprise can be real. A file saved on a machine with a
GPU records the tensors' device as cuda:0; loading it on a laptop
without one used to be a hard error before torch grew friendlier
fallbacks, and loading on a different-GPU host can still land data
in places the script never asked for. The always-safe pattern, and
the one this module uses everywhere, is
torch.load(path, map_location="cpu"): the bytes land in host memory,
and the script decides explicitly whether and where to move them
afterwards. On a training host the same parameter is the remap
lever: load a CPU-prepared checkpoint straight onto the GPU with
map_location="cuda" and skip a needless hop through host memory.
The pattern pairs naturally with the version-probe habit from card
01: probe once which devices exist, then pass the target to
map_location, and the same script moves data sensibly on every
host — never a hard-coded device string. The module's round-trip
report records the device before and after as part of its attribute
comparison, so the demo shows the outcome rather than asserting it
in prose: on this CPU-only sandbox the device is cpu before and
after, and the remap code path is present and documented rather
than silently assumed. Cross-device correctness is a branch, never
a hard-coded string.

2.6 weights_only=True: the safe default and what it really blocks

Since PyTorch 2.6 the default of torch.load is weights_only=True,
and this module verifies that fact empirically instead of repeating
it: it saves a file containing an instance of a custom class and
loads it with no keyword at all, and the load fails with
UnpicklingError — the file can still be loaded, the error explains,
if you pass weights_only=False, which you should only do for files
you trust. That error is the boundary between data and code: a .pt
file is a pickle stream, and pickle can carry executable Python, so
loading a malicious checkpoint from a model zoo or a shared bucket
through the legacy path is arbitrary code execution on your
machine. The allowlist under weights_only=True covers exactly what
checkpoints should contain: tensors, primitive types such as ints,
floats, strings and booleans, and the standard containers nesting
them — which is why the state_dict pattern composes so cleanly with
the safe default. The module also demonstrates the positive side: a
dictionary mixing tensors with a metadata dict of ints and strings
loads fine under weights_only=True, so being safe costs a checkpoint
author nothing. The one-line habit the card's implementation note
prescribes — load anything untrusted with weights_only=True and
map_location="cpu" — is the default load call this module uses in
every demonstration, and the exercise set drills it until it is
muscle memory.

2.7 Inside the .pt file: the zip container

Calling it a .pt file undersells what torch.save writes: the format
is a zip archive, and Python's standard zipfile module opens it
like any other. Listing the entries — the pickle stream describing
the saved objects, the raw byte payload of the first storage, the
format-version bookkeeping, and low-level portability hints such as
byteorder and storage alignment — turns the file from a magic black
box into a small, inspectable structure, and this module lists the
real entries of a file it just wrote. The zip wrapping explains two
practical behaviors. First, corruption fails in specific and
different ways: a file of garbage bytes dies early on this build
with a low-level error, while a truncated real archive dies in the
zip reader complaining about a missing central directory — the
module demonstrates both and catches them broadly, because the
exact exception class is an implementation detail that varies across
torch versions. Second, overhead is small and predictable: the file
is the tensor's raw bytes plus a few hundred bytes of container
entries, which is why the card's benchmark metric compares file
size against element count times dtype size. Inspecting the
container once, with three lines of zipfile, is the fastest way for
a beginner to stop fearing the format — and to recognize corruption
later, when a text dump shows a file that is not a zip at all.

2.8 Surviving corrupted files: guards instead of crashes

Files rot: interrupted writes leave truncated archives, bit flips
corrupt headers, and a path can point at the wrong thing entirely —
a directory, a zero-byte file, a file that does not exist. A
pipeline that crashes on the first bad cache is fragile; a
professional one fails softly, logs, and moves on. The module's
safe_load pattern is the guard: wrap torch.load in a try that
catches broadly, return None on any failure, and let the caller
decide whether to recompute the cache, restore a backup, or abort.
The demonstrations cover the real failure shapes verified on this
build: a nonexistent path raises FileNotFoundError, a zero-byte file
raises EOFError, garbage bytes raise an IndexError deep in the
archive reader, a truncated archive raises a RuntimeError from the
zip layer, and pointing torch.load at a non-seekable type such as an
int raises AttributeError — an exception class nobody would guess
from the documentation, which is exactly why the guard catches
broadly instead of by name. The companion habit is keeping the
original untouched: a failed load never mutates the in-memory
tensor that was saved, which the module asserts explicitly.
Robustness also means leaving no debris: the module writes its
temporary .pt files in a throwaway directory and removes it at the
end, so a save/load demonstration does not itself become the
clutter it teaches you to survive.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0 (validated on
  2.15.0+cpu). This sandbox has no CUDA device; every demo loads with
  map_location="cpu" (the always-safe pattern) and the same code runs
  unchanged on a GPU host.
- EMPIRICAL VERIFICATION (defaults): this build's torch.load defaults
  to weights_only=True, confirmed by loading a file containing an
  instance of a custom class with no keyword — it fails with
  UnpicklingError ("Weights only load failed ... we changed the
  default in PyTorch 2.6"). Dicts of primitives (ints, strings) and
  tensors load fine under weights_only=True; demonstrated, not assumed.
- EMPIRICAL CORRECTION: the module brief guessed torch.load(12345)
  raises TypeError. On this build it raises AttributeError ("'int'
  object has no attribute 'seek' ... pre-load the data into a buffer
  like io.BytesIO"). Demonstrated in Section B; the demo catches
  broadly, and TensorSerializer.load() validates the path type first
  and raises a clear TypeError.
- EMPIRICAL (real failure classes on this build): garbage bytes ->
  IndexError ("pop from empty list") for one payload but UnpicklingError
  for another — the class depends on the exact bytes; a fake zip header
  and a truncated real archive -> RuntimeError ("PytorchStreamReader
  failed reading zip archive"); zero-byte file -> EOFError; directory
  path -> IsADirectoryError; nonexistent path -> FileNotFoundError;
  saving a dict containing a module-level lambda -> PicklingError
  ("attribute lookup failed") while a method-local lambda ->
  AttributeError ("Can't get local object"). All caught broadly:
  these classes are implementation details that can vary across
  builds, hosts, and even payloads.
- Non-contiguous round trip: strides and contiguity are preserved on
  load (verified: a transposed view reloads with identical strides
  and is_contiguous() False).
- The zip entry names shown are whatever this build writes (a pickle
  stream entry, a storage payload entry, version and alignment
  entries); the archive-root prefix may differ across builds, so no
  demo asserts an exact entry list.
- Temporary .pt files are written into a tempfile.mkdtemp() directory
  and removed by main(); no .pt file is left behind in build/.
- No timing is asserted; save/load throughput is never asserted.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed: the card's input_dataset
  field is "A tensor (or dict/list of tensors) to save; a file path
  to load from". The tensors themselves are the data.
- Every tensor is synthetic and self-generated (CC0 — no license
  restrictions), fully specified by SEED = 42 and the code in this
  file: the 4x3 demo tensor, the checkpoint-dictionary tensors, the
  battery of dtype/shape samples, and the deliberate corruption
  payloads (garbage bytes, truncated archives).
- No external dataset name, URL, or license is claimed, because none
  is used; inventing one would violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself: every scenario is a
  torch.save / torch.load call.
- matplotlib >= 3.5 (figure in Section D).
- Standard library otherwise: contextlib, shutil, tempfile, zipfile,
  dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: path resolution, the throwaway-directory helper, and the
  round-trip report each exist exactly once; every demo path reuses
  them.
- Dataclasses: TensorSerializer and the scenario runner are
  dataclasses, trivially instantiable and inspectable.
- Single responsibility: serializing (A), demonstrating failure
  shapes (B), teaching (C), and plotting (D) never mix in one method.
- Fail fast with actionable messages: save() rejects non-tensors and
  non-.pt names, load() rejects non-path types (with a message that
  also explains torch's own surprising AttributeError), and
  save_dict() rejects values the weights_only allowlist would refuse.
- Reproducibility and hygiene: SEED = 42 fixes every saved tensor;
  every temporary file lives in a directory main() removes, so the
  demo never leaves the debris it teaches you to survive.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): torch.save + torch.load round trip returns
  a tensor with torch.equal values and identical shape, dtype,
  device, and numel (printed report); the dict-of-tensors checkpoint
  {"weights", "bias"} loads back part-for-part with weights_only=True
  and map_location="cpu"; zipfile lists the container entries of a
  file the module just wrote; a non-contiguous transposed view
  round-trips with its exact strides preserved; an empty (0, 3)
  tensor round-trips fine.
- Edge case 1, missing value: torch.load of a nonexistent path raises
  FileNotFoundError; caught and printed.
- Edge case 2, empty input: torch.load of a zero-byte .pt file raises
  EOFError on this build; caught and printed.
- Edge case 3, wrong type: torch.load(12345) raises AttributeError on
  this build (the brief's guessed TypeError is a real discrepancy,
  demonstrated); TensorSerializer.load(12345) raises TypeError;
  torch.load of a directory raises IsADirectoryError — all shown.
- Edge case 4, extreme value: garbage bytes raise IndexError for one
  payload and UnpicklingError for another (the class depends on the
  exact bytes — both demonstrated), a fake zip header and a truncated
  real archive raise RuntimeError, and torch.save of a lambda-
  containing dict raises PicklingError (module-level lambda) or
  AttributeError (method-local lambda) — all caught broadly and
  printed with their real classes.
- Security demo: a file containing a custom class instance fails to
  load under this build's default (weights_only=True, UnpicklingError
  mentioning the PyTorch 2.6 default change); the same file loads with
  weights_only=False; plain dicts of ints and strings load fine with
  weights_only=True.
- ELI5 walkthrough: six "STEP k/6" lines narrate pack, inspect,
  unpack, compare, preserve layout, and clean up.
- Figure: figures/fig_card_38_save_load.png exists, non-blank, with
  three titled panels — (a) the source tensor grid, (b) the
  save/load round trip with the real zip entries, (c) the reloaded
  grid plus the equality/attribute table and the file size in bytes.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above (including safe_load returning None
  for corrupted files and the original tensor staying untouched); a
  clean exit certifies they all passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Round-trip checker: save and load a battery of tensors
(float32 1-D, float64 2-D, int64 3-D, bool, and an empty (0, 3)
tensor) and assert every one is equal after the round trip. Hint:
use a throwaway tempfile directory and remove it in a finally block;
assert with torch.equal, never allclose.

Exercise 2 — Checkpoint dictionary: save the state dict {"w", "b",
"meta": {"epoch": 3}} and load it back with weights_only=True,
asserting every part — then explain in a comment why the int and the
string are allowed. Hint: primitives and standard containers are on
the weights_only allowlist; a custom class is not.

Exercise 3 — Corruption guard: implement safe_load(path) that returns
None instead of raising on corrupted files. Verify it returns the
right tensor for a valid file, None for a truncated or corrupted one,
and that the original in-memory tensor is untouched. Hint: catch
Exception broadly — this build raises IndexError for garbage and
RuntimeError for truncated archives.

SECTION 9 — HOW TO RUN

    python card_38_save_load_module.py

Saves figure figures/fig_card_38_save_load.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike; all temporary .pt files are removed on exit.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import shutil
import tempfile
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Union

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# Agg renders figures straight to files: this sandbox (and most CI
# runners) has no display server.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # the one fixed seed: every saved tensor replays from it
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


class _ToyConfig:
    """
    A tiny custom class that is deliberately NOT on the weights_only
    allowlist. Section B uses it to verify this build's default.
    """

    def __init__(self) -> None:
        self.tag = "toy"


# Module-level on purpose: pickling this lambda fails with
# PicklingError ("attribute lookup failed"), while a lambda defined
# inside a method fails earlier with AttributeError ("Can't get local
# object") — Section B demonstrates both, because the brief's guessed
# PicklingError is only one of the two real shapes.
_UNPICKLABLE_LAMBDA = lambda t: t  # noqa: E731


@contextmanager
def _throwaway_dir(prefix: str = "card38_") -> Iterator[Path]:
    """
    A temporary directory that is always removed afterwards.

    Every .pt file this module writes lives in one of these, so the
    demos never leave debris — the module practices what Section B
    preaches about surviving clutter.
    """
    directory = Path(tempfile.mkdtemp(prefix=prefix))
    try:
        yield directory
    finally:
        shutil.rmtree(directory, ignore_errors=True)


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class TensorSerializer:
    """
    The "lunchbox packer": saves tensors with torch.save, loads them
    with torch.load, and reports every attribute of the round trip.

    This is the happy-path core of the card. The single-tensor round
    trip, the dict-of-tensors checkpoint pattern, the zip-container
    inspection, and the corruption-proof safe_load all live here,
    each exactly once (DRY).

    Attributes
    ----------
    workdir : Path, str, or None
        Where .pt files are written. None means a private temporary
        directory (created lazily, removed by cleanup()).
    """

    workdir: Optional[Union[str, Path]] = None

    def __post_init__(self) -> None:
        """Validate inputs — fail fast with actionable messages."""
        if self.workdir is not None and not isinstance(self.workdir, (str, Path)):
            raise TypeError(
                "workdir must be str, Path or None, got "
                f"{type(self.workdir).__name__}"
            )
        if isinstance(self.workdir, str) and not self.workdir.strip():
            raise ValueError("workdir must be a non-empty path, got ''")
        self._directory: Optional[Path] = (
            Path(self.workdir) if self.workdir is not None else None
        )
        self._owns_dir = self._directory is None  # we created it -> we clean it

    # ------------------------------------------------------------------
    # Directory handling
    # ------------------------------------------------------------------
    @property
    def directory(self) -> Path:
        """The working directory, created lazily on first use."""
        if self._directory is None:
            self._directory = Path(tempfile.mkdtemp(prefix="card38_"))
            self._owns_dir = True
        else:
            self._directory.mkdir(parents=True, exist_ok=True)
        return self._directory

    def cleanup(self) -> None:
        """Remove the directory if this instance created it; never raise."""
        if self._owns_dir and self._directory is not None:
            shutil.rmtree(self._directory, ignore_errors=True)
        self._directory = None

    def _resolve(self, name: Union[str, Path]) -> Path:
        """A bare name means 'inside the working directory'."""
        path = Path(name)
        return path if path.is_absolute() else self.directory / path

    # ------------------------------------------------------------------
    # The card's core calls
    # ------------------------------------------------------------------
    def save(self, tensor: torch.Tensor, name: str = "single.pt") -> Path:
        """
        torch.save one tensor under a deterministic name.

        Raises
        ------
        TypeError
            If ``tensor`` is not a torch.Tensor (dicts and objects go
            through save_dict or torch.save directly — this class is
            the single-tensor specialist).
        ValueError
            If ``name`` does not end with .pt — the extension is the
            card's own convention for single-tensor files.
        """
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                f"tensor must be torch.Tensor, got {type(tensor).__name__}; "
                "use save_dict() for dictionaries"
            )
        if not isinstance(name, str) or not name.endswith(".pt"):
            raise ValueError(f"name must end with .pt, got {name!r}")
        path = self._resolve(name)
        torch.save(tensor, path)
        return path

    def load(
        self,
        name: Union[str, Path],
        weights_only: bool = True,
        map_location: str = "cpu",
    ) -> torch.Tensor:
        """
        torch.load a tensor back, safely by default.

        Raises
        ------
        TypeError
            If ``name`` is not a path-like. torch.load itself raises a
            much less helpful AttributeError here (verified on this
            build, see Section 3), so the type is checked up front.
        """
        if isinstance(name, bool) or not isinstance(name, (str, Path)):
            raise TypeError(
                f"path must be str or Path, got {type(name).__name__} "
                "(torch.load itself raises an obscure AttributeError here)"
            )
        return torch.load(  # type: ignore[no-any-return]
            self._resolve(name),
            weights_only=weights_only,
            map_location=map_location,
        )

    def round_trip(
        self, tensor: torch.Tensor, name: str = "single.pt"
    ) -> Dict[str, object]:
        """
        Save, load, and report every attribute the card cares about.

        The report is the happy-path evidence: values_equal is a
        bitwise torch.equal verdict, and the remaining fields let the
        caller compare shape, dtype, device, numel, strides,
        contiguity, and file size against the raw byte count.
        """
        path = self.save(tensor, name)
        loaded = self.load(name)
        return {
            "file": path.name,
            "values_equal": bool(torch.equal(tensor, loaded)),
            "shape": tuple(loaded.shape),
            "dtype": str(loaded.dtype).replace("torch.", ""),
            "device": str(loaded.device),
            "numel": loaded.numel(),
            "strides": tuple(loaded.stride()),
            "contiguous": bool(loaded.is_contiguous()),
            "file_bytes": path.stat().st_size,
            "raw_bytes": tensor.numel() * tensor.element_size(),
        }

    # ------------------------------------------------------------------
    # The dict-of-tensors checkpoint pattern
    # ------------------------------------------------------------------
    def save_dict(self, mapping: Dict[str, object], name: str = "bundle.pt") -> Path:
        """
        Save a checkpoint dictionary (the card's state_dict pattern).

        Values must be tensors, primitives, or nested dicts of them —
        exactly what the weights_only=True allowlist accepts, so a
        checkpoint this method writes loads safely by default.
        """
        if not isinstance(mapping, dict):
            raise TypeError(
                f"mapping must be dict, got {type(mapping).__name__}"
            )
        self._validate_checkpoint_values(mapping)
        path = self._resolve(name)
        torch.save(mapping, path)
        return path

    @staticmethod
    def _validate_checkpoint_values(mapping: Dict[str, object]) -> None:
        """Only allowlist-safe values may enter a checkpoint we write."""
        for key, value in mapping.items():
            if isinstance(value, torch.Tensor) or isinstance(value, (int, float, str, bool)):
                continue  # tensors and primitives are weights_only-safe
            if isinstance(value, dict):
                TensorSerializer._validate_checkpoint_values(value)
                continue
            raise TypeError(
                f"checkpoint value for {key!r} is {type(value).__name__}; only "
                "tensors, primitives and nested dicts of them load under "
                "weights_only=True"
            )

    # ------------------------------------------------------------------
    # The zip container
    # ------------------------------------------------------------------
    def zip_entries(self, name: Union[str, Path]) -> List[str]:
        """List the entries of the zip container torch.save wrote."""
        with zipfile.ZipFile(self._resolve(name)) as archive:
            return archive.namelist()

    # ------------------------------------------------------------------
    # The corruption guard
    # ------------------------------------------------------------------
    def safe_load(
        self,
        name: Union[str, Path],
        weights_only: bool = True,
        map_location: str = "cpu",
    ) -> Optional[torch.Tensor]:
        """
        torch.load that never raises: the tensor, or None on any failure.

        Catches Exception broadly on purpose — the real failure class
        varies by corruption shape and torch build (IndexError for
        garbage, RuntimeError for truncated archives, EOFError for
        empty files; all verified on this build, none promised by the
        API), so a guard that caught by name would be wrong somewhere.
        """
        try:
            loaded = torch.load(
                self._resolve(name),
                weights_only=weights_only,
                map_location=map_location,
            )
        except Exception:  # noqa: BLE001 — the guard is the point
            return None
        return loaded if isinstance(loaded, torch.Tensor) else None


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class TensorSerializerEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — plus the two security
    shapes the card insists on (untrusted objects, non-serializable
    objects).

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure. Torch exceptions are caught broadly enough to stay
    correct on both CPU and GPU hosts.
    """

    def scenario_missing_value(self) -> str:
        """Missing value: torch.load of a path that does not exist."""
        with _throwaway_dir() as directory:
            try:
                torch.load(directory / "definitely_missing.pt")
            except FileNotFoundError as exc:
                return f"caught FileNotFoundError: {exc}"
            return "no error (unexpected)"  # pragma: no cover — verified to raise

    def scenario_empty_input(self) -> str:
        """Empty input: a zero-byte .pt file (not an empty-shaped tensor)."""
        with _throwaway_dir() as directory:
            empty_file = directory / "empty.pt"
            empty_file.write_bytes(b"")
            try:
                torch.load(empty_file)
            except (EOFError, RuntimeError, IndexError) as exc:
                # Real class on this build: EOFError; caught broadly
                # because the class is an implementation detail.
                return f"caught {type(exc).__name__}: {exc}"
            return "no error (unexpected)"  # pragma: no cover

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: torch.load(12345), plus a directory path.

        The module brief guessed TypeError for the int; the REAL
        behavior on this build (verified, Section 3) is AttributeError
        ("'int' object has no attribute 'seek'"). Both halves —
        torch's surprise and this class's clear TypeError — are shown,
        and a directory path raises IsADirectoryError.
        """
        try:
            torch.load(12345)  # type: ignore[arg-type]
            real_line = "torch.load(12345) accepted (unexpected)"
        except Exception as exc:  # broad: this build says AttributeError
            real_line = f"torch.load(12345) -> {type(exc).__name__}: {str(exc)[:70]}"
        try:
            TensorSerializer().load(12345)  # type: ignore[arg-type]
            ours_line = "TensorSerializer.load accepted it (WRONG — should raise)"
        except TypeError as exc:
            ours_line = f"TensorSerializer.load(12345) raises TypeError: {exc}"
        with _throwaway_dir() as directory:
            try:
                torch.load(directory)
                dir_line = "torch.load(directory) accepted (unexpected)"
            except (IsADirectoryError, OSError, TypeError) as exc:
                dir_line = f"torch.load(directory) -> {type(exc).__name__}"
        return f"{real_line}; {ours_line}; {dir_line}"

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: corrupted and truncated archives.

        Verified on this build — the exception class depends on the
        exact garbage bytes: one payload dies with IndexError ("pop
        from empty list") inside the archive reader, another byte
        pattern dies with UnpicklingError, a fake zip header dies
        with RuntimeError, and a truncated real archive dies with
        RuntimeError from the zip layer. All are caught broadly,
        because the class is an implementation detail (see safe_load).
        """
        with _throwaway_dir() as directory:
            notes: List[str] = []
            for fname, payload in (
                ("garbage_t.pt", b"this is not a real torch file, just garbage bytes"),
                ("garbage_n.pt", b"not a real torch archive, just garbage bytes"),
                ("garbage_z.pt", b"PK\x03\x04 not a real archive either"),
            ):
                target = directory / fname
                target.write_bytes(payload)
                try:
                    torch.load(target)
                    notes.append(f"{fname}: loaded (unexpected)")
                except Exception as exc:  # the class varies with the bytes
                    notes.append(f"{fname} -> {type(exc).__name__}")
            real = directory / "real.pt"
            torch.save(torch.randn(1000), real)
            truncated = directory / "truncated.pt"
            truncated.write_bytes(real.read_bytes()[: real.stat().st_size // 2])
            try:
                torch.load(truncated)
                notes.append("truncated archive: loaded (unexpected)")
            except Exception as exc:  # real class here: RuntimeError
                notes.append(f"truncated archive -> {type(exc).__name__}")
        return "; ".join(notes)

    def scenario_non_serializable(self) -> str:
        """
        Non-serializable object: lambdas cannot be pickled by torch.save.

        Verified on this build: a module-level lambda fails with
        PicklingError ("attribute lookup failed"), while a lambda
        defined inside this very method fails earlier with
        AttributeError ("Can't get local object") — two real shapes,
        both demonstrated, both caught broadly.
        """
        with _throwaway_dir() as directory:
            target = directory / "lambda.pt"
            try:
                torch.save({"f": _UNPICKLABLE_LAMBDA}, target)
                module_line = "module-level lambda saved (unexpected)"
            except Exception as exc:  # real class here: PicklingError
                module_line = f"module-level lambda -> {type(exc).__name__}: {str(exc)[:60]}"
            try:
                torch.save({"f": lambda t: t}, target)  # type: ignore[dict-item]
                local_line = "local lambda saved (unexpected)"
            except Exception as exc:  # real class here: AttributeError
                local_line = f"local lambda -> {type(exc).__name__}: {str(exc)[:60]}"
        return f"{module_line}; {local_line}"

    def scenario_untrusted_object(self) -> str:
        """
        The weights_only boundary, verified against this build.

        A custom class instance fails under the default load (this
        build defaults to weights_only=True; the error names the
        PyTorch 2.6 default change), loads with weights_only=False,
        and plain dicts of primitives stay loadable with
        weights_only=True — the allowlist drawn with real behavior.
        """
        with _throwaway_dir() as directory:
            target = directory / "object.pt"
            torch.save({"obj": _ToyConfig()}, target)
            try:
                torch.load(target)  # no keyword: exercises the default
                default_line = "default load accepted the custom object (unexpected)"
            except Exception as exc:  # real class here: UnpicklingError
                default_line = (
                    f"default load -> {type(exc).__name__}: {str(exc)[:60]}"
                )
            loaded = torch.load(target, weights_only=False)  # trusted path
            trusted_line = f"weights_only=False -> loads {type(loaded['obj']).__name__}"
            plain = directory / "plain.pt"
            torch.save({"epoch": 3, "name": "run-a"}, plain)
            plain_value = torch.load(plain, weights_only=True)
            plain_line = (
                f"plain dict with weights_only=True -> loads fine: {plain_value}"
            )
        return f"{default_line}; {trusted_line}; {plain_line}"


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class TensorSerializerELI5Walkthrough:
    """
    Narrates the lunchbox story in six steps, in plain language, on a
    small seeded tensor.
    """

    def run(self) -> torch.Tensor:
        """
        Walk through the six steps and return the demo tensor so the
        caller can reuse it (DRY). Every file written here lives in a
        throwaway directory that is removed before returning.
        """
        print("STEP 1/6 — pack the lunchbox: make the tensor")
        torch.manual_seed(SEED)
        tensor = torch.randn(4, 3)
        print(f"        shape {tuple(tensor.shape)}, dtype {tensor.dtype}, "
              f"numel {tensor.numel()}")

        print("STEP 2/6 — seal it: torch.save writes demo.pt (a zip container)")
        with _throwaway_dir() as directory:
            path = directory / "demo.pt"
            torch.save(tensor, path)
            entries = TensorSerializer(workdir=directory).zip_entries("demo.pt")
            print(f"        file bytes: {path.stat().st_size} "
                  f"(raw tensor bytes: {tensor.numel() * tensor.element_size()})")
            print(f"        zip entries: {entries}")

            print("STEP 3/6 — unseal it: torch.load with map_location='cpu'")
            loaded = torch.load(path, weights_only=True, map_location="cpu")
            print(f"        shape {tuple(loaded.shape)}, dtype {loaded.dtype}, "
                  f"device {loaded.device}")

            print("STEP 4/6 — compare: values, shape, dtype, numel")
            print(f"        torch.equal original vs loaded: {torch.equal(tensor, loaded)}")
            assert torch.equal(tensor, loaded), "the round trip must be exact"

            print("STEP 5/6 — layout survives too: a transposed view keeps its strides")
            view = torch.randn(6, 3).t()  # non-contiguous
            torch.save(view, directory / "view.pt")
            view_loaded = torch.load(directory / "view.pt", weights_only=True)
            print(f"        strides before {view.stride()} -> after "
                  f"{view_loaded.stride()}, contiguous: "
                  f"{view.is_contiguous()} -> {view_loaded.is_contiguous()}")

        print("STEP 6/6 — clean the table: the throwaway directory is gone;")
        print("        a save/load demo must never leave .pt debris behind")
        return tensor


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class TensorSerializerVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the source tensor grid, (b) the round trip with the
        real zip entries, (c) the reloaded grid plus the attribute
        table and file size.

        Returns the saved path so ``main()`` can assert the file
        exists. The figure's own save/load demo cleans up after itself.
        """
        torch.manual_seed(SEED)
        tensor = torch.randn(4, 3)
        with _throwaway_dir(prefix="card38_fig_") as directory:
            serializer = TensorSerializer(workdir=directory)
            report = serializer.round_trip(tensor, "demo.pt")
            entries = serializer.zip_entries("demo.pt")

            fig, axes = plt.subplots(
                1, 3, figsize=(12.5, 4.2), constrained_layout=True
            )
            self._panel_input(axes[0], tensor)
            self._panel_process(axes[1], report, entries)
            self._panel_outcome(axes[2], tensor, report)
            fig.suptitle("Card 38 — Saving and loading single tensors")
            target = (
                Path(save_to)
                if save_to
                else FIGURES_DIR / "fig_card_38_save_load.png"
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(target, dpi=150)
            plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _draw_grid(self, ax, tensor: torch.Tensor) -> None:
        """A value grid with every element annotated."""
        data = tensor.numpy()
        image = ax.imshow(data, cmap="coolwarm", vmin=-2.5, vmax=2.5)
        for row in range(tensor.shape[0]):
            for col in range(tensor.shape[1]):
                ax.text(col, row, f"{data[row, col]:.2f}", ha="center",
                        va="center", fontsize=8)
        ax.set_xticks(range(tensor.shape[1]))
        ax.set_yticks(range(tensor.shape[0]))
        return image

    def _panel_input(self, ax, tensor: torch.Tensor) -> None:
        """Panel (a): the source tensor as an annotated value grid."""
        ax.set_title("(a) input: the tensor in RAM")
        self._draw_grid(ax, tensor)
        ax.set_xlabel("column")
        ax.set_ylabel("row")

    def _panel_process(self, ax, report: Dict[str, object], entries: List[str]) -> None:
        """Panel (b): RAM -> torch.save -> .pt zip container -> torch.load -> RAM."""
        ax.set_title("(b) processing: the round trip")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        boxes = [
            (0.2, 3.6, 2.2, "RAM\ntensor\n(values)", "#1f77b4"),
            (3.4, 3.6, 3.2, "demo.pt\nzip container", "#2e7d32"),
            (7.6, 3.6, 2.2, "RAM\ntensor\n(loaded)", "#1f77b4"),
        ]
        for x, y, width, label, color in boxes:
            ax.add_patch(plt.Rectangle((x, y), width, 2.6, fill=False,
                                       edgecolor=color, linewidth=1.6))
            ax.text(x + width / 2, y + 1.3, label, ha="center", va="center",
                    fontsize=9)
        ax.annotate("", xy=(3.35, 4.9), xytext=(2.45, 4.9),
                    arrowprops=dict(arrowstyle="->", color="#455a64"))
        ax.text(2.9, 5.5, "torch.save", ha="center", fontsize=8)
        ax.annotate("", xy=(7.55, 4.9), xytext=(6.65, 4.9),
                    arrowprops=dict(arrowstyle="->", color="#455a64"))
        ax.text(7.1, 5.5, "torch.load", ha="center", fontsize=8)
        entry_text = "\n".join(entries[:5])
        ax.text(5.0, 2.7, "entries inside demo.pt:", ha="center", fontsize=8,
                fontweight="bold")
        ax.text(5.0, 0.4, entry_text, ha="center", va="bottom", fontsize=7,
                family="monospace")
        ax.text(5.0, 9.2,
                f"file size {report['file_bytes']} bytes "
                f"(raw {report['raw_bytes']} bytes)",
                ha="center", fontsize=9, fontweight="bold")

    def _panel_outcome(self, ax, tensor: torch.Tensor, report: Dict[str, object]) -> None:
        """Panel (c): the reloaded grid + the equality/attribute table."""
        ax.set_title("(c) outcome: loaded tensor + equality report")
        grid = ax.inset_axes([0.02, 0.30, 0.44, 0.60])
        self._draw_grid(grid, tensor)
        rows = [
            ("check", "result"),
            ("values equal (torch.equal)", str(report["values_equal"])),
            ("shape", str(report["shape"])),
            ("dtype", str(report["dtype"])),
            ("device", str(report["device"])),
            ("numel", str(report["numel"])),
            ("strides preserved", str(report["strides"])),
            ("file bytes", str(report["file_bytes"])),
        ]
        table = ax.table(
            cellText=rows[1:], colLabels=rows[0], colWidths=[0.30, 0.18],
            loc="center", cellLoc="left", bbox=[0.50, 0.08, 0.48, 0.82],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        ax.axis("off")


# ======================================================================
# SECTION E — DEMO DRIVER
# ======================================================================

def section(title: str) -> None:
    """Print a visually distinct section header."""
    print()
    print("=" * 78)
    print(f" {title}")
    print("=" * 78)


def main() -> None:
    """Run every section and finish with self-checks (a clean exit = pass)."""
    serializer = TensorSerializer()  # owns a temp dir; cleaned in finally
    try:
        section("SECTION A — HAPPY PATH: save, load, compare")
        torch.manual_seed(SEED)
        tensor = torch.randn(4, 3)
        report = serializer.round_trip(tensor, "single.pt")
        for key, value in report.items():
            print(f"{key:>13}: {value}")

        print("\nthe dict-of-tensors checkpoint pattern (weights_only=True):")
        torch.manual_seed(SEED + 1)
        weights = torch.randn(3, 2)
        torch.manual_seed(SEED + 2)
        bias = torch.randn(2)
        checkpoint = {
            "weights": weights,
            "bias": bias,
            "meta": {"epoch": 3},
        }
        path = serializer.save_dict(checkpoint, "bundle.pt")
        loaded = torch.load(path, weights_only=True, map_location="cpu")
        print(f"        keys: {list(loaded)}; meta: {loaded['meta']}")
        assert torch.equal(loaded["weights"], checkpoint["weights"])
        assert torch.equal(loaded["bias"], checkpoint["bias"])

        print("\nthe zip container, listed with the zipfile module:")
        entries = serializer.zip_entries("single.pt")
        print(f"        {entries}")

        print("\nnon-contiguous round trip (strides preserved):")
        view = torch.randn(6, 3).t()
        view_report = serializer.round_trip(view, "view.pt")
        print(f"        strides {view.stride()} -> {view_report['strides']}, "
              f"contiguous: {view.is_contiguous()} -> {view_report['contiguous']}")

        print("\nempty-shaped tensor round trip:")
        empty_report = serializer.round_trip(torch.empty(0, 3), "empty.pt")
        print(f"        shape {empty_report['shape']}, equal: {empty_report['values_equal']}")

        section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
        edges = TensorSerializerEdgeCases()
        print(f"[missing value ] {edges.scenario_missing_value()}")
        print(f"[empty input   ] {edges.scenario_empty_input()}")
        print(f"[wrong type    ] {edges.scenario_wrong_type()}")
        print(f"[extreme value ] {edges.scenario_extreme_value()}")
        print(f"[non-serializbl] {edges.scenario_non_serializable()}")
        print(f"[untrusted obj ] {edges.scenario_untrusted_object()}")

        section("SECTION C — ELI5 CODE WALKTHROUGH")
        walked = TensorSerializerELI5Walkthrough().run()
        assert walked.shape == tensor.shape

        section("SECTION D — VISUALIZATION")
        fig_path = TensorSerializerVisualizer().plot()
        print(f"figure saved: {fig_path}")

        section("SECTION E — SELF-CHECKS")
        # Round trip: every attribute the card names must survive.
        assert report["values_equal"], "round trip changed the values"
        assert report["shape"] == tuple(tensor.shape), "shape changed"
        assert report["dtype"] == "float32", "dtype changed"
        assert report["device"] == "cpu", "map_location was not respected"
        assert report["numel"] == tensor.numel(), "numel changed"
        assert report["strides"] == tuple(tensor.stride()), "strides changed"
        assert report["file_bytes"] >= report["raw_bytes"], "file smaller than payload"
        assert view_report["strides"] == tuple(view.stride()), "non-contiguous layout lost"
        assert not view_report["contiguous"], "transposed view loaded contiguous"
        assert empty_report["values_equal"] and empty_report["shape"] == (0, 3)
        # The corruption guard: valid file loads, broken files return None,
        # and the in-memory original is never touched by a failed load.
        guard_valid = serializer.safe_load("single.pt")
        assert guard_valid is not None and torch.equal(guard_valid, tensor)
        garbage = serializer.directory / "garbage.pt"
        garbage.write_bytes(b"garbage bytes, not an archive at all")
        assert serializer.safe_load(garbage) is None, "guard missed garbage"
        truncated = serializer.directory / "truncated.pt"
        real = serializer._resolve("single.pt")
        truncated.write_bytes(real.read_bytes()[: real.stat().st_size // 2])
        assert serializer.safe_load(truncated) is None, "guard missed truncation"
        assert serializer.safe_load("definitely_missing.pt") is None
        assert torch.equal(tensor, serializer.load("single.pt")), \
            "a failed load must not mutate the original"
        # The documented exception shapes from Section B.
        assert "FileNotFoundError" in edges.scenario_missing_value()
        assert "EOFError" in edges.scenario_empty_input()
        wrong = edges.scenario_wrong_type()
        assert "AttributeError" in wrong and "TypeError" in wrong, \
            "the torch.load(12345) discrepancy is not shown"
        assert "IsADirectoryError" in wrong
        extreme = edges.scenario_extreme_value()
        assert "IndexError" in extreme and "UnpicklingError" in extreme
        assert "RuntimeError" in extreme, "truncation class not shown"
        assert "PicklingError" in edges.scenario_non_serializable()
        assert "AttributeError" in edges.scenario_non_serializable()
        untrusted = edges.scenario_untrusted_object()
        assert "UnpicklingError" in untrusted and "weights_only=False" in untrusted
        assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
        print("ALL SELF-CHECKS PASSED — card 38 verified")
    finally:
        # The hygiene rule from Section B: never leave .pt debris.
        serializer.cleanup()
        print("(temp .pt directory removed — no stray files left behind)")


if __name__ == "__main__":
    main()
