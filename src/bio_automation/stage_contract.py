"""Declarative stage hand-off contracts for the bio-automation pipeline.

A pipeline stage reads some artifacts (JSON/CSV files, or metadata inside an
image) and writes others.  This module lets a stage *declare* those hand-offs
and the owner-goal invariants they must satisfy, and gives two validators
(:func:`validate_inputs`, :func:`validate_outputs`) that check a declaration
against real files on disk.

The vocabulary is small on purpose:

* An :class:`Artifact` names a logical hand-off: where it lives (relative path,
  a glob, or an ``exif:<role>`` sentinel for in-image metadata), what shape it
  has (``schema``), who produces it, freshness and emptiness rules.
* A :class:`StageContract` groups a stage's input and output artifacts plus the
  names of invariant functions to run over the outputs.

Schema type-token vocabulary (``Artifact.schema`` maps a field to a token):

* scalar tokens: ``int`` ``float`` ``str`` ``bool`` ``path`` ``ISO8601``
  ``YYYY-MM-DD`` ``latlon``
* container tokens as keys: ``"[]"`` (the top-level JSON value is a list),
  ``"{}"`` (the top-level JSON value is an object)
* a ``"row.<field>"`` key = a per-row field for a list-of-objects JSON file or
  a CSV file; a plain ``"<field>"`` key = a field of a top-level object.

The validators check a *representative sample* of rows (first, middle, last),
not every row, so validation stays O(1) on big exports.

:data:`CONTRACTS` holds the declared stages; a stage runs validation only when a
runner calls :func:`validate_inputs` / :func:`validate_outputs` on its contract
(nothing here validates on import).  The first declared stage is the iNat
day-sorted export (:data:`INAT_EXPORT_BYDAY`), driven by
:mod:`bio_automation.inat_export`.  Importing this module pulls in only the
standard library (Pillow is imported lazily, inside :func:`gps_present`).
"""
from __future__ import annotations

import csv
import datetime
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

# GPS metadata lives in its own EXIF IFD (0x8825); the two tags we require.
_GPS_IFD_TAG = 0x8825
_GPS_LATITUDE = 2
_GPS_LONGITUDE = 4

_DAY_RE = re.compile(r"[\\/]\d{4}-\d{2}-\d{2}[\\/]")
_YMD_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_GLOB_CHARS = ("*", "?", "[")
_FAIL_CLASSES = ("MISSING", "EMPTY", "MALFORMED", "STALE")


class StageContractError(Exception):
    """A declared stage hand-off did not hold.

    The message always names the offending artifact and one failure class from
    :data:`_FAIL_CLASSES` (MISSING / EMPTY / MALFORMED / STALE) so a caller can
    tell a missing file from a stale one without parsing a traceback.
    """


@dataclass(frozen=True)
class Artifact:
    """One declared hand-off between stages.

    ``path`` is relative to a base directory; it may be a glob (``*`` matches
    many files) or an ``exif:<role>`` sentinel naming metadata carried inside an
    image rather than a standalone file.  ``schema`` maps fields to type tokens
    (see module docstring).  ``produced_by`` is the stage that writes it, or
    ``None`` for an external / hand-maintained artifact.  ``max_age_s`` bounds
    how old the file may be; ``non_empty`` requires content; ``optional`` lets a
    missing input be a declared skip instead of a failure.
    """

    logical_name: str
    path: str
    schema: dict
    produced_by: str | None = None
    consumed_by: tuple[str, ...] = ()
    max_age_s: float | None = None
    non_empty: bool = True
    optional: bool = False


@dataclass(frozen=True)
class StageContract:
    """A stage's declared inputs, outputs and output invariants."""

    stage: str
    inputs: tuple[Artifact, ...]
    outputs: tuple[Artifact, ...]
    invariants: tuple[str, ...] = ()


# --------------------------------------------------------------------------- #
# Failure helper
# --------------------------------------------------------------------------- #

def _fail(artifact: Artifact, cls: str, detail: str) -> "StageContractError":
    assert cls in _FAIL_CLASSES, cls  # internal guard: only the known classes
    return StageContractError(f"{artifact.logical_name}: {cls} - {detail}")


# --------------------------------------------------------------------------- #
# Path resolution
# --------------------------------------------------------------------------- #

def _is_glob(path: str) -> bool:
    return any(ch in path for ch in _GLOB_CHARS)


def _resolve(artifact: Artifact, base_dir: str | os.PathLike) -> tuple[str, list[Path]]:
    """Return ``(kind, existing_paths)`` for an artifact under ``base_dir``.

    kind is ``"exif"`` (in-image sentinel, no file), ``"glob"`` (``paths`` are
    the matches, possibly empty) or ``"file"`` (``paths`` is the single file if
    it exists, else empty).
    """
    if artifact.path.startswith("exif:"):
        return "exif", []
    base = Path(base_dir)
    if _is_glob(artifact.path):
        return "glob", sorted(base.glob(artifact.path))
    p = base / artifact.path
    return "file", [p] if p.exists() else []


# --------------------------------------------------------------------------- #
# Scalar type-token checks
# --------------------------------------------------------------------------- #

def _is_int_str(value: object) -> bool:
    if not isinstance(value, str):
        return False
    try:
        int(value.strip())
        return True
    except ValueError:
        return False


def _is_float_str(value: object) -> bool:
    if not isinstance(value, str):
        return False
    try:
        float(value.strip())
        return True
    except ValueError:
        return False


def _is_iso8601(value: object) -> bool:
    if not isinstance(value, str):
        return False
    try:
        datetime.datetime.fromisoformat(value)
        return True
    except ValueError:
        return False


def _is_ymd(value: object) -> bool:
    if not isinstance(value, str) or not _YMD_RE.match(value):
        return False
    try:
        datetime.datetime.strptime(value, "%Y-%m-%d")
        return True
    except ValueError:
        return False


def _is_latlon(value: object, text: bool) -> bool:
    if text or isinstance(value, str):
        try:
            number = float(str(value).strip())
        except ValueError:
            return False
    elif isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    else:
        number = float(value)
    return -180.0 <= number <= 180.0


def _token_ok(value: object, token: str, text: bool) -> bool:
    """True if ``value`` matches ``token``.  ``text`` = the value came from CSV
    (so every value is a string and numeric tokens check parse-ability)."""
    if token == "str":
        return isinstance(value, str)
    if token == "int":
        if text:
            return _is_int_str(value)
        return isinstance(value, int) and not isinstance(value, bool)
    if token == "float":
        if text:
            return _is_float_str(value)
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if token == "bool":
        if text:
            return isinstance(value, str) and value.strip().lower() in {"true", "false", "0", "1"}
        return isinstance(value, bool)
    if token == "path":
        return isinstance(value, str) and value.strip() != ""
    if token == "ISO8601":
        return _is_iso8601(value)
    if token == "YYYY-MM-DD":
        return _is_ymd(value)
    if token == "latlon":
        return _is_latlon(value, text)
    raise StageContractError(f"unknown schema type-token {token!r}")


# --------------------------------------------------------------------------- #
# Parsing and schema validation
# --------------------------------------------------------------------------- #

def _load(path: Path):
    """Return ``(kind, data)``.  kind is ``"json"`` or ``"csv"``.  Raises
    ``ValueError`` (JSONDecodeError is one) on a malformed body."""
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8")
    if suffix == ".json":
        return "json", json.loads(text)
    if suffix == ".csv":
        return "csv", list(csv.DictReader(text.splitlines()))
    raise ValueError(f"unsupported extension {suffix!r}")


def _sample_indices(n: int) -> list[int]:
    """First, middle and last row indices (deduplicated) - a representative
    sample, never the whole file."""
    return sorted({0, n // 2, n - 1})


def _validate_schema(artifact: Artifact, kind: str, data: object) -> None:
    """Raise MALFORMED if ``data`` does not match ``artifact.schema``."""
    schema = artifact.schema
    row_tokens = {k[len("row."):]: v for k, v in schema.items() if k.startswith("row.")}
    obj_tokens = {k: v for k, v in schema.items()
                  if not k.startswith("row.") and k not in ("[]", "{}")}
    text = kind == "csv"

    if "[]" in schema and not (kind == "csv" or isinstance(data, list)):
        raise _fail(artifact, "MALFORMED", "top-level value is not a JSON list")
    if "{}" in schema and not isinstance(data, dict):
        raise _fail(artifact, "MALFORMED", "top-level value is not a JSON object")

    if row_tokens:
        rows = data if isinstance(data, list) else None
        if rows is None:
            raise _fail(artifact, "MALFORMED", "row.* schema needs a list of objects")
        for i in _sample_indices(len(rows)):
            row = rows[i]
            if not isinstance(row, dict):
                raise _fail(artifact, "MALFORMED", f"row {i} is not an object")
            for fieldname, token in row_tokens.items():
                if fieldname not in row:
                    raise _fail(artifact, "MALFORMED", f"row {i} missing field {fieldname!r}")
                if not _token_ok(row[fieldname], token, text):
                    raise _fail(artifact, "MALFORMED",
                                f"row {i} field {fieldname!r}={row[fieldname]!r} is not {token}")

    if obj_tokens:
        if not isinstance(data, dict):
            raise _fail(artifact, "MALFORMED", "object-field schema needs a JSON object")
        for fieldname, token in obj_tokens.items():
            if fieldname not in data:
                raise _fail(artifact, "MALFORMED", f"missing field {fieldname!r}")
            if not _token_ok(data[fieldname], token, False):
                raise _fail(artifact, "MALFORMED",
                            f"field {fieldname!r}={data[fieldname]!r} is not {token}")


def _is_empty(kind: str, data: object) -> bool:
    if isinstance(data, (list, dict, str)):
        return len(data) == 0
    return data is None


def _check_one_file(artifact: Artifact, path: Path) -> tuple[str, object]:
    """Non-emptiness + parse + schema for one resolved file.  Returns the
    parsed ``(kind, data)`` so the caller can reuse it."""
    if artifact.non_empty and path.stat().st_size == 0:
        raise _fail(artifact, "EMPTY", f"{path} is a zero-byte file")
    try:
        kind, data = _load(path)
    except ValueError as exc:
        raise _fail(artifact, "MALFORMED", f"{path} did not parse: {exc}") from exc
    if artifact.non_empty and _is_empty(kind, data):
        raise _fail(artifact, "EMPTY", f"{path} parsed to no rows/fields")
    _validate_schema(artifact, kind, data)
    return kind, data


# --------------------------------------------------------------------------- #
# Validators
# --------------------------------------------------------------------------- #

def validate_inputs(contract: StageContract, base_dir: str | os.PathLike) -> list[str]:
    """Validate every non-optional input of ``contract`` under ``base_dir``.

    For each input: the file (or >=1 glob match) must exist, be non-empty (when
    required), parse and match its schema on a sampled set of rows.  When
    ``max_age_s`` is set, the file must not be older than ``now - max_age_s``,
    and - if ``produced_by`` names a stage in :data:`CONTRACTS` whose outputs
    exist - must not be older than that producer's newest output.  An
    optional+absent input is a declared skip, recorded in the returned notes.

    Raises :class:`StageContractError` naming the artifact and one of
    MISSING / EMPTY / MALFORMED / STALE.
    """
    notes: list[str] = []
    now = datetime.datetime.now().timestamp()
    for artifact in contract.inputs:
        kind, paths = _resolve(artifact, base_dir)
        if kind == "exif":
            notes.append(f"exif-input: {artifact.logical_name} ({artifact.path})")
            continue
        if not paths:
            if artifact.optional:
                notes.append(f"skip: {artifact.logical_name} (optional, absent)")
                continue
            raise _fail(artifact, "MISSING", f"no file for {artifact.path!r} under {base_dir}")
        for path in paths:
            _check_one_file(artifact, path)
            _check_freshness(artifact, path, base_dir, now)
        notes.append(f"ok: {artifact.logical_name} ({len(paths)} file(s))")
    return notes


def _check_freshness(artifact: Artifact, path: Path, base_dir: str | os.PathLike,
                     now: float) -> None:
    if artifact.max_age_s is None:
        return
    mtime = path.stat().st_mtime
    age = now - mtime
    if age > artifact.max_age_s:
        raise _fail(artifact, "STALE",
                    f"{path} is {age:.0f}s old, older than max_age_s={artifact.max_age_s:.0f}")
    producer = CONTRACTS.get(artifact.produced_by) if artifact.produced_by else None
    if producer is not None:
        newest = _newest_output_mtime(producer, base_dir)
        if newest is not None and mtime < newest:
            raise _fail(artifact, "STALE",
                        f"{path} (mtime {mtime:.0f}) predates its producer "
                        f"{artifact.produced_by!r} newest output (mtime {newest:.0f})")


def _newest_output_mtime(producer: StageContract, base_dir: str | os.PathLike) -> float | None:
    mtimes: list[float] = []
    for out in producer.outputs:
        _kind, paths = _resolve(out, base_dir)
        mtimes.extend(p.stat().st_mtime for p in paths)
    return max(mtimes) if mtimes else None


def validate_outputs(contract: StageContract, base_dir: str | os.PathLike) -> list[str]:
    """Validate every output of ``contract`` under ``base_dir``, then run each
    named invariant over the resolved output paths.

    Each output must exist, be non-empty (when required) and schema-valid, and
    its mtime must be newer than every resolved input mtime (else STALE).  The
    invariants named in ``contract.invariants`` are looked up in
    :data:`INVARIANTS` and applied to each resolved output file path.
    """
    notes: list[str] = []
    input_mtimes = _input_mtimes(contract, base_dir)
    newest_input = max(input_mtimes) if input_mtimes else None
    for artifact in contract.outputs:
        kind, paths = _resolve(artifact, base_dir)
        if kind == "exif":
            notes.append(f"exif-output: {artifact.logical_name} ({artifact.path})")
            continue
        if not paths:
            raise _fail(artifact, "MISSING", f"no file for {artifact.path!r} under {base_dir}")
        for path in paths:
            _check_one_file(artifact, path)
            if newest_input is not None and path.stat().st_mtime < newest_input:
                raise _fail(artifact, "STALE",
                            f"{path} is older than an input it was built from")
        notes.append(f"ok: {artifact.logical_name} ({len(paths)} file(s))")

    for name in contract.invariants:
        invariant = INVARIANTS.get(name)
        if invariant is None:
            raise StageContractError(f"{contract.stage}: unknown invariant {name!r}")
        for artifact in contract.outputs:
            kind, paths = _resolve(artifact, base_dir)
            for path in paths:
                invariant(str(path))
        notes.append(f"invariant-ok: {name}")
    return notes


def _input_mtimes(contract: StageContract, base_dir: str | os.PathLike) -> list[float]:
    out: list[float] = []
    for artifact in contract.inputs:
        _kind, paths = _resolve(artifact, base_dir)
        out.extend(p.stat().st_mtime for p in paths)
    return out


# --------------------------------------------------------------------------- #
# Owner-goal invariants (first-class checkable functions)
# --------------------------------------------------------------------------- #

def by_day(path: str) -> None:
    """Raise unless ``path`` contains a ``/<YYYY-MM-DD>/`` segment.

    The owner's export layout is day-sorted; a flat path means the day bucket
    was lost.
    """
    if not _DAY_RE.search(str(path)):
        raise StageContractError(
            f"by_day: {path!r} has no /<YYYY-MM-DD>/ day segment (day-sorted layout required)")


def image_has_gps(image_path: str | os.PathLike) -> bool:
    """Return True iff the image at ``image_path`` carries GPS EXIF.

    Detected with Pillow: the GPS IFD (0x8825) of the image's EXIF must contain
    both GPSLatitude (2) and GPSLongitude (4).  This is the single, shared GPS
    detection in this repo -- :func:`gps_present` (the export-postcondition
    invariant) and the ingest-time per-file GPS record
    (:mod:`bio_automation.auto_ingest`) both go through it, so there is exactly
    one definition of "carries GPS".  Pillow is imported lazily so the module
    stays dependency-free at import time.
    """
    from PIL import Image  # lazy: Pillow is a dependency but not needed to import this module

    with Image.open(image_path) as img:
        gps = img.getexif().get_ifd(_GPS_IFD_TAG)
    return _GPS_LATITUDE in gps and _GPS_LONGITUDE in gps


def gps_present(jpeg_path: str) -> None:
    """Raise unless the JPEG at ``jpeg_path`` carries GPS EXIF (see
    :func:`image_has_gps` for the detection)."""
    if not image_has_gps(jpeg_path):
        raise StageContractError(
            f"gps_present: {jpeg_path!r} has no GPS EXIF "
            f"(GPS IFD lacks GPSLatitude/GPSLongitude)")


INVARIANTS = {
    "by_day": by_day,
    "gps_present": gps_present,
}


# --------------------------------------------------------------------------- #
# Crash-safe JSON write
# --------------------------------------------------------------------------- #

def write_json_atomic(path: str | os.PathLike, obj: object) -> None:
    """Write ``obj`` as JSON to ``<path>.tmp`` then ``os.replace`` onto ``path``.

    The rename is atomic, so a crash mid-write never leaves a truncated file at
    ``path``.  Formatting mirrors :func:`bio_automation.io.write_json`
    (``indent=2, sort_keys=True``) so this is a drop-in replacement.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #

# The iNat day-sorted hand-upload export (bio_automation.inat_export): reads the
# unified review queue and writes a day-sorted tree of full-resolution JPEGs.
#
# The input is the real, checkable contract: inat_queue.json must be a non-empty
# JSON list whose rows carry the fields the export consumes (src/rel/day/group),
# no older than INAT_QUEUE_MAX_AGE_S.  The output is the day tree itself -- an
# ``exif:`` role artifact (metadata carried inside the images, not a standalone
# JSON/CSV file the generic validator could load), declared with the ``by_day``
# invariant to record that the layout is day-sorted.
#
# Note for a future reader: because the output path is the ``exif:`` sentinel,
# ``_resolve`` returns an EMPTY path list, so the generic ``validate_outputs``
# runs the declared ``by_day`` invariant over ZERO files -- the declaration is
# documentary, it does not walk the tree.  The REAL exhaustive postcondition
# (every written file under a ``/<YYYY-MM-DD>/`` day folder, GPS never LOST for a
# frame that had or was filled with it, DateTimeOriginal present, the JPEG still
# decodes) runs in ``inat_export._verify`` over every written file, because this
# generic validator cannot open JPEGs.
INAT_QUEUE_MAX_AGE_S = 30 * 86400.0

INAT_EXPORT_BYDAY = StageContract(
    stage="inat_export_byday",
    inputs=(
        Artifact(
            logical_name="inat_queue",
            path="inat_queue.json",
            schema={
                "[]": True,
                "row.src": "str",
                "row.rel": "path",
                "row.day": "YYYY-MM-DD",
                "row.group": "int",
            },
            produced_by=None,
            max_age_s=INAT_QUEUE_MAX_AGE_S,
        ),
    ),
    outputs=(
        Artifact(
            logical_name="inat_byday_tree",
            path="exif:inat-byday",
            schema={},
            produced_by="inat_export_byday",
            non_empty=False,
        ),
    ),
    invariants=("by_day",),
)

CONTRACTS: dict[str, StageContract] = {INAT_EXPORT_BYDAY.stage: INAT_EXPORT_BYDAY}
