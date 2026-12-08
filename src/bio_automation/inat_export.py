"""Day-sorted, hand-upload iNaturalist export of full-resolution originals.

The owner (decided 2026-12-08) hand-uploads to iNaturalist; this pipeline
*never* uploads.  What it must produce is a day-sorted tree of the
FULL-RESOLUTION originals -- not the resized <=2048px upload copies -- with
all metadata (camera EXIF + DateTimeOriginal + GPS) intact, ready for the
owner to drag into the iNat uploader.

The one rule that overrides every other: **never drop a frame.**  Every queue
item is exported.  A frame's own GPS is preserved when present; when absent it
is filled from the queue (``loc_source`` exif/neighbor) or from the phone GPX
track (``new_raw_geotags.json``) when a match exists.  A frame that still has no
location after that is **still exported** (day-sorted, every other field
intact) and listed in a needs-GPS report so the owner can geotag it by hand
before uploading.  Coordinates are never fabricated, and GPS that was already
on a file is never stripped.

Why this module and not the legacy ``build_zip``: the legacy
``pipeline/stages/inat_export.py`` DOES exist (``build_zip`` at line 130, used by
``pipeline/stages/inat_console.py``; its ``dms`` at line 56 and
``drop_tag_segments`` at line 63).  It builds a FLAT zip from the resized
``item.copy``, takes GPS from a console decision, has a silent raw fallback and a
2-day prune -- none of which fit the owner's day-sorted, full-res, never-drop,
hand-upload goal, so its layout/decision-GPS/fallback/prune are deliberately NOT
reused, and ``build_zip`` is left intact for the console flow.  Its two pure
helpers (``dms``, ``drop_tag_segments``) are NOT imported either, for one
concrete reason: that module is a non-importable standalone script that binds
``piexif`` and ``visionlib`` at module top level, and its helpers speak piexif's
data model (``dms`` returns ``(num, den)`` rational tuples; ``drop_tag_segments``
assumes a piexif ``load``/``dump`` round-trip downstream).  This package
deliberately keeps ``piexif`` out of its dependencies (only Pillow is declared in
``pyproject.toml``), so the two helpers are reimplemented Pillow-only here --
``dms`` returning the float triple Pillow serialises, ``_strip_and_merge`` doing
the APPn surgery against a ``PIL.Image.Exif`` block -- rather than pulling piexif
into the package to share them.

Lossless EXIF surgery (no re-encode): the full-resolution JPEG's compressed
scan is copied byte-for-byte.  Only the APPn marker segments are rewritten --
the XMP (APP1 ``http://ns.adobe.com/xap/``) and IPTC/Photoshop (APP13
``Photoshop 3.0``) segments are dropped, and a single merged Exif APP1 (camera
tags + DateTimeOriginal, with GPS kept or filled) is written in their place.
``piexif`` is deliberately not used -- it is not a declared dependency; only
Pillow (``pyproject.toml``) is, and Pillow both builds the Exif block
(:meth:`PIL.Image.Exif.tobytes`) and reads it back, exactly as
:func:`bio_automation.stage_contract.gps_present` does.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

from PIL import Image

from . import settings
from .auto_ingest import ExifReadError, read_capture_info
from .io import read_json
from .stage_contract import (
    CONTRACTS,
    StageContractError,
    by_day,
    validate_inputs,
    validate_outputs,
    write_json_atomic,
)

# GPS lives in its own EXIF IFD (0x8825); the tags iNat needs and we read back.
_GPS_IFD = 0x8825
_GPS_LAT_REF, _GPS_LAT, _GPS_LON_REF, _GPS_LON = 1, 2, 3, 4

_SOI = b"\xff\xd8"
_XMP_PREFIX = b"http://ns.adobe.com/xap/"
_IPTC_PREFIX = b"Photoshop 3.0\x00"
_EXIF_PREFIX = b"Exif\x00\x00"

_ADOBE_STOCK_SEGMENT = "adobe-stock"


class ExportError(RuntimeError):
    """A day-sorted export could not honour its own guarantees.

    Raised loud (never swallowed) for a refused adobe-stock source, a stale
    queue whose recorded ``day`` disagrees with the file's own EXIF capture
    day, or a postcondition offender (GPS lost, DateTimeOriginal missing, a
    file not under a day folder, a corrupted write).  A frame that is
    legitimately GPS-less is NOT one of these: it is exported and reported.
    """


# --------------------------------------------------------------------------- #
# Source resolution  (src -> root map; NOT a hardcoded drive)
# --------------------------------------------------------------------------- #

def default_roots() -> dict[str, Path]:
    """The ``src`` token -> root directory map, from :mod:`settings` so no drive
    letter is hardcoded here and the SAME knob the queue producer honours is read.

    The queue producer resolves ``F`` from ``BIO_SRC`` and ``NAS`` from
    ``BIO_NAS`` (``root = SRC if item['src']=='F' else NAS`` in
    ``pipeline/stages/build_inat_queue.py`` and ``inat_candidates.py``), so this
    consumer uses ``settings.SRC`` (``BIO_SRC``, default ``F:\\Bio``) and
    ``settings.NAS`` (``BIO_NAS``, default ``Y:\\Bio``) -- NOT ``BIO_LIBRARY``,
    which would silently diverge if the library were relocated via ``BIO_SRC``
    alone.  Roots stay injectable (the ``roots=`` argument) for tests.
    """
    return {"F": Path(settings.SRC), "NAS": Path(settings.NAS)}


def resolve_source(src: str, rel: str, roots: dict[str, Path]) -> Path:
    """The FULL-RESOLUTION prepared JPEG for a queue item: ``roots[src] / rel``.

    ``rel`` is the full-res relpath (e.g. ``2025/2025-06-03/inat-LR/DSC_4030-
    Enhanced-NR.jpg``), NOT ``item.copy`` (the resized upload copy).  An unknown
    ``src`` token, or a resolved path under an adobe-stock tree, fails loud.
    """
    root = roots.get(src)
    if root is None:
        raise ExportError(f"unknown source token {src!r}: not in {sorted(roots)}")
    resolved = root / rel
    if any(part.lower() == _ADOBE_STOCK_SEGMENT for part in resolved.parts):
        raise ExportError(
            f"refusing adobe-stock source {resolved}: this export is iNat originals only")
    return resolved


# --------------------------------------------------------------------------- #
# GPS value conversion
# --------------------------------------------------------------------------- #

def dms(decimal: float) -> tuple[float, float, float]:
    """A decimal degree as the EXIF GPS (degrees, minutes, seconds) triple.

    The sign is dropped (the hemisphere ref tag carries it); the magnitude is
    split into whole degrees, whole minutes and remaining seconds.  Returned as
    plain floats, the form Pillow serialises into the GPS IFD and reads back
    (see :func:`bio_automation.stage_contract.gps_present`).
    """
    magnitude = abs(float(decimal))
    degrees = int(magnitude)
    minutes_full = (magnitude - degrees) * 60
    minutes = int(minutes_full)
    seconds = round((minutes_full - minutes) * 60, 4)
    return (float(degrees), float(minutes), seconds)


def _apply_gps(exif: Image.Exif, lat: float, lon: float) -> None:
    """Embed ``lat``/``lon`` into ``exif``'s GPS IFD (dms + hemisphere refs)."""
    gps = exif.get_ifd(_GPS_IFD)
    gps[_GPS_LAT_REF] = "N" if lat >= 0 else "S"
    gps[_GPS_LAT] = dms(lat)
    gps[_GPS_LON_REF] = "E" if lon >= 0 else "W"
    gps[_GPS_LON] = dms(lon)


def _has_gps(exif: Image.Exif) -> bool:
    gps = exif.get_ifd(_GPS_IFD)
    return _GPS_LAT in gps and _GPS_LON in gps


# --------------------------------------------------------------------------- #
# Lossless JPEG APPn rewrite
# --------------------------------------------------------------------------- #

def _strip_and_merge(src_bytes: bytes, exif: Image.Exif) -> bytes:
    """Return ``src_bytes`` with XMP + IPTC segments dropped and one merged
    Exif APP1 (``exif``) in place of any existing one.

    The compressed image scan (everything from the SOS marker on) is copied
    unchanged, so this is lossless -- no pixel is re-encoded.
    """
    if src_bytes[:2] != _SOI:
        raise ExportError("source is not a JPEG (no SOI marker)")
    exif_segment = b"\xff\xe1" + (len(_EXIF_PREFIX) + len(exif.tobytes()) + 2).to_bytes(2, "big") \
        + _EXIF_PREFIX + exif.tobytes()
    out = bytearray(_SOI)
    out += exif_segment  # our merged Exif first
    i, n = 2, len(src_bytes)
    while i < n:
        if src_bytes[i] != 0xFF:
            out += src_bytes[i:]
            break
        marker = src_bytes[i + 1]
        if marker in (0xD9, 0xDA):  # EOI or SOS (start of scan): copy the rest verbatim
            out += src_bytes[i:]
            break
        if 0xD0 <= marker <= 0xD7 or marker == 0x01:  # standalone markers, no length word
            out += src_bytes[i:i + 2]
            i += 2
            continue
        seg_len = int.from_bytes(src_bytes[i + 2:i + 4], "big")
        segment = src_bytes[i:i + 2 + seg_len]
        payload = src_bytes[i + 4:i + 2 + seg_len]
        i += 2 + seg_len
        if marker == 0xE1 and (payload.startswith(_EXIF_PREFIX) or payload.startswith(_XMP_PREFIX)):
            continue  # drop the old Exif (replaced above) and XMP
        if marker == 0xED and payload.startswith(_IPTC_PREFIX):
            continue  # drop IPTC / Photoshop
        out += segment
    return bytes(out)


# --------------------------------------------------------------------------- #
# GPX geotag side-table
# --------------------------------------------------------------------------- #

def load_gpx_geotags(geotag_path: Path | None) -> dict[tuple[str, str], tuple[float, float]]:
    """``new_raw_geotags.json`` as a ``{(raw relpath, day): (lat, lon)}`` map.

    Only items with a real fix (``gps`` true and both ``lat``/``lon`` present)
    are included -- a geotag row that itself has no coordinates can never fill
    a frame.  ``None`` (no GPX track supplied) yields an empty map.
    """
    if geotag_path is None:
        return {}
    data = read_json(Path(geotag_path))
    table: dict[tuple[str, str], tuple[float, float]] = {}
    for item in data.get("items", []):
        if item.get("gps") and item.get("lat") is not None and item.get("lon") is not None:
            table[(item["rel"], item["day"])] = (float(item["lat"]), float(item["lon"]))
    return table


# --------------------------------------------------------------------------- #
# One frame
# --------------------------------------------------------------------------- #

def _resolve_gps(item: dict, gpx: dict[tuple[str, str], tuple[float, float]]
                 ) -> tuple[tuple[float, float] | None, str]:
    """The coordinates to FILL for a frame with no GPS of its own, and their
    source label.  Queue ``lat``/``lon`` (``loc_source`` exif/neighbor) win over
    the GPX track.  Returns ``(None, "none")`` when nothing fills it."""
    if item.get("lat") is not None and item.get("lon") is not None:
        return (float(item["lat"]), float(item["lon"])), "queue"
    match = gpx.get((item.get("raw"), item.get("day")))
    if match is not None:
        return match, "gpx"
    return None, "none"


def _export_one(item: dict, nn: int, out_dir: Path, roots: dict[str, Path],
                gpx: dict[tuple[str, str], tuple[float, float]]) -> dict:
    """Export a single queue item.  Returns a record describing what was
    written (used by the run report and the verify pass).  Fails loud for an
    adobe-stock source or a day cross-check mismatch; never drops the frame for
    a missing location."""
    source = resolve_source(item["src"], item["rel"], roots)
    src_bytes = source.read_bytes()

    # Day from the file's OWN EXIF capture time, cross-checked against the queue
    # so a stale queue cannot mis-sort a frame.
    capture_day = read_capture_info(source).capture_date.isoformat()
    if capture_day != item["day"]:
        raise ExportError(
            f"day mismatch for {item['rel']}: queue says {item['day']!r} but the file's EXIF "
            f"capture day is {capture_day!r}")

    src_exif = Image.open(source).getexif()
    source_had_gps = _has_gps(src_exif)

    if source_had_gps:
        gps_source = "file"  # keep the file's own GPS untouched
    else:
        coords, label = _resolve_gps(item, gpx)
        gps_source = label
        if coords is not None:
            _apply_gps(src_exif, coords[0], coords[1])

    # The intended final GPS state: present iff the frame kept its own GPS OR we
    # filled it from the queue/GPX.  Only "none" frames legitimately end GPS-less;
    # the verify pass asserts GPS survives the write for every other frame, not
    # just those whose source already had it.
    gps_expected = gps_source in ("file", "queue", "gpx")

    new_bytes = _strip_and_merge(src_bytes, src_exif)

    stem = Path(item["rel"]).stem
    name = f"g{int(item['group']):04d}_{nn:02d}_{stem}.jpg"
    day_dir = out_dir / capture_day
    dest = day_dir / name

    written = _write_idempotent(dest, new_bytes)

    return {
        "rel": item["rel"],
        "day": capture_day,
        "dest": str(dest),
        "gps_source": gps_source,
        "source_had_gps": source_had_gps,
        "gps_expected": gps_expected,
        "written": written,
    }


def _write_idempotent(dest: Path, data: bytes) -> bool:
    """Write ``data`` to ``dest`` crash-safely (``.part`` then :func:`os.replace`).

    Returns ``False`` without writing when an identical file (same size and
    sha256) is already there; leaves no ``.part`` behind in either case.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == len(data) \
            and hashlib.sha256(dest.read_bytes()).digest() == hashlib.sha256(data).digest():
        return False
    part = dest.with_name(dest.name + ".part")
    part.write_bytes(data)
    os.replace(part, dest)
    return True


# --------------------------------------------------------------------------- #
# Verify (postcondition over every written file)
# --------------------------------------------------------------------------- #

def _verify(records: list[dict]) -> list[dict]:
    """Return the list of real offenders over every written file (empty = ok).

    A real error: a frame that SHOULD carry GPS -- its source had it OR it was
    filled from the queue/GPX -- but whose written file lacks it (GPS lost); a
    written file with no readable DateTimeOriginal; a file not under a
    ``/<YYYY-MM-DD>/`` folder; a write that no longer decodes.  A frame that is
    legitimately GPS-less (its source had none and nothing filled it) is NOT an
    offender.
    """
    offenders: list[dict] = []
    for rec in records:
        dest = Path(rec["dest"])
        try:
            by_day(str(dest))
        except StageContractError:
            offenders.append({"rel": rec["rel"], "reason": "not under a /<YYYY-MM-DD>/ day folder"})
        try:
            read_capture_info(dest)
        except ExifReadError:
            offenders.append({"rel": rec["rel"], "reason": "written file has no DateTimeOriginal"})
            continue
        try:
            with Image.open(dest) as img:
                img.load()
                written_has_gps = _has_gps(img.getexif())
        except Exception as exc:  # noqa: BLE001 - any decode failure is a corrupted write
            offenders.append({"rel": rec["rel"], "reason": f"written JPEG does not decode: {exc}"})
            continue
        if rec["gps_expected"] and not written_has_gps:
            offenders.append({
                "rel": rec["rel"],
                "reason": f"GPS lost: frame GPS ({rec['gps_source']}) is missing from the written file"})
    return offenders


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

CONTRACT_STAGE = "inat_export_byday"


def export_by_day(queue_path: Path | str, out_dir: Path | str, *,
                  geotag_path: Path | str | None = None,
                  roots: dict[str, Path] | None = None,
                  report_path: Path | str | None = None) -> dict:
    """Export every item of ``inat_queue.json`` as a day-sorted full-res JPEG.

    Layout ``<out>/<YYYY-MM-DD>/g<group:04d>_<nn:02d>_<stem>.jpg`` (day from the
    file's own EXIF).  GPS is kept when the file has it, else filled from the
    queue or the GPX track, else the frame is exported anyway and listed in the
    needs-GPS report.  Writes the files and a JSON run report; uploads nothing.

    The stage's declared input contract (:data:`stage_contract.CONTRACTS`) is
    validated before, and its output contract after -- the real first contract
    in the registry.  Returns the run report dict.
    """
    queue_path = Path(queue_path)
    out_dir = Path(out_dir)
    roots = roots if roots is not None else default_roots()
    report_path = Path(report_path) if report_path is not None else out_dir / "export_byday_report.json"

    contract = CONTRACTS[CONTRACT_STAGE]
    validate_inputs(contract, queue_path.parent)

    items = read_json(queue_path)
    gpx = load_gpx_geotags(Path(geotag_path) if geotag_path is not None else None)

    group_counter: dict[int, int] = {}
    records: list[dict] = []
    for item in items:
        group = int(item["group"])
        group_counter[group] = group_counter.get(group, 0) + 1
        records.append(_export_one(item, group_counter[group], out_dir, roots, gpx))

    offenders = _verify(records)

    gps_source_counts = {"file": 0, "queue": 0, "gpx": 0}
    needs_gps: list[dict] = []
    per_day_counts: dict[str, int] = {}
    for rec in records:
        if rec["gps_source"] in gps_source_counts:
            gps_source_counts[rec["gps_source"]] += 1
        else:
            needs_gps.append({"rel": rec["rel"], "reason": "no GPS in file, no GPX match"})
        per_day_counts[rec["day"]] = per_day_counts.get(rec["day"], 0) + 1

    report = {
        "stage": CONTRACT_STAGE,
        "input_count": len(items),
        "total_exported": len(records),
        "gps_source_counts": gps_source_counts,
        "needs_gps_count": len(needs_gps),
        "needs_gps": needs_gps,
        "per_day_counts": per_day_counts,
        "offenders": offenders,
    }
    write_json_atomic(report_path, report)

    print(f"inat export-byday: exported {len(records)}/{len(items)} frame(s); "
          f"NEEDS-GPS (hand-geotag before upload): {len(needs_gps)}")

    if offenders:
        detail = "; ".join(f"{o['rel']} ({o['reason']})" for o in offenders)
        raise ExportError(f"export verify failed over {len(offenders)} file(s): {detail}")

    validate_outputs(contract, out_dir)
    return report
