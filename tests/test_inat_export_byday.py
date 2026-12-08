"""Honest tests for bio_automation.inat_export.export_by_day (AGENTS.md rules).

The export's one overriding guarantee is **never drop a frame**: every queue
item is written to its day folder, GPS kept/filled when possible and the frame
still exported (and reported) when it has none.  These tests pin that with an
exact count-equality assertion, assert the legitimately GPS-less frame exists
on disk, and give every fail-loud path a positive twin on the same fixture.

Fixtures are real: full-resolution-shaped JPEGs built with Pillow carrying a
real IFD0 DateTime, a camera Model, optional GPS, and (for the strip test)
injected XMP/IPTC APP segments.  Nothing stubs the unit under test; the one
monkeypatch (the GPS-lost test) injects a *bug* into the writer to prove the
verify pass catches it, and has a twin that runs the real writer.
"""
from __future__ import annotations

import io
import json

import pytest
from PIL import Image

from pathlib import Path

from bio_automation import inat_export, settings
from bio_automation.inat_export import (
    ExportError,
    default_roots,
    dms,
    export_by_day,
    load_gpx_geotags,
)

_GPS_IFD = 0x8825


# --------------------------------------------------------------------------- #
# Fixture builders
# --------------------------------------------------------------------------- #

def _app_seg(marker: int, payload: bytes) -> bytes:
    return bytes([0xFF, marker]) + (len(payload) + 2).to_bytes(2, "big") + payload


def _make_jpeg(*, datetime: str, gps: tuple[float, float] | None = None,
               xmp: bool = False, iptc: bool = False,
               color: tuple[int, int, int] = (10, 20, 30)) -> bytes:
    """A full-res-shaped JPEG with a real IFD0 DateTime (tag 306, what
    auto_ingest.read_capture_info reads) and camera Make/Model, plus optional
    GPS and injected XMP/IPTC segments to prove they get stripped."""
    img = Image.new("RGB", (16, 16), color)
    exif = img.getexif()
    exif[306] = datetime                 # DateTime (IFD0)
    exif[271] = "NIKON CORPORATION"      # Make
    exif[272] = "NIKON Z 9"              # Model
    if gps is not None:
        lat, lon = gps
        ifd = exif.get_ifd(_GPS_IFD)
        ifd[1] = "N" if lat >= 0 else "S"
        ifd[2] = dms(lat)
        ifd[3] = "E" if lon >= 0 else "W"
        ifd[4] = dms(lon)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif, quality=95)
    data = bytearray(buf.getvalue())
    segs = b""
    if xmp:
        segs += _app_seg(0xE1, b"http://ns.adobe.com/xap/1.0/\x00<x:xmpmeta>t</x:xmpmeta>")
    if iptc:
        segs += _app_seg(0xED, b"Photoshop 3.0\x008BIM keywords")
    return bytes(data[:2] + segs + data[2:])


def _write_source(src_root, rel: str, data: bytes) -> None:
    path = src_root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _write_queue(queue_dir, items: list[dict]):
    queue_dir.mkdir(parents=True, exist_ok=True)
    path = queue_dir / "inat_queue.json"
    path.write_text(json.dumps(items), encoding="utf-8")
    return path


def _gps_keys(path) -> set[int]:
    return set(Image.open(path).getexif().get_ifd(_GPS_IFD).keys())


def _gps_triple(path, tag: int) -> tuple[float, float, float]:
    val = Image.open(path).getexif().get_ifd(_GPS_IFD)[tag]
    return tuple(float(x) for x in val)


# A four-frame queue exercising all three GPS sources plus the never-drop
# GPS-less case.  Distinct days, groups and values so the assertions are real.
def _four_frame_setup(tmp_path):
    src_root = tmp_path / "F"
    items = [
        {"src": "F", "rel": "2026/2026-06-03/inat-LR/DSC_0001.jpg", "day": "2026-06-03",
         "group": 1, "raw": "2026/2026-06-03/DSC_0001.NEF", "loc_source": "exif"},
        {"src": "F", "rel": "2026/2026-06-03/inat-LR/DSC_0002.jpg", "day": "2026-06-03",
         "group": 1, "raw": "2026/2026-06-03/DSC_0002.NEF", "loc_source": "neighbor",
         "lat": 40.5, "lon": -74.25},
        {"src": "F", "rel": "2026/2026-06-04/inat-LR/DSC_0003.jpg", "day": "2026-06-04",
         "group": 2, "raw": "2026/2026-06-04/DSC_0003.NEF", "loc_source": "none"},
        {"src": "F", "rel": "2026/2026-06-04/inat-LR/DSC_0004.jpg", "day": "2026-06-04",
         "group": 2, "raw": "2026/2026-06-04/DSC_0004.NEF", "loc_source": "none"},
    ]
    _write_source(src_root, items[0]["rel"], _make_jpeg(datetime="2026:06:03 07:15:30",
                                                        gps=(37.5, -122.25)))
    _write_source(src_root, items[1]["rel"], _make_jpeg(datetime="2026:06:03 08:00:00",
                                                        xmp=True, iptc=True))
    _write_source(src_root, items[2]["rel"], _make_jpeg(datetime="2026:06:04 10:00:00"))
    _write_source(src_root, items[3]["rel"], _make_jpeg(datetime="2026:06:04 11:00:00"))

    geotags = {"offset": 0, "items": [
        {"rel": "2026/2026-06-04/DSC_0003.NEF", "day": "2026-06-04", "gps": True,
         "lat": 41.0, "lon": -75.0, "loc_sigma_m": 3.0, "status": "ok"},
        {"rel": "2026/2026-06-04/DSC_0004.NEF", "day": "2026-06-04", "gps": False,
         "lat": None, "lon": None, "loc_sigma_m": None, "status": "no-fix"},
    ]}
    geotag_path = tmp_path / "new_raw_geotags.json"
    geotag_path.write_text(json.dumps(geotags), encoding="utf-8")

    queue_path = _write_queue(tmp_path / "queue", items)
    out_dir = tmp_path / "out"
    return src_root, queue_path, geotag_path, out_dir, items


# --------------------------------------------------------------------------- #
# dms (exact values)
# --------------------------------------------------------------------------- #

def test_dms_exact_triples():
    assert dms(37.5) == (37.0, 30.0, 0.0)
    assert dms(-122.25) == (122.0, 15.0, 0.0)   # magnitude only; sign is the ref tag
    assert dms(41.0) == (41.0, 0.0, 0.0)


# --------------------------------------------------------------------------- #
# default_roots: consumer reads the producer's knob (BIO_SRC), not BIO_LIBRARY
# --------------------------------------------------------------------------- #

def test_default_roots_uses_bio_src_not_bio_library(monkeypatch):
    # The queue producer resolves 'F' from BIO_SRC (settings.SRC). Point SRC and
    # LIBRARY at DIFFERENT roots: default_roots must follow SRC, so a library
    # relocated via BIO_SRC alone cannot make the consumer read a stale root.
    monkeypatch.setattr(settings, "SRC", Path(r"X:\relocated-src"))
    monkeypatch.setattr(settings, "LIBRARY", Path(r"Z:\stale-library"))
    monkeypatch.setattr(settings, "NAS", Path(r"Y:\Bio-nas"))
    roots = default_roots()
    assert roots["F"] == Path(r"X:\relocated-src")    # follows BIO_SRC
    assert roots["F"] != Path(r"Z:\stale-library")    # NOT BIO_LIBRARY
    assert roots["NAS"] == Path(r"Y:\Bio-nas")         # NAS follows BIO_NAS


# --------------------------------------------------------------------------- #
# load_gpx_geotags (positive + negative on the same file)
# --------------------------------------------------------------------------- #

def test_load_gpx_keeps_fixed_and_drops_unfixed(tmp_path):
    data = {"offset": 0, "items": [
        {"rel": "a/DSC_1.NEF", "day": "2026-06-04", "gps": True, "lat": 41.0, "lon": -75.0},
        {"rel": "a/DSC_2.NEF", "day": "2026-06-04", "gps": False, "lat": None, "lon": None},
    ]}
    p = tmp_path / "g.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    table = load_gpx_geotags(p)
    assert table == {("a/DSC_1.NEF", "2026-06-04"): (41.0, -75.0)}  # fixed kept
    assert ("a/DSC_2.NEF", "2026-06-04") not in table              # unfixed dropped


# --------------------------------------------------------------------------- #
# The never-drop guarantee: count equality + every frame on disk
# --------------------------------------------------------------------------- #

def test_export_never_drops_a_frame_and_sorts_by_day(tmp_path):
    src_root, queue_path, geotag_path, out_dir, items = _four_frame_setup(tmp_path)

    report = export_by_day(queue_path, out_dir, geotag_path=geotag_path,
                           roots={"F": src_root})

    # Never-drop: exactly as many frames out as in, nothing excluded for GPS.
    assert report["input_count"] == 4
    assert report["total_exported"] == 4

    # Exact day-folder paths (day derived from each file's own EXIF).
    paths = {
        "f": out_dir / "2026-06-03" / "g0001_01_DSC_0001.jpg",
        "q": out_dir / "2026-06-03" / "g0001_02_DSC_0002.jpg",
        "x": out_dir / "2026-06-04" / "g0002_01_DSC_0003.jpg",
        "n": out_dir / "2026-06-04" / "g0002_02_DSC_0004.jpg",
    }
    for p in paths.values():
        assert p.is_file()

    assert report["per_day_counts"] == {"2026-06-03": 2, "2026-06-04": 2}
    assert report["gps_source_counts"] == {"file": 1, "queue": 1, "gpx": 1}

    # The GPS-less frame is NOT dropped: it is on disk in its day folder AND listed.
    assert paths["n"].is_file()
    assert report["needs_gps_count"] == 1
    assert report["needs_gps"] == [
        {"rel": "2026/2026-06-04/inat-LR/DSC_0004.jpg",
         "reason": "no GPS in file, no GPX match"},
    ]
    assert report["offenders"] == []

    # GPS per source: file kept exactly, queue + gpx filled to exact dms values,
    # the GPS-less frame has none.
    assert _gps_triple(paths["f"], 2) == dms(37.5)
    assert _gps_triple(paths["f"], 4) == dms(-122.25)
    assert _gps_triple(paths["q"], 2) == dms(40.5)
    assert _gps_triple(paths["q"], 4) == dms(-74.25)
    assert _gps_triple(paths["x"], 2) == dms(41.0)
    assert _gps_triple(paths["x"], 4) == dms(-75.0)
    assert _gps_keys(paths["n"]) == set()

    # Metadata: camera EXIF + DateTimeOriginal kept; XMP/IPTC stripped (item 2
    # had both injected).
    assert Image.open(paths["q"]).getexif().get(272) == "NIKON Z 9"
    q_bytes = paths["q"].read_bytes()
    assert b"http://ns.adobe.com/xap" not in q_bytes
    assert b"Photoshop 3.0" not in q_bytes


def test_export_is_idempotent_no_part_left(tmp_path):
    src_root, queue_path, geotag_path, out_dir, _ = _four_frame_setup(tmp_path)

    export_by_day(queue_path, out_dir, geotag_path=geotag_path, roots={"F": src_root})
    first = {p: (p.stat().st_size, p.stat().st_mtime_ns)
             for p in sorted(out_dir.rglob("*.jpg"))}

    export_by_day(queue_path, out_dir, geotag_path=geotag_path, roots={"F": src_root})
    second = {p: (p.stat().st_size, p.stat().st_mtime_ns)
              for p in sorted(out_dir.rglob("*.jpg"))}

    assert second == first                      # identical files, not rewritten
    assert list(out_dir.rglob("*.part")) == []  # crash-safe temp never left behind


# --------------------------------------------------------------------------- #
# Fail-loud: GPS lost (forced bug) + its clean twin
# --------------------------------------------------------------------------- #

def _one_file_gps_setup(tmp_path):
    src_root = tmp_path / "F"
    item = {"src": "F", "rel": "2026/2026-06-03/inat-LR/DSC_9001.jpg", "day": "2026-06-03",
            "group": 7, "raw": "2026/2026-06-03/DSC_9001.NEF", "loc_source": "exif"}
    _write_source(src_root, item["rel"], _make_jpeg(datetime="2026:06:03 07:15:30",
                                                    gps=(51.5, -0.12)))
    queue_path = _write_queue(tmp_path / "queue", [item])
    return src_root, queue_path, tmp_path / "out"


def test_export_gps_lost_fails_loud(tmp_path, monkeypatch):
    src_root, queue_path, out_dir = _one_file_gps_setup(tmp_path)

    real = inat_export._strip_and_merge

    def drop_gps(src_bytes, exif):
        exif.get_ifd(_GPS_IFD).clear()   # the bug: writer loses the file's GPS
        return real(src_bytes, exif)

    monkeypatch.setattr(inat_export, "_strip_and_merge", drop_gps)

    with pytest.raises(ExportError, match="GPS lost"):
        export_by_day(queue_path, out_dir, roots={"F": src_root})


def test_export_keeps_file_gps_without_the_bug(tmp_path):
    # Positive twin: same single file-GPS fixture, real writer -> GPS kept, no raise.
    src_root, queue_path, out_dir = _one_file_gps_setup(tmp_path)
    report = export_by_day(queue_path, out_dir, roots={"F": src_root})
    assert report["total_exported"] == 1
    assert report["gps_source_counts"] == {"file": 1, "queue": 0, "gpx": 0}
    assert report["offenders"] == []
    dest = out_dir / "2026-06-03" / "g0007_01_DSC_9001.jpg"
    assert _gps_triple(dest, 2) == dms(51.5)
    assert _gps_triple(dest, 4) == dms(-0.12)


# A frame with NO GPS of its own but a queue (neighbor) fix: GPS is FILLED, not
# kept.  The verify postcondition must flag GPS lost here too, not only for
# source-had-GPS frames.
def _one_file_filled_gps_setup(tmp_path):
    src_root = tmp_path / "F"
    item = {"src": "F", "rel": "2026/2026-06-03/inat-LR/DSC_9100.jpg", "day": "2026-06-03",
            "group": 8, "raw": "2026/2026-06-03/DSC_9100.NEF", "loc_source": "neighbor",
            "lat": 48.25, "lon": 11.5}
    _write_source(src_root, item["rel"], _make_jpeg(datetime="2026:06:03 09:30:00"))  # no file GPS
    queue_path = _write_queue(tmp_path / "queue", [item])
    return src_root, queue_path, tmp_path / "out"


def test_export_filled_gps_lost_fails_loud(tmp_path, monkeypatch):
    # Filled-from-queue GPS dropped by a writer bug must still be caught: the
    # postcondition covers had-or-filled, not just source_had_gps.
    src_root, queue_path, out_dir = _one_file_filled_gps_setup(tmp_path)

    real = inat_export._strip_and_merge

    def drop_gps(src_bytes, exif):
        exif.get_ifd(_GPS_IFD).clear()   # the bug: writer loses the just-filled GPS
        return real(src_bytes, exif)

    monkeypatch.setattr(inat_export, "_strip_and_merge", drop_gps)

    with pytest.raises(ExportError, match="GPS lost: frame GPS .queue."):
        export_by_day(queue_path, out_dir, roots={"F": src_root})


def test_export_fills_queue_gps_without_the_bug(tmp_path):
    # Positive twin: same fixture, real writer -> queue GPS filled to exact dms, no raise.
    src_root, queue_path, out_dir = _one_file_filled_gps_setup(tmp_path)
    report = export_by_day(queue_path, out_dir, roots={"F": src_root})
    assert report["total_exported"] == 1
    assert report["gps_source_counts"] == {"file": 0, "queue": 1, "gpx": 0}
    assert report["offenders"] == []
    dest = out_dir / "2026-06-03" / "g0008_01_DSC_9100.jpg"
    assert _gps_triple(dest, 2) == dms(48.25)
    assert _gps_triple(dest, 4) == dms(11.5)


# --------------------------------------------------------------------------- #
# Fail-loud: stale-day mismatch + its clean twin
# --------------------------------------------------------------------------- #

def test_export_day_mismatch_fails_loud(tmp_path):
    src_root = tmp_path / "F"
    # The file's EXIF says 2026-06-03, but the (stale) queue claims 2026-06-05.
    item = {"src": "F", "rel": "2026/2026-06-05/inat-LR/DSC_5.jpg", "day": "2026-06-05",
            "group": 3, "raw": "2026/2026-06-05/DSC_5.NEF"}
    _write_source(src_root, item["rel"], _make_jpeg(datetime="2026:06:03 07:15:30",
                                                    gps=(10.0, 20.0)))
    queue_path = _write_queue(tmp_path / "queue", [item])
    with pytest.raises(ExportError, match="day mismatch"):
        export_by_day(queue_path, tmp_path / "out", roots={"F": src_root})


def test_export_day_match_passes(tmp_path):
    # Positive twin: the SAME file, queue day corrected to match its EXIF.
    src_root = tmp_path / "F"
    item = {"src": "F", "rel": "2026/2026-06-03/inat-LR/DSC_5.jpg", "day": "2026-06-03",
            "group": 3, "raw": "2026/2026-06-03/DSC_5.NEF"}
    _write_source(src_root, item["rel"], _make_jpeg(datetime="2026:06:03 07:15:30",
                                                    gps=(10.0, 20.0)))
    queue_path = _write_queue(tmp_path / "queue", [item])
    report = export_by_day(queue_path, tmp_path / "out", roots={"F": src_root})
    assert report["total_exported"] == 1
    assert (tmp_path / "out" / "2026-06-03" / "g0003_01_DSC_5.jpg").is_file()


# --------------------------------------------------------------------------- #
# Fail-loud: adobe-stock source refused + its clean twin
# --------------------------------------------------------------------------- #

def test_export_refuses_adobe_stock_source(tmp_path):
    src_root = tmp_path / "F"
    item = {"src": "F", "rel": "adobe-stock/2026/DSC_8.jpg", "day": "2026-06-03",
            "group": 4, "raw": "2026/2026-06-03/DSC_8.NEF"}
    _write_source(src_root, item["rel"], _make_jpeg(datetime="2026:06:03 07:15:30"))
    queue_path = _write_queue(tmp_path / "queue", [item])
    with pytest.raises(ExportError, match="adobe-stock"):
        export_by_day(queue_path, tmp_path / "out", roots={"F": src_root})


def test_export_non_adobe_source_passes(tmp_path):
    # Positive twin: identical file under a normal (non adobe-stock) relpath.
    src_root = tmp_path / "F"
    item = {"src": "F", "rel": "2026/2026-06-03/inat-LR/DSC_8.jpg", "day": "2026-06-03",
            "group": 4, "raw": "2026/2026-06-03/DSC_8.NEF"}
    _write_source(src_root, item["rel"], _make_jpeg(datetime="2026:06:03 07:15:30"))
    queue_path = _write_queue(tmp_path / "queue", [item])
    report = export_by_day(queue_path, tmp_path / "out", roots={"F": src_root})
    assert report["total_exported"] == 1
    assert report["needs_gps_count"] == 1
    assert (tmp_path / "out" / "2026-06-03" / "g0004_01_DSC_8.jpg").is_file()
