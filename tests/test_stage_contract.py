"""Honest tests for bio_automation.stage_contract (AGENTS.md test rules).

Every negative (raises) test has a positive twin on the same fixture, uses
``pytest.raises(StageContractError, match=<failure class>)``, and exercises the
real functions (no stub of the unit under test).
"""
from __future__ import annotations

import json

import pytest
from PIL import Image

from bio_automation.stage_contract import (
    Artifact,
    StageContract,
    StageContractError,
    by_day,
    gps_present,
    validate_inputs,
    validate_outputs,
    write_json_atomic,
)

# A triage_index-shaped list of objects.  Row 0 carries the boundary values
# (negative latitude, a distinct frame name) so a type check on it is real.
GOOD_INDEX = [
    {"frame": "0001.NEF", "captured_at": "2026-12-08T10:15:00", "day": "2026-12-08", "lat": -37.5},
    {"frame": "0002.NEF", "captured_at": "2026-12-08T11:30:00", "day": "2026-12-08", "lat": 0.0},
    {"frame": "0003.NEF", "captured_at": "2026-12-08T12:45:00", "day": "2026-12-08", "lat": 122.25},
]

INDEX_SCHEMA = {
    "[]": True,
    "row.frame": "str",
    "row.captured_at": "ISO8601",
    "row.day": "YYYY-MM-DD",
    "row.lat": "latlon",
}


def _index_artifact(**kw) -> Artifact:
    return Artifact("triage_index", "triage_index.json", INDEX_SCHEMA, **kw)


def _write_index(path, rows) -> None:
    path.write_text(json.dumps(rows), encoding="utf-8")


# --------------------------------------------------------------------------- #
# validate_inputs: good fixture + mutated twins
# --------------------------------------------------------------------------- #

def test_validate_inputs_good_fixture_passes(tmp_path):
    _write_index(tmp_path / "triage_index.json", GOOD_INDEX)
    contract = StageContract("triage", inputs=(_index_artifact(),), outputs=())
    assert validate_inputs(contract, tmp_path) == ["ok: triage_index (1 file(s))"]


def test_validate_inputs_missing_raises(tmp_path):
    # Same contract as the good twin, but the file was never written.
    contract = StageContract("triage", inputs=(_index_artifact(),), outputs=())
    with pytest.raises(StageContractError, match="MISSING"):
        validate_inputs(contract, tmp_path)


def test_validate_inputs_empty_raises(tmp_path):
    _write_index(tmp_path / "triage_index.json", [])  # parses, but zero rows
    contract = StageContract("triage", inputs=(_index_artifact(),), outputs=())
    with pytest.raises(StageContractError, match="EMPTY"):
        validate_inputs(contract, tmp_path)


def test_validate_inputs_malformed_raises(tmp_path):
    bad = [dict(GOOD_INDEX[0], captured_at="not-a-timestamp")] + GOOD_INDEX[1:]
    _write_index(tmp_path / "triage_index.json", bad)
    contract = StageContract("triage", inputs=(_index_artifact(),), outputs=())
    with pytest.raises(StageContractError, match="MALFORMED"):
        validate_inputs(contract, tmp_path)


def test_validate_inputs_fresh_passes(tmp_path):
    # Positive twin of the STALE test: an input well within max_age_s passes.
    p = tmp_path / "triage_index.json"
    _write_index(p, GOOD_INDEX)
    contract = StageContract("triage", inputs=(_index_artifact(max_age_s=3600.0),), outputs=())
    assert validate_inputs(contract, tmp_path) == ["ok: triage_index (1 file(s))"]


def test_validate_inputs_stale_raises(tmp_path):
    import os
    import time

    p = tmp_path / "triage_index.json"
    _write_index(p, GOOD_INDEX)
    old = time.time() - 10_000  # far older than max_age_s below
    os.utime(p, (old, old))
    contract = StageContract("triage", inputs=(_index_artifact(max_age_s=60.0),), outputs=())
    with pytest.raises(StageContractError, match="STALE"):
        validate_inputs(contract, tmp_path)


def test_validate_inputs_optional_absent_skips(tmp_path):
    ghost = Artifact("ghost", "ghost.json", {"[]": True}, optional=True)
    contract = StageContract("triage", inputs=(ghost,), outputs=())
    assert validate_inputs(contract, tmp_path) == ["skip: ghost (optional, absent)"]


def test_validate_inputs_required_absent_is_not_skipped(tmp_path):
    # Positive twin of the skip test: the SAME artifact, not optional, raises.
    required = Artifact("ghost", "ghost.json", {"[]": True}, optional=False)
    contract = StageContract("triage", inputs=(required,), outputs=())
    with pytest.raises(StageContractError, match="MISSING"):
        validate_inputs(contract, tmp_path)


# --------------------------------------------------------------------------- #
# validate_outputs: mtime ordering + named invariant
# --------------------------------------------------------------------------- #

def test_validate_outputs_runs_invariant_and_passes(tmp_path):
    out = tmp_path / "2026-12-08" / "export.json"  # day-sorted so by_day holds
    out.parent.mkdir(parents=True)
    _write_index(out, GOOD_INDEX)
    art = Artifact("export", "2026-12-08/export.json", INDEX_SCHEMA, produced_by="triage")
    contract = StageContract("triage", inputs=(), outputs=(art,), invariants=("by_day",))
    assert validate_outputs(contract, tmp_path) == [
        "ok: export (1 file(s))",
        "invariant-ok: by_day",
    ]


def test_validate_outputs_failing_invariant_raises(tmp_path):
    # Positive twin above puts the file under a /2026-12-08/ day segment; here it
    # is flat, so the real by_day invariant must reject it.
    out = tmp_path / "export.json"
    _write_index(out, GOOD_INDEX)
    art = Artifact("export", "export.json", INDEX_SCHEMA, produced_by="triage")
    contract = StageContract("triage", inputs=(), outputs=(art,), invariants=("by_day",))
    with pytest.raises(StageContractError, match="by_day"):
        validate_outputs(contract, tmp_path)


# --------------------------------------------------------------------------- #
# gps_present
# --------------------------------------------------------------------------- #

def _write_jpeg_with_gps(path) -> None:
    img = Image.new("RGB", (1, 1), (10, 20, 30))
    exif = img.getexif()
    exif.get_ifd(0x8825).update({
        1: "S", 2: (37.0, 30.0, 0.0),   # GPSLatitudeRef, GPSLatitude
        3: "E", 4: (122.0, 15.0, 0.0),  # GPSLongitudeRef, GPSLongitude
    })
    img.save(path, exif=exif)


def test_gps_present_passes(tmp_path):
    p = tmp_path / "with_gps.jpg"
    _write_jpeg_with_gps(p)
    # Confirm the fixture really carries GPS before trusting the assertion below.
    gps = Image.open(p).getexif().get_ifd(0x8825)
    assert 2 in gps and 4 in gps
    assert gps_present(str(p)) is None


def test_gps_present_stripped_raises(tmp_path):
    # Positive twin writes the same 1x1 JPEG but without the GPS IFD.
    p = tmp_path / "no_gps.jpg"
    Image.new("RGB", (1, 1), (10, 20, 30)).save(p)
    assert Image.open(p).getexif().get_ifd(0x8825) == {}
    with pytest.raises(StageContractError, match="gps_present"):
        gps_present(str(p))


# --------------------------------------------------------------------------- #
# by_day
# --------------------------------------------------------------------------- #

def test_by_day_passes():
    assert by_day("F:/Bio-export/2026-12-08/0001.jpg") is None


def test_by_day_flat_raises():
    with pytest.raises(StageContractError, match="YYYY-MM-DD"):
        by_day("F:/Bio-export/0001.jpg")


# --------------------------------------------------------------------------- #
# write_json_atomic
# --------------------------------------------------------------------------- #

def test_write_json_atomic_overwrites_with_exact_content(tmp_path):
    p = tmp_path / "out.json"
    p.write_text('{"old": true}', encoding="utf-8")
    payload = {"b": 2, "a": [1, 2, 3], "nested": {"k": "v"}}
    write_json_atomic(p, payload)
    assert json.loads(p.read_text(encoding="utf-8")) == payload
    assert not (tmp_path / "out.json.tmp").exists()
    # Formatting mirrors io.write_json (indent=2, sort_keys=True), byte-for-byte.
    assert p.read_text(encoding="utf-8") == json.dumps(payload, indent=2, sort_keys=True)
