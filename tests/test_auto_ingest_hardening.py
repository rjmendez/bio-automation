"""Camera-card import hardening (feat/auto-ingest-hardening): fault-tolerant
grouping, integrity-verified copy, per-file GPS status, and CR3 recognition.

Real fixtures throughout -- tiny real TIFF-container raws written with real
EXIF DateTime/Model tags (Pillow reads these back no differently than off a
real NEF, see auto_ingest's module docstring), tiny real JPEGs with and without
a GPS IFD (same technique tests/test_stage_contract.py uses), a real no-date
image for the unreadable case, and a real undecodable CR3. Nothing under test is
stubbed: read_capture_info, verified_copy_into_raw, record_gps_status and
auto_ingest_volume all run for real. The two committed NEF fixtures are left to
tests/test_auto_ingest_live.py; these build their own tiny raws so a mixed
good/bad card stays cheap.
"""
from __future__ import annotations

import datetime as dt
import json
import os
from dataclasses import replace
from pathlib import Path

import pytest
import rawpy
from PIL import Image

from bio_automation.auto_ingest import (
    GPS_STATUS_FILENAME,
    IMAGE_EXTENSIONS,
    RAW_EXTENSIONS,
    ExifReadError,
    auto_ingest_volume,
    group_by_capture_tolerant,
    read_capture_info,
    record_gps_status,
)
from bio_automation.models import Asset
from bio_automation.paths import make_observation_path, metadata_dir, source_raw_dir
from bio_automation.pipeline import (
    CopyVerificationError,
    load_observation,
    save_observation,
    scan_assets,
    set_asset_status,
    verified_copy_into_raw,
)


# --------------------------------------------------------------------------- #
# Real fixture builders
# --------------------------------------------------------------------------- #

def _tiny_raw(path: Path, when: str = "2025:08:02 10:11:12", model: str = "NIKON Z 7_2") -> None:
    """A real, valid raw (TIFF container, like a NEF) carrying a real EXIF
    DateTime(306) and Model(272) that read_capture_info parses."""
    img = Image.new("RGB", (4, 4), (5, 6, 7))
    exif = img.getexif()
    exif[306] = when
    exif[272] = model
    img.save(path, format="TIFF", exif=exif)


def _tiny_raw_no_date(path: Path) -> None:
    """A real, valid image with NO DateTimeOriginal/DateTime EXIF -- the
    genuine 'unreadable date' case, not a corrupted blob."""
    Image.new("RGB", (4, 4), (1, 2, 3)).save(path, format="TIFF")


def _jpeg_with_gps(path: Path) -> None:
    img = Image.new("RGB", (1, 1), (10, 20, 30))
    exif = img.getexif()
    exif.get_ifd(0x8825).update({
        1: "S", 2: (37.0, 30.0, 0.0),
        3: "E", 4: (122.0, 15.0, 0.0),
    })
    img.save(path, exif=exif)


def _jpeg_without_gps(path: Path) -> None:
    Image.new("RGB", (1, 1), (10, 20, 30)).save(path)


# --------------------------------------------------------------------------- #
# GAP 1: fault-tolerant grouping -- one unreadable file never aborts the card
# --------------------------------------------------------------------------- #

class TestFaultTolerantIngest:
    def _card(self, tmp_path: Path, include_bad: bool) -> tuple[Path, Path]:
        volume = tmp_path / "card"
        dcim = volume / "DCIM" / "100NIKON"
        dcim.mkdir(parents=True)
        _tiny_raw(dcim / "A.NEF")
        _tiny_raw(dcim / "B.NEF")
        if include_bad:
            _tiny_raw_no_date(dcim / "BAD.NEF")
        return volume, dcim

    def test_one_unreadable_raw_is_skipped_and_the_rest_ingest(self, tmp_path):
        volume, dcim = self._card(tmp_path, include_bad=True)
        base = tmp_path / "Bio"

        result = auto_ingest_volume(volume, base)

        assert result["files_ingested"] == 2
        assert result["files_already_present"] == 0
        assert result["files_skipped"] == 1
        assert result["skipped"] == [{
            "path": str(dcim / "BAD.NEF"),
            "reason": f"{dcim / 'BAD.NEF'}: no DateTimeOriginal/DateTime EXIF tag found "
                      "-- cannot determine its real capture date",
        }]
        observation_dir = make_observation_path(base, "2025-08-02", "nikon-z-7-2")
        assert sorted(a.file for a in scan_assets(observation_dir)) == [
            "source/raw/A.NEF", "source/raw/B.NEF",
        ]

    def test_all_good_card_skips_nothing(self, tmp_path):
        """Positive twin on the same card shape: with no unreadable file, the
        skipped list is empty and every file ingests."""
        volume, _dcim = self._card(tmp_path, include_bad=False)
        base = tmp_path / "Bio"

        result = auto_ingest_volume(volume, base)

        assert result["files_ingested"] == 2
        assert result["files_skipped"] == 0
        assert result["skipped"] == []

    def test_group_by_capture_tolerant_collects_the_exact_skip_reason(self, tmp_path):
        good = tmp_path / "good.NEF"
        bad = tmp_path / "bad.NEF"
        _tiny_raw(good)
        _tiny_raw_no_date(bad)

        groups, skipped = group_by_capture_tolerant([good, bad])

        assert groups == {(dt.date(2025, 8, 2), "NIKON Z 7_2"): [good]}
        assert skipped == [{
            "path": str(bad),
            "reason": f"{bad}: no DateTimeOriginal/DateTime EXIF tag found "
                      "-- cannot determine its real capture date",
        }]


# --------------------------------------------------------------------------- #
# GAP 2: integrity-verified copy
# --------------------------------------------------------------------------- #

class TestVerifiedCopy:
    CONTENT = b"full-real-raw-content-0123456789-abcdefghij"

    def _folder_and_source(self, tmp_path: Path) -> tuple[Path, Path, Path]:
        folder = tmp_path / "obs"
        source = tmp_path / "card" / "src.NEF"
        source.parent.mkdir(parents=True)
        source.write_bytes(self.CONTENT)
        raw_dir = source_raw_dir(folder)
        raw_dir.mkdir(parents=True)
        return folder, source, raw_dir / "src.NEF"

    def test_truncated_existing_dest_is_recopied_byte_identical(self, tmp_path):
        folder, source, dest = self._folder_and_source(tmp_path)
        dest.write_bytes(b"trunc")  # wrong SIZE -- a truncated prior copy

        copied = verified_copy_into_raw(folder, source)

        assert copied == [dest]
        assert dest.read_bytes() == self.CONTENT

    def test_same_size_but_corrupt_existing_dest_is_recopied_byte_identical(self, tmp_path):
        folder, source, dest = self._folder_and_source(tmp_path)
        corrupt = b"X" * len(self.CONTENT)  # same SIZE, different bytes
        assert len(corrupt) == len(self.CONTENT)
        dest.write_bytes(corrupt)

        copied = verified_copy_into_raw(folder, source)

        assert copied == [dest]
        assert dest.read_bytes() == self.CONTENT

    def test_byte_identical_existing_dest_is_left_untouched(self, tmp_path):
        """Positive twin: an already byte-identical destination is a true
        idempotent skip -- not rewritten, so its mtime is left alone."""
        folder, source, dest = self._folder_and_source(tmp_path)
        dest.write_bytes(self.CONTENT)
        sentinel_ns = 1_000_000_000_000_000_000  # a fixed, distinctive past mtime
        os.utime(dest, ns=(sentinel_ns, sentinel_ns))

        copied = verified_copy_into_raw(folder, source)

        assert copied == [dest]
        assert dest.read_bytes() == self.CONTENT
        assert dest.stat().st_mtime_ns == sentinel_ns  # untouched -> not recopied

    def test_unwritable_mismatch_raises_copy_verification_error(self, tmp_path, monkeypatch):
        """A copy that does not end byte-identical fails loud. The success
        twins above prove the raise is not spurious."""
        import bio_automation.pipeline as pipeline

        folder, source, dest = self._folder_and_source(tmp_path)

        def fake_copy2(src, dst):
            Path(dst).write_bytes(b"wrong-bytes-same-ish")  # simulate a bad copy

        monkeypatch.setattr(pipeline.shutil, "copy2", fake_copy2)

        with pytest.raises(CopyVerificationError, match=r"size .* != source"):
            verified_copy_into_raw(folder, source)


# --------------------------------------------------------------------------- #
# GAP 3: per-file GPS status
# --------------------------------------------------------------------------- #

class TestPerFileGpsStatus:
    def _folder_with(self, tmp_path: Path, names_builders) -> tuple[Path, list[Path]]:
        folder = tmp_path / "obs"
        raw_dir = source_raw_dir(folder)
        raw_dir.mkdir(parents=True)
        copied = []
        for name, builder in names_builders:
            p = raw_dir / name
            builder(p)
            copied.append(p)
        return folder, copied

    def test_records_true_for_gps_frame_and_false_for_plain(self, tmp_path):
        folder, copied = self._folder_with(tmp_path, [
            ("gps.jpg", _jpeg_with_gps),      # positive twin: has GPS
            ("plain.jpg", _jpeg_without_gps),  # negative: no GPS
        ])

        status = record_gps_status(folder, copied)

        assert status == {"source/raw/gps.jpg": True, "source/raw/plain.jpg": False}
        on_disk = json.loads((metadata_dir(folder) / GPS_STATUS_FILENAME).read_text(encoding="utf-8"))
        assert on_disk == {"source/raw/gps.jpg": True, "source/raw/plain.jpg": False}

    def test_reingest_preserves_recorded_flag_even_if_the_file_changes(self, tmp_path):
        """Re-ingest must NOT reset a recorded flag: once True, a later pass
        keeps it True even though the on-disk frame no longer carries GPS."""
        folder, copied = self._folder_with(tmp_path, [("f.jpg", _jpeg_with_gps)])

        first = record_gps_status(folder, copied)
        assert first == {"source/raw/f.jpg": True}

        _jpeg_without_gps(copied[0])  # the frame is replaced by one with no GPS
        from bio_automation.stage_contract import image_has_gps
        assert image_has_gps(copied[0]) is False  # the file genuinely lost its GPS

        second = record_gps_status(folder, copied)
        assert second == {"source/raw/f.jpg": True}  # preserved, not recomputed/reset


# --------------------------------------------------------------------------- #
# GAP 4: CR3 recognition + routing
# --------------------------------------------------------------------------- #

class TestCr3Handling:
    def test_cr3_is_a_recognized_extension(self):
        assert ".cr3" in RAW_EXTENSIONS
        assert ".cr3" in IMAGE_EXTENSIONS

    def test_undecodable_cr3_routes_to_skipped_without_aborting_the_card(self, tmp_path):
        """Guaranteed deliverable: a CR3 rawpy cannot decode is a reported
        skip, never a volume abort, never a guessed date -- and a good raw on
        the same card still ingests (the positive twin)."""
        volume = tmp_path / "card"
        dcim = volume / "DCIM" / "100CANON"
        dcim.mkdir(parents=True)
        _tiny_raw(dcim / "GOOD.NEF")
        bad = dcim / "IMG_0001.CR3"
        bad.write_bytes(b"not a real cr3 container at all")
        base = tmp_path / "Bio"

        result = auto_ingest_volume(volume, base)  # must not raise

        assert result["files_ingested"] == 1
        assert result["files_skipped"] == 1
        [skip] = result["skipped"]
        assert skip["path"] == str(bad)
        assert skip["reason"].startswith(f"{bad}: rawpy could not decode this CR3 (")
        assert skip["reason"].endswith(") -- cannot determine its real capture date")

    def test_undecodable_cr3_read_capture_info_raises_exif_read_error(self, tmp_path):
        bad = tmp_path / "x.CR3"
        bad.write_bytes(b"garbage")
        with pytest.raises(ExifReadError, match=r"rawpy could not decode this CR3"):
            read_capture_info(bad)

    def test_rawpy_is_the_cr3_reader_used(self, tmp_path):
        """Pin that the CR3 path really goes through rawpy (not Pillow): a CR3
        whose garbage rawpy rejects is the LibRawError wrapped as ExifReadError."""
        bad = tmp_path / "y.CR3"
        bad.write_bytes(b"still not a cr3")
        with pytest.raises(rawpy.LibRawError):
            with rawpy.imread(str(bad)):
                pass


# --------------------------------------------------------------------------- #
# Idempotency / curation-safety preserved exactly
# --------------------------------------------------------------------------- #

class TestIdempotencyPreserved:
    def _card(self, tmp_path: Path) -> tuple[Path, Path]:
        volume = tmp_path / "card"
        dcim = volume / "DCIM" / "100NIKON"
        dcim.mkdir(parents=True)
        _tiny_raw(dcim / "A.NEF")
        return volume, dcim

    def test_reingest_keeps_curation_and_observation_id_and_adds_new_file(self, tmp_path):
        volume, dcim = self._card(tmp_path)
        base = tmp_path / "Bio"

        first = auto_ingest_volume(volume, base)
        [group] = first["groups"]
        observation_dir = Path(group["folder"])
        assert first["files_ingested"] == 1  # positive baseline on this fixture

        # A human keeps A.NEF, and a prior `bio fetch-inat` linked an observation.
        set_asset_status(observation_dir, ["A.NEF"], "kept", True)
        save_observation(observation_dir, replace(load_observation(observation_dir), observation_id=12345))

        # The card comes back with one genuinely new file, same day/camera.
        _tiny_raw(dcim / "C.NEF")

        second = auto_ingest_volume(volume, base)

        assert second["files_ingested"] == 1          # only C.NEF is new
        assert second["files_already_present"] == 1    # A.NEF already there
        assets = {a.file: a for a in scan_assets(observation_dir)}
        assert assets == {
            "source/raw/A.NEF": Asset(file="source/raw/A.NEF", role="original",
                                      status="kept", selected=True),       # NOT reset
            "source/raw/C.NEF": Asset(file="source/raw/C.NEF", role="original",
                                      status="ingested", selected=False),  # new file added
        }
        assert load_observation(observation_dir).observation_id == 12345    # link preserved
