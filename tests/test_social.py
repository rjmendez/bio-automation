"""social: gallery -> observation index, month selection, drafts with local-vision alt text, approval ledger, Bluesky posting.
Real Pillow JPEGs, real exiftool, real atproto TextBuilder; the stubbed dependencies are iNat (fetch), Ollama (api), the label reader and
the Bluesky client (recording fakes)."""
from __future__ import annotations

import csv
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from bio_automation import social, social_gates
from bio_automation.inat import InatNotFoundError
from bio_automation.inat_stock import embed_label
from bio_automation.social import Ledger, SkipObservation, SocialError, VisionError
from bio_automation.social_rules import Audit

TZ = dt.timezone(dt.timedelta(hours=-4))
PRINT = "https://rjmendez.darkroom.com/products/1350563"


def rules_with(**states):
    """The posting rules with some switched: rules_with(month_posting=True, daily_cap=5, auto_approve=False); the rest keep their defaults."""
    import os

    from bio_automation.social_rules import load_rules

    env = {f"BIO_SOCIAL_RULE_{k.upper()}": ("on" if v is True else "off" if v is False else str(v)) for k, v in states.items()}
    return load_rules(Path(os.devnull), env=env)


@pytest.fixture(autouse=True)
def no_real_prints_file(tmp_path, monkeypatch):
    """draft_month loads settings.SOCIAL_PRINTS_FILE by default; point it at a file that does not exist."""
    monkeypatch.setattr(social.settings, "SOCIAL_PRINTS_FILE", tmp_path / "no-prints.csv")


def jpeg(path: Path, size=(64, 48), color=(10, 90, 10)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, "JPEG")
    return path


def write_csv(path: Path, rows: list[dict]) -> Path:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


def cand(obs, title, day, raw, id_, stock="True"):
    return {"id": id_, "stock_candidate": stock, "day": day, "raw": raw, "obs_id": obs, "title": title}


def observation(obs_id=42, grade="research", iconic="Arachnida", place="Bucks County, PA, USA", geoprivacy=None, name="Araneus thaddeus",
                common="Lattice Orbweaver", observed_on="2024-10-01"):
    return {"observation_id": obs_id, "source": "inaturalist",
            "taxon": {"id": 7, "name": name, "preferred_common_name": common, "common_name": common, "iconic_taxon_name": iconic, "rank": "species"},
            "place_guess": place, "observed_on": observed_on, "geoprivacy": geoprivacy, "license": "cc-by-nc", "quality_grade": grade,
            "keywords_seed": []}


class RecordingTitles:
    def __init__(self, titles):
        self.titles, self.calls = titles, []

    def __call__(self, paths):
        self.calls.append(sorted(p.name for p in paths))
        return {p: self.titles.get(p.name, "") for p in paths}


# ----------------------------------------------------------------------------------------------------------- index

class TestObsIndex:
    def gallery(self, tmp_path):
        g = tmp_path / "gallery"
        for rel in ("2024/2024-10/2024-10-01_DSC_1.jpg", "2025/2025-10/2025-10-02_DSC_2.jpg", "2025/2025-10/2025-10-02_DSC_3.jpg",
                    "2025/2025-10/2025-10-02_DSC_4.jpg", "2025/2025-10/2025-10-02_DSC_5.jpg", "2026/2026-03/2026-03-01_DSC_6.jpg"):
            jpeg(g / rel)
        return g

    def test_each_file_resolves_from_its_evidence_or_says_why_not(self, tmp_path):
        g = self.gallery(tmp_path)
        audit = write_csv(tmp_path / "audit.csv", [{"file": "2024-10-01_DSC_1.jpg", "obs_id": "100"}])
        old = write_csv(tmp_path / "old.csv", [cand("201", "Wrong Bee", "2025-10-02", "2025/2025-10-02/DSC_2.NEF", "1"),
                                               cand("300", "Moth", "2025-10-02", "2025/2025-10-02/DSC_4.NEF", "3"),
                                               cand("301", "Moth", "2025-10-02", "2025/2025-10-02/DSC_4.NEF", "4"),
                                               cand("400", "Fly", "2025-10-02", "2025/2025-10-02/DSC_5.NEF", "5")])
        new = write_csv(tmp_path / "new.csv", [cand("200", "Right Bee", "2025-10-02", "2025/2025-10-02/DSC_2.NEF", "1"),
                                               cand("999", "Ant", "2025-10-02", "2025/2025-10-02/DSC_3.NEF", "2", stock="False")])
        titles = RecordingTitles({"2025-10-02_DSC_2.jpg": "Right Bee", "2025-10-02_DSC_4.jpg": "Moth", "2025-10-02_DSC_5.jpg": "Spider"})

        index = social.build_obs_index(g, [audit], [old, new], titles=titles)

        assert index == {
            "files": {"2024/2024-10/2024-10-01_DSC_1.jpg": 100, "2025/2025-10/2025-10-02_DSC_2.jpg": 200},
            "unresolved": {"2025/2025-10/2025-10-02_DSC_3.jpg": "no csv row names this file",
                           "2025/2025-10/2025-10-02_DSC_4.jpg": "ambiguous: observations 300, 301",
                           "2025/2025-10/2025-10-02_DSC_5.jpg": "every csv row's title differs from the one embedded in the file",
                           "2026/2026-03/2026-03-01_DSC_6.jpg": "no csv row names this file"}}
        # titles are read only for files that have candidate-csv evidence
        assert titles.calls == [["2025-10-02_DSC_2.jpg", "2025-10-02_DSC_4.jpg", "2025-10-02_DSC_5.jpg"]]

    def test_enhanced_nr_raw_maps_through_render_name(self, tmp_path):
        g = tmp_path / "gallery"
        jpeg(g / "2025/2025-04/2025-04-25_DSC_3770_14081.jpg")
        c = write_csv(tmp_path / "c.csv", [cand("55", "Wasp", "2025-04-25", "2025/2025-04-25/DSC_3770 (2025_06_03 19_23_22 UTC)-Enhanced-NR.dng", "14081")])

        index = social.build_obs_index(g, [], [c], titles=RecordingTitles({"2025-04-25_DSC_3770_14081.jpg": "Wasp"}))

        assert index == {"files": {"2025/2025-04/2025-04-25_DSC_3770_14081.jpg": 55}, "unresolved": {}}

    def test_read_titles_reads_real_embedded_titles_with_accents(self, tmp_path):
        a, b = jpeg(tmp_path / "a dir" / "café.jpg"), jpeg(tmp_path / "b.jpg")
        embed_label(a, {"title": "Mélange of moths", "caption": "c", "keywords": ["k"]})

        assert social.read_titles([a, b]) == {a: "Mélange of moths", b: ""}

    def test_index_round_trips_and_a_missing_index_names_the_command(self, tmp_path):
        idx = {"files": {"2024/2024-10/x.jpg": 1}, "unresolved": {}}
        social.write_index(idx, tmp_path / "state" / "i.json")
        assert social.load_index(tmp_path / "state" / "i.json") == idx
        with pytest.raises(SocialError, match=r"run `bio social-index` first"):
            social.load_index(tmp_path / "nope.json")


# ----------------------------------------------------------------------------------------------------------- selection

class TestSelection:
    INDEX = {"files": {"2024/2024-10/a.jpg": 1, "2024/2024-10/b.jpg": 1, "2024/2024-10/c.jpg": 2, "2025/2025-10/d.jpg": 3,
                       "2025/2025-10/e.jpg": 4, "2026/2026-10/f.jpg": 5, "2025/2025-11/g.jpg": 6, "2025/2025-01/h.jpg": 7}}

    def test_month_takes_every_year_and_no_other_month(self):
        assert social.month_observations(self.INDEX, 10) == {1: ["2024/2024-10/a.jpg", "2024/2024-10/b.jpg"], 2: ["2024/2024-10/c.jpg"],
                                                             3: ["2025/2025-10/d.jpg"], 4: ["2025/2025-10/e.jpg"], 5: ["2026/2026-10/f.jpg"]}
        assert social.month_observations(self.INDEX, 1) == {7: ["2025/2025-01/h.jpg"]}

    def test_years_take_turns_newest_first_and_excluded_are_left_out(self):
        cands = social.month_observations(self.INDEX, 10)
        order = social.order_candidates(cands, exclude={2}, seed="2026-10-21")
        year = {1: 2024, 3: 2025, 4: 2025, 5: 2026}
        assert [year[o] for o in order] == [2026, 2025, 2024, 2025]
        assert sorted(order) == [1, 3, 4, 5]
        assert social.order_candidates(cands, exclude={2}, seed="2026-10-21") == order


# ----------------------------------------------------------------------------------------------------------- edited-first selection

class TestEditedFirst:
    """social.edited_first collapses a frame's plain/-Enhanced-NR twins to the owner's edit and leads with the edits."""

    def test_edit_wins_its_frame_and_leads(self):
        # DSC_4296 has a plain and an -Enhanced-NR twin (one frame_stem): the edit wins the frame. DSC_1000 is a plain-only frame whose
        # stem sorts BEFORE DSC_4296, so the edited-first ordering (not just the sorted order) is what puts the edit at the head.
        rels = ["2025/2025-06/DSC_1000 (2025_06_08 09_00_00 UTC).jpg",
                "2025/2025-06/DSC_4296 (2025_06_08 22_03_07 UTC).jpg",
                "2025/2025-06/DSC_4296-Enhanced-NR (2025_06_08 22_03_07 UTC).jpg"]
        assert social.edited_first(rels) == ["2025/2025-06/DSC_4296-Enhanced-NR (2025_06_08 22_03_07 UTC).jpg",
                                             "2025/2025-06/DSC_1000 (2025_06_08 09_00_00 UTC).jpg"]

    def test_plain_frame_alone_is_still_chosen(self):
        # positive twin of the above: with no -Enhanced-NR twin, the plain frame survives and is returned unchanged.
        rels = ["2025/2025-06/DSC_4296 (2025_06_08 22_03_07 UTC).jpg"]
        assert social.edited_first(rels) == ["2025/2025-06/DSC_4296 (2025_06_08 22_03_07 UTC).jpg"]

    def test_two_distinct_frames_both_survive(self):
        # negative: two different frame_stems are not collapsed; both -Enhanced-NR edits survive, sorted order kept.
        rels = ["2025/2025-06/DSC_5000-Enhanced-NR (2025_06_08).jpg",
                "2025/2025-06/DSC_4296-Enhanced-NR (2025_06_08).jpg"]
        assert social.edited_first(rels) == ["2025/2025-06/DSC_4296-Enhanced-NR (2025_06_08).jpg",
                                             "2025/2025-06/DSC_5000-Enhanced-NR (2025_06_08).jpg"]

    def test_dated_plain_and_enhanced_collapse_to_the_edit(self):
        # real gallery names: render_name writes a plain twin as <day>_<clean>_<catalogid>.jpg but the owner's edit as
        # <day>_<clean> (...)-Enhanced-NR.jpg (no catalog id). The key strips the trailing catalog id so the plain twin
        # (2025-06-02_DSC_3843_83) keys the same as its edit (2025-06-02_DSC_3843): the edit wins the frame and leads.
        # Positive twin: DSC_1000 is a plain-only _<id> frame with no edit and still survives, returned unchanged.
        rels = ["2025/2025-06/2025-06-02_DSC_1000_55.jpg",
                "2025/2025-06/2025-06-02_DSC_3843_83.jpg",
                "2025/2025-06/2025-06-02_DSC_3843 (2025_06_03 19_23_22 UTC)-Enhanced-NR.jpg"]
        assert social.edited_first(rels) == ["2025/2025-06/2025-06-02_DSC_3843 (2025_06_03 19_23_22 UTC)-Enhanced-NR.jpg",
                                             "2025/2025-06/2025-06-02_DSC_1000_55.jpg"]

    def test_review_enhanced_edit_unites_with_its_dated_plain_twin(self):
        # a _review/stock-enhanced edit (no catalog id, different path prefix) collapses with its dated
        # <year>/<year-month>/..._<id>.jpg plain twin: the path prefix is excluded from the key, so the edit wins the frame
        # and is the one survivor.
        rels = ["2025/2025-06/2025-06-02_DSC_3843_83.jpg",
                "_review/stock-enhanced/2025-06-02_DSC_3843 (2025_06_03 19_23_22 UTC)-Enhanced-NR.jpg"]
        assert social.edited_first(rels) == ["_review/stock-enhanced/2025-06-02_DSC_3843 (2025_06_03 19_23_22 UTC)-Enhanced-NR.jpg"]

    def test_same_frame_number_different_day_stays_distinct(self):
        # reviewer nit (positive twin of the collapse tests above): two files share the camera frame number DSC_4296 but sit in
        # different month folders (different days) and both belong to one observation. The day stays in the key, so they are
        # distinct frames and BOTH survive -- the catalog-id strip must not fold two real frames into one.
        rels = ["2024/2024-06/2024-06-25_DSC_4296_18214.jpg",
                "2025/2025-06/2025-06-02_DSC_4296_83.jpg"]
        assert social.edited_first(rels) == ["2024/2024-06/2024-06-25_DSC_4296_18214.jpg",
                                             "2025/2025-06/2025-06-02_DSC_4296_83.jpg"]

    def test_draft_month_leads_each_post_with_the_edit(self, tmp_path):
        # end to end: the edit twin of obs 1 leads its post; obs 2 has only a plain frame (positive twin) and that plain frame leads.
        g = tmp_path / "gallery"
        index = {"files": {}}
        files = {"2024/2024-10/DSC_1 (2024_10_01).jpg": 1, "2024/2024-10/DSC_1-Enhanced-NR (2024_10_01).jpg": 1,
                 "2024/2024-10/DSC_2 (2024_10_01).jpg": 2}
        for rel, obs in files.items():
            jpeg(g / rel, size=(300, 200))
            index["files"][rel] = obs
        ledger = Ledger(tmp_path / "ledger.jsonl")
        report = social.draft_month(index, ledger, today=dt.date(2026, 10, 21), gallery_dir=g, drafts_dir=tmp_path / "drafts",
                                    keep_pending=2, model="vis:1", fetch=RecordingFetch({1: observation(1), 2: observation(2)}),
                                    read_label=labels, describe_fn=RecordingDescribe(), pick_model=no_model, style_source=lambda: None)
        assert sorted(report["drafted"]) == ["2026-10-obs1", "2026-10-obs2"]
        leads = {d: social.load_draft(tmp_path / "drafts" / d)["images"][0]["source"] for d in report["drafted"]}
        assert leads == {"2026-10-obs1": "2024/2024-10/DSC_1-Enhanced-NR (2024_10_01).jpg",
                         "2026-10-obs2": "2024/2024-10/DSC_2 (2024_10_01).jpg"}
        # obs 1's post carries ONE image: the plain twin was collapsed into its edit
        assert len(social.load_draft(tmp_path / "drafts" / "2026-10-obs1")["images"]) == 1


# ----------------------------------------------------------------------------------------------------------- images

class TestPrepareImage:
    def test_smooth_image_fits_at_the_first_quality_and_the_size_cap(self, tmp_path):
        src = tmp_path / "s.jpg"
        grad = np.tile(np.linspace(0, 255, 3000, dtype=np.uint8), (2000, 1))
        Image.fromarray(np.stack([grad, grad, grad], -1)).save(src, "JPEG", quality=95)

        info = social.prepare_image(src, tmp_path / "o.jpg", max_bytes=1_000_000, max_edge=1200)

        assert (info["width"], info["height"], info["quality"]) == (1200, 800, 90)
        assert info["bytes"] == (tmp_path / "o.jpg").stat().st_size

    def test_noisy_image_is_squeezed_under_the_byte_limit(self, tmp_path):
        src = tmp_path / "n.jpg"
        Image.fromarray(np.random.default_rng(0).integers(0, 255, (2000, 3000, 3), dtype=np.uint8)).save(src, "JPEG", quality=95)

        info = social.prepare_image(src, tmp_path / "o.jpg", max_bytes=100_000, max_edge=1200)

        # 1200 px does not fit even at quality 60, so the size steps down (x0.85: 1020, 867) and the quality restarts at 90
        assert (info["width"], info["height"], info["quality"]) == (867, 578, 70)
        assert info["bytes"] <= 100_000
        assert info["bytes"] == (tmp_path / "o.jpg").stat().st_size

    def test_orientation_is_applied_and_no_metadata_survives(self, tmp_path):
        src = tmp_path / "e.jpg"
        im = Image.new("RGB", (300, 200), (200, 30, 30))
        exif = im.getexif()
        exif[0x0112] = 6                                   # rotate 90 CW on display
        exif[0x8825] = {1: "N", 2: (40.0, 1.0, 0.0)}       # GPS IFD
        im.save(src, "JPEG", exif=exif.tobytes())

        info = social.prepare_image(src, tmp_path / "o.jpg")

        assert (info["width"], info["height"]) == (200, 300)
        out = (tmp_path / "o.jpg").read_bytes()
        assert b"Exif" not in out
        assert dict(Image.open(tmp_path / "o.jpg").getexif()) == {}

    def test_defaults_are_the_official_apps_post_limits_4000_px_and_2_mb(self, tmp_path):
        src = tmp_path / "big.jpg"
        grad = np.tile(np.linspace(0, 255, 5000, dtype=np.uint8), (3000, 1))
        Image.fromarray(np.stack([grad, grad, grad], -1)).save(src, "JPEG", quality=95)

        info = social.prepare_image(src, tmp_path / "o.jpg")

        assert (info["width"], info["height"], info["quality"]) == (4000, 2400, 90)
        assert info["bytes"] <= 2_000_000
        assert (social.settings.BSKY_IMAGE_MAX_BYTES, social.settings.BSKY_IMAGE_MAX_EDGE) == (2_000_000, 4000)

    def test_impossible_limit_raises(self, tmp_path):
        src = jpeg(tmp_path / "x.jpg", size=(400, 300))
        with pytest.raises(SocialError, match=r"no JPEG of at least 256 px fits 10 bytes"):
            social.prepare_image(src, tmp_path / "o.jpg", max_bytes=10, max_edge=400)


# ----------------------------------------------------------------------------------------------------------- vision

class FakeOllama:
    def __init__(self, tags=(), content="A spider rests at the centre of its web.", size=100, size_vram=100, model="vis:1"):
        self.tags, self.content, self.size, self.size_vram, self.model = list(tags), content, size, size_vram, model
        self.calls = []

    def __call__(self, path, body=None, **kw):
        self.calls.append((path, body))
        if path == "/api/tags":
            return {"models": [{"name": n} for n in self.tags]}
        if path == "/api/chat":
            return {"message": {"role": "assistant", "content": self.content}}
        if path == "/api/ps":
            return {"models": [{"name": self.model, "size": self.size, "size_vram": self.size_vram}]}
        raise AssertionError(path)


POOL = """
[[models.pool]]
name = "big-vision:latest"
roles = ["vision"]
rank = 1

[[models.pool]]
name = "small-vision:latest"
roles = ["vision"]
rank = 2

[[models.pool]]
name = "chat:latest"
roles = ["gen"]
rank = 0
"""


class TestVisionModel:
    def test_env_wins(self, monkeypatch, tmp_path):
        monkeypatch.setenv("BIO_VISION_MODEL", "mine:7b")
        api = FakeOllama()
        assert social.vision_model(api=api, pool_file=tmp_path / "none.toml") == "mine:7b"
        assert api.calls == []

    def test_best_ranked_installed_vision_model_of_the_pool(self, monkeypatch, tmp_path):
        monkeypatch.delenv("BIO_VISION_MODEL", raising=False)
        (tmp_path / "p.toml").write_text(POOL, encoding="utf-8")
        assert social.vision_model(api=FakeOllama(tags=["big-vision:latest", "small-vision:latest", "chat:latest"]), pool_file=tmp_path / "p.toml") == "big-vision:latest"
        assert social.vision_model(api=FakeOllama(tags=["small-vision:latest", "chat:latest"]), pool_file=tmp_path / "p.toml") == "small-vision:latest"

    def test_no_installed_vision_model_raises(self, monkeypatch, tmp_path):
        monkeypatch.delenv("BIO_VISION_MODEL", raising=False)
        (tmp_path / "p.toml").write_text(POOL, encoding="utf-8")
        with pytest.raises(VisionError, match=r"no installed model has the 'vision' role"):
            social.vision_model(api=FakeOllama(tags=["chat:latest"]), pool_file=tmp_path / "p.toml")


CONTEXT = {"common_name": "Lattice Orbweaver", "scientific_name": "Araneus thaddeus", "rank": "species", "grade": "Research Grade",
           "observed_on": "October 1, 2024", "place": "Bucks County, PA, USA", "title": "Lattice Orbweaver on web",
           "caption": "Lattice Orbweaver on web.", "keywords": ["web", "autumn"]}


class TestDescribe:
    def test_the_vision_request_bounds_num_ctx_so_the_model_loads_beside_the_text_model(self, tmp_path):
        img = jpeg(tmp_path / "1.jpg")
        api = FakeOllama()
        social.describe(img, CONTEXT, model="vis:1", api=api)
        path, body = api.calls[0]
        assert path == "/api/chat" and body["options"]["num_ctx"] == social.settings.VISION_NUM_CTX

    def test_alt_text_comes_from_the_model_with_every_fact_in_the_prompt(self, tmp_path):
        img = jpeg(tmp_path / "1.jpg", size=(2000, 1000))
        api = FakeOllama(content="  A spider rests\n at the centre of its web. ")

        assert social.describe(img, CONTEXT, model="vis:1", api=api) == "A spider rests at the centre of its web."
        path, body = api.calls[0]
        assert path == "/api/chat" and body["model"] == "vis:1" and body["think"] is False and body["stream"] is False
        prompt = body["messages"][0]["content"]
        for line in ("- Common name: Lattice Orbweaver", "- Scientific name: Araneus thaddeus", "- Date: October 1, 2024",
                     "- Place: Bucks County, PA, USA", "- Stock title: Lattice Orbweaver on web", "- Stock keywords: web, autumn"):
            assert line in prompt.splitlines()
        sent = Image.open(__import__("io").BytesIO(__import__("base64").b64decode(body["messages"][0]["images"][0])))
        assert sent.size == (1024, 512)

    def test_model_partly_in_system_memory_is_refused(self, tmp_path):
        img = jpeg(tmp_path / "1.jpg")
        with pytest.raises(VisionError, match=r"vis:1 is not fully on the GPU"):
            social.describe(img, CONTEXT, model="vis:1", api=FakeOllama(size=100, size_vram=60))

    def test_empty_answer_is_refused(self, tmp_path):
        img = jpeg(tmp_path / "1.jpg")
        with pytest.raises(VisionError, match=r"returned no alt text"):
            social.describe(img, CONTEXT, model="vis:1", api=FakeOllama(content="  "))

    def test_overlong_answer_is_capped_at_the_bluesky_limit(self, tmp_path):
        img = jpeg(tmp_path / "1.jpg")
        assert social.describe(img, CONTEXT, model="vis:1", api=FakeOllama(content="a" * 2500)) == "A" + "a" * 1999

    def test_cleanup_drops_the_opener_and_sentences_that_restate_date_or_place(self, tmp_path):
        img = jpeg(tmp_path / "1.jpg")
        answer = ("The image shows a lattice orbweaver at the hub of its web. Its abdomen is orange with a pale lattice. "
                  "The photo was taken on October 1, 2024, in Bucks County, PA, USA. The background is dark green foliage.")
        assert social.describe(img, CONTEXT, model="vis:1", api=FakeOllama(content=answer)) == (
            "A lattice orbweaver at the hub of its web. Its abdomen is orange with a pale lattice. The background is dark green foliage.")

    def test_cleanup_keeps_an_answer_that_would_otherwise_be_empty_and_leaves_clean_text_alone(self):
        assert social.clean_alt("Seen in Bucks County, PA, USA.", CONTEXT) == "Seen in Bucks County, PA, USA."
        assert social.clean_alt("A spider on a web.  Light from the left.", CONTEXT) == "A spider on a web. Light from the left."
        assert social.clean_alt("This photo is soft at the edges.", {}) == "This photo is soft at the edges."
        assert social.clean_alt("This photo depicts a moth.", {}) == "A moth."


# ----------------------------------------------------------------------------------------------------------- post text

def long_place(n: int) -> str:
    """A county-level place of exactly n characters ("PPP... County, PA, USA"): posts only ever show the county, so a limit test needs a long county name."""
    suffix = " County, PA, USA"
    return "P" * (n - len(suffix)) + suffix


class TestText:
    def test_full_post(self):
        segs = social.text_segments(observation())
        assert social.segments_text(segs) == ("Lattice Orbweaver (Araneus thaddeus)\nResearch Grade\nOctober 1, 2024 · Bucks County, PA, USA\n"
                                              "https://www.inaturalist.org/observations/42\n"
                                              "#macrophotography #nature #inaturalist #Arachnida #arachnids")
        assert "reviewed" not in social.segments_text(segs)                      # nobody reviews a scheduled post: it must not claim it
        assert [s for s in segs if s[0] == "link"] == [["link", "https://www.inaturalist.org/observations/42", "https://www.inaturalist.org/observations/42"]]

    def test_lowercase_common_name_is_capitalised_for_display(self):
        text = social.segments_text(social.text_segments(observation(name="Verbena hastata", common="blue vervain", iconic="Plantae")))
        assert text.startswith("Blue vervain (Verbena hastata)\nResearch Grade\n")
        assert social.display_name({"name": "Verbena hastata"}) == "Verbena hastata"

    def test_private_location_is_left_out_and_shown_when_obscured(self):
        assert "Bucks County" not in social.segments_text(social.text_segments(observation(geoprivacy="private")))
        assert "October 1, 2024 · Bucks County, PA, USA\n" in social.segments_text(social.text_segments(observation(geoprivacy="obscured")))

    def test_unknown_iconic_taxon_gets_the_common_tags_and_its_name(self):
        text = social.segments_text(social.text_segments(observation(iconic="Chromista")))
        assert text.endswith("\n#macrophotography #nature #inaturalist #Chromista")
        assert social.segments_text(social.text_segments(observation(iconic=None))).endswith("\n#macrophotography #nature #inaturalist")

    def test_tags_are_dropped_from_the_end_to_fit_300(self):
        # with a 105-character place the post is exactly 300 characters with every Fungi tag ("fungi" is #Fungi already); one more drops the last
        exact = social.segments_text(social.text_segments(observation(iconic="Fungi", place=long_place(105))))
        assert len(exact) == 300
        assert exact.endswith("\n#macrophotography #nature #inaturalist #Fungi #mycology #mushrooms #fungifriends")
        over = social.segments_text(social.text_segments(observation(iconic="Fungi", place=long_place(106))))
        assert len(over) == 287
        assert over.endswith("\n#macrophotography #nature #inaturalist #Fungi #mycology #mushrooms")

    def test_a_print_link_goes_after_the_inat_link(self):
        segs = social.text_segments(observation(), PRINT)
        assert social.segments_text(segs) == ("Lattice Orbweaver (Araneus thaddeus)\nResearch Grade\nOctober 1, 2024 · Bucks County, PA, USA\n"
                                              "https://www.inaturalist.org/observations/42\nPrints: " + PRINT + "\n"
                                              "#macrophotography #nature #inaturalist #Arachnida #arachnids")
        assert [s[2] for s in segs if s[0] == "link"] == ["https://www.inaturalist.org/observations/42", PRINT]
        assert social.text_segments(observation(), None) == social.text_segments(observation())

    def test_tags_go_before_the_print_link_and_come_back_when_it_has_to_go(self):
        # a 130-character place fits with the print link and no tags (300); at 131 the link goes and the tags that fit return (291)
        kept = social.segments_text(social.text_segments(observation(iconic="Fungi", place=long_place(130)), PRINT))
        assert len(kept) == 300 and kept.endswith("Prints: " + PRINT + "\n")
        dropped = social.segments_text(social.text_segments(observation(iconic="Fungi", place=long_place(131)), PRINT))
        assert len(dropped) == 291 and "Prints:" not in dropped
        assert dropped.endswith("\n#macrophotography #nature #inaturalist #Fungi")

    def test_too_long_without_tags_raises(self):
        with pytest.raises(SocialError, match=r"observation 42: post text is \d+ characters even without hashtags"):
            social.text_segments(observation(place=long_place(400)))


class TestPrints:
    def test_csv_is_read_into_obs_id_to_url_and_a_missing_file_is_empty(self, tmp_path):
        path = write_csv(tmp_path / "p.csv", [{"obs_id": "42", "url": PRINT}, {"obs_id": " 7 ", "url": "https://example.com/x "},
                                              {"obs_id": "42", "url": PRINT}])
        assert social.load_prints(path) == {42: PRINT, 7: "https://example.com/x"}
        assert social.load_prints(tmp_path / "none.csv") == {}

    @pytest.mark.parametrize("rows,error", [
        ([{"obs": "42", "url": PRINT}], r"p\.csv: needs the header obs_id,url"),
        ([{"obs_id": "42", "url": "http://insecure.example/x"}], r"p\.csv line 2: expected an observation id and an https:// url"),
        ([{"obs_id": "x42", "url": PRINT}], r"p\.csv line 2: expected an observation id"),
        ([{"obs_id": "42", "url": PRINT}, {"obs_id": "42", "url": "https://example.com/other"}],
         r"p\.csv line 3: observation 42 already has " + PRINT)])
    def test_malformed_rows_raise_naming_the_line(self, tmp_path, rows, error):
        with pytest.raises(SocialError, match=error):
            social.load_prints(write_csv(tmp_path / "p.csv", rows))


# ----------------------------------------------------------------------------------------------------------- drafting

class RecordingFetch:
    def __init__(self, obs_by_id):
        self.obs_by_id, self.calls = obs_by_id, []

    def __call__(self, obs_id):
        self.calls.append(obs_id)
        v = self.obs_by_id[obs_id]
        if isinstance(v, Exception):
            raise v
        return v


class RecordingDescribe:
    def __init__(self):
        self.calls = []

    def __call__(self, image, context, *, model):
        self.calls.append((Path(image).name, context["title"], model))
        return f"alt for {context['title']}"


def labels(path):
    return {"title": f"title {Path(path).stem}", "caption": "cap", "keywords": ["k1", "k2"]}


def no_model():
    raise AssertionError("pick_model must not be called when a model is given or nothing is needed")


class TestDraft:
    def setup_gallery(self, tmp_path, n_files=5):
        g = tmp_path / "gallery"
        rels = [f"2024/2024-10/2024-10-01_DSC_{i}.jpg" for i in range(n_files)]
        for r in rels:
            jpeg(g / r, size=(300, 200))
        return g, rels

    def test_make_draft_writes_up_to_four_images_with_alt_text_and_the_post(self, tmp_path):
        g, rels = self.setup_gallery(tmp_path)
        desc = RecordingDescribe()
        draft = social.make_draft(42, rels, month="2026-10", gallery_dir=g, drafts_dir=tmp_path / "drafts", model="vis:1",
                                  fetch=RecordingFetch({42: observation()}), read_label=labels, describe_fn=desc,
                                  now=dt.datetime(2026, 10, 21, 9, 0, tzinfo=TZ))
        assert draft["draft_id"] == "2026-10-obs42"
        assert [(i["file"], i["source"], i["alt"], i["width"], i["height"]) for i in draft["images"]] == [
            (f"{n + 1}.jpg", rels[n], f"alt for title 2024-10-01_DSC_{n}", 300, 200) for n in range(4)]
        assert desc.calls == [(f"{n + 1}.jpg", f"title 2024-10-01_DSC_{n}", "vis:1") for n in range(4)]
        on_disk = json.loads((tmp_path / "drafts" / "2026-10-obs42" / "draft.json").read_text(encoding="utf-8"))
        assert on_disk == draft
        assert sorted(p.name for p in (tmp_path / "drafts" / "2026-10-obs42").iterdir()) == ["1.jpg", "2.jpg", "3.jpg", "4.jpg", "draft.json"]

    @pytest.mark.parametrize("value,reason", [
        (observation(grade="casual"), "observation 42 is casual"),
        (InatNotFoundError("gone"), "observation 42 no longer exists on iNat"),
        ({**observation(), "taxon": {}}, "observation 42 has no taxon")])
    def test_unpostable_observations_are_skipped_before_any_image_work(self, tmp_path, value, reason):
        g, rels = self.setup_gallery(tmp_path, 1)
        desc = RecordingDescribe()
        with pytest.raises(SkipObservation, match=reason):
            social.make_draft(42, rels, month="2026-10", gallery_dir=g, drafts_dir=tmp_path / "d", model="m",
                              fetch=RecordingFetch({42: value}), read_label=labels, describe_fn=desc)
        assert desc.calls == []
        assert not (tmp_path / "d").exists()

    def test_draft_month_tops_up_to_keep_pending_skipping_casual_and_seen(self, tmp_path):
        g = tmp_path / "gallery"
        index = {"files": {}}
        for obs, year in ((1, 2024), (2, 2025), (3, 2026), (4, 2025), (5, 2024)):
            rel = f"{year}/{year}-10/{year}-10-0{obs}_DSC_{obs}.jpg"
            jpeg(g / rel, size=(300, 200))
            index["files"][rel] = obs
        index["files"]["2025/2025-11/2025-11-01_DSC_9.jpg"] = 9
        ledger = Ledger(tmp_path / "ledger.jsonl")
        ledger.append("drafted", "2026-10-obs4", obs_id=4, month="2026-10")      # pending already
        ledger.append("drafted", "2025-10-obs5", obs_id=5, month="2025-10")
        ledger.append("posted", "2025-10-obs5", obs_id=5, month="2025-10")       # posted last year: never again
        fetch = RecordingFetch({1: observation(1), 2: observation(2, grade="casual"), 3: observation(3)})

        report = social.draft_month(index, ledger, today=dt.date(2026, 10, 21), gallery_dir=g, drafts_dir=tmp_path / "drafts",
                                    keep_pending=3, model="vis:1", fetch=fetch, read_label=labels, describe_fn=RecordingDescribe(),
                                    pick_model=no_model, style_source=lambda: None, rules=rules_with(month_candidates=True, month_posting=True))

        assert report == {"month": "2026-10", "pending": 1, "drafted": ["2026-10-obs3", "2026-10-obs1"],
                          "skipped": {2: "observation 2 is casual"}}
        assert fetch.calls == [3, 2, 1]
        assert {k: v["state"] for k, v in ledger.drafts().items()} == {"2026-10-obs4": "drafted", "2025-10-obs5": "posted",
                                                                      "2026-10-obs3": "drafted", "2026-10-obs1": "drafted"}

    def test_with_the_month_rules_off_the_default_any_observation_is_a_candidate_and_old_drafts_stay_pending(self, tmp_path):
        g = tmp_path / "gallery"
        index = {"files": {}}
        for obs, rel in ((1, "2024/2024-10/a.jpg"), (2, "2025/2025-11/b.jpg"), (3, "2025/2025-03/c.jpg"), (4, "2026/2026-07/d.jpg")):
            jpeg(g / rel, size=(300, 200))
            index["files"][rel] = obs
        ledger = Ledger(tmp_path / "ledger.jsonl")
        ledger.append("drafted", "2026-09-obs4", obs_id=4, month="2026-09")          # an earlier month's draft: still pending, its observation taken
        fetch = RecordingFetch({o: observation(o) for o in (1, 2, 3, 4)})
        report = social.draft_month(index, ledger, today=dt.date(2026, 10, 21), gallery_dir=g, drafts_dir=tmp_path / "drafts", keep_pending=4,
                                    model="vis:1", fetch=fetch, read_label=labels, describe_fn=RecordingDescribe(), pick_model=no_model,
                                    style_source=lambda: None, prints={}, rules=rules_with())
        assert report["pending"] == 1 and sorted(report["drafted"]) == ["2026-10-obs1", "2026-10-obs2", "2026-10-obs3"]
        assert sorted(fetch.calls) == [1, 2, 3]

    def test_an_expired_draft_of_an_earlier_month_comes_back_but_rejected_posted_and_posting_never_do(self, tmp_path):
        g = tmp_path / "gallery"
        index = {"files": {}}
        for obs in (1, 2, 3, 4, 5):
            rel = f"2024/2024-10/2024-10-0{obs}_DSC_{obs}.jpg"
            jpeg(g / rel, size=(300, 200))
            index["files"][rel] = obs
        ledger = Ledger(tmp_path / "ledger.jsonl")
        for obs, events in ((1, ["drafted"]), (2, ["drafted", "approved"]), (3, ["drafted", "rejected"]),
                            (4, ["drafted", "approved", "posted"]), (5, ["drafted", "approved", "posting"])):
            for e in events:
                ledger.append(e, f"2025-10-obs{obs}", obs_id=obs, month="2025-10")
        fetch = RecordingFetch({o: observation(o) for o in (1, 2, 3, 4, 5)})

        report = social.draft_month(index, ledger, today=dt.date(2026, 10, 1), gallery_dir=g, drafts_dir=tmp_path / "drafts",
                                    keep_pending=10, model="vis:1", fetch=fetch, read_label=labels, describe_fn=RecordingDescribe(),
                                    pick_model=no_model, style_source=lambda: None, rules=rules_with(month_posting=True))

        assert sorted(report["drafted"]) == ["2026-10-obs1", "2026-10-obs2"]
        assert sorted(fetch.calls) == [1, 2]

        again = social.draft_month(index, Ledger(tmp_path / "l2.jsonl"), today=dt.date(2026, 10, 1), gallery_dir=g, drafts_dir=tmp_path / "d2",
                                   keep_pending=10, model="vis:1", fetch=fetch, read_label=labels, describe_fn=RecordingDescribe(),
                                   pick_model=no_model, style_source=lambda: None, rules=rules_with(month_posting=True))
        assert sorted(again["drafted"]) == ["2026-10-obs1", "2026-10-obs2", "2026-10-obs3", "2026-10-obs4", "2026-10-obs5"]   # twin: nothing posted yet

    def test_draft_month_adds_the_print_link_only_to_listed_observations_and_reads_the_csv_by_default(self, tmp_path, monkeypatch):
        g = tmp_path / "gallery"
        index = {"files": {}}
        for obs in (1, 2):
            rel = f"2024/2024-10/2024-10-0{obs}_DSC_{obs}.jpg"
            jpeg(g / rel, size=(300, 200))
            index["files"][rel] = obs
        monkeypatch.setattr(social.settings, "SOCIAL_PRINTS_FILE", write_csv(tmp_path / "prints.csv", [{"obs_id": "2", "url": PRINT}]))

        report = social.draft_month(index, Ledger(tmp_path / "ledger.jsonl"), today=dt.date(2026, 10, 21), gallery_dir=g,
                                    drafts_dir=tmp_path / "drafts", keep_pending=2, model="vis:1",
                                    fetch=RecordingFetch({1: observation(1), 2: observation(2)}), read_label=labels,
                                    describe_fn=RecordingDescribe(), pick_model=no_model, style_source=lambda: None)

        assert sorted(report["drafted"]) == ["2026-10-obs1", "2026-10-obs2"]
        links = {d: [s[2] for s in social.load_draft(tmp_path / "drafts" / d)["text"] if s[0] == "link"] for d in report["drafted"]}
        assert links == {"2026-10-obs1": ["https://www.inaturalist.org/observations/1"],
                         "2026-10-obs2": ["https://www.inaturalist.org/observations/2", PRINT]}

    def test_draft_month_does_nothing_when_enough_are_pending(self, tmp_path):
        ledger = Ledger(tmp_path / "ledger.jsonl")
        ledger.append("approved", "2026-10-obs4", obs_id=4, month="2026-10")
        fetch = RecordingFetch({})
        report = social.draft_month({"files": {"2024/2024-10/a.jpg": 1}}, ledger, today=dt.date(2026, 10, 21), gallery_dir=tmp_path,
                                    drafts_dir=tmp_path / "d", keep_pending=1, fetch=fetch, pick_model=no_model)
        assert report == {"month": "2026-10", "pending": 1, "drafted": [], "skipped": {}}
        assert fetch.calls == []


# ----------------------------------------------------------------------------------------------------------- approval + posting

URI = "at://did:plc:me/app.bsky.feed.post/3abc"


class RecordingSend:
    """Stands in for bsky_post (the helper boundary): records every request, then answers or raises as configured."""

    def __init__(self, fail=None):
        self.calls, self.fail = [], fail

    def __call__(self, request):
        self.calls.append(request)
        if self.fail:
            raise self.fail
        return URI, "bafyabc"


def write_draft(drafts_dir: Path, draft_id: str, obs_id: int, month: str) -> Path:
    d = drafts_dir / draft_id
    jpeg(d / "1.jpg", size=(300, 200))
    jpeg(d / "2.jpg", size=(200, 300), color=(1, 2, 3))
    draft = {"draft_id": draft_id, "month": month, "obs_id": obs_id, "text": social.text_segments(observation(obs_id)),
             "images": [{"file": "1.jpg", "alt": "first alt", "width": 300, "height": 200}, {"file": "2.jpg", "alt": "second alt", "width": 200, "height": 300}]}
    (d / "draft.json").write_text(json.dumps(draft), encoding="utf-8")
    return d


class TestPrintsIgnoreTheMonth:
    """An observation with a print is a draft candidate whatever month it was shot in, and is drafted first (owner, 2026-10-22)."""

    def gallery(self, tmp_path):
        g, index = tmp_path / "gallery", {"files": {}}
        for obs, rel in ((1, "2024/2024-10/2024-10-01_DSC_1.jpg"), (2, "2025/2025-10/2025-10-02_DSC_2.jpg"),
                         (3, "2026/2026-10/2026-10-03_DSC_3.jpg"), (7, "2025/2025-07/2025-07-07_DSC_7.jpg")):
            jpeg(g / rel, size=(300, 200))
            index["files"][rel] = obs
        return g, index

    def run(self, tmp_path, index, g, *, prints, keep_pending, ledger=None, rules=None):
        fetch = RecordingFetch({o: observation(o) for o in (1, 2, 3, 7)})
        ledger = ledger or Ledger(tmp_path / "ledger.jsonl")
        report = social.draft_month(index, ledger, today=dt.date(2026, 10, 21), gallery_dir=g, drafts_dir=tmp_path / "drafts",
                                    keep_pending=keep_pending, model="vis:1", fetch=fetch, read_label=labels,
                                    describe_fn=RecordingDescribe(), pick_model=no_model, style_source=lambda: None, prints=prints, rules=rules)
        return report, fetch, ledger

    def test_a_july_observation_with_a_print_is_drafted_in_october_and_belongs_to_october(self, tmp_path):
        g, index = self.gallery(tmp_path)
        report, fetch, ledger = self.run(tmp_path, index, g, prints={7: PRINT}, keep_pending=1)
        assert (report["drafted"], fetch.calls) == (["2026-10-obs7"], [7])
        assert ledger.drafts()["2026-10-obs7"]["month"] == "2026-10"
        links = [s[2] for s in social.load_draft(tmp_path / "drafts" / "2026-10-obs7")["text"] if s[0] == "link"]
        assert links == ["https://www.inaturalist.org/observations/7", PRINT]

    def test_without_a_print_the_same_july_observation_is_a_candidate_too_and_comes_after_the_year_rotation(self, tmp_path):
        g, index = self.gallery(tmp_path)
        report, fetch, _ = self.run(tmp_path, index, g, prints={}, keep_pending=10)
        assert sorted(report["drafted"]) == ["2026-10-obs1", "2026-10-obs2", "2026-10-obs3", "2026-10-obs7"]

    def test_with_the_month_candidates_rule_on_only_this_months_observations_qualify_a_print_or_not(self, tmp_path):
        g, index = self.gallery(tmp_path)
        report, fetch, _ = self.run(tmp_path, index, g, prints={7: PRINT}, keep_pending=10, rules=rules_with(month_candidates=True))
        assert sorted(report["drafted"]) == ["2026-10-obs1", "2026-10-obs2", "2026-10-obs3"] and 7 not in fetch.calls

    def test_with_prints_first_off_a_print_gives_no_precedence(self, tmp_path):
        g, index = self.gallery(tmp_path)
        first = self.run(tmp_path / "a", index, g, prints={7: PRINT}, keep_pending=1)[0]["drafted"]
        second = self.run(tmp_path / "b", index, g, prints={7: PRINT}, keep_pending=1, rules=rules_with(prints_first=False))[0]["drafted"]
        assert first == ["2026-10-obs7"] and second != ["2026-10-obs7"]

    def test_a_print_does_not_bring_back_a_posted_observation(self, tmp_path):
        g, index = self.gallery(tmp_path)
        ledger = Ledger(tmp_path / "ledger.jsonl")
        ledger.append("drafted", "2025-07-obs7", obs_id=7, month="2025-07")
        ledger.append("posted", "2025-07-obs7", obs_id=7, month="2025-07")
        report, fetch, _ = self.run(tmp_path, index, g, prints={7: PRINT}, keep_pending=10, ledger=ledger)
        assert 7 not in fetch.calls and "2026-10-obs7" not in report["drafted"]

    def test_observations_with_a_print_come_first_and_the_rest_keep_their_order(self, tmp_path):
        g, index = self.gallery(tmp_path)
        baseline, _, _ = self.run(tmp_path / "a", index, g, prints={}, keep_pending=3)
        order = [int(d.rsplit("obs", 1)[1]) for d in baseline["drafted"]]
        last = order[-1]
        with_print, _, _ = self.run(tmp_path / "b", index, g, prints={last: PRINT}, keep_pending=3)
        assert [int(d.rsplit("obs", 1)[1]) for d in with_print["drafted"]] == [last] + order[:-1]


NOW = dt.datetime(2026, 10, 21, 9, 0, tzinfo=TZ)


class TestPosting:
    def ready(self, tmp_path, n=2):
        ledger, drafts = Ledger(tmp_path / "l.jsonl"), tmp_path / "drafts"
        for i in range(1, n + 1):
            write_draft(drafts, f"2026-10-obs{i}", i, "2026-10")
            ledger.append("drafted", f"2026-10-obs{i}", obs_id=i, month="2026-10", now=NOW - dt.timedelta(days=2, minutes=-i))
        return ledger, drafts

    def test_dry_run_shows_the_oldest_approved_draft_and_records_nothing(self, tmp_path):
        ledger, drafts = self.ready(tmp_path)
        social.approve(ledger, drafts, "2026-10-obs2")
        social.approve(ledger, drafts, "2026-10-obs1")
        before = ledger.records()
        send = RecordingSend()

        result = social.post_next(ledger, drafts, now=NOW, send=send)

        assert result["status"] == "dry-run" and result["draft_id"] == "2026-10-obs2"
        assert result["alts"] == ["first alt", "second alt"]
        assert result["image_bytes"] == [(drafts / "2026-10-obs2" / f).stat().st_size for f in ("1.jpg", "2.jpg")]
        assert ledger.records() == before
        assert send.calls == []

    def test_live_post_sends_text_images_alts_ratios_and_records_the_uri(self, tmp_path):
        ledger, drafts = self.ready(tmp_path, 1)
        social.approve(ledger, drafts, "2026-10-obs1")
        send = RecordingSend()

        result = social.post_next(ledger, drafts, now=NOW, live=True, send=send)

        assert result["status"] == "posted" and result["uri"] == URI
        assert send.calls == [{"text": social.segments_text(social.text_segments(observation(1))), "langs": ["en"],
                               "images": [{"path": str(drafts / "2026-10-obs1" / "1.jpg"), "alt": "first alt", "width": 300, "height": 200},
                                          {"path": str(drafts / "2026-10-obs1" / "2.jpg"), "alt": "second alt", "width": 200, "height": 300}]}]
        assert [(r["event"], r.get("uri")) for r in ledger.records()][-2:] == [("posting", None), ("posted", URI)]

    def test_one_post_a_day(self, tmp_path):
        ledger, drafts = self.ready(tmp_path)
        social.approve(ledger, drafts, "2026-10-obs1")
        social.approve(ledger, drafts, "2026-10-obs2")
        send = RecordingSend()
        social.post_next(ledger, drafts, now=NOW, live=True, send=send, posts_per_day=1)

        again = social.post_next(ledger, drafts, now=NOW + dt.timedelta(hours=3), live=True, send=send, posts_per_day=1)
        assert again == {"status": "done for today", "posted_today": ["2026-10-obs1"]}
        assert len(send.calls) == 1
        tomorrow = social.post_next(ledger, drafts, now=NOW + dt.timedelta(days=1), live=True, send=send, posts_per_day=1)
        assert tomorrow["status"] == "posted" and tomorrow["draft_id"] == "2026-10-obs2"

    def test_with_month_posting_on_only_this_months_approved_drafts_are_posted(self, tmp_path):
        ledger, drafts = self.ready(tmp_path, 1)
        social.approve(ledger, drafts, "2026-10-obs1")
        rules = rules_with(month_posting=True, auto_approve=False)
        assert social.post_next(ledger, drafts, now=NOW + dt.timedelta(days=15), rules=rules) == {"status": "nothing approved", "month": "2026-11"}
        assert social.post_next(ledger, drafts, now=NOW, rules=rules)["status"] == "dry-run"

    def test_by_default_an_approved_draft_of_an_earlier_month_is_still_posted(self, tmp_path):
        ledger, drafts = self.ready(tmp_path, 1)
        social.approve(ledger, drafts, "2026-10-obs1")
        assert social.post_next(ledger, drafts, now=NOW + dt.timedelta(days=45))["draft_id"] == "2026-10-obs1"

    def test_unapproved_drafts_are_never_posted(self, tmp_path):
        ledger, drafts = self.ready(tmp_path)
        social.approve(ledger, drafts, "2026-10-obs1")
        social.reject(ledger, "2026-10-obs1", "blurry")
        assert social.post_next(ledger, drafts, now=NOW, auto_approve=False) == {"status": "nothing approved", "month": "2026-10"}

    def test_a_draft_edited_after_approval_is_refused_until_approved_again(self, tmp_path):
        ledger, drafts = self.ready(tmp_path, 1)
        social.approve(ledger, drafts, "2026-10-obs1")
        d = json.loads((drafts / "2026-10-obs1" / "draft.json").read_text())
        d["images"][0]["alt"] = "edited alt"
        (drafts / "2026-10-obs1" / "draft.json").write_text(json.dumps(d))
        with pytest.raises(SocialError, match=r"draft 2026-10-obs1 changed after it was approved"):
            social.post_next(ledger, drafts, now=NOW)
        social.approve(ledger, drafts, "2026-10-obs1")
        assert social.post_next(ledger, drafts, now=NOW)["alts"] == ["edited alt", "second alt"]

    def test_nothing_sent_keeps_the_approval_and_its_place_in_line(self, tmp_path):
        ledger, drafts = self.ready(tmp_path)
        social.approve(ledger, drafts, "2026-10-obs1")
        social.approve(ledger, drafts, "2026-10-obs2")

        with pytest.raises(SocialError, match=r"nothing was posted \(refresh refused\); 2026-10-obs1 stays approved for the next run"):
            social.post_next(ledger, drafts, now=NOW, live=True, send=RecordingSend(fail=social.NothingSent("refresh refused")))

        state = ledger.drafts()["2026-10-obs1"]
        assert state["state"] == "approved"
        assert state["last_error"]["error"] == "refresh refused"
        send = RecordingSend()
        result = social.post_next(ledger, drafts, now=NOW + dt.timedelta(hours=1), live=True, send=send)
        assert result["draft_id"] == "2026-10-obs1" and result["status"] == "posted"

    def test_a_send_that_raises_otherwise_blocks_posting_until_resolved(self, tmp_path):
        ledger, drafts = self.ready(tmp_path)
        social.approve(ledger, drafts, "2026-10-obs1")
        social.approve(ledger, drafts, "2026-10-obs2")
        with pytest.raises(SocialError, match=r"posting 2026-10-obs1 failed with an unknown outcome \(SocialError: helper exit 4: timeout\)"):
            social.post_next(ledger, drafts, now=NOW, live=True, send=RecordingSend(fail=SocialError("helper exit 4: timeout")))
        assert ledger.drafts()["2026-10-obs1"]["state"] == "posting"
        send = RecordingSend()
        with pytest.raises(SocialError, match=r"outcome unknown for 2026-10-obs1"):
            social.post_next(ledger, drafts, now=NOW + dt.timedelta(days=1), live=True, send=send)
        assert send.calls == []

        social.resolve(ledger, "2026-10-obs1", posted_uri="at://did:plc:me/app.bsky.feed.post/3zzz", now=NOW)
        assert ledger.drafts()["2026-10-obs1"]["state"] == "posted"
        assert social.post_next(ledger, drafts, now=NOW + dt.timedelta(days=1), live=True, send=send)["draft_id"] == "2026-10-obs2"

    def test_resolve_not_posted_makes_it_approvable_again(self, tmp_path):
        ledger, drafts = self.ready(tmp_path, 1)
        social.approve(ledger, drafts, "2026-10-obs1")
        with pytest.raises(SocialError, match="unknown outcome"):
            social.post_next(ledger, drafts, now=NOW, live=True, send=RecordingSend(fail=TimeoutError("t")))
        social.resolve(ledger, "2026-10-obs1", posted_uri=None)
        assert ledger.drafts()["2026-10-obs1"]["state"] == "failed"
        social.approve(ledger, drafts, "2026-10-obs1")
        assert ledger.drafts()["2026-10-obs1"]["state"] == "approved"

    def test_state_rules(self, tmp_path):
        ledger, drafts = self.ready(tmp_path, 1)
        with pytest.raises(SocialError, match=r"no draft 'nope'"):
            social.approve(ledger, drafts, "nope")
        with pytest.raises(SocialError, match=r"draft 2026-10-obs1 is not awaiting an outcome \(state drafted\)"):
            social.resolve(ledger, "2026-10-obs1", posted_uri=None)
        social.reject(ledger, "2026-10-obs1")
        with pytest.raises(SocialError, match=r"draft 2026-10-obs1 is rejected; only a drafted or failed draft can be approved"):
            social.approve(ledger, drafts, "2026-10-obs1")
        with pytest.raises(SocialError, match=r"unknown ledger event 'bogus'"):
            ledger.append("bogus", "x")


def drafted(tmp_path, n=4, *, month="2026-10", legacy=False):
    """n drafted (unapproved) drafts 2026-10-obs1.. in `month`, drafted in that order; `legacy` puts the old review-claim line in each."""
    ledger, drafts = Ledger(tmp_path / "l.jsonl"), tmp_path / "drafts"
    for i in range(1, n + 1):
        d = write_draft(drafts, f"{month}-obs{i}", i, month)
        if legacy:
            p = d / "draft.json"
            doc = json.loads(p.read_text(encoding="utf-8"))
            idx = next(k for k, s in enumerate(doc["text"]) if s == ["text", "\n"])
            doc["text"][idx] = ["text", "\nAlt text: local AI model, reviewed.\n"]
            p.write_text(json.dumps(doc), encoding="utf-8")
        ledger.append("drafted", f"{month}-obs{i}", obs_id=i, month=month, now=NOW - dt.timedelta(days=2, minutes=-i))
    return ledger, drafts


def events(ledger, draft_id):
    return [r["event"] for r in ledger.records() if r["draft_id"] == draft_id]


class TestScheduledPosts:
    """Three scheduled posts a day with no per-draft review: the run approves the oldest drafted draft itself (owner, 2026-10-22)."""

    def test_three_scheduled_posts_a_day_then_done_for_today_and_the_next_day_goes_on(self, tmp_path):
        ledger, drafts = drafted(tmp_path, 5)
        send = RecordingSend()
        slots = [NOW + dt.timedelta(hours=h) for h in (-1, 3, 11)]                      # 08:00, 12:00, 20:00
        got = [social.post_next(ledger, drafts, now=t, live=True, send=send)["draft_id"] for t in slots]
        assert got == ["2026-10-obs1", "2026-10-obs2", "2026-10-obs3"]
        approved_at = {r["draft_id"]: r["at"] for r in ledger.records() if r["event"] == "approved"}
        assert approved_at == {f"2026-10-obs{i}": slots[i - 1].isoformat(timespec="seconds") for i in (1, 2, 3)}   # the run's clock, not the real date
        fourth = social.post_next(ledger, drafts, now=NOW + dt.timedelta(hours=12), live=True, send=send)
        assert fourth == {"status": "done for today", "posted_today": ["2026-10-obs1", "2026-10-obs2", "2026-10-obs3"]}
        assert len(send.calls) == 3
        assert social.post_next(ledger, drafts, now=NOW + dt.timedelta(days=1), live=True, send=send)["draft_id"] == "2026-10-obs4"

    def test_a_run_approves_the_oldest_drafted_draft_first_and_says_so(self, tmp_path):
        ledger, drafts = drafted(tmp_path, 2)
        r = social.post_next(ledger, drafts, now=NOW, live=True, send=RecordingSend())
        assert (r["status"], r["draft_id"], r["approved_by_this_run"], r["manual"]) == ("posted", "2026-10-obs1", True, False)
        assert events(ledger, "2026-10-obs1") == ["drafted", "approved", "posting", "posted"]
        assert events(ledger, "2026-10-obs2") == ["drafted"]

    def test_an_already_approved_draft_goes_before_any_auto_approval(self, tmp_path):
        ledger, drafts = drafted(tmp_path, 2)
        social.approve(ledger, drafts, "2026-10-obs2")
        r = social.post_next(ledger, drafts, now=NOW, live=True, send=RecordingSend())
        assert (r["draft_id"], r["approved_by_this_run"]) == ("2026-10-obs2", False)
        assert events(ledger, "2026-10-obs1") == ["drafted"]

    def test_with_auto_approval_off_nothing_is_posted_until_the_owner_approves(self, tmp_path):
        ledger, drafts = drafted(tmp_path, 2)
        send = RecordingSend()
        before = ledger.records()
        assert social.post_next(ledger, drafts, now=NOW, live=True, send=send, auto_approve=False) == {"status": "nothing approved", "month": "2026-10"}
        assert (send.calls, ledger.records()) == ([], before)

    def test_the_setting_is_the_default_for_auto_approval(self, tmp_path, monkeypatch):
        ledger, drafts = drafted(tmp_path, 1)
        monkeypatch.setattr(social.settings, "SOCIAL_AUTO_APPROVE", False)
        assert social.post_next(ledger, drafts, now=NOW, live=True, send=RecordingSend())["status"] == "nothing approved"
        monkeypatch.setattr(social.settings, "SOCIAL_AUTO_APPROVE", True)
        assert social.post_next(ledger, drafts, now=NOW, live=True, send=RecordingSend())["status"] == "posted"

    def test_a_draft_of_an_earlier_month_is_auto_approved_unless_month_posting_is_on_and_a_rejected_one_is_never_posted(self, tmp_path):
        ledger, drafts = drafted(tmp_path, 1, month="2026-09")
        strict = rules_with(month_posting=True)
        assert social.post_next(ledger, drafts, now=NOW, live=True, send=RecordingSend(), rules=strict) == {"status": "nothing approved", "month": "2026-10"}
        assert social.post_next(ledger, drafts, now=NOW, live=True, send=RecordingSend())["draft_id"] == "2026-09-obs1"
        ledger2, drafts2 = drafted(tmp_path / "b", 2)
        social.reject(ledger2, "2026-10-obs1", "blurry")
        assert social.post_next(ledger2, drafts2, now=NOW, live=True, send=RecordingSend())["draft_id"] == "2026-10-obs2"

    def test_a_dry_run_records_nothing_even_when_it_would_auto_approve(self, tmp_path):
        ledger, drafts = drafted(tmp_path, 2)
        before = ledger.records()
        r = social.post_next(ledger, drafts, now=NOW, send=RecordingSend())
        assert (r["status"], r["draft_id"], r["approved_by_this_run"]) == ("dry-run", "2026-10-obs1", True)
        assert ledger.records() == before

    def test_the_legacy_review_claim_is_dropped_from_what_is_shown_and_what_is_sent(self, tmp_path):
        ledger, drafts = drafted(tmp_path, 1, legacy=True)
        assert "reviewed" in (drafts / "2026-10-obs1" / "draft.json").read_text(encoding="utf-8")
        dry = social.post_next(ledger, drafts, now=NOW)
        assert "reviewed" not in dry["text"]
        assert "reviewed" in (drafts / "2026-10-obs1" / "draft.json").read_text(encoding="utf-8")     # a dry-run changes no file
        send = RecordingSend()
        social.post_next(ledger, drafts, now=NOW, live=True, send=send)
        assert send.calls[0]["text"] == dry["text"]
        assert "reviewed" not in (drafts / "2026-10-obs1" / "draft.json").read_text(encoding="utf-8")


class TestManualPosts:
    def test_a_manual_post_is_neither_counted_in_nor_stopped_by_the_daily_cap(self, tmp_path):
        ledger, drafts = drafted(tmp_path, 4)
        send = RecordingSend()
        social.post_next(ledger, drafts, now=NOW, live=True, send=send, posts_per_day=1)               # the one scheduled post
        assert social.post_next(ledger, drafts, now=NOW, live=True, send=send, posts_per_day=1)["status"] == "done for today"
        r = social.post_next(ledger, drafts, now=NOW, live=True, send=send, posts_per_day=1, manual=True)   # the cap does not stop it
        assert (r["status"], r["draft_id"], r["manual"]) == ("posted", "2026-10-obs2", True)
        assert [x.get("manual") for x in ledger.records() if x["event"] == "posted"] == [None, True]

    def test_manual_posts_do_not_use_up_the_scheduled_ones(self, tmp_path):
        ledger, drafts = drafted(tmp_path, 4)
        send = RecordingSend()
        social.post_next(ledger, drafts, now=NOW, live=True, send=send, posts_per_day=1, manual=True)
        social.post_next(ledger, drafts, now=NOW, live=True, send=send, posts_per_day=1, manual=True)
        scheduled = social.post_next(ledger, drafts, now=NOW, live=True, send=send, posts_per_day=1)
        assert (scheduled["status"], scheduled["manual"]) == ("posted", False)
        again = social.post_next(ledger, drafts, now=NOW, live=True, send=send, posts_per_day=1)
        assert again == {"status": "done for today", "posted_today": [scheduled["draft_id"]]}

    def test_a_named_draft_is_posted_whatever_its_month_and_is_approved_by_that_act(self, tmp_path):
        ledger, drafts = drafted(tmp_path, 3, month="2026-09")
        send = RecordingSend()
        r = social.post_next(ledger, drafts, now=NOW, live=True, send=send, draft_id="2026-09-obs2")
        assert (r["status"], r["draft_id"], r["manual"], r["approved_by_this_run"]) == ("posted", "2026-09-obs2", True, True)
        assert events(ledger, "2026-09-obs2") == ["drafted", "approved", "posting", "posted"]
        assert [rec["month"] for rec in ledger.records() if rec["draft_id"] == "2026-09-obs2"] == ["2026-09"] * 4
        assert events(ledger, "2026-09-obs1") == ["drafted"] and len(send.calls) == 1

    def test_a_named_draft_must_exist_and_not_be_posted_or_rejected(self, tmp_path):
        ledger, drafts = drafted(tmp_path, 2)
        with pytest.raises(SocialError, match=r"^no draft 'nope' in "):
            social.post_next(ledger, drafts, now=NOW, live=True, send=RecordingSend(), draft_id="nope")
        social.reject(ledger, "2026-10-obs1", "blurry")
        with pytest.raises(SocialError, match=r"^draft 2026-10-obs1 is rejected; only a drafted, failed or approved draft can be posted$"):
            social.post_next(ledger, drafts, now=NOW, live=True, send=RecordingSend(), draft_id="2026-10-obs1")
        assert social.post_next(ledger, drafts, now=NOW, live=True, send=RecordingSend(), draft_id="2026-10-obs2")["status"] == "posted"

    def test_social_post_manual_and_draft_through_the_cli(self, tmp_path, monkeypatch, capsys):
        from bio_automation import cli, settings

        monkeypatch.setattr(settings, "SOCIAL_LEDGER", tmp_path / "l.jsonl")
        monkeypatch.setattr(settings, "SOCIAL_DIR", tmp_path / "social")
        write_draft(tmp_path / "social" / "drafts", "2026-09-obs7", 7, "2026-09")
        Ledger().append("drafted", "2026-09-obs7", obs_id=7, month="2026-09")
        monkeypatch.setenv("BIO_SOCIAL_RULE_LIVE_RECHECK", "off")      # this test has no iNat to ask; the re-check would call the real API
        monkeypatch.setenv("BIO_SOCIAL_RULE_IMAGE_FLOOR", "off")       # the draft's images are flat one-colour JPEGs: the pre_send image re-screen would call them blurry
        monkeypatch.setattr("sys.argv", ["bio", "social-post", "--draft", "2026-09-obs7"])
        assert cli.main() == 0
        out = json.loads(capsys.readouterr().out)
        assert (out["status"], out["draft_id"], out["manual"]) == ("dry-run", "2026-09-obs7", True)
        assert [r["event"] for r in Ledger().records()] == ["drafted"]


class TestApprovalDropsTheReviewClaim:
    def test_approving_a_legacy_draft_removes_the_line_and_the_hash_covers_the_result(self, tmp_path):
        ledger, drafts = drafted(tmp_path, 1, legacy=True)
        social.approve(ledger, drafts, "2026-10-obs1")
        text = social.segments_text(social.load_draft(drafts / "2026-10-obs1")["text"])
        assert "reviewed" not in text and "inaturalist.org/observations/1\n#macrophotography" in text
        assert social.draft_hash(drafts / "2026-10-obs1") == ledger.drafts()["2026-10-obs1"]["approved_hash"]

    def test_a_draft_without_the_line_is_left_byte_for_byte_alone(self, tmp_path):
        ledger, drafts = drafted(tmp_path, 1)
        before = (drafts / "2026-10-obs1" / "draft.json").read_bytes()
        social.approve(ledger, drafts, "2026-10-obs1")
        assert (drafts / "2026-10-obs1" / "draft.json").read_bytes() == before

    def test_strip_review_claim_changes_only_the_claim(self):
        segs = [["text", "head\n"], ["link", "u", "u"], ["text", "\nAlt text: local AI model, reviewed.\n"], ["tag", "#a", "a"]]
        assert social.strip_review_claim(segs) == [["text", "head\n"], ["link", "u", "u"], ["text", "\n"], ["tag", "#a", "a"]]


class TestOnePosterAtATime:
    def approved(self, tmp_path):
        ledger, drafts = Ledger(tmp_path / "l.jsonl"), tmp_path / "drafts"
        write_draft(drafts, "2026-10-obs1", 1, "2026-10")
        ledger.append("drafted", "2026-10-obs1", obs_id=1, month="2026-10", now=NOW - dt.timedelta(days=2))
        social.approve(ledger, drafts, "2026-10-obs1")
        return ledger, drafts

    def test_a_live_run_refuses_while_another_run_holds_the_ledger_and_sends_nothing(self, tmp_path):
        ledger, drafts = self.approved(tmp_path)
        send = RecordingSend()
        with social.ledger_lock(ledger.path):
            with pytest.raises(SocialError, match=r"^another social-post run is posting \(.*l\.jsonl\.lock\); nothing was sent by this one$"):
                social.post_next(ledger, drafts, now=NOW, live=True, send=send)
        assert (send.calls, ledger.drafts()["2026-10-obs1"]["state"]) == ([], "approved")

    def test_the_same_run_posts_once_the_other_is_done(self, tmp_path):
        ledger, drafts = self.approved(tmp_path)
        with social.ledger_lock(ledger.path):
            pass
        send = RecordingSend()
        assert social.post_next(ledger, drafts, now=NOW, live=True, send=send)["status"] == "posted"
        assert len(send.calls) == 1

    def test_a_dry_run_does_not_need_the_lock(self, tmp_path):
        ledger, drafts = self.approved(tmp_path)
        with social.ledger_lock(ledger.path):
            assert social.post_next(ledger, drafts, now=NOW, send=RecordingSend())["status"] == "dry-run"

    def test_the_lock_is_held_while_the_send_runs(self, tmp_path):
        ledger, drafts = self.approved(tmp_path)
        seen = []

        def send(request):
            try:
                with social.ledger_lock(ledger.path):
                    seen.append("a second run got in")
            except SocialError as e:
                seen.append(str(e).split(" (")[0])
            return URI, "bafyabc"

        social.post_next(ledger, drafts, now=NOW, live=True, send=send)
        assert seen == ["another social-post run is posting"]
        with social.ledger_lock(ledger.path):                                 # and released afterwards
            pass


class TestResolveRecords:
    def stuck(self, tmp_path):
        ledger, drafts = Ledger(tmp_path / "l.jsonl"), tmp_path / "drafts"
        write_draft(drafts, "2026-10-obs1", 1, "2026-10")
        ledger.append("drafted", "2026-10-obs1", obs_id=1, month="2026-10", now=NOW - dt.timedelta(days=2))
        social.approve(ledger, drafts, "2026-10-obs1")
        with pytest.raises(SocialError, match="unknown outcome"):
            social.post_next(ledger, drafts, now=NOW, live=True, send=RecordingSend(fail=TimeoutError("t")))
        return ledger

    def test_a_resolved_post_is_stamped_with_the_time_the_owner_gives(self, tmp_path):
        ledger = self.stuck(tmp_path)
        when = dt.datetime(2026, 10, 20, 23, 50, tzinfo=TZ)
        assert social.resolve(ledger, "2026-10-obs1", posted_uri=URI, now=when)["at"].startswith("2026-10-20T23:50:00")

    def test_an_owner_supplied_uri_that_is_not_an_at_uri_is_refused_and_the_draft_stays_posting(self, tmp_path):
        ledger = self.stuck(tmp_path)
        for bad in ("https://bsky.app/profile/x/post/3x", "  ", "3x"):
            with pytest.raises(SocialError, match=r"^posted_uri must be the post's at:// URI, got '"):
                social.resolve(ledger, "2026-10-obs1", posted_uri=bad)
        assert ledger.drafts()["2026-10-obs1"]["state"] == "posting"
        assert social.resolve(ledger, "2026-10-obs1", posted_uri=URI)["event"] == "posted"


# ----------------------------------------------------------------------------------------------------------- bsky-oauth boundary

class RecordingAccount:
    """Stands in for bsky_oauth.Account: records post() calls, then answers or raises as configured."""

    def __init__(self, fail=None):
        self.calls, self.fail = [], fail

    def post(self, text, images, *, langs):
        self.calls.append((text, images, langs))
        if self.fail:
            raise self.fail
        from bsky_oauth import PostRef

        return PostRef("at://did:plc:me/app.bsky.feed.post/3x", "bafyx")


REQUEST = {"text": "Ä spider #nature", "langs": ["en"], "images": [{"path": "D:/d/1.jpg", "alt": "first", "width": 300, "height": 200},
                                                                   {"path": "D:/d/2.jpg", "alt": "second", "width": 200, "height": 300}]}


class TestBskyBoundary:
    def test_poster_profile_comes_from_settings(self, tmp_path, monkeypatch):
        from bsky_oauth import Profile

        monkeypatch.setattr(social.settings, "BSKY_OAUTH_DIR", tmp_path / "oauth")
        monkeypatch.setattr(social.settings, "BSKY_CLIENT_ID", "https://example.github.io/bio-social-oauth/poster/client-metadata.json")
        monkeypatch.setattr(social.settings, "BSKY_REDIRECT_URI", "https://example.github.io/bio-social-oauth/callback.html")
        assert social.poster_profile() == Profile(
            "poster", "https://example.github.io/bio-social-oauth/poster/client-metadata.json",
            "https://example.github.io/bio-social-oauth/callback.html", "atproto repo:app.bsky.feed.post?action=create blob:image/*",
            tmp_path / "oauth", "bio-automation photo posts")

    def test_bsky_post_hands_the_request_to_the_account_and_returns_uri_and_cid(self):
        from bsky_oauth import Image

        acct = RecordingAccount()
        assert social.bsky_post(REQUEST, account=acct) == ("at://did:plc:me/app.bsky.feed.post/3x", "bafyx")
        assert acct.calls == [("Ä spider #nature", [Image(Path("D:/d/1.jpg"), "first", 300, 200), Image(Path("D:/d/2.jpg"), "second", 200, 300)],
                               ("en",))]

    def test_errors_before_the_write_are_nothing_sent_and_an_unknown_outcome_is_not(self):
        from bsky_oauth import BskyError, NothingSent, UnknownOutcome

        with pytest.raises(social.NothingSent, match=r"^no Bluesky session yet$"):
            social.bsky_post(REQUEST, account=RecordingAccount(fail=NothingSent("no Bluesky session yet")))
        with pytest.raises(social.NothingSent, match=r"^the Node dependencies are not installed$"):
            social.bsky_post(REQUEST, account=RecordingAccount(fail=BskyError("the Node dependencies are not installed")))
        with pytest.raises(UnknownOutcome, match=r"^createRecord timed out$"):
            social.bsky_post(REQUEST, account=RecordingAccount(fail=UnknownOutcome("createRecord timed out")))

    def test_the_real_library_without_a_session_sends_nothing(self, tmp_path, monkeypatch):
        monkeypatch.setattr(social.settings, "BSKY_OAUTH_DIR", tmp_path / "oauth")
        with pytest.raises(social.NothingSent, match=r"no Bluesky session yet for this profile"):
            social.bsky_post(REQUEST)


class TestLocalFailuresBeforeTheWrite:
    def test_an_unreadable_image_is_nothing_sent(self):
        acct = RecordingAccount(fail=FileNotFoundError(2, "No such file or directory", "D:/d/1.jpg"))
        with pytest.raises(social.NothingSent, match=r"^cannot read the image D:.d.1\.jpg: "):
            social.bsky_post(REQUEST, account=acct)

    def test_an_unreadable_session_file_is_nothing_sent(self, tmp_path, monkeypatch):
        monkeypatch.setattr(social.settings, "BSKY_OAUTH_DIR", tmp_path / "oauth")
        acct = RecordingAccount(fail=PermissionError(13, "Permission denied", str(tmp_path / "oauth" / "account.json")))
        with pytest.raises(social.NothingSent, match=r"^cannot read the Bluesky session file .*account\.json: "):
            social.bsky_post(REQUEST, account=acct)

    def test_an_oserror_that_names_no_local_file_is_not_nothing_sent(self, tmp_path, monkeypatch):
        monkeypatch.setattr(social.settings, "BSKY_OAUTH_DIR", tmp_path / "oauth")
        with pytest.raises(ConnectionResetError, match="reset by peer"):
            social.bsky_post(REQUEST, account=RecordingAccount(fail=ConnectionResetError("reset by peer")))
        with pytest.raises(PermissionError, match="elsewhere"):
            social.bsky_post(REQUEST, account=RecordingAccount(fail=PermissionError(13, "elsewhere", str(tmp_path / "other.txt"))))


# ----------------------------------------------------------------------------------------------------------- CLI

class TestCli:
    def test_approve_through_the_cli_and_a_bad_id_is_a_one_line_error(self, tmp_path, monkeypatch, capsys):
        from bio_automation import cli, settings

        monkeypatch.setattr(settings, "SOCIAL_LEDGER", tmp_path / "l.jsonl")
        monkeypatch.setattr(settings, "SOCIAL_DIR", tmp_path / "social")
        write_draft(tmp_path / "social" / "drafts", "2026-10-obs1", 1, "2026-10")
        Ledger().append("drafted", "2026-10-obs1", obs_id=1, month="2026-10")

        monkeypatch.setattr("sys.argv", ["bio", "social-approve", "2026-10-obs1"])
        assert cli.main() == 0
        assert Ledger().drafts()["2026-10-obs1"]["state"] == "approved"

        monkeypatch.setattr("sys.argv", ["bio", "social-approve", "nope"])
        assert cli.main() == 1
        assert capsys.readouterr().err == f"bio social-approve: no draft 'nope' in {tmp_path / 'l.jsonl'}\n"


    def test_social_resolve_takes_the_time_the_post_went_out(self, tmp_path, monkeypatch):
        from bio_automation import cli, settings

        monkeypatch.setattr(settings, "SOCIAL_LEDGER", tmp_path / "l.jsonl")
        monkeypatch.setattr(settings, "SOCIAL_DIR", tmp_path / "social")
        write_draft(tmp_path / "social" / "drafts", "2026-10-obs1", 1, "2026-10")
        ledger = Ledger()
        ledger.append("drafted", "2026-10-obs1", obs_id=1, month="2026-10")
        ledger.append("approved", "2026-10-obs1", obs_id=1, month="2026-10", hash="h")
        ledger.append("posting", "2026-10-obs1", obs_id=1, month="2026-10")

        monkeypatch.setattr("sys.argv", ["bio", "social-resolve", "2026-10-obs1", "--posted-uri", URI, "--posted-at", "2026-10-20T23:50"])
        assert cli.main() == 0
        assert [(r["event"], r["at"][:16]) for r in Ledger().records()][-1] == ("posted", "2026-10-20T23:50")


class TestLedgerAppendKeepsRecordsApart:
    def raw(self, ledger):
        return ledger.path.read_bytes()

    def test_a_complete_last_record_without_a_newline_gets_one_before_the_next_record(self, tmp_path):
        ledger = Ledger(tmp_path / "l.jsonl")
        ledger.path.write_bytes(b'{"at": "2026-10-21T09:00:00-04:00", "draft_id": "d1", "event": "drafted", "obs_id": 1}')
        ledger.append("approved", "d1", obs_id=1, month="2026-10", hash="h", now=NOW)
        lines = self.raw(ledger).split(b"\n")
        assert [json.loads(x)["event"] for x in lines[:-1]] == ["drafted", "approved"] and lines[-1] == b""
        assert ledger.drafts()["d1"]["state"] == "approved"

    def test_a_torn_last_record_refuses_the_append_and_leaves_the_file_alone(self, tmp_path):
        ledger = Ledger(tmp_path / "l.jsonl")
        torn = b'{"at": "2026-10-21T09:00:00-04:00", "draft_id": "d1", "ev'
        ledger.path.write_bytes(torn)
        with pytest.raises(SocialError, match=r"^the ledger .*l.jsonl ends with a torn record \(no newline\); nothing was appended; run `bio social-integrity --repair-tail`$"):
            ledger.append("approved", "d1", obs_id=1, month="2026-10", now=NOW)
        assert self.raw(ledger) == torn

    def test_positive_twin_a_newline_terminated_ledger_gets_no_blank_line(self, tmp_path):
        ledger = Ledger(tmp_path / "l.jsonl")
        ledger.append("drafted", "d1", obs_id=1, month="2026-10", now=NOW)
        ledger.append("approved", "d1", obs_id=1, month="2026-10", hash="h", now=NOW)
        assert [x for x in self.raw(ledger).split(b"\n")][-1] == b"" and b"\n\n" not in self.raw(ledger)
        assert [r["event"] for r in ledger.records()] == ["drafted", "approved"]


class TestOwnerCommandsTakeTheLedgerLock:
    """social-approve / -reject / -resolve write the ledger, so they wait for a running post and read the state again once they hold the lock."""

    def world(self, tmp_path, monkeypatch, *events):
        from bio_automation import settings

        monkeypatch.setattr(settings, "SOCIAL_LEDGER", tmp_path / "l.jsonl")
        monkeypatch.setattr(settings, "SOCIAL_DIR", tmp_path / "social")
        monkeypatch.setattr(social, "LEDGER_LOCK_POLL_S", 0.01)
        write_draft(tmp_path / "social" / "drafts", "2026-10-obs1", 1, "2026-10")
        ledger = Ledger()
        for ev in events:
            ledger.append(ev, "2026-10-obs1", obs_id=1, month="2026-10", **({"hash": social.draft_hash(tmp_path / "social" / "drafts" / "2026-10-obs1")} if ev == "approved" else {}))
        return ledger

    def during_a_post(self, ledger, then_append):
        """Hold the ledger lock in a thread like a running post, append `then_append` to the ledger after 0.2 s, release."""
        import threading
        import time

        held = threading.Event()

        def hold():
            with social.ledger_lock(ledger.path):
                held.set()
                time.sleep(0.2)
                if then_append:
                    ledger.append(then_append, "2026-10-obs1", obs_id=1, month="2026-10")

        t = threading.Thread(target=hold)
        t.start()
        assert held.wait(5)
        return t

    def run(self, monkeypatch, *argv):
        from bio_automation import cli

        monkeypatch.setattr("sys.argv", ["bio", *argv])
        return cli.main()

    @pytest.mark.parametrize("command", [["social-approve", "2026-10-obs1"], ["social-reject", "2026-10-obs1"]])
    def test_approve_and_reject_wait_for_the_post_and_then_refuse_a_draft_that_is_posting(self, tmp_path, monkeypatch, capsys, command):
        ledger = self.world(tmp_path, monkeypatch, "drafted", "approved")
        t = self.during_a_post(ledger, "posting")
        assert self.run(monkeypatch, *command) == 1
        t.join()
        err = capsys.readouterr().err
        assert "draft 2026-10-obs1 is posting; " in err and err.count("\n") == 1
        assert [r["event"] for r in ledger.records()] == ["drafted", "approved", "posting"]

    def test_resolve_waits_for_the_post_and_then_settles_the_posting_draft(self, tmp_path, monkeypatch):
        ledger = self.world(tmp_path, monkeypatch, "drafted", "approved")
        t = self.during_a_post(ledger, "posting")
        assert self.run(monkeypatch, "social-resolve", "2026-10-obs1", "--not-posted") == 0
        t.join()
        assert [r["event"] for r in ledger.records()] == ["drafted", "approved", "posting", "failed"]

    def test_with_the_lock_held_for_good_they_give_up_after_the_wait_and_write_nothing(self, tmp_path, monkeypatch, capsys):
        ledger = self.world(tmp_path, monkeypatch, "drafted")
        monkeypatch.setattr(social, "LEDGER_LOCK_WAIT_S", 0.0)
        with social.ledger_lock(ledger.path):
            assert self.run(monkeypatch, "social-approve", "2026-10-obs1") == 1
        assert "another social-post run is posting" in capsys.readouterr().err
        assert [r["event"] for r in ledger.records()] == ["drafted"]

    def test_positive_twin_without_a_running_post_approve_reject_and_resolve_work(self, tmp_path, monkeypatch):
        ledger = self.world(tmp_path, monkeypatch, "drafted")
        assert self.run(monkeypatch, "social-approve", "2026-10-obs1") == 0
        assert self.run(monkeypatch, "social-reject", "2026-10-obs1") == 0
        assert [r["event"] for r in ledger.records()] == ["drafted", "approved", "rejected"]


# ----------------------------------------------------------------------------------------------------------- owner's style in alt text

class RecordingEmbedApi:
    """Stands in for Ollama: /api/tags lists the embed model, /api/embed answers one vector per input, /api/ps reports residency."""

    def __init__(self, vram=100):
        self.calls, self.vram = [], vram

    def __call__(self, path, body=None, **kw):
        self.calls.append((path, body))
        if path == "/api/tags":
            return {"models": [{"name": "emb:1"}]}
        if path == "/api/embed":
            return {"embeddings": [[float(len(t))] for t in body["input"]]}
        if path == "/api/ps":
            return {"models": [{"name": "emb:1", "size": 100, "size_vram": self.vram}]}
        raise AssertionError(path)


EMBED_POOL = '[[models.pool]]\nname = "emb:1"\nroles = ["embed"]\nrank = 1\n'


class TestStyleWiring:
    def test_embedder_batches_requests_and_keeps_the_order(self, tmp_path, monkeypatch):
        monkeypatch.delenv("BIO_EMBED_MODEL", raising=False)
        (tmp_path / "p.toml").write_text(EMBED_POOL, encoding="utf-8")
        api = RecordingEmbedApi()
        model, embed = social.embedder(api=api, pool_file=tmp_path / "p.toml")
        texts = ["x" * n for n in range(1, 131)]
        assert model == "emb:1"
        assert embed(texts) == [[float(n)] for n in range(1, 131)]
        assert [len(b["input"]) for p, b in api.calls if p == "/api/embed"] == [64, 64, 2]

    def test_embedder_refuses_cpu_inference(self, tmp_path, monkeypatch):
        monkeypatch.setenv("BIO_EMBED_MODEL", "emb:1")
        _, embed = social.embedder(api=RecordingEmbedApi(vram=40))
        with pytest.raises(social.GpuBusyError, match=r"emb:1 is not fully on the GPU"):   # GpuBusyError (not a plain VisionError) so the drafter defers the run instead of failing it
            embed(["a"])
        _, embed = social.embedder(api=RecordingEmbedApi(vram=100))
        assert embed(["abc"]) == [[3.0]]

    def test_prompt_carries_the_rules_examples_and_name_and_drops_the_generic_length(self):
        styled = social.alt_text_prompt({**CONTEXT, "style": {"rules": ["Length: about 118 characters.", "No emoji."],
                                                              "examples": ["A red and black spotted beetle hunting.", "A spider on a web."]}})
        lines = styled.splitlines()
        assert "- Call the organism 'Lattice Orbweaver' (the photographer's identification), not a vaguer word like 'growth' or 'plant'." in lines
        assert lines[-7:] == ["Write it the way the photographer writes alt text (learned from their own posts):",
                              "- Length: about 118 characters.", "- No emoji.", "",
                              "The photographer's own alt texts for similar subjects (match this voice and length, not their content):",
                              "- A red and black spotted beetle hunting.", "- A spider on a web."]
        assert "- One to three sentences, under 350 characters." not in lines
        plain = social.alt_text_prompt(CONTEXT).splitlines()
        assert plain[-1] == "- One to three sentences, under 350 characters."

    def test_make_draft_asks_the_style_for_each_photo_subject_and_records_the_examples(self, tmp_path):
        g = tmp_path / "gallery"
        rels = ["2024/2024-10/2024-10-01_DSC_1.jpg"]
        jpeg(g / rels[0], size=(300, 200))
        asked, seen = [], []

        def style(subject):
            asked.append(subject)
            return {"rules": ["No emoji."], "examples": ["A spider on a web."]}

        def desc(image, context, *, model):
            seen.append(context["style"])
            return "alt"

        draft = social.make_draft(42, rels, month="2026-10", gallery_dir=g, drafts_dir=tmp_path / "d", model="vis:1",
                                  fetch=RecordingFetch({42: observation()}), read_label=labels, describe_fn=desc, style=style)
        assert asked == ["Lattice Orbweaver Araneus thaddeus title 2024-10-01_DSC_1 k1, k2"]
        assert seen == [{"rules": ["No emoji."], "examples": ["A spider on a web."]}]
        assert draft["images"][0]["style_examples"] == ["A spider on a web."]

    def test_drafting_without_a_style_profile_drafts_nothing(self, tmp_path, monkeypatch):
        monkeypatch.setattr(social.settings, "SOCIAL_STYLE_PROFILE", tmp_path / "missing.json")
        g = tmp_path / "gallery"
        jpeg(g / "2024/2024-10/a.jpg")
        fetch, ledger = RecordingFetch({1: observation(1)}), Ledger(tmp_path / "l.jsonl")
        from bio_automation.social_style import StyleError

        with pytest.raises(StyleError, match=r"no style profile at .*missing\.json: run `bio social-style` first"):
            social.draft_month({"files": {"2024/2024-10/a.jpg": 1}}, ledger, today=dt.date(2026, 10, 21), gallery_dir=g,
                               drafts_dir=tmp_path / "d", keep_pending=1, model="vis:1", fetch=fetch, read_label=labels,
                               describe_fn=RecordingDescribe())
        assert fetch.calls == [] and ledger.records() == []
        report = social.draft_month({"files": {"2024/2024-10/a.jpg": 1}}, ledger, today=dt.date(2026, 10, 21), gallery_dir=g,
                                    drafts_dir=tmp_path / "d", keep_pending=1, model="vis:1", fetch=fetch, read_label=labels,
                                    describe_fn=RecordingDescribe(), style_source=lambda: (lambda s: {"rules": [], "examples": []}))
        assert report["drafted"] == ["2026-10-obs1"]

    def test_a_json_wrapped_answer_is_unwrapped_and_other_braces_are_left_alone(self):
        assert social.clean_alt('{ "scene": "A spotted lanternfly on wood.", "confidence": 0.99 }', {}) == "A spotted lanternfly on wood."
        assert social.clean_alt('{"a": "short", "b": "the longer one wins."}', {}) == "The longer one wins."
        assert social.clean_alt("{not json} a moth.", {}) == "{not json} a moth."
        assert social.clean_alt('{"confidence": 0.9}', {}) == '{"confidence": 0.9}'


class TestAnswerChecks:
    DATED = {"observed_on": "October 9, 2025", "place": "SGL220, PA, USA"}

    def test_a_trailing_date_place_clause_is_cut_and_the_description_kept(self):
        assert social.clean_alt("A close-up of a cocklebur with spiky, reddish-brown burs and green leaves, photographed on October 9, 2025, "
                                "in SGL220, PA, USA.", self.DATED) == "A close-up of a cocklebur with spiky, reddish-brown burs and green leaves."
        assert social.clean_alt("A spider on a web. Taken in SGL220, PA, USA.", self.DATED) == "A spider on a web."
        assert social.clean_alt("A spider on a web.", self.DATED) == "A spider on a web."

    def test_unusable_answers_skip_the_observation_and_usable_ones_pass(self, tmp_path):
        img = jpeg(tmp_path / "1.jpg")
        with pytest.raises(social.UnusableAnswer, match=r"gave no usable alt text for 1\.jpg: '\{'"):
            social.describe(img, CONTEXT, model="vis:1", api=FakeOllama(content="{"))
        with pytest.raises(social.UnusableAnswer, match=r"gave no usable alt text for 1\.jpg: 'A moth.'"):
            social.describe(img, CONTEXT, model="vis:1", api=FakeOllama(content="A moth."))
        assert social.describe(img, CONTEXT, model="vis:1", api=FakeOllama(content="A moth on a wall.")) == "A moth on a wall."
        assert issubclass(social.UnusableAnswer, SkipObservation)

    def test_a_skipped_draft_leaves_no_folder_and_the_next_observation_is_drafted(self, tmp_path):
        g = tmp_path / "gallery"
        index = {"files": {}}
        for obs in (1, 2):
            rel = f"2024/2024-10/2024-10-0{obs}_DSC_{obs}.jpg"
            jpeg(g / rel, size=(300, 200))
            index["files"][rel] = obs

        def desc(image, context, *, model):
            if "obs1" in str(image):
                raise social.UnusableAnswer("vis:1 gave no usable alt text for 1.jpg: '{'")
            return "A spider on a web."

        ledger = Ledger(tmp_path / "l.jsonl")
        report = social.draft_month(index, ledger, today=dt.date(2026, 10, 21), gallery_dir=g, drafts_dir=tmp_path / "drafts",
                                    keep_pending=2, model="vis:1", fetch=RecordingFetch({1: observation(1), 2: observation(2)}),
                                    read_label=labels, describe_fn=desc, pick_model=no_model, style_source=lambda: None)
        assert report["drafted"] == ["2026-10-obs2"]
        assert report["skipped"] == {1: "vis:1 gave no usable alt text for 1.jpg: '{'"}
        assert sorted(p.name for p in (tmp_path / "drafts").iterdir()) == ["2026-10-obs2"]


class SequencedOllama(FakeOllama):
    """FakeOllama whose /api/chat answers come from a list, one per call; records every chat body."""

    def __init__(self, answers, **kw):
        super().__init__(**kw)
        self.answers, self.chats = list(answers), []

    def __call__(self, path, body=None, **kw):
        if path == "/api/chat":
            self.calls.append((path, body))
            self.chats.append(json.loads(json.dumps(body)))
            return {"message": {"role": "assistant", "content": self.answers.pop(0)}}
        return super().__call__(path, body, **kw)


BANDED = {**CONTEXT, "style": {"rules": ["No emoji."], "examples": ["A spider on a web."], "band": [73, 164]}}
SHORT = "A spider on its web."                                                                       # 20 characters
GOOD = "A lattice orbweaver at the hub of its web, orange abdomen with a pale lattice, dark green leaves behind."   # 104
LONG = GOOD + " " + GOOD


class TestLengthBand:
    def test_a_short_answer_is_corrected_in_the_same_conversation(self, tmp_path):
        img = jpeg(tmp_path / "1.jpg")
        api = SequencedOllama([SHORT, GOOD])
        assert social.describe(img, BANDED, model="vis:1", api=api) == GOOD
        assert len(api.chats) == 2
        second = api.chats[1]["messages"]
        assert [m["role"] for m in second] == ["user", "assistant", "user"]
        assert second[1]["content"] == SHORT
        assert second[2]["content"].startswith("That is 20 characters; the photographer's alt texts are usually 73-164. Make it longer:")
        assert second[2]["content"].endswith("Write it again. Answer with the alt text only.")
        assert second[0]["images"] == api.chats[0]["messages"][0]["images"]

    def test_a_long_answer_is_asked_to_be_shorter(self, tmp_path):
        img = jpeg(tmp_path / "1.jpg")
        api = SequencedOllama([LONG, GOOD])
        assert social.describe(img, BANDED, model="vis:1", api=api) == GOOD
        assert api.chats[1]["messages"][2]["content"].startswith(f"That is {len(LONG)} characters; the photographer's alt texts are usually "
                                                                 "73-164. Make it shorter:")

    def test_a_mood_word_is_named_and_corrected(self, tmp_path):
        img = jpeg(tmp_path / "1.jpg")
        moody = GOOD.replace("orange abdomen", "vibrant orange abdomen")
        api = SequencedOllama([moody, GOOD])
        assert social.describe(img, BANDED, model="vis:1", api=api) == GOOD
        assert api.chats[1]["messages"][2]["content"] == ("Drop 'vibrant': the photographer does not use words like that. "
                                                          "Write it again. Answer with the alt text only.")

    def test_an_answer_inside_the_band_is_kept_without_a_second_call(self, tmp_path):
        img = jpeg(tmp_path / "1.jpg")
        api = SequencedOllama([GOOD])
        assert social.describe(img, BANDED, model="vis:1", api=api) == GOOD
        assert len(api.chats) == 1

    def test_at_most_two_corrections_and_the_closest_answer_wins(self, tmp_path):
        img = jpeg(tmp_path / "1.jpg")
        mid = "A lattice orbweaver on its web, orange."                                                 # 39: closer than 20
        api = SequencedOllama([SHORT, mid, SHORT])
        assert social.describe(img, BANDED, model="vis:1", api=api) == mid
        assert len(api.chats) == 3
        api = SequencedOllama([SHORT, mid, GOOD])
        assert social.describe(img, BANDED, model="vis:1", api=api) == GOOD
        assert len(api.chats) == 3

    def test_an_unusable_follow_up_ends_the_corrections_and_keeps_the_best(self, tmp_path):
        img = jpeg(tmp_path / "1.jpg")
        mid = "A lattice orbweaver on its web, orange."
        api = SequencedOllama([mid, "{"])
        assert social.describe(img, BANDED, model="vis:1", api=api) == mid
        assert len(api.chats) == 2

    def test_every_answer_is_recorded_for_the_draft(self, tmp_path):
        img = jpeg(tmp_path / "1.jpg")
        mid = "A lattice orbweaver on its web, orange."
        ctx = {**BANDED, "attempts": []}
        assert social.describe(img, ctx, model="vis:1", api=SequencedOllama([SHORT, mid, GOOD])) == GOOD
        assert ctx["attempts"] == [SHORT, mid, GOOD]

    def test_without_a_style_band_there_is_no_correction(self, tmp_path):
        img = jpeg(tmp_path / "1.jpg")
        api = SequencedOllama([SHORT])
        assert social.describe(img, CONTEXT, model="vis:1", api=api) == SHORT
        assert len(api.chats) == 1

    def test_band_distance_and_style_cost(self):
        assert [social.band_distance(n, [73, 164]) for n in (20, 72, 73, 164, 165, 200)] == [53, 1, 0, 0, 1, 36]
        assert social.style_cost(GOOD, [73, 164]) == 0
        assert social.style_cost(SHORT, [73, 164]) == 53
        assert social.style_cost(GOOD.replace("orange", "vibrant orange"), [73, 164]) == 100


class TestPlaceForms:
    def test_forms_normalise_spacing_and_add_a_specific_first_part(self):
        assert social.place_and_date_forms({"observed_on": "October 3, 2025", "place": "SGL220 , PA, USA"}) == [
            "october 3, 2025", "sgl220, pa, usa", "sgl220"]
        assert social.place_and_date_forms({"place": "PA, USA"}) == ["pa, usa"]
        assert social.place_and_date_forms({"place": "Reinholds"}) == ["reinholds"]
        assert social.place_and_date_forms({}) == []

    def test_the_place_is_caught_however_the_model_spaces_it(self):
        ctx = {"observed_on": "October 3, 2025", "place": "SGL220 , PA, USA"}
        assert social.clean_alt("A white bramble flower with yellow stamens and green leaves, photographed in autumn in SGL220, PA, USA.", ctx) == (
            "A white bramble flower with yellow stamens and green leaves, photographed in autumn.")
        assert social.clean_alt("A white bramble flower with yellow stamens, growing at sgl220 beside a trail.", ctx) == (
            "A white bramble flower with yellow stamens, growing.")
        assert social.clean_alt("A white bramble flower with yellow stamens beside a trail.", ctx) == (
            "A white bramble flower with yellow stamens beside a trail.")


# ----------------------------------------------------------------------------------------------------------- state hardening

class DropFirst:
    """A titles reader that misses the given file names on its first call (as exiftool does for a locked file), then reads them."""

    def __init__(self, titles, miss):
        self.titles, self.miss, self.calls = titles, set(miss), []

    def __call__(self, paths):
        self.calls.append(sorted(p.name for p in paths))
        out = {p: self.titles[p.name] for p in paths if p.name in self.titles and p.name not in self.miss}
        self.miss = set()
        return out


class TestTitleCacheCachesOnlySuccessfulReads:
    def world(self, tmp_path):
        g = tmp_path / "gallery"
        jpeg(g / "2025/2025-10/2025-10-02_DSC_2.jpg")
        c = write_csv(tmp_path / "c.csv", [cand("200", "Right Bee", "2025-10-02", "2025/2025-10-02/DSC_2.NEF", "1")])
        return g, c, tmp_path / "cache" / "titles.json"

    def test_a_file_exiftool_missed_once_is_read_again_next_run_and_then_resolves(self, tmp_path):
        g, c, cache = self.world(tmp_path)
        titles = DropFirst({"2025-10-02_DSC_2.jpg": "Right Bee"}, miss=["2025-10-02_DSC_2.jpg"])
        first = social.build_obs_index(g, [], [c], titles=titles, title_cache=cache)
        assert first == {"files": {}, "unresolved": {"2025/2025-10/2025-10-02_DSC_2.jpg": "every csv row's title differs from the one embedded in the file"}}
        assert json.loads(cache.read_text(encoding="utf-8")) == {"version": 1, "titles": {}}
        second = social.build_obs_index(g, [], [c], titles=titles, title_cache=cache)
        assert second == {"files": {"2025/2025-10/2025-10-02_DSC_2.jpg": 200}, "unresolved": {}}
        assert titles.calls == [["2025-10-02_DSC_2.jpg"], ["2025-10-02_DSC_2.jpg"]]

    def test_positive_twin_a_successful_read_is_cached_and_not_read_again(self, tmp_path):
        g, c, cache = self.world(tmp_path)
        titles = DropFirst({"2025-10-02_DSC_2.jpg": "Right Bee"}, miss=[])
        social.build_obs_index(g, [], [c], titles=titles, title_cache=cache)
        entry = json.loads(cache.read_text(encoding="utf-8"))["titles"]["2025/2025-10/2025-10-02_DSC_2.jpg"]
        assert entry["title"] == "Right Bee"
        social.build_obs_index(g, [], [c], titles=titles, title_cache=cache)
        assert titles.calls == [["2025-10-02_DSC_2.jpg"]]

    def test_a_file_that_was_read_and_has_no_title_is_cached_as_empty(self, tmp_path):
        g, c, cache = self.world(tmp_path)
        titles = RecordingTitles({})                                  # answers '' for the file: read fine, no title embedded
        social.build_obs_index(g, [], [c], titles=titles, title_cache=cache)
        social.build_obs_index(g, [], [c], titles=titles, title_cache=cache)
        assert titles.calls == [["2025-10-02_DSC_2.jpg"]]
        assert json.loads(cache.read_text(encoding="utf-8"))["titles"]["2025/2025-10/2025-10-02_DSC_2.jpg"]["title"] == ""

    def test_read_titles_leaves_a_file_exiftool_did_not_report_out_of_the_result(self, tmp_path):
        a = jpeg(tmp_path / "a.jpg")
        embed_label(a, {"title": "Wasp", "caption": "c", "keywords": ["k"]})
        gone = tmp_path / "gone.jpg"
        assert social.read_titles([a, gone]) == {a: "Wasp"}

    def test_read_titles_drops_a_file_exiftool_reports_an_error_for_and_a_good_twin_is_kept(self, tmp_path):
        good = jpeg(tmp_path / "good.jpg")
        embed_label(good, {"title": "Wasp", "caption": "c", "keywords": ["k"]})
        empty = tmp_path / "empty.jpg"
        empty.write_bytes(b"")
        assert social.read_titles([good, empty]) == {good: "Wasp"}

    def test_an_errored_file_is_never_cached_as_an_empty_title_and_is_read_again(self, tmp_path):
        g = tmp_path / "gallery"
        jpeg(g / "2025/2025-10/2025-10-02_DSC_2.jpg")
        empty = g / "2025/2025-10/2025-10-02_DSC_3.jpg"
        empty.write_bytes(b"")
        c = write_csv(tmp_path / "c.csv", [cand("200", "Right Bee", "2025-10-02", "2025/2025-10-02/DSC_2.NEF", "1"),
                                            cand("201", "Other Bee", "2025-10-02", "2025/2025-10-02/DSC_3.NEF", "2")])
        cache = tmp_path / "cache" / "titles.json"
        social.build_obs_index(g, [], [c], titles=social.read_titles, title_cache=cache)
        assert sorted(json.loads(cache.read_text(encoding="utf-8"))["titles"]) == ["2025/2025-10/2025-10-02_DSC_2.jpg"]


class TestStalledDrafts:
    """A draft whose send keeps sending nothing (e.g. a deterministic upload error) must not block the queue."""

    def attempt(self, ledger, drafts, tmp_path, *, now=NOW, fail=True):
        send = RecordingSend(fail=social.NothingSent("image upload failed") if fail else None)
        audit = Audit(tmp_path / "audit.jsonl", run="r", now=lambda: now)
        try:
            return social.post_next(ledger, drafts, now=now, live=True, send=send, rules=rules_with(daily_cap=9), audit=audit), send
        except SocialError as e:
            return str(e), send

    def stall(self, tmp_path, n=2):
        ledger = Ledger(tmp_path / "l.jsonl")
        drafts = tmp_path / "drafts"
        for i in (1, 2):
            write_draft(drafts, f"2026-10-obs{i}", i, "2026-10")
            ledger.append("drafted", f"2026-10-obs{i}", obs_id=i, month="2026-10", now=NOW - dt.timedelta(days=2, minutes=-i))
        for _ in range(n):
            msg, send = self.attempt(ledger, drafts, tmp_path)
            assert msg == "nothing was posted (image upload failed); 2026-10-obs1 stays approved for the next run"
        return ledger, drafts

    def test_two_consecutive_nothing_sent_failures_skip_the_draft_for_the_rest_of_the_day(self, tmp_path):
        ledger, drafts = self.stall(tmp_path)
        assert ledger.nothing_sent_streaks()["2026-10-obs1"]["count"] == 2
        result, send = self.attempt(ledger, drafts, tmp_path, now=NOW + dt.timedelta(hours=3), fail=False)
        assert (result["status"], len(send.calls)) == ("posted", 1)
        assert events(ledger, "2026-10-obs2")[-1] == "posted" and events(ledger, "2026-10-obs1")[-1] == "error"
        [rec] = [r for r in Audit(tmp_path / "audit.jsonl").records() if r["event"] == "draft_stalled"]
        assert (rec["draft_id"], rec["count"], rec["action"]) == ("2026-10-obs1", 2, "skipped")

    def test_positive_twin_one_failure_does_not_stall_the_draft(self, tmp_path):
        ledger, drafts = self.stall(tmp_path, n=1)
        result, send = self.attempt(ledger, drafts, tmp_path, now=NOW + dt.timedelta(hours=3), fail=False)
        assert result["status"] == "posted" and events(ledger, "2026-10-obs1")[-1] == "posted"
        assert [r for r in Audit(tmp_path / "audit.jsonl").records() if r["event"] == "draft_stalled"] == []

    def test_the_next_day_the_draft_is_tried_again(self, tmp_path):
        ledger, drafts = self.stall(tmp_path)
        result, send = self.attempt(ledger, drafts, tmp_path, now=NOW + dt.timedelta(days=1), fail=False)
        assert result["status"] == "posted" and events(ledger, "2026-10-obs1")[-1] == "posted"

    def test_after_three_days_the_draft_is_marked_failed_and_the_alert_names_it(self, tmp_path):
        from bio_automation import social_alerts

        ledger, drafts = self.stall(tmp_path)
        later = NOW + dt.timedelta(days=3)
        result, send = self.attempt(ledger, drafts, tmp_path, now=later, fail=False)
        assert result["status"] == "posted" and ledger.drafts()["2026-10-obs1"]["state"] == "failed"
        [rec] = [r for r in Audit(tmp_path / "audit.jsonl").records() if r["event"] == "draft_stalled"]
        assert (rec["draft_id"], rec["action"]) == ("2026-10-obs1", "failed")
        alerts, _ = social_alerts.scan(later + dt.timedelta(minutes=5), audit_path=tmp_path / "audit.jsonl", ledger_path=ledger.path, rules=rules_with(),
                                       slots=[], taxonomy_file=tmp_path / "none.json", disk_free=lambda p: 10 ** 12)
        stalled = [a for a in alerts if a.kind == "draft_stalled"]
        assert [(a.level, a.message.startswith("draft_stalled 2026-10-obs1: ")) for a in stalled] == [("error", True)]

    def test_an_owner_approval_ends_the_streak(self, tmp_path):
        ledger, drafts = self.stall(tmp_path)
        social.approve(ledger, drafts, "2026-10-obs1", rules=rules_with(), audit=Audit(tmp_path / "audit.jsonl"))
        assert "2026-10-obs1" not in ledger.nothing_sent_streaks()


class TestCorruptLedgerIsAudited:
    def corrupt(self, tmp_path, tail):
        ledger = Ledger(tmp_path / "l.jsonl")
        ledger.append("drafted", "d1", obs_id=1, month="2026-10")
        with open(ledger.path, "a", encoding="utf-8", newline="\n") as f:
            f.write(tail)
        return ledger

    def audited(self):
        return [r for r in Audit().records() if r["event"] == "ledger_corrupt"]

    def test_a_torn_last_line_is_audited_once_with_line_and_kind_and_no_ledger_content(self, tmp_path):
        ledger = self.corrupt(tmp_path, '{"at": "2026-10-21T09:00:00-04:00", "event": "appro')
        for _ in range(2):
            with pytest.raises(SocialError, match=r"corrupt at line 2 \(torn_tail: .*\); posting is blocked until it is repaired; .*--repair-tail"):
                ledger.records()
        (rec,) = self.audited()
        assert (rec["line"], rec["kind"], rec["reason"], rec["path"]) == (2, "torn_tail", "torn_tail at line 2", str(ledger.path))
        assert "appro" not in json.dumps(rec)

    def test_a_garbage_line_in_the_middle_is_bad_json(self, tmp_path):
        ledger = self.corrupt(tmp_path, "garbage\n")
        with pytest.raises(SocialError, match=r"corrupt at line 2 \(bad_json: "):
            ledger.records()
        (rec,) = self.audited()
        assert (rec["line"], rec["kind"]) == (2, "bad_json")

    def test_a_scheduled_post_on_such_a_ledger_sends_nothing_and_the_event_is_in_the_runs_audit_log(self, tmp_path):
        ledger = self.corrupt(tmp_path, "{torn")
        send, audit = RecordingSend(), Audit(tmp_path / "run-audit.jsonl")
        with pytest.raises(SocialError, match="posting is blocked"):
            social.post_next(ledger, tmp_path / "drafts", now=NOW, live=True, send=send, rules=rules_with(), audit=audit)
        assert send.calls == []
        assert [(r["event"], r["kind"], r["run"]) for r in audit.records()] == [("ledger_corrupt", "torn_tail", audit.run)]
        assert self.audited() == []                                    # went to the run's own log, not the default one

    def test_positive_twin_a_clean_ledger_audits_nothing(self, tmp_path):
        ledger = Ledger(tmp_path / "l.jsonl")
        ledger.append("drafted", "d1", obs_id=1, month="2026-10")
        assert [r["draft_id"] for r in ledger.records()] == ["d1"]
        assert self.audited() == []


def _month_world(tmp_path, observations=(1, 2, 3)):
    g, index = tmp_path / "gallery", {"files": {}}
    for o in observations:
        rel = f"2025/2025-10/2025-10-0{o}_DSC_{o}.jpg"
        jpeg(g / rel, size=(300, 200))
        index["files"][rel] = o
    return g, index, Ledger(tmp_path / "ledger.jsonl")


def _draft_month(tmp_path, g, index, ledger, *, keep_pending=3, audit=None):
    return social.draft_month(index, ledger, today=dt.date(2026, 10, 21), gallery_dir=g, drafts_dir=tmp_path / "drafts", keep_pending=keep_pending,
                              model="vis:1", fetch=RecordingFetch({o: observation(o) for o in (1, 2, 3)}), read_label=labels,
                              describe_fn=RecordingDescribe(), pick_model=no_model, style_source=lambda: None, prints={}, rules=rules_with(),
                              audit=audit or Audit(tmp_path / "audit.jsonl"))


class TestLedgerWritersTakeTheLock:
    def test_a_draft_append_waits_for_a_running_post_and_then_lands(self, tmp_path, monkeypatch):
        import threading
        import time

        monkeypatch.setattr(social, "LEDGER_LOCK_POLL_S", 0.01)
        ledger = Ledger(tmp_path / "l.jsonl")
        held, release = threading.Event(), threading.Event()

        def hold():
            with social.ledger_lock(ledger.path):
                held.set()
                release.wait(5)

        t = threading.Thread(target=hold)
        t.start()
        held.wait(5)
        threading.Timer(0.2, release.set).start()
        start = time.monotonic()
        ledger.append_locked("drafted", "d1", obs_id=1, month="2026-10")
        t.join()
        assert time.monotonic() - start >= 0.15
        assert [(r["event"], r["draft_id"]) for r in ledger.records()] == [("drafted", "d1")]

    def test_a_draft_run_gives_up_after_the_wait_and_writes_no_ledger_record(self, tmp_path, monkeypatch):
        monkeypatch.setattr(social, "LEDGER_LOCK_WAIT_S", 0.0)
        g, index, ledger = _month_world(tmp_path, (1,))
        with social.ledger_lock(ledger.path):
            with pytest.raises(SocialError, match=r"^another social-post run is posting \(.*ledger\.jsonl\.lock\); nothing was sent by this one$"):
                _draft_month(tmp_path, g, index, ledger, keep_pending=1)
        assert ledger.records() == []

    def test_positive_twin_without_a_running_post_the_draft_run_records_its_drafts(self, tmp_path):
        g, index, ledger = _month_world(tmp_path, (1,))
        assert _draft_month(tmp_path, g, index, ledger, keep_pending=1)["drafted"] == ["2026-10-obs1"]
        assert [r["event"] for r in ledger.records()] == ["drafted"]

    def small_draft(self, tmp_path):
        ledger, drafts = drafted(tmp_path, 1)
        p = drafts / "2026-10-obs1" / "draft.json"
        doc = json.loads(p.read_text(encoding="utf-8"))
        for img in doc["images"]:
            img["width"], img["height"] = 500, 333
        p.write_text(json.dumps(doc), encoding="utf-8")
        return ledger, drafts

    def test_withdraw_small_does_not_withdraw_a_draft_a_post_run_moved_on_meanwhile(self, tmp_path):
        ledger, drafts = self.small_draft(tmp_path)
        social.approve(ledger, drafts, "2026-10-obs1")

        class PostRunInterleaves(Ledger):
            """Its first listing is the real one; right after it the post run appends posting and posted (the interleaving)."""
            listed = 0

            def drafts(self):
                out = super().drafts()
                type(self).listed += 1
                if type(self).listed == 1:
                    self.append("posting", "2026-10-obs1", obs_id=1, month="2026-10")
                    self.append("posted", "2026-10-obs1", obs_id=1, month="2026-10", uri="at://u")
                return out

        racing = PostRunInterleaves(ledger.path)
        audit = Audit(tmp_path / "audit.jsonl")
        assert social.withdraw_small(racing, drafts, min_edge=1000, audit=audit) == []
        assert [r["event"] for r in Ledger(ledger.path).records() if r["draft_id"] == "2026-10-obs1"] == ["drafted", "approved", "posting", "posted"]
        (rec,) = audit.records()
        assert (rec["event"], rec["draft_id"], rec["state"]) == ("withdraw_skipped", "2026-10-obs1", "posted")

    def test_positive_twin_withdraw_small_withdraws_a_draft_that_is_still_pending(self, tmp_path):
        ledger, drafts = self.small_draft(tmp_path)
        social.approve(ledger, drafts, "2026-10-obs1")
        assert social.withdraw_small(ledger, drafts, min_edge=1000, audit=Audit(tmp_path / "audit.jsonl")) == ["2026-10-obs1"]
        assert ledger.drafts()["2026-10-obs1"]["state"] == "withdrawn"

    def test_withdraw_small_refuses_when_the_lock_stays_held(self, tmp_path, monkeypatch):
        monkeypatch.setattr(social, "LEDGER_LOCK_WAIT_S", 0.0)
        ledger, drafts = self.small_draft(tmp_path)
        with social.ledger_lock(ledger.path):
            with pytest.raises(SocialError, match="another social-post run is posting"):
                social.withdraw_small(ledger, drafts, min_edge=1000, audit=Audit(tmp_path / "audit.jsonl"))
        assert ledger.drafts()["2026-10-obs1"]["state"] == "drafted"


class TestWithdrawalCap:
    def withdrawn_times(self, ledger, obs, n, *, hook="live_recheck", reason="photo changed"):
        for k in range(n):
            did = f"2026-10-obs{obs}-try{k}"
            ledger.append("drafted", did, obs_id=obs, month="2026-10")
            ledger.append("withdrawn", did, obs_id=obs, month="2026-10", reason=f"{reason} {k}", **({"hook": hook} if hook else {}))

    def test_an_observation_withdrawn_three_times_by_the_gates_is_no_candidate_and_is_audited(self, tmp_path):
        g, index, ledger = _month_world(tmp_path)
        self.withdrawn_times(ledger, 1, 3)
        audit = Audit(tmp_path / "audit.jsonl")
        report = _draft_month(tmp_path, g, index, ledger, keep_pending=3, audit=audit)
        assert sorted(report["drafted"]) == ["2026-10-obs2", "2026-10-obs3"]
        skipped = [r for r in audit.records() if r["event"] == "draft_skipped"]
        assert [(r["obs_id"], r["reason"]) for r in skipped] == [(1, "withdrawn 3 times: photo changed 2")]

    def test_positive_twin_two_withdrawals_still_leave_the_observation_a_candidate(self, tmp_path):
        g, index, ledger = _month_world(tmp_path)
        self.withdrawn_times(ledger, 1, 2)
        report = _draft_month(tmp_path, g, index, ledger, keep_pending=3)
        assert sorted(report["drafted"]) == ["2026-10-obs1", "2026-10-obs2", "2026-10-obs3"]

    def test_withdrawals_that_no_gate_made_do_not_count(self, tmp_path):
        g, index, ledger = _month_world(tmp_path)
        self.withdrawn_times(ledger, 1, 3, hook=None, reason="photo(s) under 1000 px")
        report = _draft_month(tmp_path, g, index, ledger, keep_pending=3)
        assert "2026-10-obs1" in report["drafted"]

    def test_withdrawal_counts_are_per_observation(self, tmp_path):
        _, _, ledger = _month_world(tmp_path)
        self.withdrawn_times(ledger, 1, 3)
        self.withdrawn_times(ledger, 2, 1)
        assert ledger.withdrawal_counts() == {1: (3, "photo changed 2"), 2: (1, "photo changed 0")}

    def test_a_pre_send_withdrawal_records_which_hook_made_it(self, tmp_path):
        from bio_automation import social_hooks

        ledger, drafts = drafted(tmp_path, 1)
        social_hooks.register("floor", "pre_send", lambda ctx: social_hooks.Verdict("withdraw", "too small"))
        result = social.post_next(ledger, drafts, now=NOW, live=True, send=RecordingSend(), rules=rules_with(), audit=Audit(tmp_path / "a.jsonl"))
        assert result == {"status": "nothing approved", "month": "2026-10", "withdrawn": ["2026-10-obs1"], "withdrawn_count": 1,
                          "withdrawn_reasons": {"2026-10-obs1": "too small"}}
        (rec,) = [r for r in ledger.records() if r["event"] == "withdrawn"]
        assert (rec["hook"], rec["reason"]) == ("floor", "too small")
        assert ledger.withdrawal_counts() == {1: (1, "too small")}


class TestCountyLevel:
    """Owner rule (2026-10-24): a post is only ever as specific as the county."""

    @pytest.mark.parametrize("guess, expected", [
        ("Lancaster County, PA, USA", "Lancaster County, PA, USA"),
        ("Mill Creek Township, Lancaster County, PA, USA", "Lancaster County, PA, USA"),
        ("Pottsville Borough, Schuylkill County, PA, US", "Schuylkill County, PA, US"),       # a Pennsylvania borough is a town, finer than the county
        ("Reinholds, PA, USA", "PA, USA"),
        ("SGL220 , PA, USA", "PA, USA"),
        ("Pennsylvania, US", "Pennsylvania, US"),
        ("PA, USA", "PA, USA"),
        ("Cabo San Lucas, Baja California Sur, Mexico", "Mexico"),
        ("Some Park, Costa Rica", None),                                                       # nothing that coarse can be told: no place, never a guess
        ("", None),
        (None, None),
    ])
    def test_the_place_is_cut_back_to_the_county(self, guess, expected):
        assert social.county_level(guess) == expected

    def test_public_place_is_the_county_level_place_and_nothing_for_a_private_observation(self):
        assert social.public_place({"geoprivacy": None, "place_guess": "Mill Creek Township, Lancaster County, PA, USA"}) == "Lancaster County, PA, USA"
        assert social.public_place({"geoprivacy": "obscured", "place_guess": "Mill Creek Township, Lancaster County, PA, USA"}) == "Lancaster County, PA, USA"
        assert social.public_place({"geoprivacy": "private", "place_guess": "Mill Creek Township, Lancaster County, PA, USA"}) is None

    def test_the_post_text_shows_the_county_and_not_the_finer_place(self):
        text = social.segments_text(social.text_segments(observation(place="Mill Creek Township, Lancaster County, PA, USA")))
        assert "October 1, 2024 · Lancaster County, PA, USA\n" in text
        assert "Mill Creek" not in text
        town = social.segments_text(social.text_segments(observation(place="Reinholds, PA, USA")))
        assert "October 1, 2024 · PA, USA\n" in town and "Reinholds" not in town

    def test_an_unknown_place_leaves_the_place_out_of_the_post_instead_of_showing_a_guess(self):
        text = social.segments_text(social.text_segments(observation(place="Some Park, Costa Rica")))
        assert text.splitlines()[2] == "October 1, 2024" and "Costa" not in text

    def test_the_gate_forbids_the_words_finer_than_the_county_and_allows_the_county_and_state(self):
        obs = observation(place="Hawk Mountain, Berks County, PA, USA")
        assert social_gates.forbidden_tokens(obs) == ["Hawk", "Mountain"]
        assert social_gates.alt_leaks("Seen on Hawk Mountain.", obs) == ["place finer than the county"]
        assert social_gates.alt_leaks("Seen in Berks County, Pennsylvania.", obs) == []
        private = observation(place="Hawk Mountain, Berks County, PA, USA", geoprivacy="private")
        assert social_gates.alt_leaks("Seen in Berks County.", private) == ["place finer than the county"]    # private: no place at all, county included


class TestConsoleEncoding:
    """`bio social-list` crashed on the first emoji of a draft in a cp1252 console (UnicodeEncodeError)."""

    def _strict_cp1252(self):
        import io
        raw = io.BytesIO()
        return raw, io.TextIOWrapper(raw, encoding="cp1252", errors="strict", write_through=True, newline="\n")

    def test_without_the_guard_a_cp1252_stream_raises_on_an_emoji(self, monkeypatch):
        _, stream = self._strict_cp1252()
        with pytest.raises(UnicodeEncodeError, match="can't encode character"):
            print("Fungi Friday \U0001F344", file=stream)

    def test_with_the_guard_the_emoji_prints_as_a_question_mark_and_the_rest_is_intact(self, monkeypatch):
        import sys
        from bio_automation import cli
        raw, out = self._strict_cp1252()
        err_raw, err = self._strict_cp1252()
        monkeypatch.setattr(sys, "stdout", out)
        monkeypatch.setattr(sys, "stderr", err)
        cli.tolerate_console_encoding()
        print("Fungi Friday \U0001F344 caf\u00e9")
        print("warning \U0001F7E1", file=sys.stderr)
        assert raw.getvalue() == b"Fungi Friday ? caf\xe9\n"
        assert err_raw.getvalue() == b"warning ?\n"

    def test_a_stream_that_cannot_be_reconfigured_is_left_alone(self, monkeypatch):
        import io, sys
        from bio_automation import cli
        monkeypatch.setattr(sys, "stdout", io.StringIO())          # a StringIO has no reconfigure(): the guard must not raise
        cli.tolerate_console_encoding()
        print("still works")
        assert sys.stdout.getvalue() == "still works\n"


class _GpuApi:
    """Records Ollama calls. /api/ps reports `model` with `size` and a size_vram taken in turn from `vram` (one value per read; None =
    the model is not loaded, so ps lists nothing); the last value repeats once the list runs out. /api/generate only records."""

    def __init__(self, vram, size=100, model="vis:1"):
        self.vram, self.size, self.model = list(vram), size, model
        self.calls = []
        self._i = 0

    def __call__(self, path, body=None, **kw):
        self.calls.append((path, body))
        if path == "/api/ps":
            v = self.vram[self._i] if self._i < len(self.vram) else self.vram[-1]
            self._i += 1
            return {"models": [] if v is None else [{"name": self.model, "size": self.size, "size_vram": v}]}
        if path == "/api/generate":
            return {}
        raise AssertionError(path)


class _Clock:
    """A fake monotonic clock that advances only when sleep() is called, so a wait loop runs in no real time."""

    def __init__(self):
        self.t = 0.0

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds


class TestFullyOnGpu:
    def test_vram_at_or_above_the_size_is_on_the_gpu(self):
        assert social._fully_on_gpu({"size": 100, "size_vram": 100}) is True        # exactly placed
        assert social._fully_on_gpu({"size": 100, "size_vram": 140}) is True        # fully placed, with headroom

    def test_a_short_absent_or_zero_size_entry_is_not_on_the_gpu(self):
        assert social._fully_on_gpu({"size": 100, "size_vram": 99}) is False         # one byte in system RAM is still CPU inference
        assert social._fully_on_gpu(None) is False                                   # not loaded at all
        assert social._fully_on_gpu({"size": 0, "size_vram": 0}) is False            # a 0-size entry is not really a loaded model


class TestEnsureOnGpu:
    def test_a_model_already_wholly_on_the_gpu_returns_at_once_without_loading(self):
        api, clock = _GpuApi(vram=[100]), _Clock()
        social._ensure_on_gpu("vis:1", api, wait_s=600, poll_s=6, sleep=clock.sleep, clock=clock.now)
        assert [p for p, _ in api.calls] == ["/api/ps"]          # one placement check, nothing (re)loaded
        assert clock.t == 0.0                                    # and no waiting

    def test_it_waits_out_a_busy_gpu_and_returns_once_the_model_lands_on_the_gpu(self):
        api, clock = _GpuApi(vram=[None, 60, 100]), _Clock()     # not loaded, then CPU-partial, then wholly on the GPU
        social._ensure_on_gpu("vis:1", api, wait_s=600, poll_s=6, sleep=clock.sleep, clock=clock.now)
        gen = [body for p, body in api.calls if p == "/api/generate"]
        assert {"model": "vis:1", "keep_alive": 0} in gen        # dropped the CPU-partial copy so the reload could land on the GPU
        assert [b for b in gen if b.get("keep_alive") == "10m"]  # and (re)loaded it
        assert clock.t == 12.0                                   # two 6 s polls, no more

    def test_a_model_that_never_lands_on_the_gpu_is_refused_after_the_wait(self):
        api, clock = _GpuApi(vram=[60]), _Clock()                # always CPU-partial
        with pytest.raises(social.GpuBusyError, match=r"vis:1 is not fully on the GPU after 18s"):   # GpuBusyError so the CLI can tell contention from a real failure and defer
            social._ensure_on_gpu("vis:1", api, wait_s=18, poll_s=6, sleep=clock.sleep, clock=clock.now)
        assert clock.t == 18.0

    def test_a_zero_wait_refuses_a_model_that_is_not_already_on_the_gpu(self):
        api, clock = _GpuApi(vram=[60]), _Clock()                # the positive twin is the already-on-GPU case above
        with pytest.raises(social.GpuBusyError, match=r"vis:1 is not fully on the GPU after 0s"):
            social._ensure_on_gpu("vis:1", api, wait_s=0, poll_s=6, sleep=clock.sleep, clock=clock.now)
        assert [p for p, _ in api.calls] == ["/api/ps"]          # refused on the first check, nothing loaded
        assert clock.t == 0.0


class TestDraftMonthGpuWait:
    def _one_research_grade_obs(self, tmp_path):
        g = tmp_path / "gallery"
        jpeg(g / "2024/2024-10/a.jpg", size=(300, 200))
        return g, {"files": {"2024/2024-10/a.jpg": 1}}

    def test_the_waiter_runs_with_the_resolved_model_before_any_alt_text(self, tmp_path):
        g, index = self._one_research_grade_obs(tmp_path)
        desc = RecordingDescribe()
        seen = []
        report = social.draft_month(index, Ledger(tmp_path / "l.jsonl"), today=dt.date(2026, 10, 21), gallery_dir=g, drafts_dir=tmp_path / "d",
                                    keep_pending=1, model="vis:1", fetch=RecordingFetch({1: observation(1)}), read_label=labels,
                                    describe_fn=desc, pick_model=no_model, style_source=lambda: None,
                                    ensure_gpu=lambda m: seen.append((m, len(desc.calls))))
        assert report["drafted"] == ["2026-10-obs1"]
        assert seen == [("vis:1", 0)]                            # called once, with the resolved model, before any image was described

    def test_a_wait_failure_stops_the_run_before_any_alt_text(self, tmp_path):
        g, index = self._one_research_grade_obs(tmp_path)
        desc = RecordingDescribe()

        def refuse(model):
            raise VisionError(f"{model} is not fully on the GPU after 600s (loaded: None); refusing CPU inference")

        with pytest.raises(VisionError, match=r"vis:1 is not fully on the GPU"):
            social.draft_month(index, Ledger(tmp_path / "l.jsonl"), today=dt.date(2026, 10, 21), gallery_dir=g, drafts_dir=tmp_path / "d",
                               keep_pending=1, model="vis:1", fetch=RecordingFetch({1: observation(1)}), read_label=labels,
                               describe_fn=desc, pick_model=no_model, style_source=lambda: None, ensure_gpu=refuse)
        assert desc.calls == []                                  # gated before any inference

    def test_nothing_eligible_to_draft_never_waits_on_the_gpu(self, tmp_path):
        seen = []

        def no_style():
            raise AssertionError("the style/embed model must not load when nothing is eligible to draft")

        report = social.draft_month({"files": {}}, Ledger(tmp_path / "l.jsonl"), today=dt.date(2026, 10, 21),   # empty index: the queue wants a draft but nothing is eligible
                                    gallery_dir=tmp_path / "g", drafts_dir=tmp_path / "d", keep_pending=1, model="vis:1",
                                    pick_model=no_model, style_source=no_style, ensure_gpu=lambda m: seen.append(m))
        assert report["drafted"] == [] and report["pending"] == 0    # need > 0 (an empty queue wants one) yet there is nothing to draft
        assert seen == []                                            # so no GPU wait and no model load — the positive twin above waits with ("vis:1", 0)


class TestSocialDraftDefersOnBusyGpu:
    def _args(self, tmp_path):
        import argparse
        return argparse.Namespace(date="2026-10-21", index=str(tmp_path / "i.json"), gallery_dir=str(tmp_path / "g"),
                                  keep_pending=None, no_themes=True)

    def _stub_deps(self, monkeypatch, tmp_path):
        from bio_automation import cli, social, social_rules
        rules = rules_with(themes=False, lower_quality_photos=False)          # built before the patch; skips the themed and local-photo paths
        monkeypatch.setattr(social_rules, "load_rules", lambda *a, **k: rules)
        monkeypatch.setattr(social, "load_index", lambda p: {"files": {}})
        monkeypatch.setattr(social, "Ledger", lambda *a, **k: object())       # unused once draft_month and run_maintenance are stubbed
        monkeypatch.setattr(cli, "run_maintenance", lambda *a, **k: None)
        return cli, social

    def test_a_busy_gpu_defers_the_run_with_exit_zero_and_no_failure(self, tmp_path, monkeypatch, capsys):
        cli, social = self._stub_deps(monkeypatch, tmp_path)

        def busy(*a, **k):
            raise social.GpuBusyError("vis:1 is not fully on the GPU after 600s (loaded: None); the shared GPUs stayed busy")

        monkeypatch.setattr(social, "draft_month", busy)
        assert cli.cmd_social_draft(self._args(tmp_path)) == 0                 # exit 0 => social-prep marks the step ok, no prep_failed alert
        report = json.loads(capsys.readouterr().out)
        assert report["deferred"].startswith("vis:1 is not fully on the GPU") and report["local_photos"] == 0 and report["withdrawn"] == []

    def test_a_different_vision_failure_is_not_swallowed(self, tmp_path, monkeypatch):
        cli, social = self._stub_deps(monkeypatch, tmp_path)

        def broken(*a, **k):
            raise social.VisionError("vis:1 returned no alt text")            # a real failure, not GPU contention: it must still fail the step

        monkeypatch.setattr(social, "draft_month", broken)
        with pytest.raises(VisionError, match=r"returned no alt text"):
            cli.cmd_social_draft(self._args(tmp_path))
