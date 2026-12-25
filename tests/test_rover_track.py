"""pipeline/stages/rover_track.py: the pool's exports land as one file pair per UTC day. No network: the fetch is a
recording fake that returns exports shaped like the pool's (damanode QCSV_HEADER / STOPS_HEADER)."""
from __future__ import annotations

import importlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

STAGES = Path(__file__).resolve().parents[1] / "pipeline" / "stages"
QH = "seq,utc,lat_deg,lon_deg,h_ell_m,grade,q,sats,corr_age_s,epe_h_m,epe_v_m,movement,still,thinned,base_key,gap"
SH = "start_utc,end_utc,lat_deg,lon_deg,h_ell_m,n,spread_m,grade,base_key,source"
P1 = "7,2026-12-24T23:59:59.000Z,40.1,-76.1,120.0,fixed,4,30,1.0,0.02,0.03,moving,0,0,b1,"
GAP = "8,,,,,,,,,,,,,,,outage"
P2 = "9,2026-12-25T00:00:01.000Z,40.2,-76.2,121.0,float,5,28,2.0,0.40,0.60,still,1,1,b1,"
S1 = "2026-12-24T23:50:00.000Z,2026-12-25T00:10:00.000Z,40.15,-76.15,120.5,40,0.8,fixed,b1,still"
QCSV = "\n".join([QH, "1,,,,,,,,,,,,,,,overrun", P1, GAP, P2]) + "\n"
STOPS = "\n".join([SH, S1]) + "\n"
NOW = datetime(2026, 12, 25, 1, 2, 3, tzinfo=timezone.utc)


@pytest.fixture
def rt(monkeypatch):
    monkeypatch.syspath_prepend(str(STAGES))
    monkeypatch.delitem(sys.modules, "rover_track", raising=False)
    yield importlib.import_module("rover_track")
    sys.modules.pop("rover_track", None)


def _run(rt, tmp_path, qcsv=QCSV, stops=STOPS):
    token = tmp_path / "token"
    token.write_text("s3cret\n", encoding="utf-8")
    calls = []

    def get(url, dev, tok, query):
        calls.append((url, dev, tok, query))
        return qcsv if "qcsv" in query else stops

    out = rt.run(data=str(tmp_path / "data"), dev="rover-x", url="https://pool.example", token_file=str(token), get=get, now=NOW)
    return out, calls, tmp_path / "data" / "rover_track" / "rover-x"


def test_exports_are_split_by_utc_day(rt, tmp_path):
    (report, summary), calls, folder = _run(rt, tmp_path)
    assert calls == [("https://pool.example", "rover-x", "s3cret", "format=qcsv"),
                     ("https://pool.example", "rover-x", "s3cret", "kind=stops&format=csv")]
    # the untimed outage row stays with the point before it; the stop is filed under the day it starts
    assert (folder / "2026-12-24.q.csv").read_text(encoding="utf-8") == f"{QH}\n{P1}\n{GAP}\n"
    assert (folder / "2026-12-25.q.csv").read_text(encoding="utf-8") == f"{QH}\n{P2}\n"
    assert (folder / "2026-12-24.stops.csv").read_text(encoding="utf-8") == f"{SH}\n{S1}\n"
    assert sorted(p.name for p in folder.iterdir()) == ["2026-12-24.q.csv", "2026-12-24.stops.csv", "2026-12-25.q.csv", "index.json"]
    assert report == {"q": {"written": ["2026-12-24", "2026-12-25"], "kept": [], "dropped": 1},
                      "stops": {"written": ["2026-12-24"], "kept": [], "dropped": 0}}
    assert summary == json.loads((folder / "index.json").read_text(encoding="utf-8")) == {
        "device": "rover-x", "fetched_utc": "2026-12-25T01:02:03Z", "day_is": "UTC",
        "days": {"2026-12-24": {"points": 2, "stops": 1}, "2026-12-25": {"points": 1, "stops": 0}}}


def test_a_shorter_export_does_not_replace_a_fuller_day(rt, tmp_path):
    _run(rt, tmp_path)
    shorter = "\n".join([QH, P1, P2, "10,2026-12-25T00:00:02.000Z,40.3,-76.3,121.0,float,5,28,2.0,0.40,0.60,still,1,1,b1,"]) + "\n"
    (report, summary), _, folder = _run(rt, tmp_path, qcsv=shorter)
    assert report["q"] == {"written": ["2026-12-25"], "kept": ["2026-12-24"], "dropped": 0}
    assert (folder / "2026-12-24.q.csv").read_text(encoding="utf-8") == f"{QH}\n{P1}\n{GAP}\n"       # 2 rows kept over 1
    assert (folder / "2026-12-25.q.csv").read_text(encoding="utf-8").splitlines()[1:] == [P2, shorter.splitlines()[3]]
    assert summary["days"] == {"2026-12-24": {"points": 2, "stops": 1}, "2026-12-25": {"points": 2, "stops": 0}}


def test_a_changed_header_is_refused_and_nothing_is_written(rt, tmp_path):
    renamed = QCSV.replace("lat_deg", "latitude")
    with pytest.raises(rt.RoverTrackError, match=r"HEADER changed: missing column\(s\) lat_deg$"):
        _run(rt, tmp_path, qcsv=renamed)
    assert not (tmp_path / "data").exists()
    # same fixture with the pool's real header: accepted
    assert rt.split_days(QCSV, "utc", rt.KINDS["q"][2])[2] == 1


def test_an_empty_reply_is_refused(rt):
    with pytest.raises(rt.RoverTrackError, match="^EMPTY export: no header line$"):
        rt.split_days("", "utc", ("utc",))
    assert rt.split_days(QH + "\n", "utc", ("utc",)) == (QH, {}, 0)


def test_the_stage_is_registered_before_the_geotag_stage():
    sys.path.insert(0, str(STAGES.parent))
    try:
        run = importlib.import_module("run")
    finally:
        sys.path.remove(str(STAGES.parent))
    names = [s["name"] for s in run.STAGES]
    st = run.STAGES[names.index("rover_track")]
    assert names.index("gpx_index") < names.index("rover_track") < names.index("geotag_raws")
    assert st["cmd"][1:] == [str(STAGES / "rover_track.py")]
