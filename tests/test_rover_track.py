"""pipeline/stages/rover_track.py: the pool's exports land as one file pair per UTC day. No network: the fetch is a
recording fake that returns exports shaped like the pool's (damanode QCSV_HEADER / STOPS_HEADER, gap row as pinned by
the pool's own quality test)."""
from __future__ import annotations

import importlib
import http.client
import io
import json
import sys
import urllib.error
from datetime import datetime, timezone
from pathlib import Path

import pytest

STAGES = Path(__file__).resolve().parents[1] / "pipeline" / "stages"
QH = "seq,utc,lat_deg,lon_deg,h_ell_m,grade,q,sats,corr_age_s,epe_h_m,epe_v_m,movement,still,thinned,base_key,gap"
SH = "start_utc,end_utc,lat_deg,lon_deg,h_ell_m,n,spread_m,grade,base_key,source"
UNTIMED = "1,,40.05,-76.05,119.0,phone,1,9,,,,,0,0,,"
P1 = "7,2026-12-24T23:59:58.000Z,40.1,-76.1,120.0,fixed,4,30,1.0,0.02,0.03,moving,0,0,b1,"
GAP = "8,2026-12-24T23:59:59.000Z,,,,gap,,,,,,,,,,outage:7:8100"
P2 = "9,2026-12-25T00:00:01.000Z,40.2,-76.2,121.0,float,5,28,2.0,0.40,0.60,still,1,1,b1,"
P3 = "10,2026-12-25T00:10:01.000Z,40.2,-76.2,121.0,fixed,4,28,2.0,0.02,0.03,still,1,1,b1,"
S24 = "2026-12-24T23:50:00.000Z,2026-12-25T00:10:00.000Z,40.15,-76.15,120.5,40,0.8,fixed,b1,still"
S25A = "2026-12-25T00:00:01.000Z,2026-12-25T00:00:01.000Z,40.2,-76.2,121.0,1,0.0,float,b1,still"
S25B = "2026-12-25T00:05:00.000Z,2026-12-25T00:05:00.000Z,40.2,-76.2,121.0,1,0.0,float,,still"
S25 = "2026-12-25T00:00:01.000Z,2026-12-25T00:10:01.000Z,40.2,-76.2,121.0,2,0.0,fixed,b1,still"
QCSV = "\n".join([QH, UNTIMED, P1, GAP, P2]) + "\n"
STOPS = "\n".join([SH, S24, S25A, S25B]) + "\n"
NOW = datetime(2026, 12, 25, 1, 2, 3, tzinfo=timezone.utc)


@pytest.fixture
def rt(monkeypatch):
    monkeypatch.syspath_prepend(str(STAGES))
    monkeypatch.delitem(sys.modules, "rover_track", raising=False)
    yield importlib.import_module("rover_track")
    sys.modules.pop("rover_track", None)


def _args(tmp_path, qcsv=QCSV, stops=STOPS, token="s3cret\n"):
    tok = tmp_path / "token"
    tok.write_text(token, encoding="utf-8")
    calls = []

    def get(url, dev, tok, query):
        calls.append((url, dev, tok, query))
        if isinstance(stops, Exception) and "stops" in query:
            raise stops
        return qcsv if "qcsv" in query else stops

    kw = dict(data=str(tmp_path / "data"), dev="rover-x", url="https://pool.example", token_file=str(tok), get=get, now=NOW)
    return kw, calls, tmp_path / "data" / "rover_track" / "rover-x"


def _run(rt, tmp_path, **over):
    kw, calls, folder = _args(tmp_path, **over)
    return rt.run(**kw), calls, folder


def test_exports_are_split_by_utc_day(rt, tmp_path):
    (report, summary), calls, folder = _run(rt, tmp_path)
    assert calls == [("https://pool.example", "rover-x", "s3cret", "format=qcsv"),
                     ("https://pool.example", "rover-x", "s3cret", "kind=stops&format=csv")]
    # bytes, not text: the files are LF whatever the platform; a stop is filed under the day it starts
    assert (folder / "2026-12-24.q.csv").read_bytes() == f"{QH}\n{P1}\n{GAP}\n".encode()
    assert (folder / "2026-12-25.q.csv").read_bytes() == f"{QH}\n{P2}\n".encode()
    assert (folder / "2026-12-24.stops.csv").read_bytes() == f"{SH}\n{S24}\n".encode()
    assert (folder / "2026-12-25.stops.csv").read_bytes() == f"{SH}\n{S25A}\n{S25B}\n".encode()
    assert (folder / "untimed.q.csv").read_bytes() == f"{QH}\n{UNTIMED}\n".encode()
    assert sorted(p.name for p in folder.iterdir()) == ["2026-12-24.q.csv", "2026-12-24.stops.csv", "2026-12-25.q.csv",
                                                        "2026-12-25.stops.csv", "index.json", "untimed.q.csv"]
    assert report == {"written": ["2026-12-24", "2026-12-25"], "kept": [], "untimed": 1}
    assert summary == json.loads((folder / "index.json").read_text(encoding="utf-8")) == {
        "device": "rover-x", "fetched_utc": "2026-12-25T01:02:03Z", "day_is": "UTC", "untimed_points": 1,
        "days": {"2026-12-24": {"points": 2, "stops": 1}, "2026-12-25": {"points": 1, "stops": 2}}}


def test_a_later_export_with_fewer_longer_stops_replaces_the_day(rt, tmp_path):
    _run(rt, tmp_path)
    later_q = "\n".join([QH, P1, P2, P3]) + "\n"                    # 12-24 lost a row at the pool; 12-25 grew
    (report, summary), _, folder = _run(rt, tmp_path, qcsv=later_q, stops="\n".join([SH, S25]) + "\n")
    assert report == {"written": ["2026-12-25"], "kept": ["2026-12-24"], "untimed": 0}
    assert (folder / "2026-12-24.q.csv").read_bytes() == f"{QH}\n{P1}\n{GAP}\n".encode()    # 2 rows kept over 1
    assert (folder / "2026-12-24.stops.csv").read_bytes() == f"{SH}\n{S24}\n".encode()      # and its stops with it
    assert (folder / "2026-12-25.q.csv").read_bytes() == f"{QH}\n{P2}\n{P3}\n".encode()
    assert (folder / "2026-12-25.stops.csv").read_bytes() == f"{SH}\n{S25}\n".encode()      # 1 stop replaces 2
    assert (folder / "untimed.q.csv").read_bytes() == f"{QH}\n\n".encode()
    assert summary["days"] == {"2026-12-24": {"points": 2, "stops": 1}, "2026-12-25": {"points": 2, "stops": 1}}


def test_the_same_number_of_points_is_rewritten_and_stops_gone_from_the_export_are_removed(rt, tmp_path):
    _run(rt, tmp_path)
    regraded = QCSV.replace(P2, P2.replace("float", "fixed"))
    (report, _), _, folder = _run(rt, tmp_path, qcsv=regraded, stops="\n".join([SH, S24]) + "\n")
    assert report["written"] == ["2026-12-24", "2026-12-25"]
    assert (folder / "2026-12-25.q.csv").read_bytes() == f"{QH}\n{P2.replace('float', 'fixed')}\n".encode()
    assert not (folder / "2026-12-25.stops.csv").exists()
    assert (folder / "2026-12-24.stops.csv").exists()


def test_a_failed_stops_fetch_writes_nothing(rt, tmp_path):
    err = urllib.error.HTTPError("https://pool.example", 429, "rate limited", {}, io.BytesIO(b""))
    with pytest.raises(rt.RoverTrackError, match="^POOL answered HTTP 429$"):
        _run(rt, tmp_path, stops=err)
    assert not (tmp_path / "data").exists()
    with pytest.raises(rt.RoverTrackError, match=r"^POOL not reachable \(TimeoutError\)$"):
        _run(rt, tmp_path, stops=TimeoutError("slow"))
    with pytest.raises(rt.RoverTrackError, match=r"^POOL not reachable \(IncompleteRead\)$"):
        _run(rt, tmp_path, stops=http.client.IncompleteRead(b"start_utc"))
    with pytest.raises(rt.RoverTrackError, match=r"^EXPORT not readable \(ValueError\)$"):
        _run(rt, tmp_path, qcsv=QCSV.replace("2026-12-25T00:00:01.000Z", "40.2"))
    assert not (tmp_path / "data").exists()
    (report, _), _, _ = _run(rt, tmp_path)                           # same fixture, pool answering: stored
    assert report["written"] == ["2026-12-24", "2026-12-25"]


def test_a_changed_header_is_refused_and_nothing_is_written(rt, tmp_path):
    with pytest.raises(rt.RoverTrackError, match=r"^HEADER changed: missing column\(s\) lat_deg$"):
        _run(rt, tmp_path, qcsv=QCSV.replace("lat_deg", "latitude"))
    assert not (tmp_path / "data").exists()
    assert rt.split_days(QCSV, "utc", rt.KINDS["q"][2]) == (QH, {"2026-12-24": [P1, GAP], "2026-12-25": [P2]}, [UNTIMED])


def test_an_empty_reply_is_refused(rt):
    with pytest.raises(rt.RoverTrackError, match="^EMPTY export: no header line$"):
        rt.split_days("", "utc", ("utc",))
    assert rt.split_days(QH + "\n", "utc", ("utc",)) == (QH, {}, [])


def test_a_token_file_with_two_lines_is_refused_without_showing_it(rt, tmp_path):
    with pytest.raises(rt.RoverTrackError, match="^TOKEN file must hold one token with no spaces or line breaks$"):
        _run(rt, tmp_path, token="s3cret\nextra\n")
    with pytest.raises(rt.RoverTrackError, match=r"^TOKEN file not readable \(FileNotFoundError\)$"):
        rt.read_token(str(tmp_path / "absent"))
    (tmp_path / "utf16").write_text("s3cret", encoding="utf-16")
    with pytest.raises(rt.RoverTrackError, match=r"^TOKEN file not readable \(UnicodeDecodeError\)$"):
        rt.read_token(str(tmp_path / "utf16"))
    with pytest.raises(rt.RoverTrackError, match="^TOKEN file must hold one token"):
        _run(rt, tmp_path, token="\ufeffs3cret\n")
    assert _run(rt, tmp_path, token="  s3cret\n")[1][0][2] == "s3cret"          # one token, surrounding blanks trimmed


def test_fetch_sends_the_token_to_the_track_url_and_refuses_redirects(rt, monkeypatch):
    seen, built = [], []

    class Opener:
        def open(self, req, timeout):
            seen.append((req.full_url, req.get_header("Authorization"), req.get_method(), timeout))
            return io.BytesIO("utc\n\u00b5\n".encode())

    assert rt.fetch("https://pool.example/", "rover-x", "s3cret", "format=qcsv", timeout=9, opener=Opener()) == "utc\n\u00b5\n"
    assert seen == [("https://pool.example/v1/track/rover-x?format=qcsv", "Bearer s3cret", "GET", 9)]
    monkeypatch.setattr(rt.urllib.request, "build_opener", lambda *handlers: (built.append(handlers), Opener())[1])
    assert rt.fetch("https://pool.example", "rover-x", "s3cret", "format=qcsv") == "utc\n\u00b5\n"
    assert built == [(rt._NoRedirect,)] and seen[1][3] == 280
    assert rt._NoRedirect().redirect_request(None, None, 302, "Found", {}, "https://elsewhere.example/") is None


def test_main_prints_counts_and_days_but_no_positions_or_token(rt, tmp_path, capsys):
    kw, _, _ = _args(tmp_path)
    rt.main(**kw)
    out = capsys.readouterr()
    assert out.out == ("rover_track: rover-x: wrote 2 day(s), kept 0 fuller on disk, 1 untimed point(s); "
                       "2 day(s) on disk, 2026-12-24 to 2026-12-25\n")
    assert out.err == ""
    kw["token_file"] = str(tmp_path / "absent")
    with pytest.raises(SystemExit, match=r"^rover_track: TOKEN file not readable \(FileNotFoundError\)$"):
        rt.main(**kw)


def test_the_stage_runs_last_so_a_pool_outage_blocks_no_other_stage(monkeypatch):
    monkeypatch.syspath_prepend(str(STAGES.parent))
    monkeypatch.delitem(sys.modules, "run", raising=False)
    run = importlib.import_module("run")
    try:
        assert [s["name"] for s in run.STAGES][-2:] == ["inat_suggest", "rover_track"]
        assert run.STAGES[-1]["cmd"][1:] == [str(STAGES / "rover_track.py")]
    finally:
        sys.modules.pop("run", None)
