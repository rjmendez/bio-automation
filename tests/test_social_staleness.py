"""social_staleness: the pure staleness watchdog. Every input is a list of plain dicts built in the test; the clock is a fixed NOW. Each
negative test (fresh = no warning) has a positive twin (stale = warning) on the same stage, and the exact age, SLA and message are pinned."""
from __future__ import annotations

import datetime as dt

from bio_automation import settings, social_staleness
from bio_automation.social_staleness import StaleStage, stale_stages

TZ = settings.LOCAL_TZ
NOW = dt.datetime(2026, 10, 23, 14, 0, tzinfo=TZ)
SLAS = {"engagement": 3.0, "draft": 3.0, "post": 2.0}

ENGAGEMENT_HINT = "the scheduled engagement refresh may have stopped (run `bio social-engagement --refresh` and check its task)"
DRAFT_HINT = "no new draft has been produced (check `bio social-prep` and the themed stock)"
POST_HINT = "no scheduled post has gone out (check the posting task and run-social.ps1)"


def iso(d: dt.datetime) -> str:
    return d.isoformat(timespec="seconds")


def drafted_at(d: dt.datetime, draft_id: str = "d1") -> dict:
    return {"event": "drafted", "draft_id": draft_id, "at": iso(d)}


def posted_at(d: dt.datetime, draft_id: str = "p1", **extra) -> dict:
    return {"event": "posted", "draft_id": draft_id, "at": iso(d), **extra}


def snap_at(d: dt.datetime) -> dict:
    return {"uri": "at://post", "at": iso(d)}


# -------------------------------------------------------------------------------------------------------- drafting

def test_a_recent_draft_is_not_stale():
    assert stale_stages(NOW, ledger=[drafted_at(NOW - dt.timedelta(days=2))], engagement_snaps=[], slas=SLAS) == []


def test_an_old_draft_is_stale_with_the_exact_age_and_message():
    at = NOW - dt.timedelta(days=4)
    assert stale_stages(NOW, ledger=[drafted_at(at)], engagement_snaps=[], slas=SLAS) == [
        StaleStage("draft", 4.0, 3.0, iso(at), f"drafting last succeeded 4.0 days ago ({iso(at)}), over the 3-day limit: {DRAFT_HINT}")]


def test_a_draft_exactly_at_the_sla_is_not_stale():
    assert stale_stages(NOW, ledger=[drafted_at(NOW - dt.timedelta(days=3))], engagement_snaps=[], slas=SLAS) == []


def test_a_draft_one_second_past_the_sla_is_stale():
    stale = stale_stages(NOW, ledger=[drafted_at(NOW - dt.timedelta(days=3, seconds=1))], engagement_snaps=[], slas=SLAS)
    assert [(s.stage, s.sla_days) for s in stale] == [("draft", 3.0)]


# -------------------------------------------------------------------------------------------------------- engagement refresh

def test_a_recent_engagement_snapshot_is_not_stale():
    assert stale_stages(NOW, ledger=[], engagement_snaps=[snap_at(NOW - dt.timedelta(days=2))], slas=SLAS) == []


def test_an_old_engagement_snapshot_is_stale_and_the_newest_line_wins():
    at = NOW - dt.timedelta(days=5)
    snaps = [snap_at(NOW - dt.timedelta(days=9)), snap_at(at)]          # the newest snapshot (5 days) is the last success, not the oldest
    assert stale_stages(NOW, ledger=[], engagement_snaps=snaps, slas=SLAS) == [
        StaleStage("engagement", 5.0, 3.0, iso(at), f"engagement refresh last succeeded 5.0 days ago ({iso(at)}), over the 3-day limit: {ENGAGEMENT_HINT}")]


# -------------------------------------------------------------------------------------------------------- scheduled posting

def test_a_recent_scheduled_post_is_not_stale():
    assert stale_stages(NOW, ledger=[posted_at(NOW - dt.timedelta(days=1))], engagement_snaps=[], slas=SLAS) == []


def test_an_old_scheduled_post_is_stale_with_the_exact_age_and_message():
    at = NOW - dt.timedelta(days=3)
    assert stale_stages(NOW, ledger=[posted_at(at)], engagement_snaps=[], slas=SLAS) == [
        StaleStage("post", 3.0, 2.0, iso(at), f"scheduled posting last succeeded 3.0 days ago ({iso(at)}), over the 2-day limit: {POST_HINT}")]


def test_a_paused_pipeline_does_not_report_stale_posting():
    assert stale_stages(NOW, ledger=[posted_at(NOW - dt.timedelta(days=5))], engagement_snaps=[], paused=True, slas=SLAS) == []


def test_the_same_stale_posting_is_reported_when_not_paused():
    stale = stale_stages(NOW, ledger=[posted_at(NOW - dt.timedelta(days=5))], engagement_snaps=[], paused=False, slas=SLAS)
    assert [s.stage for s in stale] == ["post"]


def test_a_recent_manual_post_does_not_count_as_a_scheduled_success():
    ledger = [posted_at(NOW - dt.timedelta(days=5)), posted_at(NOW - dt.timedelta(hours=1), draft_id="m", manual=True)]
    stale = stale_stages(NOW, ledger=ledger, engagement_snaps=[], slas=SLAS)
    assert [(s.stage, s.age_days) for s in stale] == [("post", 5.0)]


def test_a_recent_scheduled_post_clears_the_stage():
    ledger = [posted_at(NOW - dt.timedelta(days=5)), posted_at(NOW - dt.timedelta(hours=1), draft_id="s2")]
    assert stale_stages(NOW, ledger=ledger, engagement_snaps=[], slas=SLAS) == []


def test_a_post_whose_draft_is_in_the_manual_ids_does_not_count():
    ledger = [posted_at(NOW - dt.timedelta(days=5)), posted_at(NOW - dt.timedelta(hours=1), draft_id="man")]
    stale = stale_stages(NOW, ledger=ledger, engagement_snaps=[], manual_ids={"man"}, slas=SLAS)
    assert [s.stage for s in stale] == ["post"]


def test_without_the_manual_id_the_recent_post_clears_the_stage():
    ledger = [posted_at(NOW - dt.timedelta(days=5)), posted_at(NOW - dt.timedelta(hours=1), draft_id="man")]
    assert stale_stages(NOW, ledger=ledger, engagement_snaps=[], manual_ids=set(), slas=SLAS) == []


# -------------------------------------------------------------------------------------------------------- no success, ordering, bad times

def test_a_stage_with_no_recorded_success_is_not_reported():
    assert stale_stages(NOW, ledger=[], engagement_snaps=[], slas=SLAS) == []


def test_a_stage_with_an_old_recorded_success_is_reported():
    assert [s.stage for s in stale_stages(NOW, ledger=[drafted_at(NOW - dt.timedelta(days=9))], engagement_snaps=[], slas=SLAS)] == ["draft"]


def test_all_three_stale_stages_are_listed_in_stage_order():
    ledger = [drafted_at(NOW - dt.timedelta(days=9)), posted_at(NOW - dt.timedelta(days=9))]
    stale = stale_stages(NOW, ledger=ledger, engagement_snaps=[snap_at(NOW - dt.timedelta(days=9))], slas=SLAS)
    assert [s.stage for s in stale] == ["engagement", "draft", "post"]


def test_an_unparseable_timestamp_is_ignored_not_crashed():
    assert stale_stages(NOW, ledger=[{"event": "drafted", "draft_id": "x", "at": "not-a-time"}], engagement_snaps=[], slas=SLAS) == []


def test_a_good_timestamp_next_to_a_bad_one_is_used():
    ledger = [{"event": "drafted", "draft_id": "x", "at": "not-a-time"}, drafted_at(NOW - dt.timedelta(days=9))]
    assert [s.stage for s in stale_stages(NOW, ledger=ledger, engagement_snaps=[], slas=SLAS)] == ["draft"]


# -------------------------------------------------------------------------------------------------------- SLA defaults come from settings

def test_default_slas_read_the_settings_values(monkeypatch):
    monkeypatch.setattr(settings, "SOCIAL_ENGAGEMENT_STALE_DAYS", 7.0)
    monkeypatch.setattr(settings, "SOCIAL_DRAFT_STALE_DAYS", 5.0)
    monkeypatch.setattr(settings, "SOCIAL_POST_STALE_DAYS", 4.0)
    assert social_staleness.default_slas() == {"engagement": 7.0, "draft": 5.0, "post": 4.0}


def test_slas_none_stays_quiet_under_the_settings_default(monkeypatch):
    monkeypatch.setattr(settings, "SOCIAL_DRAFT_STALE_DAYS", 10.0)
    assert stale_stages(NOW, ledger=[drafted_at(NOW - dt.timedelta(days=9))], engagement_snaps=[], slas=None) == []


def test_slas_none_warns_once_over_the_settings_default(monkeypatch):
    monkeypatch.setattr(settings, "SOCIAL_DRAFT_STALE_DAYS", 2.0)
    assert [s.stage for s in stale_stages(NOW, ledger=[drafted_at(NOW - dt.timedelta(days=9))], engagement_snaps=[], slas=None)] == ["draft"]
