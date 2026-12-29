"""Staleness watchdog for the Bluesky posting pipeline: has each critical stage produced a success recently?

Twice a stage failed SILENTLY for about three weeks and nothing surfaced it: the engagement refresh lost a dropped scheduled
trigger, and a Qdrant sync crashed. The rate/volume alarms (``low_throughput``) catch a decline while posts still flow, and the
slot/queue alarms (``expected_post_missing``, ``queue_empty``) fire only on a passed slot with a draft waiting or on a drained
queue. None of them notice a stage that has simply stopped producing anything at all. This module does: for each stage it takes
the AGE of the last success and warns when that age passes the stage's SLA.

Stages and the "last success" each reads:
  engagement  the newest snapshot line in the engagement log (``social_engagement.read_snapshots``)
  draft       the newest ledger ``drafted`` event
  post        the newest ledger ``posted`` event that is NOT a manual send (the scheduled pipeline's own posts)

Qdrant freshness is the fourth such stage; it is already watched exactly this way by ``sync_marker.stale`` -> the ``qdrant_stale``
alert, so this module does not re-report it (re-reporting would duplicate that alert).

A stage with NO recorded success at all is NOT reported: a stage that has never once run is a setup matter other checks surface
(``queue_empty``, the self-check's missing session, and so on). The watchdog's job is a RUNNING stage that stopped — which is what
both real incidents were (each stage had run before it died). This also means a fresh or long-idle install raises nothing here.

The ``post`` stage is skipped while posting is paused: a deliberate pause is not a failure.

Pure: every input is passed in; the per-stage SLA defaults come from settings when the caller does not override them."""
from __future__ import annotations

import datetime as dt
from typing import Iterable, NamedTuple

from . import settings

STAGES = ("engagement", "draft", "post")

LABELS = {"engagement": "engagement refresh", "draft": "drafting", "post": "scheduled posting"}
HINTS = {
    "engagement": "the scheduled engagement refresh may have stopped (run `bio social-engagement --refresh` and check its task)",
    "draft": "no new draft has been produced (check `bio social-prep` and the themed stock)",
    "post": "no scheduled post has gone out (check the posting task and run-social.ps1)",
}


class StaleStage(NamedTuple):
    stage: str          # engagement | draft | post
    age_days: float     # how long since the last success
    sla_days: float     # the limit it passed
    last_at: str        # iso time of the last success
    message: str        # the owner-facing line (what is stale, for how long, what to do)


def default_slas() -> dict[str, float]:
    """The per-stage SLA in days, read from settings at call time (so an env override takes effect)."""
    return {"engagement": settings.SOCIAL_ENGAGEMENT_STALE_DAYS, "draft": settings.SOCIAL_DRAFT_STALE_DAYS,
            "post": settings.SOCIAL_POST_STALE_DAYS}


def _parse(text, tz) -> dt.datetime | None:
    """An iso timestamp as a tz-aware datetime, or None when it is missing or unparseable; a naive time takes `tz`."""
    try:
        t = dt.datetime.fromisoformat(str(text))
    except (ValueError, TypeError):
        return None
    return t if t.tzinfo else t.replace(tzinfo=tz)


def _newest(times: Iterable[dt.datetime | None]) -> dt.datetime | None:
    present = [t for t in times if t is not None]
    return max(present) if present else None


def _last_engagement(snaps: list[dict], tz) -> dt.datetime | None:
    return _newest(_parse(r.get("at"), tz) for r in snaps)


def _last_drafted(ledger: list[dict], tz) -> dt.datetime | None:
    return _newest(_parse(r.get("at"), tz) for r in ledger if r.get("event") == "drafted")


def _last_posted(ledger: list[dict], manual_ids: frozenset, tz) -> dt.datetime | None:
    """The newest scheduled post: a ledger ``posted`` record that is neither flagged ``manual`` nor among the manual draft ids
    (the audit's view of manual sends), the same way social_alerts counts scheduled posts."""
    return _newest(_parse(r.get("at"), tz) for r in ledger
                   if r.get("event") == "posted" and not r.get("manual") and r.get("draft_id") not in manual_ids)


def stale_stages(now: dt.datetime, *, ledger: list[dict], engagement_snaps: list[dict], manual_ids: Iterable = (),
                 paused: bool = False, slas: dict[str, float] | None = None) -> list[StaleStage]:
    """The stages whose last success is older than their SLA, in STAGES order.

    now: tz-aware current time. ledger: ledger records (dicts). engagement_snaps: engagement snapshot records (dicts with "at").
    manual_ids: draft ids the audit log marks as manual sends. paused: when True the ``post`` stage is not checked. slas: {stage:
    days} overriding default_slas(). A stage with no recorded success is omitted (see the module docstring)."""
    tz = now.tzinfo
    slas = default_slas() if slas is None else slas
    manual = frozenset(manual_ids)
    last = {"engagement": _last_engagement(engagement_snaps, tz), "draft": _last_drafted(ledger, tz),
            "post": None if paused else _last_posted(ledger, manual, tz)}
    out: list[StaleStage] = []
    for stage in STAGES:
        at = last[stage]
        if at is None:
            continue
        age = (now - at).total_seconds() / 86400
        sla = slas[stage]
        if age > sla:
            last_at = at.isoformat(timespec="seconds")
            out.append(StaleStage(stage, age, sla, last_at,
                                  f"{LABELS[stage]} last succeeded {age:.1f} days ago ({last_at}), over the {sla:g}-day limit: {HINTS[stage]}"))
    return out
