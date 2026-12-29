"""Taste for the Bluesky posts: variety, a lean toward what engages, a soft seasonal lean, and a cap on the downloaded photo cache
(rules variety, expected_likes, seasonal_boost, photo_cache_cap).

  seasonal_boost   (order, priority 40, first)  candidates photographed within +-SEASON_DAYS of today's day of the year (any year) move to the FRONT.
  expected_likes   (order, priority 45, middle)  candidates are sorted by how much engagement their kind of organism has earned, most first,
                                         but one whose CLASS is among the last N posted waits behind the classes that are not, so the engagement
                                         lean ranks within a rotation and cannot fill a bounded window from a single class.
  variety          (order, priority 60, LAST)  candidates of the same genus as any of the last N posted drafts move to the END of the list.
  photo_cache_cap  (maintenance, 80)     settings.INAT_BEST_PHOTO_DIR is kept under <value> GB: least recently used files first, never one
                                         a pending (drafted/approved) draft still names, never anything outside that directory.

rank_themes is the theme-level sibling of expected_likes, used by the drafter (not a hook): a themed order run only ever holds one theme, so
engagement cannot sort theme against theme there; rank_themes gives a weekday's competing themes a deterministic weighted rotation keyed on the
ISO week, scored by the same empirical-Bayes shrinkage over the engagement log's `theme` field, so a strong theme wins a scarce slot more weeks
while a weak one still surfaces (never starved) and the per-observation term goes on ranking inside whichever theme leads.

The three order hooks only reorder (stable, nothing is removed), so a short list is never made shorter and every candidate is still drafted in
time. But a drafting run takes only the top of the ordered list, so the order decides which candidates are drafted SOONEST: expected_likes keeps
classes rotating and variety (LAST) keeps genera rotating, and it is that rotation -- not the reorder-only property -- that stops one clade from
taking a whole week however well it engages. The taxonomy comes from the hook context when it has one, else from the cache file
settings.OBS_TAXONOMY_FILE, read tolerantly: a missing or broken file is no change."""
from __future__ import annotations

import datetime as dt
import json
import os
import statistics
from pathlib import Path
from typing import Iterable

from . import settings, social_hooks
from .social_rules import Audit

SEASON_DAYS = 15
BYTES_PER_GB = 1024 ** 3
DEFAULT_LAST_N = 3
DEFAULT_CAP_GB = 10
DEFAULT_SHRINK = 4                                    # empirical-Bayes weight: a kind's own average counts fully only after this many posts
EXPECTED_ROUND = 1                                   # expected-engagement scores are bucketed to this many decimals so near-ties keep their incoming order
ENGAGEMENT_RANKS = ("kingdom", "phylum", "class", "order", "family", "genus")   # coarse -> fine; each level pulls the estimate toward its own kind's mean


# --------------------------------------------------------------------------------------------------- taxonomy

def _load_taxonomy_file() -> dict:
    try:
        raw = json.loads(Path(settings.OBS_TAXONOMY_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return raw if isinstance(raw, dict) else {}


def _entry(taxonomy: dict, obs_id) -> dict:
    for key in (obs_id, str(obs_id)):
        e = taxonomy.get(key)
        if isinstance(e, dict):
            return e
    try:
        e = taxonomy.get(int(obs_id))
    except (TypeError, ValueError):
        return {}
    return e if isinstance(e, dict) else {}


def genus_of(entry: dict) -> str | None:
    """The genus of a taxonomy entry: its lineage's genus, else the first word of a species-or-lower name; None for a coarser taxon."""
    tx = entry.get("taxon") if isinstance(entry, dict) else None
    if not isinstance(tx, dict):
        return None
    for a in tx.get("lineage") or []:
        if isinstance(a, dict) and a.get("rank") == "genus" and a.get("name"):
            return a["name"]
    if tx.get("rank") == "genus" and tx.get("name"):
        return tx["name"]
    if tx.get("rank") in ("species", "subspecies", "variety", "form", "hybrid") and tx.get("name"):
        return str(tx["name"]).split()[0]
    return None


def _taxonomy(ctx: dict) -> dict:
    tax = ctx.get("taxonomy")
    return tax if isinstance(tax, dict) and tax else _load_taxonomy_file()


def _stable_partition(items: list, first) -> None:
    """Reorder `items` in place: those for which first(item) is true come first, both groups in their old order."""
    items[:] = [x for x in items if first(x)] + [x for x in items if not first(x)]


# --------------------------------------------------------------------------------------------------- variety

def recent_posted_obs(ledger, n: int) -> list:
    """The observation ids of the last `n` posted drafts (latest post last in ledger order)."""
    posted = [(v["seq"], v) for v in ledger.drafts().values() if v["state"] == "posted"]
    posted.sort(key=lambda p: p[0])
    out: list = []
    for _, v in posted[-n:] if n > 0 else []:
        out += list(v.get("obs_ids") or ([v["obs_id"]] if v.get("obs_id") is not None else []))
    return out


def variety(ctx: dict):
    taxonomy = _taxonomy(ctx)
    if not taxonomy:
        return None
    n = ctx["rules"].value("variety") or DEFAULT_LAST_N
    recent = {genus_of(_entry(taxonomy, o)) for o in recent_posted_obs(ctx["ledger"], n)} - {None}
    if not recent:
        return None
    _stable_partition(ctx["candidates"], lambda o: genus_of(_entry(taxonomy, o)) not in recent)
    return None


# --------------------------------------------------------------------------------------------------- seasonal boost

def day_distance(observed_on: str | None, today: dt.date) -> int | None:
    """Days between the observation's calendar day and `today`'s calendar day, ignoring years (the nearer way round the year end);
    None when the date is missing or unreadable."""
    try:
        d = dt.date.fromisoformat(str(observed_on)[:10])
    except ValueError:
        return None
    best = None
    for year in (today.year - 1, today.year, today.year + 1):
        try:
            same = d.replace(year=year)
        except ValueError:                               # 29 February in a year without one
            same = dt.date(year, 3, 1)
        gap = abs((same - today).days)
        best = gap if best is None else min(best, gap)
    return best


def seasonal_boost(ctx: dict):
    taxonomy = _taxonomy(ctx)
    if not taxonomy:
        return None
    today = ctx["today"]

    def in_season(o) -> bool:
        gap = day_distance(_entry(taxonomy, o).get("observed_on"), today)
        return gap is not None and gap <= SEASON_DAYS

    _stable_partition(ctx["candidates"], in_season)
    return None


# --------------------------------------------------------------------------------------------------- expected engagement

def _rank(entry: dict, rank: str) -> str | None:
    """The name of the observation's taxon at `rank`: a lineage ancestor at that rank, or the taxon itself when it sits at that rank. At genus,
    a species-or-lower taxon with no genus ancestor falls back to the first word of its name -- the same grouping variety's genus_of uses."""
    tx = entry.get("taxon") if isinstance(entry, dict) else None
    for node in (tx or {}).get("lineage") or []:
        if isinstance(node, dict) and node.get("rank") == rank and node.get("name"):
            return node["name"]
    if isinstance(tx, dict) and tx.get("rank") == rank and tx.get("name"):
        return tx["name"]
    if rank == "genus" and isinstance(tx, dict) and tx.get("rank") in ("species", "subspecies", "variety", "form", "hybrid") and tx.get("name"):
        return str(tx["name"]).split()[0]
    return None


def _clade(entry: dict) -> str | None:
    """The coarse coverage unit of an observation for rotation: its class, else its kingdom, else None."""
    return _rank(entry, "class") or _rank(entry, "kingdom")


def _expected_table(ledger, taxonomy: dict, k: int) -> dict | None:
    """The engagement history as {prior, groups, k}: prior is the overall mean score of every posted snapshot; groups maps (rank, name) to
    [posts, total score] for each kind of organism those posts belonged to. None when there is no engagement snapshot yet (so no reordering)."""
    from . import social_engagement as se

    snaps = se.latest_per_post(se.read_snapshots())
    if not snaps:
        return None
    lead = se.taxonomy_keys(ledger)                                  # {draft_id: lead observation id}
    groups: dict[tuple[str, str], list[int]] = {}
    for s in snaps:
        obs = lead.get(s.get("draft_id"))
        ent = _entry(taxonomy, obs) if obs is not None else {}
        sc = se.score(s)
        for rank in ENGAGEMENT_RANKS:
            name = _rank(ent, rank)
            if name:
                g = groups.setdefault((rank, name), [0, 0])
                g[0] += 1
                g[1] += sc
    return {"prior": statistics.mean(se.score(s) for s in snaps), "groups": groups, "k": max(1, int(k))}


def _expected_score(table: dict, entry: dict) -> float:
    """The expected engagement for an observation: starting from the overall average, each taxonomic level from kingdom down to genus pulls
    the estimate toward that kind's own average, shrunk by the weight k (a level with few posts barely moves it)."""
    est = float(table["prior"])
    k = table["k"]
    for rank in ENGAGEMENT_RANKS:
        name = _rank(entry, rank)
        g = table["groups"].get((rank, name)) if name else None
        if g:
            posts, total = g
            est = (total + k * est) / (posts + k)
    return est


def expected_likes(ctx: dict):
    taxonomy = _taxonomy(ctx)
    if not taxonomy:
        return None
    k = ctx["rules"].value("expected_likes") or DEFAULT_SHRINK
    table = _expected_table(ctx["ledger"], taxonomy, k)
    if table is None:
        return None                                                  # no engagement history yet: leave the order alone
    n = ctx["rules"].value("variety") or DEFAULT_LAST_N
    recent_classes = {_clade(_entry(taxonomy, o)) for o in recent_posted_obs(ctx["ledger"], n)} - {None}
    scored = {o: _expected_score(table, _entry(taxonomy, o)) for o in ctx["candidates"]}
    # a class posted in the last n drafts waits behind classes that were not (coverage rotation); engagement ranks within each group; stable,
    # so equal-score and unknown-kind candidates keep their incoming order. Nothing is removed.
    ctx["candidates"].sort(key=lambda o: (_clade(_entry(taxonomy, o)) in recent_classes, -round(scored[o], EXPECTED_ROUND)))
    return None


# --------------------------------------------------------------------------------------------------- engaging themes first
#
# The taxonomic term above ranks observations WITHIN one order run, but every themed order run holds a single theme (draft_themes calls the
# hook once per theme), so it can never sort theme against theme. A weekday that carries more themes than the drafter has slots picks between
# them by the calendar's week rotation alone, blind to the fact that (measured) texture-tuesday ~8.4 and mushroom-monday ~7.0 engage while
# beetle-tuesday ~3.0 and bee-wednesday ~2.3 do not. rank_themes is the parallel, per-theme empirical-Bayes term for that choice: it runs over
# the whole theme, not one observation, so draft_themes applies it where the theme is actually known -- when it selects the day's themes --
# and the taxonomic term goes on ranking observations inside the chosen theme.
#
# It is a weighted ROTATION, not a hard sort (owner, "sink, not vanish"): a strong theme leads more weeks, a weak one leads fewer, but every
# enabled theme still leads periodically and none is ever starved. The lead is deterministic in the ISO week number -- the same week signal
# themes_for already rotates by -- never the clock or chance.

def _theme_table(k: int, log=None) -> dict | None:
    """The engagement history BY THEME as {prior, groups, k}: prior is the overall mean score of every posted snapshot; groups maps each
    theme slug to [posts, total score]. None when there is no engagement snapshot yet (so the theme order is left alone). The theme comes
    from the snapshot line's own `theme` field, which social_engagement writes for every post ("single" for an ordinary one-photo post)."""
    from . import social_engagement as se

    snaps = se.latest_per_post(se.read_snapshots(log))
    if not snaps:
        return None
    groups: dict[str, list[int]] = {}
    for s in snaps:
        g = groups.setdefault(s.get("theme") or "single", [0, 0])
        g[0] += 1
        g[1] += se.score(s)
    return {"prior": statistics.mean(se.score(s) for s in snaps), "groups": groups, "k": max(1, int(k))}


def _theme_score(table: dict, theme_key: str) -> float:
    """The expected engagement of one theme: the overall average pulled toward the theme's own average, shrunk by the weight k so a theme
    with few posts barely moves off the prior. The same empirical-Bayes shrinkage _expected_score uses, as one term for the whole theme."""
    est = float(table["prior"])
    g = table["groups"].get(theme_key)
    if g:
        posts, total = g
        est = (total + table["k"] * est) / (posts + table["k"])
    return est


def _theme_weight(table: dict, theme_key: str) -> int:
    """A theme's integer slot weight: its empirical-Bayes engagement estimate rounded, never below 1 so no enabled theme can be starved."""
    return max(1, round(_theme_score(table, theme_key)))


def _weighted_schedule(weights: list[tuple[str, int]]) -> list[str]:
    """A deterministic, SPREAD schedule in which each key appears `weight` times, by smooth weighted round-robin (the nginx/SWRR interleave):
    across sum(weights) steps every key accrues its weight, the highest running total is emitted each step and drops by the total, so heavy
    keys recur evenly instead of clumping. Ties go to the earlier key in `weights`. Example: [("b", 3), ("t", 8)] spreads to
    t b t t t b t t t b t (t eight times, b three)."""
    total = sum(w for _, w in weights)
    current = {key: 0 for key, _ in weights}
    out: list[str] = []
    for _ in range(total):
        for key, w in weights:
            current[key] += w
        lead = max(weights, key=lambda kw: current[kw[0]])[0]        # first max in list order: a deterministic tie-break
        current[lead] -= total
        out.append(lead)
    return out


def rank_themes(day_themes: list, k: int, week: int, *, log=None) -> list:
    """`day_themes` (one weekday's enabled themes) ordered for ISO `week` as a deterministic weighted rotation: a strong theme leads more
    weeks, a weak one fewer, but every theme leads periodically and none is starved ("sink, not vanish").

    Each theme gets an integer weight max(1, round(EB engagement)) from the same empirical-Bayes shrinkage expected_likes uses on taxa, over
    the engagement log's `theme` field. _weighted_schedule spreads those weights into a cycle of length sum(weights); the lead of a week is
    schedule[week % len], and the rest of the week's order is the remaining distinct themes read cyclically from there (so per_day > 1 draws
    the next themes in that week's weighted turn). Over one full cycle a theme leads exactly `weight` weeks. The schedule is built in a
    week-independent canonical order (by theme key), so the incoming themes_for rotation never shifts it. With no engagement snapshot yet
    (table is None), or a single theme, the incoming themes_for order is returned unchanged -- exactly today's behaviour."""
    if len(day_themes) <= 1:
        return list(day_themes)
    table = _theme_table(k, log=log)
    if table is None:
        return list(day_themes)
    ordered = sorted(day_themes, key=lambda t: t.key)               # week-independent schedule input, so week % len is the only rotation
    schedule = _weighted_schedule([(t.key, _theme_weight(table, t.key)) for t in ordered])
    by_key = {t.key: t for t in day_themes}
    start = week % len(schedule)
    seen: list[str] = []
    for i in range(len(schedule)):
        key = schedule[(start + i) % len(schedule)]
        if key not in seen:
            seen.append(key)
    return [by_key[key] for key in seen]


# --------------------------------------------------------------------------------------------------- photo cache cap

def _is_link(p: Path) -> bool:
    return p.is_symlink() or os.path.isjunction(p)


def _referenced(ledger, drafts_dir: Path) -> set[Path] | None:
    """Resolved paths the pending drafts name as image sources; None when a pending draft cannot be read (then nothing may be deleted)."""
    out: set[Path] = set()
    for did, v in ledger.drafts().items():
        if v["state"] not in ("drafted", "approved"):
            continue
        try:
            doc = json.loads((Path(drafts_dir) / did / "draft.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        for img in doc.get("images") or []:
            src = img.get("source") if isinstance(img, dict) else None
            if src:
                try:
                    out.add(Path(src).resolve())
                except (OSError, ValueError):
                    pass
    return out


def _cache_files(root: Path) -> list[tuple[Path, int, float]]:
    """(path, bytes, last use) of every regular file under `root`; links, and anything resolving outside `root`, are left out."""
    rooted = root.resolve()
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        here = Path(dirpath)
        dirnames[:] = [d for d in dirnames if not _is_link(here / d)]
        for name in filenames:
            p = here / name
            if _is_link(p):
                continue
            try:
                if not p.resolve().is_relative_to(rooted):
                    continue
                st = p.stat()
            except OSError:
                continue
            out.append((p, st.st_size, max(st.st_atime, st.st_mtime)))
    return out


def evict(root: Path, cap_bytes: int, keep: Iterable[Path]) -> dict:
    """Delete least recently used files under `root` until it holds at most `cap_bytes`, never one in `keep` (resolved paths).
    Returns {"before", "after", "deleted", "freed", "kept_referenced"}; a `root` that is missing or is a link is left alone."""
    root = Path(root)
    keep = set(keep)
    result = {"before": 0, "after": 0, "deleted": 0, "freed": 0, "kept_referenced": 0}
    if not root.is_dir() or _is_link(root):
        return result
    files = _cache_files(root)
    total = sum(s for _, s, _ in files)
    result["before"] = result["after"] = total
    if total <= cap_bytes:
        return result
    for p, size, _ in sorted(files, key=lambda f: (f[2], str(f[0]))):
        if result["after"] <= cap_bytes:
            break
        if p.resolve() in keep:
            result["kept_referenced"] += 1
            continue
        try:
            p.unlink()
        except OSError:
            continue
        result["deleted"] += 1
        result["freed"] += size
        result["after"] -= size
    return result


def photo_cache_cap(ctx: dict):
    root = Path(settings.INAT_BEST_PHOTO_DIR)
    gb = ctx["rules"].value("photo_cache_cap") or DEFAULT_CAP_GB
    if not root.is_dir() or _is_link(root):
        return None
    keep = _referenced(ctx["ledger"], ctx["drafts_dir"])
    if keep is None:
        return None                                    # a pending draft whose photos are unknown: delete nothing
    res = evict(root, gb * BYTES_PER_GB, keep)
    if res["deleted"]:
        Audit().log("cache_evicted", directory=str(root), cap_gb=gb, files=res["deleted"], bytes=res["freed"], bytes_before=res["before"],
                    bytes_after=res["after"], kept_referenced=res["kept_referenced"])
    return None


def register_hooks() -> None:
    # seasonal_boost first, then expected_likes, variety LAST: a stable reorder run later wins, so a recently posted genus stays demoted
    # however well its kind engages, and the engagement lean in turn wins over the seasonal lean.
    social_hooks.register("seasonal_boost", "order", seasonal_boost, rule="seasonal_boost", priority=40)
    social_hooks.register("expected_likes", "order", expected_likes, rule="expected_likes", priority=45)
    social_hooks.register("variety", "order", variety, rule="variety", priority=60)
    social_hooks.register("photo_cache_cap", "maintenance", photo_cache_cap, rule="photo_cache_cap", priority=80)
