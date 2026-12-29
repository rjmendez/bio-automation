"""social_taste: variety, seasonal boost and the photo cache cap, each through the hook framework with the real ledger and audit log."""
from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path

import pytest
from test_social import NOW, rules_with

from bio_automation import settings, social_hooks, social_taste
from bio_automation.social import Ledger
from bio_automation.social_rules import Audit

TODAY = dt.date(2026, 10, 23)


def entry(genus=None, observed_on=None, species=None):
    tx = {"name": species or genus, "rank": "species" if species else "genus", "lineage": []}
    if genus:
        tx["lineage"] = [{"rank": "genus", "name": genus}]
    return {"taxon": tx, "observed_on": observed_on}


def write_taxonomy(entries: dict):
    path = Path(settings.OBS_TAXONOMY_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({str(k): v for k, v in entries.items()}), encoding="utf-8")


def posted(ledger, draft_id, obs_ids):
    ledger.append("drafted", draft_id, obs_ids=obs_ids, obs_id=obs_ids[0], now=NOW)
    ledger.append("posted", draft_id, now=NOW)


def entry_full(kingdom=None, klass=None, genus=None, species=None, observed_on=None):
    """A taxonomy entry with as many lineage ranks as are given (kingdom/class/genus) and a taxon at its finest named rank."""
    lineage = [{"rank": r, "name": n} for r, n in (("kingdom", kingdom), ("class", klass), ("genus", genus)) if n]
    rank = "species" if species else "genus" if genus else "class" if klass else "kingdom"
    return {"taxon": {"name": species or genus or klass or kingdom, "rank": rank, "lineage": lineage}, "observed_on": observed_on}


def snap(draft_id, likes=0, reposts=0, replies=0, quotes=0, theme=None):
    """Append one engagement snapshot line for a posted draft to settings.SOCIAL_ENGAGEMENT_LOG (the real format social_engagement writes).
    `theme` is written only when given, so a snapshot with no theme exercises the "single" default the reader applies."""
    path = Path(settings.SOCIAL_ENGAGEMENT_LOG)
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {"uri": f"at://{draft_id}", "at": NOW.isoformat(timespec="seconds"), "draft_id": draft_id,
           "likeCount": likes, "repostCount": reposts, "replyCount": replies, "quoteCount": quotes}
    if theme is not None:
        rec["theme"] = theme
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")


def order(tmp_path, candidates, *, rules=None, ledger=None, kind="single", taxonomy=None, today=TODAY):
    social_taste.register_hooks()
    ctx = {"candidates": candidates, "kind": kind, "taxonomy": taxonomy, "ledger": ledger or Ledger(tmp_path / "l.jsonl"), "today": today,
           "rules": rules or rules_with()}
    social_hooks.run("order", ctx, rules=ctx["rules"], audit=Audit())
    return ctx["candidates"]


class TestVariety:
    def test_candidates_of_a_recent_genus_go_to_the_end_in_their_old_order(self, tmp_path):
        write_taxonomy({1: entry("Amanita"), 2: entry("Boletus"), 3: entry("Amanita"), 4: entry("Russula"), 9: entry("Amanita")})
        ledger = Ledger(tmp_path / "l.jsonl")
        posted(ledger, "d9", [9])
        assert order(tmp_path, [1, 2, 3, 4], ledger=ledger) == [2, 4, 1, 3]

    def test_positive_twin_without_a_recent_post_of_the_genus_the_order_is_unchanged(self, tmp_path):
        write_taxonomy({1: entry("Amanita"), 2: entry("Boletus"), 3: entry("Amanita"), 4: entry("Russula"), 9: entry("Cortinarius")})
        ledger = Ledger(tmp_path / "l.jsonl")
        posted(ledger, "d9", [9])
        assert order(tmp_path, [1, 2, 3, 4], ledger=ledger) == [1, 2, 3, 4]

    def test_only_the_last_n_posted_drafts_count(self, tmp_path):
        write_taxonomy({1: entry("Amanita"), 2: entry("Boletus"), 5: entry("Amanita"), 6: entry("Russula"), 7: entry("Cortinarius")})
        ledger = Ledger(tmp_path / "l.jsonl")
        for did, o in (("d5", 5), ("d6", 6), ("d7", 7)):
            posted(ledger, did, [o])
        assert order(tmp_path, [1, 2], ledger=ledger, rules=rules_with(variety=2)) == [1, 2]       # Amanita was 3 posts ago
        assert order(tmp_path, [1, 2], ledger=ledger, rules=rules_with(variety=3)) == [2, 1]       # within the last 3

    def test_every_observation_of_a_themed_post_counts_and_a_theme_list_is_reordered_too(self, tmp_path):
        write_taxonomy({1: entry("Amanita"), 2: entry("Boletus"), 3: entry("Russula"), 8: entry("Boletus"), 9: entry("Cortinarius")})
        ledger = Ledger(tmp_path / "l.jsonl")
        posted(ledger, "2026-10-19-mushroom-monday", [8, 9])
        assert order(tmp_path, [1, 2, 3], ledger=ledger, kind="theme:mushroom-monday") == [1, 3, 2]

    def test_unposted_drafts_do_not_count(self, tmp_path):
        write_taxonomy({1: entry("Amanita"), 2: entry("Boletus"), 9: entry("Amanita")})
        ledger = Ledger(tmp_path / "l.jsonl")
        ledger.append("drafted", "d9", obs_ids=[9], obs_id=9, now=NOW)
        assert order(tmp_path, [1, 2], ledger=ledger) == [1, 2]

    def test_a_missing_taxonomy_file_changes_nothing(self, tmp_path):
        ledger = Ledger(tmp_path / "l.jsonl")
        posted(ledger, "d9", [9])
        assert not Path(settings.OBS_TAXONOMY_FILE).exists()
        assert order(tmp_path, [3, 1, 2], ledger=ledger) == [3, 1, 2]
        assert Audit().records() == []                                                               # silent: nothing audited

    def test_an_empty_or_broken_taxonomy_changes_nothing(self, tmp_path):
        ledger = Ledger(tmp_path / "l.jsonl")
        posted(ledger, "d9", [9])
        write_taxonomy({})
        assert order(tmp_path, [3, 1, 2], ledger=ledger) == [3, 1, 2]
        Path(settings.OBS_TAXONOMY_FILE).write_text("{not json", encoding="utf-8")
        assert order(tmp_path, [3, 1, 2], ledger=ledger) == [3, 1, 2]

    def test_candidates_without_a_known_genus_keep_their_place_at_the_front(self, tmp_path):
        write_taxonomy({1: entry("Amanita"), 9: entry("Amanita")})
        ledger = Ledger(tmp_path / "l.jsonl")
        posted(ledger, "d9", [9])
        assert order(tmp_path, [1, 2, 3], ledger=ledger) == [2, 3, 1]                                 # 2 and 3 are not in the taxonomy

    def test_a_species_without_lineage_falls_back_to_the_first_word_of_its_name(self, tmp_path):
        write_taxonomy({1: entry(species="Amanita muscaria"), 2: entry("Boletus"), 9: entry(species="Amanita phalloides")})
        ledger = Ledger(tmp_path / "l.jsonl")
        posted(ledger, "d9", [9])
        assert order(tmp_path, [1, 2], ledger=ledger) == [2, 1]

    def test_the_context_taxonomy_is_used_when_the_hook_is_given_one(self, tmp_path):
        ledger = Ledger(tmp_path / "l.jsonl")
        posted(ledger, "d9", [9])
        tax = {1: entry("Amanita"), 2: entry("Boletus"), 9: entry("Amanita")}
        assert order(tmp_path, [1, 2], ledger=ledger, taxonomy=tax) == [2, 1]

    def test_switched_off_the_rule_leaves_the_order_alone(self, tmp_path):
        write_taxonomy({1: entry("Amanita"), 2: entry("Boletus"), 9: entry("Amanita")})
        ledger = Ledger(tmp_path / "l.jsonl")
        posted(ledger, "d9", [9])
        assert order(tmp_path, [1, 2], ledger=ledger, rules=rules_with(variety=False)) == [1, 2]

    def test_nothing_is_removed(self, tmp_path):
        write_taxonomy({1: entry("Amanita"), 2: entry("Amanita"), 9: entry("Amanita")})
        ledger = Ledger(tmp_path / "l.jsonl")
        posted(ledger, "d9", [9])
        assert order(tmp_path, [1, 2], ledger=ledger) == [1, 2]


class TestSeasonalBoost:
    ON = {"seasonal_boost": True, "variety": False}

    def boosted(self, tmp_path, dates, today=TODAY):
        write_taxonomy({o: entry("G", d) for o, d in dates.items()})
        return order(tmp_path, list(dates), rules=rules_with(**self.ON), today=today)

    def test_the_rule_is_off_by_default(self, tmp_path):
        write_taxonomy({1: entry("G", "2020-04-01"), 2: entry("G", "2020-10-23")})
        assert order(tmp_path, [1, 2], rules=rules_with(variety=False)) == [1, 2]

    def test_in_season_observations_of_any_year_go_to_the_front_in_their_old_order(self, tmp_path):
        assert self.boosted(tmp_path, {1: "2020-04-01", 2: "2019-10-20", 3: "2022-01-01", 4: "2023-10-30"}) == [2, 4, 1, 3]

    def test_fifteen_days_either_side_is_in_and_sixteen_is_out(self, tmp_path):
        got = self.boosted(tmp_path, {1: "2021-09-01", 2: "2021-10-08", 3: "2021-11-07", 4: "2021-11-08", 5: "2021-10-07"})
        assert got == [2, 3, 1, 4, 5]                      # 10-08 is 15 days before, 11-07 15 after; 10-07 and 11-08 are 16

    def test_the_season_wraps_around_the_year_end(self, tmp_path):
        today = dt.date(2027, 1, 5)
        got = self.boosted(tmp_path, {1: "2020-07-01", 2: "2020-12-22", 3: "2020-12-20", 4: "2019-01-19"}, today=today)
        assert got == [2, 4, 1, 3]                         # 12-22 is 14 days before 01-05; 12-20 is 16; 01-19 is 14 after

    def test_missing_or_unreadable_dates_stay_behind(self, tmp_path):
        write_taxonomy({1: entry("G", None), 2: entry("G", "garbage"), 3: entry("G", "2020-10-23")})
        assert order(tmp_path, [1, 2, 3, 4], rules=rules_with(**self.ON)) == [3, 1, 2, 4]

    def test_a_29_february_observation_is_read_without_error(self, tmp_path):
        assert self.boosted(tmp_path, {1: "2020-10-01", 2: "2020-02-29"}, today=dt.date(2027, 3, 5)) == [2, 1]

    def test_a_missing_or_empty_taxonomy_changes_nothing(self, tmp_path):
        assert order(tmp_path, [3, 1, 2], rules=rules_with(**self.ON)) == [3, 1, 2]
        write_taxonomy({})
        assert order(tmp_path, [3, 1, 2], rules=rules_with(**self.ON)) == [3, 1, 2]

    def test_variety_runs_last_so_a_recently_posted_genus_stays_demoted_even_in_season(self, tmp_path):
        write_taxonomy({1: entry("Amanita", "2020-10-23"), 2: entry("Boletus", "2020-04-01"), 9: entry("Amanita", "2020-04-01")})
        ledger = Ledger(tmp_path / "l.jsonl")
        posted(ledger, "d9", [9])
        assert order(tmp_path, [2, 1], ledger=ledger, rules=rules_with(seasonal_boost=True)) == [2, 1]
        assert [h.name for h in social_hooks.hooks("order")] == ["seasonal_boost", "expected_likes", "variety"]

    def test_positive_twin_seasonal_still_leads_among_genera_variety_does_not_demote(self, tmp_path):
        write_taxonomy({1: entry("Russula", "2020-10-23"), 2: entry("Boletus", "2020-04-01"), 9: entry("Amanita", "2020-04-01")})
        ledger = Ledger(tmp_path / "l.jsonl")
        posted(ledger, "d9", [9])
        assert order(tmp_path, [2, 1], ledger=ledger, rules=rules_with(seasonal_boost=True)) == [1, 2]


class TestExpectedLikes:
    """The order of the queue leans toward the kinds of organism that have earned the most engagement, shrunk toward the overall average,
    and still yields to variety so coverage is kept. variety is switched off in the isolation tests so only this hook runs."""

    def history(self, tmp_path, snaps):
        """A ledger of posted drafts and their engagement snapshots: snaps = {draft_id: (lead_obs_id, score)}."""
        ledger = Ledger(tmp_path / "l.jsonl")
        for did, (obs, sc) in snaps.items():
            posted(ledger, did, [obs])
            snap(did, likes=sc)
        return ledger

    def test_a_candidate_of_a_more_engaging_clade_is_drafted_first(self, tmp_path):
        write_taxonomy({100: entry_full("Fungi", "Agaricomycetes", "Amanita"), 101: entry_full("Fungi", "Agaricomycetes", "Boletus"),
                        200: entry_full("Plantae", "Magnoliopsida", "Taraxacum"),
                        1: entry_full("Fungi", "Agaricomycetes", "Russula"), 2: entry_full("Plantae", "Magnoliopsida", "Bellis")})
        ledger = self.history(tmp_path, {"d100": (100, 10), "d101": (101, 10), "d200": (200, 0)})
        assert order(tmp_path, [2, 1], ledger=ledger, rules=rules_with(variety=False)) == [1, 2]

    def test_positive_twin_when_the_plant_clade_engages_more_it_leads_instead(self, tmp_path):
        write_taxonomy({100: entry_full("Fungi", "Agaricomycetes", "Amanita"), 101: entry_full("Fungi", "Agaricomycetes", "Boletus"),
                        200: entry_full("Plantae", "Magnoliopsida", "Taraxacum"),
                        1: entry_full("Fungi", "Agaricomycetes", "Russula"), 2: entry_full("Plantae", "Magnoliopsida", "Bellis")})
        ledger = self.history(tmp_path, {"d100": (100, 0), "d101": (101, 0), "d200": (200, 10)})
        assert order(tmp_path, [1, 2], ledger=ledger, rules=rules_with(variety=False)) == [2, 1]

    def test_without_any_engagement_history_the_order_is_unchanged(self, tmp_path):
        write_taxonomy({1: entry_full("Fungi", "Agaricomycetes", "Amanita"), 2: entry_full("Plantae", "Magnoliopsida", "Taraxacum")})
        assert not Path(settings.SOCIAL_ENGAGEMENT_LOG).exists()
        assert order(tmp_path, [2, 1], rules=rules_with(variety=False)) == [2, 1]

    def test_switched_off_the_order_is_unchanged_even_with_history(self, tmp_path):
        write_taxonomy({100: entry_full("Fungi", "Agaricomycetes", "Amanita"), 200: entry_full("Plantae", "Magnoliopsida", "Taraxacum"),
                        1: entry_full("Fungi", "Agaricomycetes", "Russula"), 2: entry_full("Plantae", "Magnoliopsida", "Bellis")})
        ledger = self.history(tmp_path, {"d100": (100, 10), "d200": (200, 0)})
        assert order(tmp_path, [2, 1], ledger=ledger, rules=rules_with(variety=False, expected_likes=False)) == [2, 1]

    def test_an_empty_or_broken_taxonomy_changes_nothing_even_with_history(self, tmp_path):
        ledger = self.history(tmp_path, {"d100": (100, 10), "d200": (200, 0)})
        write_taxonomy({})
        assert order(tmp_path, [2, 1], ledger=ledger, rules=rules_with(variety=False)) == [2, 1]
        Path(settings.OBS_TAXONOMY_FILE).write_text("{not json", encoding="utf-8")
        assert order(tmp_path, [2, 1], ledger=ledger, rules=rules_with(variety=False)) == [2, 1]

    def test_variety_still_demotes_a_just_posted_genus_even_when_its_kind_engages_most(self, tmp_path):
        write_taxonomy({100: entry_full("Fungi", "Agaricomycetes", "Amanita"), 200: entry_full("Plantae", "Magnoliopsida", "Taraxacum"),
                        1: entry_full("Fungi", "Agaricomycetes", "Amanita"), 2: entry_full("Plantae", "Magnoliopsida", "Bellis")})
        ledger = self.history(tmp_path, {"d100": (100, 10), "d200": (200, 0)})
        assert order(tmp_path, [1, 2], ledger=ledger) == [2, 1]          # expected_likes puts Amanita first, variety (default on) demotes it
        assert [h.name for h in social_hooks.hooks("order")] == ["seasonal_boost", "expected_likes", "variety"]

    def test_positive_twin_a_fresh_high_engaging_genus_keeps_the_lead(self, tmp_path):
        write_taxonomy({100: entry_full("Fungi", "Agaricomycetes", "Amanita"), 200: entry_full("Plantae", "Magnoliopsida", "Taraxacum"),
                        1: entry_full("Fungi", "Agaricomycetes", "Russula"), 2: entry_full("Plantae", "Magnoliopsida", "Bellis")})
        ledger = self.history(tmp_path, {"d100": (100, 10), "d200": (200, 0)})
        assert order(tmp_path, [2, 1], ledger=ledger) == [1, 2]          # Russula is fungi (high) and not just posted, so variety leaves it in front

    def test_a_fresh_class_leads_a_recently_posted_class_even_when_the_recent_class_engages_more(self, tmp_path):
        # only fungi have been posted and they engage well; a plant candidate of a class NOT posted recently still leads, so a single clade
        # cannot take the whole window however well it engages (the reviewer's weekly-collapse counterexample, now guarded)
        write_taxonomy({100: entry_full("Fungi", "Agaricomycetes", "Amanita"), 101: entry_full("Fungi", "Agaricomycetes", "Boletus"),
                        1: entry_full("Fungi", "Agaricomycetes", "Russula"), 2: entry_full("Plantae", "Magnoliopsida", "Bellis")})
        ledger = self.history(tmp_path, {"d100": (100, 10), "d101": (101, 10)})
        assert order(tmp_path, [1, 2], ledger=ledger, rules=rules_with(variety=False)) == [2, 1]

    def test_positive_twin_when_both_classes_were_posted_recently_engagement_decides(self, tmp_path):
        write_taxonomy({100: entry_full("Fungi", "Agaricomycetes", "Amanita"), 200: entry_full("Plantae", "Magnoliopsida", "Taraxacum"),
                        1: entry_full("Fungi", "Agaricomycetes", "Russula"), 2: entry_full("Plantae", "Magnoliopsida", "Bellis")})
        ledger = self.history(tmp_path, {"d100": (100, 10), "d200": (200, 0)})      # both classes are among the recent posts, so neither waits
        assert order(tmp_path, [2, 1], ledger=ledger, rules=rules_with(variety=False)) == [1, 2]

    def test_rank_falls_back_to_the_first_word_of_a_species_name_at_genus(self):
        sp = {"taxon": {"rank": "species", "name": "Amanita muscaria", "lineage": []}}
        assert social_taste._rank(sp, "genus") == "Amanita"
        assert social_taste._rank({"taxon": {"rank": "genus", "name": "Boletus", "lineage": []}}, "genus") == "Boletus"

    def test_rank_does_not_invent_a_genus_for_a_coarse_taxon(self):
        fam = {"taxon": {"rank": "family", "name": "Amanitaceae", "lineage": []}}
        assert social_taste._rank(fam, "genus") is None
        assert social_taste._rank({"taxon": {"rank": "species", "name": "Amanita muscaria", "lineage": []}}, "class") is None

    def test_the_shrinkage_weight_pulls_a_thin_estimate_toward_the_overall_average(self, tmp_path):
        ledger = Ledger(tmp_path / "l.jsonl")
        posted(ledger, "da", [10])
        posted(ledger, "db", [20])
        snap("da", likes=12)
        snap("db", likes=0)                                              # prior = mean(12, 0) = 6.0
        tax = {10: entry_full(genus="Aaa"), 20: entry_full(genus="Bbb")}
        aaa = entry_full(genus="Aaa")                                    # one post of genus Aaa scored 12
        t1 = social_taste._expected_table(ledger, tax, 1)
        t9 = social_taste._expected_table(ledger, tax, 9)
        assert t1["prior"] == 6.0 and t9["prior"] == 6.0
        assert social_taste._expected_score(t1, aaa) == pytest.approx((12 + 1 * 6.0) / (1 + 1))     # 9.0
        assert social_taste._expected_score(t9, aaa) == pytest.approx((12 + 9 * 6.0) / (1 + 9))     # 6.6

    def test_reposts_replies_and_quotes_count_toward_engagement_not_only_likes(self, tmp_path):
        ledger = Ledger(tmp_path / "l.jsonl")
        posted(ledger, "da", [10])
        snap("da", likes=1, reposts=2, replies=3, quotes=4)
        t = social_taste._expected_table(ledger, {10: entry_full(genus="Aaa")}, 4)
        assert t["prior"] == 10.0                                        # 1 + 2 + 3 + 4, not just the 1 like

    def test_no_engagement_snapshot_yields_no_table(self, tmp_path):
        assert social_taste._expected_table(Ledger(tmp_path / "l.jsonl"), {1: entry_full(genus="Aaa")}, 4) is None

    def test_nothing_is_removed(self, tmp_path):
        write_taxonomy({100: entry_full("Fungi", "Agaricomycetes", "Amanita"),
                        1: entry_full("Fungi", "Agaricomycetes", "Russula"), 2: entry_full("Plantae", "Magnoliopsida", "Bellis")})
        ledger = self.history(tmp_path, {"d100": (100, 10)})
        got = order(tmp_path, [1, 2], ledger=ledger, rules=rules_with(variety=False))
        assert sorted(got) == [1, 2] and len(got) == 2


class TestRankThemes:
    """rank_themes: a weekday's competing themes as a deterministic weighted rotation keyed on the ISO week -- the SAME empirical-Bayes
    shrinkage expected_likes applies to taxa, one weight per theme -- so a strong theme leads more weeks, a weak one still surfaces and none
    is starved ("sink, not vanish"); a no-op (pure themes_for order) without history."""

    def themes(self, *keys):
        from bio_automation.themes import Theme
        return [Theme(k, k.title(), 1, (), "", {"order": ["X"]}, {}) for k in keys]

    def strong_texture(self):
        """Engagement history making texture weight 8, beetle weight 3 (k=1): prior 6.4, texture EB 7.68, beetle EB 3.2."""
        for i in range(4):
            snap(f"tx{i}", likes=8, theme="texture-tuesday")
        snap("bt", likes=0, theme="beetle-tuesday")

    def test_the_smooth_weighted_schedule_spreads_the_weights_without_clumping(self):
        # the owner's worked example: beetle 3, texture 8 over an 11-week cycle; texture recurs evenly, beetle lands at 1, 5, 9.
        assert social_taste._weighted_schedule([("beetle", 3), ("texture", 8)]) == [
            "texture", "beetle", "texture", "texture", "texture", "beetle", "texture", "texture", "texture", "beetle", "texture"]

    def test_the_strong_theme_leads_most_weeks_and_the_weak_one_still_surfaces(self, tmp_path):
        self.strong_texture()
        t = social_taste._theme_table(1)
        assert social_taste._theme_weight(t, "texture-tuesday") == 8 and social_taste._theme_weight(t, "beetle-tuesday") == 3
        ts = self.themes("beetle-tuesday", "texture-tuesday")
        leads = [social_taste.rank_themes(ts, 1, w)[0].key for w in range(11)]
        assert leads == ["texture-tuesday", "beetle-tuesday", "texture-tuesday", "texture-tuesday", "texture-tuesday",
                         "beetle-tuesday", "texture-tuesday", "texture-tuesday", "texture-tuesday", "beetle-tuesday", "texture-tuesday"]
        assert leads.count("texture-tuesday") == 8 and leads.count("beetle-tuesday") == 3        # strong leads the majority, 8 of 11
        assert [w for w in range(11) if leads[w] == "beetle-tuesday"] == [1, 5, 9]               # the weak theme leads on these exact weeks
        assert social_taste.rank_themes(ts, 1, 11)[0].key == leads[0]                            # week 11 wraps to week 0

    def test_positive_twin_when_beetle_engages_more_it_leads_the_majority_and_texture_surfaces(self, tmp_path):
        for i in range(4):
            snap(f"bt{i}", likes=8, theme="beetle-tuesday")
        snap("tx", likes=0, theme="texture-tuesday")                     # mirror image: beetle weight 8, texture weight 3
        t = social_taste._theme_table(1)
        assert social_taste._theme_weight(t, "beetle-tuesday") == 8 and social_taste._theme_weight(t, "texture-tuesday") == 3
        ts = self.themes("beetle-tuesday", "texture-tuesday")
        leads = [social_taste.rank_themes(ts, 1, w)[0].key for w in range(11)]
        assert leads.count("beetle-tuesday") == 8 and leads.count("texture-tuesday") == 3
        assert [w for w in range(11) if leads[w] == "texture-tuesday"] == [1, 5, 9]

    def test_the_full_week_order_lists_every_theme_lead_first_for_per_day_above_one(self, tmp_path):
        self.strong_texture()
        ts = self.themes("beetle-tuesday", "texture-tuesday")
        assert [t.key for t in social_taste.rank_themes(ts, 1, 0)] == ["texture-tuesday", "beetle-tuesday"]   # week 0: texture leads, beetle is next
        assert [t.key for t in social_taste.rank_themes(ts, 1, 1)] == ["beetle-tuesday", "texture-tuesday"]   # week 1: beetle leads, texture is next

    def test_a_theme_that_rounds_to_zero_engagement_still_gets_weight_one_never_starved(self, tmp_path):
        snap("tx", likes=1, theme="texture-tuesday")
        for i in range(9):
            snap(f"d{i}", likes=0, theme="dead-theme")                   # prior 0.1; dead EB 0.01 rounds to 0
        t = social_taste._theme_table(1)
        assert round(social_taste._theme_score(t, "dead-theme")) == 0    # the raw rounded estimate is zero ...
        assert social_taste._theme_weight(t, "dead-theme") == 1          # ... but the floor keeps it in the rotation, so it can never vanish
        leads = [social_taste.rank_themes(self.themes("dead-theme", "texture-tuesday"), 1, w)[0].key for w in range(11)]
        assert "dead-theme" in leads                                     # and it does lead at least one week of the cycle

    def test_the_shrinkage_weight_pulls_a_thin_theme_estimate_toward_the_overall_average(self, tmp_path):
        snap("a", likes=12, theme="texture-tuesday")
        snap("b", likes=0, theme="single")                              # prior = mean(12, 0) = 6.0
        t1 = social_taste._theme_table(1)
        t9 = social_taste._theme_table(9)
        assert t1["prior"] == 6.0 and t9["prior"] == 6.0
        assert t1["groups"]["texture-tuesday"] == [1, 12] and t1["groups"]["single"] == [1, 0]
        assert social_taste._theme_score(t1, "texture-tuesday") == pytest.approx((12 + 1 * 6.0) / (1 + 1))     # 9.0
        assert social_taste._theme_score(t9, "texture-tuesday") == pytest.approx((12 + 9 * 6.0) / (1 + 9))     # 6.6

    def test_a_theme_with_no_posts_gets_exactly_the_overall_average(self, tmp_path):
        snap("a", likes=12, theme="texture-tuesday")
        snap("b", likes=0, theme="texture-tuesday")                     # prior = 6.0
        t = social_taste._theme_table(4)
        assert social_taste._theme_score(t, "jumping-spider-friday") == pytest.approx(6.0)     # never posted: the prior, unmoved

    def test_reposts_replies_and_quotes_count_toward_a_theme_not_only_likes(self, tmp_path):
        snap("a", likes=1, reposts=2, replies=3, quotes=4, theme="texture-tuesday")
        t = social_taste._theme_table(4)
        assert t["groups"]["texture-tuesday"] == [1, 10] and t["prior"] == 10.0                 # 1 + 2 + 3 + 4

    def test_a_snapshot_without_a_theme_counts_as_single(self, tmp_path):
        snap("a", likes=5)                                              # no theme field written
        assert social_taste._theme_table(4)["groups"] == {"single": [1, 5]}

    def test_positive_twin_a_snapshot_with_a_theme_counts_under_that_theme(self, tmp_path):
        snap("a", likes=5, theme="mushroom-monday")
        assert social_taste._theme_table(4)["groups"] == {"mushroom-monday": [1, 5]}

    def test_no_engagement_snapshot_yields_no_table_and_leaves_the_week_rotation_alone(self, tmp_path):
        assert not Path(settings.SOCIAL_ENGAGEMENT_LOG).exists()
        assert social_taste._theme_table(4) is None
        ts = self.themes("beetle-tuesday", "texture-tuesday")
        for w in (0, 1, 7, 44):
            assert [t.key for t in social_taste.rank_themes(ts, 4, w)] == ["beetle-tuesday", "texture-tuesday"]   # themes_for order, every week, unchanged

    def test_every_enabled_theme_appears_no_matter_how_weak(self, tmp_path):
        self.strong_texture()
        snap("mo", likes=0, theme="moth-monday")
        got = social_taste.rank_themes(self.themes("beetle-tuesday", "texture-tuesday", "moth-monday"), 1, 3)
        assert sorted(t.key for t in got) == ["beetle-tuesday", "moth-monday", "texture-tuesday"]    # all three present; none starved


class Cache:
    """A photo cache directory with files of known size and age, and a ledger of pending drafts naming some of them."""

    def __init__(self, tmp_path, monkeypatch, cap_bytes):
        self.tmp, self.drafts = tmp_path, tmp_path / "drafts"
        self.dir = tmp_path / "inat_best"
        self.dir.mkdir()
        monkeypatch.setattr(settings, "INAT_BEST_PHOTO_DIR", self.dir)
        monkeypatch.setattr(social_taste, "BYTES_PER_GB", cap_bytes)           # the cap is 1 "GB" = cap_bytes
        self.ledger = Ledger(tmp_path / "l.jsonl")

    def photo(self, name, size, age_days):
        p = self.dir / name
        p.write_bytes(b"x" * size)
        t = NOW.timestamp() - age_days * 86400
        os.utime(p, (t, t))
        return p

    def pending(self, draft_id, sources, state="drafted"):
        d = self.drafts / draft_id
        d.mkdir(parents=True)
        (d / "draft.json").write_text(json.dumps({"images": [{"file": "1.jpg", "source": str(s)} for s in sources]}), encoding="utf-8")
        self.ledger.append("drafted", draft_id, obs_id=1, now=NOW)
        if state != "drafted":
            self.ledger.append(state, draft_id, now=NOW)

    def run(self, gb=1):
        social_taste.register_hooks()
        rules = rules_with(photo_cache_cap=gb)
        social_hooks.run("maintenance", {"drafts_dir": self.drafts, "ledger": self.ledger, "rules": rules, "today": TODAY}, rules=rules, audit=Audit())

    def left(self):
        return sorted(p.name for p in self.dir.iterdir())


@pytest.fixture
def cache(tmp_path, monkeypatch):
    return Cache(tmp_path, monkeypatch, 100)


class TestPhotoCacheCap:
    def test_the_least_recently_used_files_go_first_until_the_cache_is_under_the_cap(self, cache):
        cache.photo("new.jpg", 40, 1)
        cache.photo("old.jpg", 40, 30)
        cache.photo("mid.jpg", 40, 10)
        cache.run()                                              # 120 bytes, cap 100: the oldest alone brings it to 80
        assert cache.left() == ["mid.jpg", "new.jpg"]
        rec = [r for r in Audit().records() if r["event"] == "cache_evicted"]
        assert [(r["files"], r["bytes"], r["bytes_before"], r["bytes_after"], r["cap_gb"]) for r in rec] == [(1, 40, 120, 80, 1)]

    def test_deletion_keeps_going_until_under_the_cap(self, cache):
        for name, age in (("a.jpg", 40), ("b.jpg", 30), ("c.jpg", 20), ("d.jpg", 10)):
            cache.photo(name, 60, age)
        cache.run()                                              # 240 -> two oldest go (120 > 100 still: three go)
        assert cache.left() == ["d.jpg"]
        assert [(r["files"], r["bytes"]) for r in Audit().records() if r["event"] == "cache_evicted"] == [(3, 180)]

    def test_under_the_cap_nothing_is_deleted_or_audited(self, cache):
        cache.photo("a.jpg", 50, 5)
        cache.photo("b.jpg", 50, 50)                             # exactly 100 bytes = the cap
        cache.run()
        assert cache.left() == ["a.jpg", "b.jpg"]
        assert Audit().records() == []

    def test_one_byte_over_the_cap_deletes_the_oldest(self, cache):
        cache.photo("a.jpg", 50, 5)
        cache.photo("b.jpg", 51, 50)
        cache.run()
        assert cache.left() == ["a.jpg"]

    def test_a_file_a_pending_draft_names_is_never_deleted_even_when_it_is_the_oldest(self, cache):
        keep = cache.photo("old.jpg", 40, 90)
        cache.photo("mid.jpg", 40, 20)
        cache.photo("new.jpg", 40, 1)
        cache.pending("2026-10-obs1", [keep])
        cache.run()
        assert cache.left() == ["new.jpg", "old.jpg"]
        assert [r["kept_referenced"] for r in Audit().records() if r["event"] == "cache_evicted"] == [1]

    def test_approved_drafts_protect_their_files_and_posted_ones_do_not(self, cache):
        a = cache.photo("a.jpg", 40, 90)
        b = cache.photo("b.jpg", 40, 80)
        cache.photo("c.jpg", 40, 1)
        cache.pending("2026-10-obs1", [a], state="approved")
        cache.pending("2026-10-obs2", [b], state="posted")
        cache.run()
        assert cache.left() == ["a.jpg", "c.jpg"]

    def test_a_pending_draft_that_cannot_be_read_stops_all_deletion(self, cache):
        cache.photo("a.jpg", 80, 90)
        cache.photo("b.jpg", 80, 1)
        cache.ledger.append("drafted", "2026-10-obs3", obs_id=3, now=NOW)         # no draft.json on disk
        cache.run()
        assert cache.left() == ["a.jpg", "b.jpg"]

    def test_a_referencing_path_spelled_differently_still_protects_the_file(self, cache):
        cache.photo("old.jpg", 70, 90)
        cache.photo("mid.jpg", 30, 20)
        cache.photo("new.jpg", 20, 1)
        cache.pending("2026-10-obs1", [cache.dir / ".." / "inat_best" / "old.jpg"])
        cache.run()
        assert cache.left() == ["new.jpg", "old.jpg"]

    def test_a_missing_directory_is_a_no_op(self, cache, monkeypatch):
        monkeypatch.setattr(settings, "INAT_BEST_PHOTO_DIR", cache.tmp / "nope")
        cache.run()
        assert Audit().records() == []

    def test_the_rule_off_deletes_nothing(self, cache):
        cache.photo("a.jpg", 80, 90)
        cache.photo("b.jpg", 80, 1)
        social_taste.register_hooks()
        rules = rules_with(photo_cache_cap=False)
        social_hooks.run("maintenance", {"drafts_dir": cache.drafts, "ledger": cache.ledger, "rules": rules, "today": TODAY}, rules=rules, audit=Audit())
        assert cache.left() == ["a.jpg", "b.jpg"]

    def test_the_cap_is_in_gigabytes(self, tmp_path, monkeypatch):
        c = Cache(tmp_path, monkeypatch, 100)
        monkeypatch.setattr(social_taste, "BYTES_PER_GB", 100)
        c.photo("a.jpg", 150, 90)
        c.photo("b.jpg", 40, 1)
        c.run(gb=2)                                              # 190 bytes, cap 2 x 100 = 200
        assert c.left() == ["a.jpg", "b.jpg"]
        c.run(gb=1)                                              # cap 100
        assert c.left() == ["b.jpg"]


class TestPathSafety:
    def test_a_symlink_inside_the_cache_is_neither_followed_nor_deleted(self, cache):
        outside = cache.tmp / "outside"
        outside.mkdir()
        target = outside / "precious.jpg"
        target.write_bytes(b"y" * 500)
        link = cache.dir / "link.jpg"
        try:
            link.symlink_to(target)
        except OSError:
            pytest.skip("symlinks need privilege on this machine")
        cache.photo("a.jpg", 80, 90)
        cache.photo("b.jpg", 80, 1)
        cache.run()
        assert target.exists() and target.read_bytes() == b"y" * 500
        assert cache.left() == ["b.jpg", "link.jpg"]

    def test_a_linked_subdirectory_is_not_entered(self, cache):
        outside = cache.tmp / "outside"
        outside.mkdir()
        (outside / "precious.jpg").write_bytes(b"y" * 500)
        sub = cache.dir / "sub"
        try:
            sub.symlink_to(outside, target_is_directory=True)
        except OSError:
            pytest.skip("symlinks need privilege on this machine")
        cache.run()
        assert (outside / "precious.jpg").exists()

    def test_a_cache_directory_that_is_itself_a_link_is_left_alone(self, cache, monkeypatch):
        real = cache.tmp / "real"
        real.mkdir()
        (real / "a.jpg").write_bytes(b"y" * 500)
        link = cache.tmp / "linkdir"
        try:
            link.symlink_to(real, target_is_directory=True)
        except OSError:
            pytest.skip("symlinks need privilege on this machine")
        monkeypatch.setattr(settings, "INAT_BEST_PHOTO_DIR", link)
        cache.run()
        assert (real / "a.jpg").read_bytes() == b"y" * 500
        assert Audit().records() == []

    def test_positive_twin_a_plain_file_in_a_subdirectory_is_evicted(self, cache):
        (cache.dir / "sub").mkdir()
        p = cache.dir / "sub" / "deep.jpg"
        p.write_bytes(b"z" * 200)
        os.utime(p, (1, 1))
        cache.photo("b.jpg", 10, 1)
        cache.run()
        assert not p.exists() and cache.left() == ["b.jpg", "sub"]

    def test_files_outside_the_cache_directory_are_never_touched(self, cache):
        sibling = cache.tmp / "inat_best_other"
        sibling.mkdir()
        (sibling / "x.jpg").write_bytes(b"y" * 500)
        cache.photo("a.jpg", 80, 90)
        cache.photo("b.jpg", 80, 1)
        cache.run()
        assert (sibling / "x.jpg").exists() and cache.left() == ["b.jpg"]
