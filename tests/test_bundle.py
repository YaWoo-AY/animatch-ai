"""End-to-end checks on the committed app_data/ bundle: what the hosted page loads and serves."""
import math
import py_compile
from pathlib import Path

import numpy as np
import pytest

import explain
import parsers
import recommend
import scoring

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "app_data"


@pytest.fixture(scope="module")
def page():
    index = parsers.load_index(RUNTIME / "anime.json")
    records = list(index["by_anilist"].values())
    catalog = scoring.Catalog(records)
    matrices = scoring.runtime_matrix_loader(catalog, RUNTIME)
    return {
        "index": index, "records": records, "catalog": catalog, "matrices": matrices,
        "starts": recommend.entry_points(records), "links": recommend.retelling_links(records),
        "facts": explain.Facts(records), "spoilers": explain.load_spoiler_terms(RUNTIME / "spoiler_tags.json"),
    }


@pytest.fixture(scope="module")
def user(page):
    """A made-up list: 30 well-known titles rated 6 to 10, a few unrated, one on the plan-to-watch list."""
    by_pop = sorted(page["records"], key=lambda r: -(r["popularity"] or 0))
    entries = []
    for i, r in enumerate(by_pop[:300:10]):
        entries.append({"anilist_id": r["anilist_id"], "mal_id": r["mal_id"], "status": "completed",
                        "score": None if i % 5 == 4 else float(6 + i % 5), "progress": 12})
    planned = by_pop[401]
    entries.append({"anilist_id": planned["anilist_id"], "mal_id": planned["mal_id"], "status": "planning",
                    "score": None, "progress": 0})
    matched, unmatched = parsers.match_to_index(entries, page["index"])
    assert len(matched) == len(entries) and not unmatched
    return matched


def run(page, user, **kw):
    return recommend.recommend(user, page["catalog"], page["matrices"], starts=page["starts"],
                               retellings=page["links"], **kw)


def test_bundle_loads_with_a_finite_vector_for_every_title(page):
    vectors = page["matrices"]("minilm", "base")
    assert vectors.shape[0] == len(page["records"]) == len(page["catalog"].records)
    assert np.isfinite(vectors).all()
    assert page["spoilers"]


def test_default_list_has_k_unseen_entry_points_with_reasons(page, user):
    model, recs = run(page, user, k=10)
    assert model is not None and len(recs) == 10
    seen = {e["franchise_id"] for e in user if e["status"] == "completed"}
    hidden = set(seen).union(*(page["links"].get(f, set()) for f in seen))
    fids = [r["franchise_id"] for r in recs]
    assert len(set(fids)) == 10 and not set(fids) & hidden
    for r in recs:
        assert r["anilist_id"] == page["starts"][r["franchise_id"]]["anilist_id"]
        assert r["because"] and all(math.isfinite(s) for _, s in r["because"])


def test_deeper_cuts_and_limits_are_respected(page, user):
    _, recs = run(page, user, k=10, skip_popular=300, limits={"max_episodes": 13, "min_year": 2015})
    head = scoring.head_franchises(page["catalog"], 300)
    assert recs and not {r["franchise_id"] for r in recs} & head
    assert all(1 <= r["episodes"] <= 13 and r["year"] >= 2015 for r in recs)


def test_without_a_model_every_pick_gets_a_template_that_passes_the_check(page, user):
    _, recs = run(page, user, k=10)
    results, _ = explain.explain_picks(recs, page["facts"], page["spoilers"], config=None, use_cache=False)
    assert len(results) == len(recs)
    for rec, res in zip(recs, results):
        assert res["source"] == "template"
        item = explain.item_facts(rec, page["facts"])
        assert explain.check(res["text"], item, page["facts"], page["spoilers"]) == []


def test_the_page_script_compiles():
    py_compile.compile(str(ROOT / "app.py"), doraise=True)
