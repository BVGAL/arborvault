import json
from pathlib import Path

import pytest

from arborvault.searchtome import (
    BM25,
    SYSTEM_PROMPT,
    USER_PROMPT,
    aggregate,
    arborvault_rankings,
    build_tree,
    check_source,
    paired_bootstrap,
    parse_generation,
    query_metrics,
    ranking,
    section_number,
    stair_messages,
)

LEAVES = [
    {"title": "1.1 Soil texture", "content": "Sand, silt and clay particles define texture."},
    {"title": "1.2 Soil horizons", "content": "Horizons are layers such as topsoil and subsoil."},
    {"title": "1.2.1 The O horizon", "content": "The O horizon holds organic matter and litter."},
    {"title": "2.1 Water", "content": "Water moves through pores by gravity and capillarity."},
]


def test_bm25_ranks_the_matching_section_and_breaks_ties_by_order():
    index = BM25([leaf["title"] + " " + leaf["content"] for leaf in LEAVES])
    assert ranking(index.scores("Which layers are topsoil and subsoil?"))[0] == 1
    assert ranking(index.scores("zzz unknown"))[:2] == [0, 1]


def test_tree_infers_chapters_and_keeps_real_parent_sections():
    nodes = build_tree("doc", "Soil", LEAVES)
    by_title = {n.title: n for n in nodes}
    assert section_number("1.2.1 The O horizon") == "1.2.1"
    assert by_title["Chapter 1"].content == ""
    assert by_title["1.2.1 The O horizon"].parent_id == by_title["1.2 Soil horizons"].id
    assert by_title["2.1 Water"].parent_id == by_title["Chapter 2"].id
    assert [n.locator["leaf"] for n in nodes if n.locator["kind"] == "leaf"] == [0, 1, 2, 3]
    assert by_title["1.2 Soil horizons"].content == LEAVES[1]["content"]


def test_unchanged_engine_returns_leaf_indices():
    queries = [{"query": "organic matter litter horizon"}, {"query": "capillarity water pores"}]
    auto = arborvault_rankings("Soil", LEAVES, queries, "auto", k=4)
    assert auto[0]["ranking"][0] == 2
    assert auto[1]["ranking"][0] == 3
    assert all(set(r["ranking"]) <= {0, 1, 2, 3} for r in auto)


def test_stair_prompt_is_verbatim_and_lists_every_leaf():
    messages = stair_messages("Soil", [leaf["title"] for leaf in LEAVES], "What is texture?")
    assert messages[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert "Table of Contents:\n1.1 Soil texture\n1.2 Soil horizons\n" in messages[1]["content"]
    assert USER_PROMPT.startswith("Book: {title}\n")
    assert messages[1]["content"].endswith("Query:\nWhat is texture?\n\nRelevant Sections:")


def test_generation_parsing_is_lenient_but_reports_strict_and_hallucinations():
    titles = [leaf["title"] for leaf in LEAVES]
    parsed = parse_generation('["1.2 soil  Horizons", "2.1", "9.9 Invented", 3]', titles)
    assert parsed["ranking"] == [1, 3]
    assert parsed["strict"] == []
    assert parsed["hallucinations"] == 2
    assert parse_generation('["1.1 Soil texture"]', titles)["strict"] == [0]
    assert parse_generation("not a list", titles) == {
        "ranking": [],
        "strict": [],
        "hallucinations": 1,
        "parsed": False,
    }


def test_metrics_match_stair_definitions_for_one_gold_section():
    assert query_metrics([2, 0, 1], 0)["recall@1"] == 0.0
    assert query_metrics([2, 0, 1], 0)["recall@3"] == 1.0
    assert query_metrics([2, 0, 1], 0)["ndcg@3"] == pytest.approx(1 / 1.584962500721156)
    assert query_metrics([2, 0, 1], 0)["mrr@10"] == 0.5
    assert query_metrics([], 0)["recall@10"] == 0.0


def test_macro_weights_books_equally_and_bootstrap_is_deterministic():
    rows_a, rows_b = [], []
    for i in range(6):
        domain, gold = ("a", i % 2) if i < 4 else ("b", 0)
        rows_a.append({"id": str(i), "domain": domain, "gold": gold, "metrics": {"recall@1": 1.0}})
        hit = float(i % 2 == 0)
        rows_b.append({"id": str(i), "domain": domain, "gold": gold, "metrics": {"recall@1": hit}})
    summary = aggregate(rows_b)
    assert summary["macro"]["recall@1"] == pytest.approx((0.5 + 0.5) / 2)
    first = paired_bootstrap(rows_a, rows_b, "recall@1", replicates=200, seed=7)
    assert first == paired_bootstrap(rows_a, rows_b, "recall@1", replicates=200, seed=7)
    assert first["difference"] == pytest.approx(0.5)


def test_source_check_rejects_modified_files(tmp_path):
    (tmp_path / "a.jsonl").write_text("{}\n", encoding="utf-8")
    config = {"source": {"local_path": str(tmp_path), "sha256": {"a.jsonl": "0" * 64}}}
    with pytest.raises(ValueError):
        check_source(config)
    config["source"]["sha256"]["missing.jsonl"] = "0" * 64
    del config["source"]["sha256"]["a.jsonl"]
    with pytest.raises(FileNotFoundError):
        check_source(config)


def test_config_pins_every_source_file_and_model_revision():
    config = json.loads(Path("configs/searchtome-v1.json").read_text(encoding="utf-8"))
    names = set(config["source"]["sha256"])
    for domain in config["books"]:
        assert {f"{domain}/{s}.jsonl" for s in ("corpus", "train", "dev", "test")} <= names
    assert config["source"]["revision"] == "48d3b3545950b3857dc3657fb22e4b79b8ed8df5"
    assert all(len(m["revision"]) == 40 for m in config["systems"]["llm_models"].values())
    assert len(config["systems"]["e5_content"]["revision"]) == 40
