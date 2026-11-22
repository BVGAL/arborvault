import argparse
import importlib.util
import json
from pathlib import Path

import pytest

from arborvault.searchtome import file_hash, paired_bootstrap, query_metrics
from arborvault.searchtome_fusion import (
    choose,
    fuse_grid,
    fuse_rows,
    reciprocal_rank_fusion,
    select_k,
    select_system,
)

CONFIG = json.loads(Path("configs/searchtome-v1-fusion.json").read_text(encoding="utf-8"))


def row(index, gold, ranking, domain="book"):
    return {
        "id": f"{domain}/dev/{index}",
        "domain": domain,
        "gold": gold,
        "ranking": ranking,
        "metrics": query_metrics(ranking, gold),
    }


def load_runner():
    spec = importlib.util.spec_from_file_location("fusion", "scripts/run_searchtome_fusion.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner


def test_swapped_leaders_tie_exactly_and_the_first_component_wins():
    assert reciprocal_rank_fusion([[1, 2, 3], [2, 1, 3]], 60)[:2] == [1, 2]
    assert reciprocal_rank_fusion([[2, 1, 3], [1, 2, 3]], 60)[:2] == [2, 1]


def test_rank_starts_at_one():
    # starting at 0 would tie leaves 1, 9 and 2 and put leaf 1 first
    assert reciprocal_rank_fusion([[1, 2], [9, 2]], 1)[0] == 2
    # starting at 2 would put leaf 2 (two third places) above leaf 1 (one first place)
    assert reciprocal_rank_fusion([[1, 7, 2], [8, 9, 2]], 1)[0] == 1


def test_components_have_equal_weights():
    # a heavier first component would put leaf 1 first in the first case,
    # a heavier second component would put leaf 1 first in the second
    assert reciprocal_rank_fusion([[1, 2, 3], [2, 3, 1]], 1)[0] == 2
    assert reciprocal_rank_fusion([[2, 3, 1], [1, 2, 3]], 1)[0] == 2


def test_small_k_favours_a_first_place_and_large_k_favours_agreement():
    first = [1, 5, 2, 3, 4, 6, 7, 8, 9, 10]
    second = [11, 12, 13, 14, 15, 16, 17, 18, 19, 5]
    assert reciprocal_rank_fusion([first, second], 1)[0] == 1
    assert reciprocal_rank_fusion([first, second], 60)[0] == 5


def test_three_way_ties_do_not_depend_on_rounding():
    # every leaf holds ranks 1, 2 and 3 once, in a different order of summation
    assert reciprocal_rank_fusion([[1, 2, 3], [2, 3, 1], [3, 1, 2]], 5) == [1, 2, 3]


def test_a_leaf_a_component_did_not_list_is_below_the_leaves_it_listed():
    # an exact tie: the first component listed leaf 8 and not leaf 7, so 8 wins
    # although 7 has the lower index
    assert reciprocal_rank_fusion([[8], [7]], 60) == [8, 7]
    # absent from a list adds nothing: leaf 8 is listed twice
    assert reciprocal_rank_fusion([[7, 8], [8]], 60)[0] == 8


def test_a_component_that_listed_neither_tied_leaf_leaves_it_to_the_next():
    # leaves 9 and 8 tie; the first component listed neither, the second prefers 9
    assert reciprocal_rank_fusion([[1], [9, 8], [8, 9]], 60)[:2] == [9, 8]


def test_fused_rows_keep_ten_leaves_and_recompute_the_metrics():
    a = [row(0, 4, list(range(10)))]
    b = [row(0, 4, [4] + list(range(10, 19)))]
    fused = fuse_rows([a, b], 60)[0]
    assert len(fused["ranking"]) == 10 and fused["ranking"][0] == 4
    assert fused["metrics"] == query_metrics(fused["ranking"], 4)
    assert fused["metrics"]["recall@1"] == 1.0


def test_components_are_paired_by_question_id_and_must_agree():
    a = [row(0, 1, [1, 2]), row(1, 2, [2, 1]), row(2, 3, [3, 1])]
    b = [row(2, 3, [1, 3]), row(0, 1, [2, 1]), row(1, 2, [1, 2])]
    in_order = [row(0, 1, [2, 1]), row(1, 2, [1, 2]), row(2, 3, [1, 3])]
    assert fuse_rows([a, b], 60) == fuse_rows([a, in_order], 60)
    assert [r["id"] for r in fuse_rows([a, b], 60)] == [r["id"] for r in a]
    with pytest.raises(ValueError):  # a question is missing
        fuse_rows([a, b[:2]], 60)
    with pytest.raises(ValueError):  # a question appears twice
        fuse_rows([a, b + b[:1]], 60)
    with pytest.raises(ValueError):  # another question
        fuse_rows([a, b[:2] + [row(7, 3, [3])]], 60)
    with pytest.raises(ValueError):  # the gold leaf differs
        fuse_rows([a, b[:2] + [row(1, 9, [1, 2])]], 60)


def test_selection_rules_break_ties_as_declared():
    assert select_k({1: 0.70, 5: 0.72, 20: 0.72, 60: 0.71}) == 20
    sizes = {"single": 1, "pair": 2, "triple": 3}
    assert select_system({"single": 0.7, "pair": 0.7, "triple": 0.6}, sizes) == "single"
    assert select_system({"single": 0.7, "pair": 0.8, "triple": 0.8}, sizes) == "pair"


def test_reference_never_uses_stair_and_the_candidate_always_does():
    # e5 and stair are each right on half of the questions, bm25 is always wrong
    rows = {
        "e5": [row(i, 0, [0, 1, 2] if i % 2 else [1, 0, 2]) for i in range(8)],
        "stair": [row(i, 0, [2, 0, 1] if i % 2 else [0, 2, 1]) for i in range(8)],
        "bm25": [row(i, 0, [2, 1, 0]) for i in range(8)],
    }
    fused = fuse_grid(rows, CONFIG["combinations"], CONFIG["k_grid"])
    selected, systems, reference, candidate = choose(CONFIG, rows, fused)
    assert set(selected) == set(CONFIG["combinations"])
    assert reference in ("e5_content", "bm25_content", "rrf_e5_bm25")
    assert "stair" in CONFIG["combinations"][candidate]
    assert CONFIG["components"]["stair"] in systems and candidate in systems


def test_declared_plan_matches_the_published_phase_2_artifacts():
    base = Path(CONFIG["base"]["artifacts"])
    assert file_hash(base / "manifest.json") == CONFIG["base"]["manifest_sha256"]
    files = json.loads((base / "manifest.json").read_text(encoding="utf-8"))["files"]
    for run in CONFIG["components"].values():
        assert f"dev/{run}.jsonl" in files and f"test/{run}.jsonl" in files
    assert list(CONFIG["components"]) == ["e5", "stair", "bm25"]
    for parts in CONFIG["combinations"].values():
        assert set(parts) <= set(CONFIG["components"]) and len(parts) >= 2
        # tie-break order follows the declared component order
        assert parts == [part for part in CONFIG["components"] if part in parts]
    assert CONFIG["k_grid"] == [1, 5, 20, 60]
    assert (
        CONFIG["control"] == "rrf_e5_bm25" and "stair" not in CONFIG["combinations"]["rrf_e5_bm25"]
    )
    assert CONFIG["combinations"][CONFIG["pair"]] == ["e5", "stair"]


def test_runner_refuses_the_test_split_until_the_plan_is_frozen():
    runner = load_runner()
    with pytest.raises(SystemExit):
        runner.require_frozen({"status": "DRAFT: not frozen", "test_plan": {}})
    with pytest.raises(SystemExit):
        runner.require_frozen({"status": "FROZEN 2026"})
    runner.require_frozen({"status": "FROZEN 2026", "test_plan": {}})


def test_runner_refuses_a_plan_that_is_not_the_development_selection():
    runner = load_runner()
    selected = {"rrf_e5_bm25": 1, "rrf_e5_stair_bm25": 1}
    good = {
        "selected_k": dict(selected),
        "reference": "e5_content",
        "candidate": "rrf_e5_stair_bm25",
    }
    runner.check_plan(good, selected, "e5_content", "rrf_e5_stair_bm25")
    wrong = [
        good | {"selected_k": selected | {"rrf_e5_stair_bm25": 5}},
        good | {"selected_k": {"rrf_e5_stair_bm25": 1}},
        good | {"reference": "e5"},
        good | {"candidate": "rrf_e5_stair"},
        good | {"note": "extra"},
        {key: value for key, value in good.items() if key != "candidate"},
        {},
    ]
    for plan in wrong:
        with pytest.raises(SystemExit):
            runner.check_plan(plan, selected, "e5_content", "rrf_e5_stair_bm25")


def test_test_plan_in_the_configuration_is_the_development_selection():
    # reads development rows only
    runner = load_runner()
    selected, _, _, reference, candidate = runner.development_selection(CONFIG)
    runner.check_plan(CONFIG["test_plan"], selected, reference, candidate)
    assert reference == "e5_content" and candidate == "rrf_e5_stair_bm25"


def test_stair_alone_is_never_the_reference_and_the_control_never_the_candidate():
    def chosen(e5, stair, bm25):
        rows = {
            "e5": [row(i, 0, e5) for i in range(4)],
            "stair": [row(i, 0, stair) for i in range(4)],
            "bm25": [row(i, 0, bm25) for i in range(4)],
        }
        fused = fuse_grid(rows, CONFIG["combinations"], CONFIG["k_grid"])
        return choose(CONFIG, rows, fused)[2:]

    # STAIR alone and rrf_stair_bm25 are right, every system without STAIR is wrong
    reference, _ = chosen([1, 0, 2], [0, 1, 2], [1, 0, 2])
    assert reference in ("e5_content", "bm25_content", "rrf_e5_bm25")
    # the systems without STAIR and the triple are right, the two pairs with STAIR are wrong
    _, candidate = chosen([0, 1, 2], [1, 2, 0], [0, 1, 2])
    assert "stair" in CONFIG["combinations"][candidate]


def test_verdict_passes_only_when_the_lower_bound_of_recall_at_1_is_above_zero():
    runner = load_runner()

    def summary(low, high):
        entry = {
            "recall@1": {"difference": 0.1, "interval95": [low, high], "replicates": 1},
            "recall@3": {"difference": 0.1, "interval95": [0.05, 0.15], "replicates": 1},
        }
        return {"candidate": "c", "systems": {"c": {"versus_reference": entry}}}

    assert runner.verdict(summary(0.001, 0.2), "reference")["passed"] is True
    assert runner.verdict(summary(0.0, 0.2), "reference")["passed"] is False
    assert runner.verdict(summary(-0.05, 0.2), "reference")["passed"] is False


def stand_in(folder, dev, test, **changes):
    """A stand-in artifacts folder built from development rows, and its configuration."""
    files = {}
    for split, rows in (("dev", dev), ("test", test)):
        (folder / split).mkdir(parents=True)
        for part, run in CONFIG["components"].items():
            path = folder / split / f"{run}.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows[part]), encoding="utf-8")
            files[f"{split}/{run}.jsonl"] = {"sha256": file_hash(path)}
    (folder / "manifest.json").write_text(json.dumps({"files": files}), encoding="utf-8")
    base = {"artifacts": str(folder), "manifest_sha256": file_hash(folder / "manifest.json")}
    return CONFIG | {"status": "FROZEN stand-in", "base": base} | changes


def test_test_command_scores_the_test_rows_once_at_the_selected_k(tmp_path):
    # the stand-in test split is every eighth development row; no test row is read
    runner = load_runner()
    dev = runner.component_rows(CONFIG, "dev")
    test = {part: rows[::-8] for part, rows in dev.items()}
    bootstrap = CONFIG["bootstrap"] | {"replicates": 200}
    config = stand_in(tmp_path / "artifacts", dev, test, bootstrap=bootstrap)
    args = argparse.Namespace(output=str(tmp_path / "out"))
    wrong_plan = config["test_plan"] | {"candidate": "rrf_e5_stair"}
    for refused in (config | {"status": "DRAFT"}, config | {"test_plan": wrong_plan}):
        with pytest.raises(SystemExit):
            runner.command_test(args, refused)
    assert not (tmp_path / "out").exists()
    runner.command_test(args, config)
    summary = json.loads((tmp_path / "out/test/summary.json").read_text(encoding="utf-8"))
    plan = CONFIG["test_plan"]
    fused = {
        name: fuse_rows([test[part] for part in CONFIG["combinations"][name]], k)
        for name, k in plan["selected_k"].items()
    }
    for name, k in plan["selected_k"].items():
        assert runner.read_rows(tmp_path / "out/test" / f"{name}__k{k}.jsonl") == fused[name]
    assert summary["split"] == "test" and summary["selected_k"] == plan["selected_k"]
    assert set(summary["systems"]) == set(CONFIG["components"].values()) | set(fused)
    baselines = (("primary", test["e5"]), ("secondary_control", fused[CONFIG["control"]]))
    for key, other in baselines:
        delta = paired_bootstrap(
            fused[plan["candidate"]], other, "recall@1", replicates=200, seed=42
        )
        assert summary[key] == delta | {"passed": delta["interval95"][0] > 0}
    with pytest.raises(SystemExit):  # the single run is never overwritten
        runner.command_test(args, config)
    for changed in ("manifest.json", f"test/{CONFIG['components']['stair']}.jsonl"):
        path = tmp_path / "artifacts" / changed
        original = path.read_bytes()
        path.write_bytes(original + b"\n")
        with pytest.raises(SystemExit):
            runner.command_test(argparse.Namespace(output=str(tmp_path / "other")), config)
        path.write_bytes(original)
    assert not (tmp_path / "other").exists()


def test_test_command_refuses_when_the_development_gate_is_not_passed(tmp_path):
    runner = load_runner()
    rows = runner.component_rows(CONFIG, "dev")
    one_book = {part: [r for r in rs if r["domain"] == "education"] for part, rs in rows.items()}
    same = {part: rows["e5"][:50] for part in rows}  # identical components: a gain of zero
    for number, dev in enumerate((one_book, same)):
        config = stand_in(tmp_path / f"artifacts{number}", dev, dev)
        selected, _, systems, reference, candidate = runner.development_selection(config)
        config["test_plan"] = {
            "selected_k": selected,
            "reference": reference,
            "candidate": candidate,
        }
        gate = runner.compare(systems[candidate], systems[reference], config)["recall@1"]
        low, high = gate["interval95"]
        assert low <= 0 <= high and (number == 0) == (low < 0 < high)
        with pytest.raises(SystemExit, match="gate"):
            runner.command_test(argparse.Namespace(output=str(tmp_path / f"out{number}")), config)
        assert not (tmp_path / f"out{number}").exists()
