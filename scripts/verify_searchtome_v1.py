"""Verify the published SearchTome v1 artifacts. See docs/benchmarks/searchtome-v1.

Checks every file against the manifest, recomputes each run's averages from its
per-question rows, and recomputes the pre-declared primary comparison on the test
split. It needs no model, GPU or copy of the dataset.
"""

import json
from pathlib import Path

from arborvault.searchtome import aggregate, file_hash, paired_bootstrap, read_json

ROOT = Path("docs/benchmarks/searchtome-v1")
CONFIG = Path("configs/searchtome-v1.json")
PRIMARY = "stair_lora_generate__Qwen--Qwen3-1.7B__a3"
REFERENCE = "bm25_content"
QUERIES = {"dev": 1056, "test": 6005}


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def verify_files(manifest, config):
    assert manifest["config_sha256"] == file_hash(CONFIG), "Configuration changed"
    assert manifest["source"]["revision"] == config["source"]["revision"]
    present = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*") if p.is_file()}
    assert present - {"README.md", "manifest.json"} == set(manifest["files"]), "File list differs"
    for name, entry in manifest["files"].items():
        assert file_hash(ROOT / name) == entry["sha256"], "Artifact changed: " + name
    for book, expected in config["test_plan"]["adapter_a3_sha256"].items():
        assert manifest["adapters_sha256"]["Qwen--Qwen3-1.7B/a3/" + book] == expected, book


def verify_split(split, config):
    """Recompute the averages of every run of one split; return its rows and summary."""
    summary = read_json(ROOT / split / "summary.json")["systems"]
    runs = {p.stem: read_rows(p) for p in sorted((ROOT / split).glob("*.jsonl"))}
    assert set(runs) == set(summary), "Runs differ from the summary"
    ids = {row["id"] for row in runs[REFERENCE]}
    assert len(ids) == QUERIES[split]
    for name, rows in runs.items():
        assert len(rows) == len(ids) and {row["id"] for row in rows} == ids, name
        meta = read_json(ROOT / split / (name + ".meta.json"))
        assert meta["split"] == split, name
        assert meta["source_revision"] == config["source"]["revision"], name
        fresh = aggregate(rows)
        for scope in ("macro", "micro"):
            for metric, value in fresh[scope].items():
                assert abs(value - summary[name][scope][metric]) < 1e-12, (split, name, metric)
    return runs, summary


def main():
    config = read_json(CONFIG)
    verify_files(read_json(ROOT / "manifest.json"), config)
    development, _ = verify_split("dev", config)
    runs, summary = verify_split("test", config)
    system, model, adapter = PRIMARY.split("__")
    planned = f"{system} with {model.replace('--', '/')} and adapter {adapter}"
    assert config["test_plan"]["phase_2_primary"] == planned, "Primary differs from the test plan"
    comparison = paired_bootstrap(
        runs[PRIMARY],
        runs[REFERENCE],
        "recall@1",
        replicates=config["bootstrap"]["replicates"],
        seed=config["bootstrap"]["seed"],
    )
    assert comparison == summary[PRIMARY]["versus_" + REFERENCE]["recall@1"], "Bootstrap differs"
    low, high = comparison["interval95"]
    primary = summary[PRIMARY]["macro"]["recall@1"]
    reference = summary[REFERENCE]["macro"]["recall@1"]
    print(f"{len(runs)} test and {len(development)} development runs match their summaries")
    print(f"primary macro Recall@1 {primary:.3f}, {REFERENCE} {reference:.3f}")
    print(f"difference {comparison['difference']:+.3f} [{low:+.3f}, {high:+.3f}]")
    print("pre-declared criterion (interval excludes zero):", "met" if low > 0 else "NOT met")
    return comparison


if __name__ == "__main__":
    main()
