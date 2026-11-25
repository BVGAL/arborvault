"""Verify the published SearchTome v1 fusion artifacts.

See docs/benchmarks/searchtome-v1-fusion. Checks every file against the manifest,
recomputes every fused ranking of both splits from the phase 2 rows, the averages,
the development gate and the two pre-declared test comparisons. It needs no model,
GPU or copy of the dataset.
"""

import importlib.util
from pathlib import Path

from arborvault.searchtome import aggregate, file_hash, paired_bootstrap, read_json
from arborvault.searchtome_fusion import fuse_rows

ROOT = Path("docs/benchmarks/searchtome-v1-fusion")
CONFIG = Path("configs/searchtome-v1-fusion.json")
QUERIES = {"dev": 1056, "test": 6005}


def load_runner():
    spec = importlib.util.spec_from_file_location("fusion", "scripts/run_searchtome_fusion.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner


def verify_files(manifest, config):
    assert manifest["config_sha256"] == file_hash(CONFIG), "Configuration changed"
    assert manifest["base_manifest_sha256"] == config["base"]["manifest_sha256"]
    present = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*") if p.is_file()}
    assert present - {"README.md", "manifest.json"} == set(manifest["files"]), "File list differs"
    for name, entry in manifest["files"].items():
        assert file_hash(ROOT / name) == entry["sha256"], "Artifact changed: " + name


def verify_split(runner, config, split):
    """Refuse unless the published rows and averages of one split can be recomputed."""
    plan = config["test_plan"]
    summary = read_json(ROOT / split / "summary.json")
    assert summary["selected_k"] == plan["selected_k"], split
    assert (summary["reference"], summary["candidate"]) == (plan["reference"], plan["candidate"])
    rows = runner.component_rows(config, split)
    systems = {config["components"][part]: rows[part] for part in rows}
    for name, k in plan["selected_k"].items():
        parts = config["combinations"][name]
        systems[name] = fuse_rows([rows[part] for part in parts], k)
        published = runner.read_rows(ROOT / split / f"{name}__k{k}.jsonl")
        assert published == systems[name], f"Fused rows differ: {split} {name}"
    assert set(systems) == set(summary["systems"]), split
    for name, system_rows in systems.items():
        assert len(system_rows) == QUERIES[split], (split, name)
        fresh = aggregate(system_rows)
        for scope in ("macro", "micro"):
            for metric, value in fresh[scope].items():
                published = summary["systems"][name][scope][metric]
                assert abs(value - published) < 1e-12, (split, name, metric)
    return systems, summary


def verdict(systems, name, other, config):
    delta = paired_bootstrap(
        systems[name],
        systems[other],
        "recall@1",
        replicates=config["bootstrap"]["replicates"],
        seed=config["bootstrap"]["seed"],
    )
    return delta | {"passed": delta["interval95"][0] > 0}


def main():
    config = read_json(CONFIG)
    runner = load_runner()
    runner.require_frozen(config)
    verify_files(read_json(ROOT / "manifest.json"), config)
    candidate, reference = config["test_plan"]["candidate"], config["test_plan"]["reference"]
    development, summary = verify_split(runner, config, "dev")
    gate = verdict(development, candidate, reference, config)
    assert gate == summary["development_gate"] and gate["passed"], "Development gate differs"
    test, summary = verify_split(runner, config, "test")
    primary = verdict(test, candidate, reference, config)
    control = verdict(test, candidate, config["control"], config)
    assert primary == summary["primary"], "Primary comparison differs"
    assert control == summary["secondary_control"], "Control comparison differs"
    macro = {name: aggregate(rows)["macro"]["recall@1"] for name, rows in test.items()}
    print("fused rows, averages, gate and test comparisons match the published files")
    print(
        f"test macro Recall@1: {candidate} {macro[candidate]:.3f}, {reference} {macro[reference]:.3f}"
    )
    for label, value in (("primary", primary), ("against the control", control)):
        low, high = value["interval95"]
        state = "interval above zero" if value["passed"] else "interval NOT above zero"
        print(f"{label}: {value['difference']:+.3f} [{low:+.3f}, {high:+.3f}] -> {state}")
    return {"primary": primary, "secondary_control": control}


if __name__ == "__main__":
    main()
