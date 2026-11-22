"""SearchTome v1 phase 3: rank fusion of published rankings.

See docs/searchtome-v1-phase3-addendum.md. No model, GPU or dataset copy is needed.

dev   score every declared combination and k, select by the declared rules, compare
test  score the four selected combinations once (refused until the plan is frozen,
      equal to the development selection, and the development gate is passed)
"""

import argparse
import json
from pathlib import Path

from arborvault.searchtome import aggregate, file_hash, paired_bootstrap, read_json, write_json
from arborvault.searchtome_fusion import choose, fuse_grid, fuse_rows


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def component_rows(config, split):
    """Rows of every component, verified against the phase 2 manifest."""
    base = Path(config["base"]["artifacts"])
    if file_hash(base / "manifest.json") != config["base"]["manifest_sha256"]:
        raise SystemExit("The phase 2 manifest differs from the one pinned in the configuration")
    files = read_json(base / "manifest.json")["files"]
    rows = {}
    for part, run in config["components"].items():
        name = f"{split}/{run}.jsonl"
        if file_hash(base / name) != files[name]["sha256"]:
            raise SystemExit("Component rows changed: " + name)
        rows[part] = read_rows(base / name)
    return rows


def require_frozen(config):
    if not config["status"].startswith("FROZEN") or "test_plan" not in config:
        raise SystemExit("The fused test is refused until the plan is frozen and committed")


def check_plan(plan, selected, reference, candidate):
    """The frozen plan must be exactly what the declared rules select on development."""
    expected = {"selected_k": selected, "reference": reference, "candidate": candidate}
    if {key: plan.get(key) for key in expected} != expected or set(plan) != set(expected):
        raise SystemExit("The frozen test plan differs from the development selection")


def compare(rows, other, config):
    return {
        metric: paired_bootstrap(
            rows,
            other,
            metric,
            replicates=config["bootstrap"]["replicates"],
            seed=config["bootstrap"]["seed"],
        )
        for metric in ("recall@1", "recall@3")
    }


def baselines(config, reference):
    """The systems every system is compared with, by label."""
    names = config["components"]
    return {
        "reference": reference,
        "e5_content": names["e5"],
        "bm25_content": names["bm25"],
        "control": config["control"],
        "pair": config["pair"],
    }


def report(split, systems, reference, candidate, config):
    """Averages of every system and its paired comparisons with the declared baselines."""
    summary = {"split": split, "reference": reference, "candidate": candidate, "systems": {}}
    for name, rows in systems.items():
        entry = aggregate(rows)
        for label, other in baselines(config, reference).items():
            if name != other:
                entry["versus_" + label] = compare(rows, systems[other], config)
        summary["systems"][name] = entry
    return summary


def verdict(summary, label):
    """Candidate minus a baseline in macro Recall@1; passed if the interval is above zero."""
    delta = summary["systems"][summary["candidate"]]["versus_" + label]["recall@1"]
    return delta | {"passed": delta["interval95"][0] > 0}


def show(summary):
    width = max(len(name) for name in summary["systems"])
    print(f"{'system':{width}}  R@1 macro  R@3 macro  MRR@10  dR@1 vs reference [95%]")
    for name, entry in summary["systems"].items():
        macro = entry["macro"]
        delta = entry.get("versus_reference", {}).get("recall@1")
        interval = (
            f"{delta['difference']:+.3f} [{delta['interval95'][0]:+.3f}, "
            f"{delta['interval95'][1]:+.3f}]"
            if delta
            else "reference"
        )
        role = " <- candidate" if name == summary["candidate"] else ""
        print(
            f"{name:{width}}  {macro['recall@1']:.3f}      {macro['recall@3']:.3f}      "
            f"{macro['mrr@10']:.3f}   {interval}{role}"
        )


def write_outputs(folder, fused, summary):
    """Write everything at the end, so that a failure leaves nothing behind."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, rows in fused.items():
        text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        (folder / (name + ".jsonl")).write_text(text, encoding="utf-8", newline="\n")
    write_json(folder / "summary.json", summary)


def refuse_existing(folder):
    if folder.exists() and any(folder.iterdir()):
        raise SystemExit(f"Refusing to overwrite {folder}")


def development_selection(config):
    """Apply the declared rules to the development rows; reads no test file."""
    rows = component_rows(config, "dev")
    fused = fuse_grid(rows, config["combinations"], config["k_grid"])
    selected, systems, reference, candidate = choose(config, rows, fused)
    return selected, fused, systems, reference, candidate


def command_dev(args, config):
    folder = Path(args.output) / "dev"
    refuse_existing(folder)
    selected, fused, systems, reference, candidate = development_selection(config)
    summary = report("dev", systems, reference, candidate, config)
    summary["grid"] = {
        name: {str(k): aggregate(fused_rows)["macro"] for k, fused_rows in by_k.items()}
        for name, by_k in fused.items()
    }
    summary["selected_k"] = selected
    summary["development_gate"] = verdict(summary, "reference")
    write_outputs(
        folder, {f"{name}__k{k}": fused[name][k] for name, k in selected.items()}, summary
    )
    print("Recall@1 macro on the grid:")
    for name, by_k in summary["grid"].items():
        cells = "  ".join(f"k={k}: {values['recall@1']:.3f}" for k, values in by_k.items())
        print(f"  {name:18} {cells}   selected k={selected[name]}")
    show(summary)
    print("development gate:", "passed" if summary["development_gate"]["passed"] else "NOT passed")


def command_test(args, config):
    require_frozen(config)
    folder = Path(args.output) / "test"
    refuse_existing(folder)
    selected, _, development, reference, candidate = development_selection(config)
    check_plan(config["test_plan"], selected, reference, candidate)
    gate = compare(development[candidate], development[reference], config)["recall@1"]
    if not gate["interval95"][0] > 0:
        raise SystemExit("The development gate is not passed: the fused test is not scored")
    rows = component_rows(config, "test")
    names = config["components"]
    systems = {names[part]: rows[part] for part in names}
    fused = {}
    for name, k in selected.items():
        parts = config["combinations"][name]
        systems[name] = fused[f"{name}__k{k}"] = fuse_rows([rows[part] for part in parts], k)
    summary = report("test", systems, reference, candidate, config)
    summary["selected_k"] = selected
    summary["primary"] = verdict(summary, "reference")
    summary["secondary_control"] = verdict(summary, "control")
    write_outputs(folder, fused, summary)
    show(summary)
    for label, key in (("primary", "primary"), ("against the control", "secondary_control")):
        value = summary[key]
        low, high = value["interval95"]
        state = "interval above zero" if value["passed"] else "interval NOT above zero"
        print(f"{label}: {value['difference']:+.4f} [{low:+.4f}, {high:+.4f}] -> {state}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["dev", "test"])
    parser.add_argument("--config", default="configs/searchtome-v1-fusion.json")
    parser.add_argument("--output", default="data/runs/searchtome-v1-fusion")
    args = parser.parse_args()
    config = read_json(args.config)
    if args.command == "dev":
        command_dev(args, config)
    else:
        command_test(args, config)


if __name__ == "__main__":
    main()
