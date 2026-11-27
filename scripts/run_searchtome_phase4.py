"""SearchTome v1 phase 4, development only. See docs/searchtome-v1-phase4-development.md.

dense   rank the leaves with one dense model on train or dev (never overwrites)
rerank  score the candidate pools of dev with one reranker (never overwrites)
report  put every development system in one table

The test split is never read: no command accepts it.
"""

import argparse
import json
import time
from pathlib import Path

from arborvault.searchtome import (
    DOMAINS,
    aggregate,
    check_source,
    load_book,
    paired_bootstrap,
    query_metrics,
    read_json,
    read_jsonl,
    write_json,
)
from arborvault.searchtome_fusion import fuse_rows, macro, select_k
from arborvault.searchtome_stage2 import rerank_order, union


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    path.write_text(text, encoding="utf-8", newline="\n")


def refuse(path):
    if path.exists():
        raise SystemExit(f"Refusing to overwrite {path}")


def row(query, ranked):
    return {
        "id": query["id"],
        "domain": query["domain"],
        "gold": query["gold"],
        "ranking": ranked[:10],
        "metrics": query_metrics(ranked, query["gold"]),
    }


def dense_settings(config, base, key):
    if key == "e5":
        e5 = base["systems"]["e5_content"]
        return {
            "model": e5["model"],
            "revision": e5["revision"],
            "pooling": "mean",
            "query_prefix": "query: ",
            "document_template": "passage: {title}\n{chunk}",
            "max_length": e5["max_length"],
        }
    return config["dense"][key]


def command_dense(args, config, base):
    from arborvault.searchtome_stage2 import Encoder, dense_rankings

    output = Path(args.output) / args.split / f"dense_{args.model}.jsonl"
    refuse(output)
    root = check_source(base)
    started = time.monotonic()
    encoder = Encoder(dense_settings(config, base, args.model))
    rows, passages = [], 0
    for domain in DOMAINS:
        leaves, queries = load_book(root, domain, args.split)
        rankings, count = dense_rankings(
            encoder,
            leaves,
            queries,
            config["passages"]["chunk_words"],
            config["passages"]["stride_words"],
        )
        passages += count
        rows.extend(row(q, ranked) for q, ranked in zip(queries, rankings, strict=True))
        print(f"{domain}: {time.monotonic() - started:.0f}s", flush=True)
    write_rows(output, rows)
    write_json(
        output.with_suffix(".meta.json"),
        {
            "model": args.model,
            "split": args.split,
            "passages": passages,
            "inputs_at_the_length_limit": encoder.truncated,
            "seconds": time.monotonic() - started,
        },
    )
    print(args.model, args.split, "macro R@1", round(aggregate(rows)["macro"]["recall@1"], 4))


def dev_components(args, config):
    names = config["base"]
    published = Path(names["published_dev_rows"])
    dense = read_jsonl(Path(args.output) / "dev" / f"dense_{args.dense}.jsonl")
    return {
        "dense": dense,
        "bm25": read_jsonl(published / (names["bm25"] + ".jsonl")),
        "stair": read_jsonl(published / (names["stair"] + ".jsonl")),
    }


def pools(components):
    """Per question id: the pool without STAIR and the pool with it (a superset)."""
    by_id = {name: {r["id"]: r["ranking"] for r in rows} for name, rows in components.items()}
    result = {}
    for item in components["dense"]:
        key = item["id"]
        without = union([by_id["dense"][key], by_id["bm25"][key]])
        result[key] = (without, union([without, by_id["stair"][key]]))
    return result


def command_rerank(args, config, base):
    from arborvault.searchtome_stage2 import Reranker, rerank_pool_scores

    output = Path(args.output) / "dev" / f"rerank_{args.model}__{args.dense}.json"
    refuse(output)
    settings = config["rerankers"][args.model]
    candidates = pools(dev_components(args, config))
    root = check_source(base)
    started = time.monotonic()
    reranker = Reranker(settings)
    scores, pairs = {}, 0
    for domain in DOMAINS:
        leaves, queries = load_book(root, domain, "dev")
        results, count = rerank_pool_scores(
            reranker,
            leaves,
            queries,
            [candidates[q["id"]][1] for q in queries],
            config["passages"]["chunk_words"],
            config["passages"]["stride_words"],
            settings["batch"],
        )
        pairs += count
        for query, values in zip(queries, results, strict=True):
            scores[query["id"]] = {str(leaf): round(value, 6) for leaf, value in values.items()}
        print(f"{domain}: {time.monotonic() - started:.0f}s, {pairs} pairs", flush=True)
    write_json(
        output,
        {
            "model": args.model,
            "dense": args.dense,
            "pairs": pairs,
            "seconds": time.monotonic() - started,
            "scores": scores,
        },
    )


def reranked(components, candidates, scores, with_stair):
    """Rows of the reranker alone over the pool without or with STAIR."""
    rows = []
    for item in components["dense"]:
        pool = candidates[item["id"]][1 if with_stair else 0]
        values = {leaf: scores[item["id"]][str(leaf)] for leaf in pool}
        rows.append(row(item, rerank_order(pool, values)))
    return rows


def best_fusion(parts, grid):
    """Fuse the parts (listed by development Recall@1) at the k with the best Recall@1."""
    ordered = sorted(parts, key=lambda name: -macro(parts[name]))
    by_k = {k: fuse_rows([parts[name] for name in ordered], k) for k in grid}
    k = select_k({k: macro(rows) for k, rows in by_k.items()})
    return by_k[k], k, ordered


def command_report(args, config, base):
    folder = Path(args.output)
    names, grid = config["base"], config["selection"]["k_grid"]
    published = Path(names["published_dev_rows"])
    train = {
        p.stem.removeprefix("dense_"): macro(read_jsonl(p))
        for p in sorted((folder / "train").glob("dense_*.jsonl"))
    }
    selected = max(train, key=lambda name: (train[name], name)) if train else args.dense
    args.dense = selected
    components = dev_components(args, config)
    systems = {names["e5"]: read_jsonl(published / (names["e5"] + ".jsonl"))}
    systems |= {names["bm25"]: components["bm25"], names["stair"]: components["stair"]}
    for path in sorted((folder / "dev").glob("dense_*.jsonl")):
        systems[path.stem] = read_jsonl(path)
    fusion_k = {}

    def add(label, parts):
        systems[label], fusion_k[label], _ = best_fusion(parts, grid)

    e5, bm25, stair = systems[names["e5"]], components["bm25"], components["stair"]
    dense = components["dense"]
    add("rrf_e5_bm25", {"e5": e5, "bm25": bm25})
    add("rrf_e5_stair_bm25", {"e5": e5, "stair": stair, "bm25": bm25})
    add("rrf_dense_bm25", {"dense": dense, "bm25": bm25})
    add("rrf_dense_stair", {"dense": dense, "stair": stair})
    add("rrf_dense_stair_bm25", {"dense": dense, "stair": stair, "bm25": bm25})
    candidates = pools(components)
    for path in sorted((folder / "dev").glob(f"rerank_*__{selected}.json")):
        key = path.stem.removeprefix("rerank_").removesuffix("__" + selected)
        scores = read_json(path)["scores"]
        without = reranked(components, candidates, scores, False)
        with_stair = reranked(components, candidates, scores, True)
        systems[f"{key}_only_without_stair"] = without
        systems[f"{key}_only_with_stair"] = with_stair
        add(f"rrf_dense_bm25_{key}", {"dense": dense, "bm25": bm25, "x": without})
        add(
            f"rrf_dense_stair_bm25_{key}",
            {"dense": dense, "stair": stair, "bm25": bm25, "x": with_stair},
        )
    reference = systems["rrf_e5_stair_bm25"]
    arguments = config["bootstrap"]
    summary = {"train_dense_recall@1": train, "selected_dense": selected, "systems": {}}
    for name, rows in systems.items():
        entry = aggregate(rows)
        entry["k"] = fusion_k.get(name)
        if name != "rrf_e5_stair_bm25":
            entry["versus_phase3_hybrid"] = paired_bootstrap(
                rows, reference, "recall@1", **arguments
            )
        summary["systems"][name] = entry
    pool_gold = {
        label: sum(q["gold"] in candidates[q["id"]][index] for q in dense) / len(dense)
        for index, label in enumerate(("without_stair", "with_stair"))
    }
    summary["gold_in_pool_micro"] = pool_gold
    write_json(folder / "dev" / "summary.json", summary)
    print("dense on train:", {k: round(v, 4) for k, v in train.items()}, "-> selected", selected)
    print("gold in the second-stage pool:", {k: round(v, 4) for k, v in pool_gold.items()})
    width = max(len(name) for name in systems)
    print(f"{'development system':{width}}  R@1    R@3    k   minus phase 3 hybrid [95%]")
    ranked = sorted(summary["systems"].items(), key=lambda item: -item[1]["macro"]["recall@1"])
    for name, entry in ranked:
        delta = entry.get("versus_phase3_hybrid")
        text = (
            f"{delta['difference']:+.3f} [{delta['interval95'][0]:+.3f}, "
            f"{delta['interval95'][1]:+.3f}]"
            if delta
            else "reference"
        )
        k = entry["k"] if entry["k"] else "-"
        print(
            f"{name:{width}}  {entry['macro']['recall@1']:.3f}  {entry['macro']['recall@3']:.3f}  "
            f"{k!s:>2}  {text}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["dense", "rerank", "report"])
    parser.add_argument("--config", default="configs/searchtome-v1-phase4.json")
    parser.add_argument("--output", default="data/runs/searchtome-v1-phase4")
    parser.add_argument("--model", help="dense or reranker key of the configuration, or e5")
    parser.add_argument("--dense", help="rerank: the dense model whose pools are scored")
    parser.add_argument("--split", choices=["train", "dev"], default="dev")
    args = parser.parse_args()
    config = read_json(args.config)
    base = read_json(config["base"]["config"])
    if args.command == "dense":
        command_dense(args, config, base)
    elif args.command == "rerank":
        command_rerank(args, config, base)
    else:
        command_report(args, config, base)


if __name__ == "__main__":
    main()
