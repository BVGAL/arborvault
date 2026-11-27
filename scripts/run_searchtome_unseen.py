"""SearchTome v1, development only: does a selector work on a book it has never seen?

For each book, train one adapter on the train questions of the other five and rank
the leaves of the held-out book for its development questions. A finished fold is
skipped, so the command can be run again. The test split is never read.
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
    query_metrics,
    read_json,
    write_json,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/searchtome-v1-phase4.json")
    parser.add_argument("--output", default="data/runs/searchtome-v1-phase4/dev")
    parser.add_argument("--adapters", default="data/adapters/searchtome-v1-unseen")
    parser.add_argument("--token-budget", type=int, default=2200)
    parser.add_argument("--smoke", type=int, help="rehearsal: N questions per book, two folds")
    args = parser.parse_args()
    config = read_json(args.config)
    base = read_json(config["base"]["config"])
    plan = config["unseen_books"]
    settings = base["systems"]["stair_lora"]["adapters"][plan["adapter"]] | plan["overrides"]
    validation = base["systems"]["stair_lora"]["validation"]
    root = check_source(base)

    from arborvault.searchtome_models import ChatModel, stair_lora_constrained_rankings
    from arborvault.searchtome_shared import train_shared_adapter

    model = plan["model"]
    chat = ChatModel(model, base["systems"]["llm_models"][model]["revision"])
    folder = Path(args.output + ("-smoke" if args.smoke else ""))
    adapters = Path(args.adapters + ("-smoke" if args.smoke else ""))
    domains = DOMAINS[:2] if args.smoke else DOMAINS
    for held_out in domains:
        output = folder / f"unseen__{held_out}.jsonl"
        if output.exists():
            print(f"{held_out}: already done", flush=True)
            continue
        started = time.monotonic()
        books = []
        for domain in DOMAINS:
            if domain == held_out or (args.smoke and domain not in DOMAINS[:3]):
                continue
            leaves, queries = load_book(root, domain, "train")
            queries = queries[: args.smoke * 4] if args.smoke else queries
            books.append((base["books"][domain], [leaf["title"] for leaf in leaves], queries))
        print(f"{held_out}: training on {len(books)} other books", flush=True)
        adapter = adapters / held_out
        if not adapter.exists():
            report = train_shared_adapter(
                chat,
                books,
                settings,
                validation,
                adapter,
                log=lambda line: print(line, flush=True),
                token_budget=args.token_budget,
            )
            print(
                f"{held_out}: best step {report['best_step']}/{report['steps_run']}, exact on "
                f"held-out questions of the training books {report['best_validation_accuracy']:.3f}",
                flush=True,
            )
        leaves, queries = load_book(root, held_out, "dev")
        queries = queries[: args.smoke] if args.smoke else queries
        chat.use_adapter(adapter)
        results = stair_lora_constrained_rankings(
            chat, base["books"][held_out], [leaf["title"] for leaf in leaves], queries
        )
        chat.model = chat.model.unload().eval()
        rows = [
            {
                "id": query["id"],
                "domain": held_out,
                "gold": query["gold"],
                "ranking": result["ranking"][:10],
                "metrics": query_metrics(result["ranking"], query["gold"]),
            }
            for query, result in zip(queries, results, strict=True)
        ]
        output.parent.mkdir(parents=True, exist_ok=True)
        text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        output.write_text(text, encoding="utf-8", newline="\n")
        value = aggregate(rows)["macro"]["recall@1"]
        print(
            f"{held_out}: Recall@1 on the unseen book {value:.3f} "
            f"({time.monotonic() - started:.0f}s)",
            flush=True,
        )
    done = [p for p in sorted(folder.glob("unseen__*.jsonl"))]
    rows = [json.loads(line) for p in done for line in p.read_text(encoding="utf-8").splitlines()]
    if rows:
        summary = aggregate(rows)
        write_json(folder / "unseen_summary.json", summary)
        print("books done:", len(done), "macro Recall@1:", round(summary["macro"]["recall@1"], 4))
        print({d: round(v["recall@1"], 3) for d, v in summary["per_book"].items()})
    print("UNSEEN_DONE")


if __name__ == "__main__":
    main()
