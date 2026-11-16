"""SearchTome v1: section localization inside a book. See docs/searchtome-v1-protocol.md.

check      verify the pinned local source copy
questions  write a declared set of synthetic training questions from section content
train      train one declared LoRA adapter per book on the train split (never overwrites)
run        score one system on one split, writing per-query rows (never overwrites)
summarize  aggregate every scored system and bootstrap differences against BM25
"""

import argparse
import json
import platform
import sys
import time
from pathlib import Path

from arborvault.searchtome import (
    BM25,
    DOMAINS,
    aggregate,
    arborvault_rankings,
    check_source,
    load_book,
    paired_bootstrap,
    query_metrics,
    ranking,
    read_json,
    write_json,
)

SYSTEMS = (
    "bm25_content",
    "bm25_title",
    "e5_content",
    "arborvault_auto",
    "arborvault_navigation",
    "stair_generate",
    "stair_constrained",
    "stair_lora_generate",
    "stair_lora_constrained",
)
LORA_SYSTEMS = {"stair_lora_generate", "stair_lora_constrained"}
LLM_SYSTEMS = {"stair_generate", "stair_constrained"} | LORA_SYSTEMS


def run_name(system, model, adapter=None):
    name = system + ("__" + model.replace("/", "--") if model else "")
    return name + ("__" + adapter if adapter else "")


def adapter_folder(args, domain):
    return Path(args.adapters) / args.model.replace("/", "--") / args.adapter / domain


def runtime():
    info = {"python": sys.version.split()[0], "platform": platform.platform()}
    try:
        import torch
        import transformers

        info |= {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
    except ImportError:
        pass
    return info


def score_book(system, config, root, domain, split, chat, adapter=None):
    leaves, queries = load_book(root, domain, split)
    titles = [leaf["title"] for leaf in leaves]
    book = config["books"][domain]
    settings = config["systems"]
    extras = [{} for _ in queries]
    if system in {"bm25_content", "bm25_title"}:
        fields = (
            [leaf["title"] + "\n" + leaf["content"] for leaf in leaves]
            if system == "bm25_content"
            else titles
        )
        index = BM25(fields, settings[system]["k1"], settings[system]["b"])
        rankings = [ranking(index.scores(q["query"])) for q in queries]
    elif system == "e5_content":
        from arborvault.searchtome_models import e5_rankings

        rankings, _ = e5_rankings(settings["e5_content"], leaves, queries)
    elif system in {"arborvault_auto", "arborvault_navigation"}:
        mode = system.split("_", 1)[1]
        results = arborvault_rankings(book, leaves, queries, mode, settings[system]["k"])
        rankings = [r.pop("ranking") for r in results]
        extras = results
    else:
        from arborvault.searchtome_models import (
            stair_constrained_rankings,
            stair_generate_rankings,
            stair_lora_constrained_rankings,
        )

        if adapter:
            chat.use_adapter(adapter)
        if system in {"stair_generate", "stair_lora_generate"}:
            results = stair_generate_rankings(chat, book, titles, queries)
        elif system == "stair_lora_constrained":
            results = stair_lora_constrained_rankings(chat, book, titles, queries)
        else:
            results = stair_constrained_rankings(chat, book, titles, queries)
        rankings = [r.pop("ranking") for r in results]
        extras = results
    rows = []
    for query, ranked, extra in zip(queries, rankings, extras, strict=True):
        row = {
            "id": query["id"],
            "domain": domain,
            "gold": query["gold"],
            "ranking": ranked[:10],
            "metrics": query_metrics(ranked, query["gold"]),
        }
        if "strict" in extra:
            extra = dict(extra)
            extra["strict_metrics"] = query_metrics(extra.pop("strict"), query["gold"])
        rows.append(row | ({"extra": extra} if extra else {}))
    return rows


def load_chat(args, config):
    from arborvault.searchtome_models import ChatModel

    if args.model not in config["systems"]["llm_models"]:
        raise SystemExit("Model not declared in the configuration")
    return ChatModel(args.model, config["systems"]["llm_models"][args.model]["revision"])


def declared_adapter(args, config):
    adapters = config["systems"]["stair_lora"]["adapters"]
    if args.adapter not in adapters:
        raise SystemExit("Adapter not declared in the configuration")
    return adapters[args.adapter]


def questions_file(args, name, domain):
    return Path(args.questions) / name / f"{domain}.jsonl"


def command_questions(args, config):
    from arborvault.searchtome_models import ChatModel
    from arborvault.searchtome_questions import generation_jobs, parse_questions

    sets = config["systems"]["stair_lora"]["question_sets"]
    if args.set not in sets:
        raise SystemExit("Question set not declared in the configuration")
    settings = sets[args.set]
    root = check_source(config)
    domains = args.domains or DOMAINS
    for domain in domains:
        if questions_file(args, args.set, domain).exists():
            raise SystemExit(f"Refusing to overwrite {questions_file(args, args.set, domain)}")
    chat = ChatModel(settings["generator"], settings["revision"])
    for domain in domains:
        started = time.monotonic()
        leaves, _ = load_book(root, domain, "train")
        jobs = generation_jobs(
            config["books"][domain], leaves, settings["chunk_words"], settings["pairs_per_chunk"]
        )
        order = sorted(range(len(jobs)), key=lambda i: len(jobs[i][2][1]["content"]))
        rows, unusable = [], 0
        for offset in range(0, len(order), args.batch):
            group = [jobs[i] for i in order[offset : offset + args.batch]]
            outputs = chat.generate_batch([job[2] for job in group], settings["max_new_tokens"])
            for (leaf, chunk, _), raw in zip(group, outputs, strict=True):
                questions = parse_questions(raw)
                unusable += not questions
                for index, question in enumerate(questions):
                    rows.append(
                        {
                            "id": f"{args.set}/{domain}/{leaf}-{chunk}-{index}",
                            "leaf": leaf,
                            "chunk": chunk,
                            "query": question,
                        }
                    )
        rows.sort(key=lambda row: (row["leaf"], row["chunk"], row["id"]))
        output = questions_file(args, args.set, domain)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            encoding="utf-8",
            newline="\n",
        )
        write_json(
            output.with_suffix(".meta.json"),
            {
                "set": args.set,
                "settings": settings,
                "chunks": len(jobs),
                "unusable_outputs": unusable,
                "questions": len(rows),
                "seconds": time.monotonic() - started,
                "runtime": runtime(),
            },
        )
        print(
            f"{domain}: {len(rows)} questions from {len(jobs)} chunks, "
            f"{unusable} unusable outputs, {time.monotonic() - started:.0f}s",
            flush=True,
        )


def command_train(args, config):
    from arborvault.searchtome_train import train_adapter

    if not args.model or not args.adapter:
        raise SystemExit("--model and --adapter are required")
    settings = declared_adapter(args, config)
    validation = config["systems"]["stair_lora"]["validation"]
    root = check_source(config)
    domains = args.domains or DOMAINS
    for domain in domains:
        if adapter_folder(args, domain).exists():
            raise SystemExit(f"Refusing to overwrite {adapter_folder(args, domain)}")
    chat = load_chat(args, config)
    for domain in domains:
        leaves, queries = load_book(root, domain, "train")
        titles = [leaf["title"] for leaf in leaves]
        extra = []
        if settings.get("extra_questions"):
            from arborvault.searchtome_questions import load_questions

            extra = load_questions(
                questions_file(args, settings["extra_questions"], domain), len(leaves)
            )
        print(f"{domain}: {len(queries)} training queries, {len(extra)} synthetic", flush=True)
        report = train_adapter(
            chat,
            config["books"][domain],
            titles,
            queries,
            settings,
            validation,
            adapter_folder(args, domain),
            log=lambda line: print(line, flush=True),
            token_budget=args.token_budget,
            extra=extra,
        )
        print(
            f"{domain}: best step {report['best_step']}/{report['steps_run']} "
            f"validation {report['best_validation_loss']:.4f} in {report['seconds']:.0f}s",
            flush=True,
        )


def command_run(args, config):
    if args.split == "test" and config["status"].startswith("DRAFT"):
        raise SystemExit("Refusing to score the test split while the protocol is a DRAFT")
    if (args.system in LLM_SYSTEMS) != bool(args.model):
        raise SystemExit("--model is required for STAIR systems and only for them")
    if (args.system in LORA_SYSTEMS) != bool(args.adapter):
        raise SystemExit("--adapter is required for LoRA systems and only for them")
    domains = args.domains or DOMAINS
    if args.adapter:
        declared_adapter(args, config)
        missing = [d for d in domains if not adapter_folder(args, d).is_dir()]
        if missing:
            raise SystemExit(f"Adapter not trained for: {', '.join(missing)}")
    root = check_source(config)
    name = run_name(args.system, args.model, args.adapter)
    output = Path(args.output) / args.split / (name + ".jsonl")
    if output.exists():
        raise SystemExit(f"Refusing to overwrite {output}")
    chat = load_chat(args, config) if args.model else None
    started = time.monotonic()
    rows = []
    for domain in domains:
        book_started = time.monotonic()
        adapter = adapter_folder(args, domain) if args.adapter else None
        rows.extend(score_book(args.system, config, root, domain, args.split, chat, adapter))
        print(f"{domain}: {time.monotonic() - book_started:.1f}s", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
        newline="\n",
    )
    write_json(
        output.with_suffix(".meta.json"),
        {
            "system": args.system,
            "model": args.model,
            "adapter": args.adapter,
            "split": args.split,
            "domains": list(domains),
            "seconds": time.monotonic() - started,
            "runtime": runtime(),
            "source_revision": config["source"]["revision"],
        },
    )
    summary = aggregate(rows)
    print(json.dumps({"macro": summary["macro"], "queries": summary["queries"]}, indent=2))


def command_summarize(args, config):
    folder = Path(args.output) / args.split
    runs = {
        p.stem: [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()]
        for p in sorted(folder.glob("*.jsonl"))
    }
    if "bm25_content" not in runs:
        raise SystemExit("bm25_content is the reference system and must be scored first")
    report = {"split": args.split, "systems": {}}
    for name, rows in runs.items():
        entry = aggregate(rows)
        for other in ("bm25_content", "e5_content"):
            if name != other and other in runs:
                entry["versus_" + other] = {
                    metric: paired_bootstrap(rows, runs[other], metric, **config["bootstrap_args"])
                    for metric in ("recall@1", "recall@3")
                }
        strict = [r for r in rows if "strict_metrics" in r.get("extra", {})]
        if strict:
            entry["stair_strict_macro"] = aggregate(
                [r | {"metrics": r["extra"]["strict_metrics"]} for r in strict]
            )["macro"]
            predicted = sum(len(r["ranking"]) + r["extra"]["hallucinations"] for r in strict)
            entry["hallucination_rate"] = sum(r["extra"]["hallucinations"] for r in strict) / max(
                predicted, 1
            )
            entry["unparsed_outputs"] = sum(not r["extra"]["parsed"] for r in strict)
        report["systems"][name] = entry
    write_json(folder / "summary.json", report)
    width = max(len(n) for n in runs)
    print(f"{'system':{width}}  R@1 macro  R@3 macro  nDCG@3  R@1 micro  dR@1 vs BM25 [95%]")
    for name, entry in report["systems"].items():
        macro, micro = entry["macro"], entry["micro"]
        delta = entry.get("versus_bm25_content", {}).get("recall@1")
        interval = (
            f"{delta['difference']:+.3f} [{delta['interval95'][0]:+.3f}, "
            f"{delta['interval95'][1]:+.3f}]"
            if delta
            else "reference"
        )
        print(
            f"{name:{width}}  {macro['recall@1']:.3f}      {macro['recall@3']:.3f}      "
            f"{macro['ndcg@3']:.3f}   {micro['recall@1']:.3f}      {interval}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["check", "questions", "train", "run", "summarize"])
    parser.add_argument("--config", default="configs/searchtome-v1.json")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--system", choices=SYSTEMS)
    parser.add_argument("--model")
    parser.add_argument("--adapter", help="adapter declared under systems.stair_lora.adapters")
    parser.add_argument("--adapters", default="data/adapters/searchtome-v1")
    parser.add_argument("--set", help="question set under stair_lora.question_sets")
    parser.add_argument("--questions", default="data/derived/searchtome-v1/questions")
    parser.add_argument("--batch", type=int, default=24, help="questions: prompts per batch")
    parser.add_argument(
        "--token-budget",
        type=int,
        default=2200,
        help="train only: tokens held with gradients at once; sized for the GPU memory",
    )
    parser.add_argument("--domains", nargs="*", choices=DOMAINS)
    parser.add_argument("--output", default="data/runs/searchtome-v1")
    args = parser.parse_args()
    config = read_json(args.config)
    config["bootstrap_args"] = {
        "replicates": config["bootstrap"]["replicates"],
        "seed": config["bootstrap"]["seed"],
    }
    if args.command == "check":
        root = check_source(config)
        for domain in DOMAINS:
            counts = {s: len(load_book(root, domain, s)[1]) for s in ("train", "dev", "test")}
            print(domain, len(load_book(root, domain, "dev")[0]), "leaves", counts)
    elif args.command == "questions":
        command_questions(args, config)
    elif args.command == "train":
        command_train(args, config)
    elif args.command == "run":
        if not args.system:
            raise SystemExit("--system is required")
        command_run(args, config)
    else:
        command_summarize(args, config)


if __name__ == "__main__":
    main()
