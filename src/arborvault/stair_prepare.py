"""Prepare one document for the STAIR selector of the section ranker.

    ARBORVAULT_API_KEY=... arborvault-prepare --engine http://localhost:8000 \
        --namespace demo --document <id> --adapters /adapters

The command asks the engine for the sections of the document, writes training
questions from their text with a language model, fine-tunes a LoRA adapter that maps
a question to the section it was written from, and stores it under the index key of
that document version. The ranker picks it up on the next question. A new version of
the document has a new key and needs a new run. It needs a CUDA GPU.
"""

import argparse
import json
import os
import re
import shutil
import time
from pathlib import Path

from .searchtome_questions import generation_jobs, parse_questions
from .stair_selector import KEY, STAIR, toc_lines

QUESTION = re.compile(r'''"question"\s*:\s*"((?:[^"\\]|\\.)*)"''')


def written_questions(raw):
    """The questions of one model output, also when it is not the one list asked for.

    Small models often answer with several lists in a row, or stop inside the last
    entry. Every complete ``"question": "..."`` is still a usable question.
    """
    questions = parse_questions(raw)
    if not questions:
        found = []
        for text in QUESTION.findall(raw):
            try:
                found.append(" ".join(json.loads(f'"{text}"').split()))
            except ValueError:
                continue
        questions = list(dict.fromkeys(q for q in found if q))
    return questions


def training_questions(chat, title, lines, sections, settings, log=print):
    """Questions written from every chunk of every section: {"leaf", "chunk", "query"}."""
    leaves = [
        {"title": line, "content": section["content"]}
        for line, section in zip(lines, sections, strict=True)
    ]
    jobs = generation_jobs(title, leaves, settings["chunk_words"], settings["pairs_per_chunk"])
    # Similar lengths share a batch, so padding stays small.
    order = sorted(range(len(jobs)), key=lambda i: len(jobs[i][2][1]["content"]))
    rows, unusable = [], 0
    for offset in range(0, len(order), settings["batch"]):
        group = [jobs[i] for i in order[offset : offset + settings["batch"]]]
        outputs = chat.generate_batch([job[2] for job in group], settings["max_new_tokens"])
        for (leaf, chunk, _), raw in zip(group, outputs, strict=True):
            questions = written_questions(raw)
            unusable += not questions
            rows += [{"leaf": leaf, "chunk": chunk, "query": q} for q in questions]
        log(f"  questions: {min(offset + settings['batch'], len(jobs))}/{len(jobs)} chunks")
    rows.sort(key=lambda row: (row["leaf"], row["chunk"]))
    return rows, {"chunks": len(jobs), "unusable_outputs": unusable}


def prepare_document(document, folder, load, train=None, settings=STAIR, log=print, **options):
    """Write the selector of one document version to ``folder/<index key>``.

    ``document`` is what the engine returns for ``.../sections``. ``load(model,
    revision)`` returns a chat model. Questions are kept next to the unfinished
    adapter, so a run that failed while training does not write them again.
    """
    key, title, sections = document["index"], document["title"], document["sections"]
    if not KEY.fullmatch(key):
        raise ValueError("Invalid index key")
    lines = toc_lines([section["title"] for section in sections])
    if len(lines) < 2:
        raise ValueError("A selector needs a document with at least two sections")
    final = Path(folder) / key
    if final.exists():
        raise FileExistsError(f"{final} already holds a selector for this document version")
    work = Path(folder) / (key + ".partial")
    work.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    generator = settings["questions"]
    stored, chat = work / "questions.json", None
    if stored.is_file():
        questions = json.loads(stored.read_text(encoding="utf-8"))
    else:
        chat = load(generator["model"], generator["revision"])
        rows, counts = training_questions(chat, title, lines, sections, generator, log)
        questions = {"generator": generator, "rows": rows} | counts
        stored.write_text(json.dumps(questions, ensure_ascii=False), encoding="utf-8")
    rows = questions["rows"]
    covered = len({row["leaf"] for row in rows})
    log(f"{len(rows)} questions for {covered} of {len(lines)} sections")
    if len(rows) < 2 * len(lines) or covered < len(lines) / 2:
        raise ValueError("Too few usable questions to train a selector for this document")
    same = (generator["model"], generator["revision"]) == (settings["model"], settings["revision"])
    if chat is None or not same:
        chat = None  # release the generator before the base model is loaded
        chat = load(settings["model"], settings["revision"])
    if train is None:
        from .searchtome_train import train_adapter as train
    report = train(
        chat,
        title,
        lines,
        [{"query": row["query"], "gold": row["leaf"]} for row in rows],
        settings["adapter"],
        settings["validation"],
        work,
        log=log,
        **options,
    )
    meta = {
        "index": key,
        "title": title,
        "toc": lines,
        "model": settings["model"],
        "revision": settings["revision"],
        "questions": len(rows),
        "sections_with_questions": covered,
        "validation_accuracy": report["best_validation_accuracy"],
        "seconds": time.monotonic() - started,
    }
    (work / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    work.rename(final)  # the ranker only ever sees a finished folder
    return meta


def fetch_document(client, namespace, document, token):
    """The sections of a document and its index key, as the engine sends them to the ranker."""
    response = client.get(
        f"/v1/namespaces/{namespace}/documents/{document}/sections",
        headers={"Authorization": "Bearer " + token},
    )
    response.raise_for_status()
    return response.json()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--engine", required=True, help="address of the ArborVault API")
    parser.add_argument("--namespace", required=True)
    parser.add_argument("--document", required=True, help="document id")
    parser.add_argument("--adapters", default=os.getenv("RANKER_ADAPTERS"))
    parser.add_argument("--generator", help="model that writes the questions")
    parser.add_argument("--generator-revision")
    parser.add_argument("--token-budget", type=int, default=2200, help="lower it on a small GPU")
    parser.add_argument("--discard", action="store_true", help="drop an unfinished earlier run")
    args = parser.parse_args()
    if not args.adapters:
        raise SystemExit("--adapters or RANKER_ADAPTERS is required")
    if not os.getenv("ARBORVAULT_API_KEY"):
        raise SystemExit("Set ARBORVAULT_API_KEY to a credential that can read the document")
    if bool(args.generator) != bool(args.generator_revision):
        raise SystemExit("--generator and --generator-revision go together")
    import httpx
    import torch

    from .searchtome_models import ChatModel

    if not torch.cuda.is_available():
        raise SystemExit("Training a selector needs a CUDA GPU and none is visible here")
    with httpx.Client(base_url=args.engine, timeout=120) as client:
        document = fetch_document(
            client, args.namespace, args.document, os.environ["ARBORVAULT_API_KEY"]
        )
    settings = STAIR
    if args.generator:
        questions = STAIR["questions"] | {
            "model": args.generator,
            "revision": args.generator_revision,
        }
        settings = STAIR | {"questions": questions}
    if args.discard:
        shutil.rmtree(Path(args.adapters) / (document["index"] + ".partial"), ignore_errors=True)
    print(f"{document['title']}: {len(document['sections'])} sections", flush=True)
    try:
        meta = prepare_document(
            document,
            args.adapters,
            ChatModel,
            settings=settings,
            log=lambda line: print(line, flush=True),
            token_budget=args.token_budget,
        )
    except (FileExistsError, ValueError) as error:
        raise SystemExit(str(error)) from None
    print(
        f"selector ready in {meta['seconds']:.0f}s: {meta['questions']} questions, "
        f"{meta['validation_accuracy']:.3f} of the held-out ones answered exactly",
        flush=True,
    )


if __name__ == "__main__":
    main()
