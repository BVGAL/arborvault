"""SearchTome v1: locate the answering leaf section of a book (the STAIR task).

Lexical systems, the unchanged ArborVault engine, STAIR output parsing, metrics and a
section-clustered bootstrap. Model-based systems live in ``searchtome_models``.
"""

import ast
import hashlib
import json
import math
import random
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from .domain import Node
from .memory import MemoryStore
from .retrieval import TitleSelector, retrieve, tokens

DOMAINS = (
    "education",
    "finance",
    "law",
    "medicine",
    "natural_sciences",
    "social_sciences",
)
SPLITS = ("train", "dev", "test")
KS = (1, 3, 5, 10)
SECTION_NUMBER = re.compile(r"^(\d+(?:\.\d+)*)\.?\s")

# Verbatim from stair-clean src/stair/core/prompts.py (STAIR authors, released code).
SYSTEM_PROMPT = (
    "You are a helpful assistant tasked with selecting the most relevant "
    "sections from a book's table of contents that best answers a user query."
)
USER_PROMPT = (
    "Book: {title}\n"
    "Select all relevant sections from the table of contents below that can "
    "help answer the user query. Return the output only as a Python list of "
    "strings, where each string follows the format:\n"
    '"section_num title"\n'
    'Example Output: ["1.1 Section Name", "2.3 Another Section"]\n'
    "Do not include any explanations or additional text.\n\n"
    "Table of Contents:\n{toc}\n\n"
    "Query:\n{question}\n\n"
    "Relevant Sections:"
)


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def check_source(config, root=None):
    """Verify every pinned source file; refuse to run on a modified copy."""
    root = Path(root or config["source"]["local_path"])
    for name, expected in config["source"]["sha256"].items():
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing pinned SearchTome file: {path}")
        if file_hash(path) != expected:
            raise ValueError(f"SearchTome file changed: {name}")
    return root


def load_book(root, domain, split):
    leaves = read_jsonl(Path(root) / domain / "corpus.jsonl")
    titles = [leaf["title"] for leaf in leaves]
    if len(set(titles)) != len(titles):
        raise ValueError("Leaf titles must be unique within a book")
    index = {title: i for i, title in enumerate(titles)}
    queries = []
    for row in read_jsonl(Path(root) / domain / f"{split}.jsonl"):
        queries.append(
            {
                "id": f"{domain}/{split}/{row['query_id']}",
                "domain": domain,
                "query": row["query"],
                "gold": index[row["gold_doc_title"]],
            }
        )
    return leaves, queries


class BM25:
    """Okapi BM25 with ArborVault's tokenizer; deterministic ties by index."""

    def __init__(self, texts, k1=1.2, b=0.75):
        self.k1, self.b = k1, b
        self.docs = []
        frequency = defaultdict(int)
        for text in texts:
            counts = defaultdict(int)
            for token in tokens(text):
                counts[token] += 1
            self.docs.append((counts, sum(counts.values())))
            for token in counts:
                frequency[token] += 1
        n = len(texts)
        self.average = sum(length for _, length in self.docs) / max(n, 1)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in frequency.items()}

    def scores(self, query):
        wanted = set(tokens(query))
        values = []
        for counts, length in self.docs:
            norm = self.k1 * (1 - self.b + self.b * length / max(self.average, 1e-9))
            values.append(
                sum(
                    self.idf[t] * counts[t] * (self.k1 + 1) / (counts[t] + norm)
                    for t in wanted
                    if t in counts
                )
            )
        return values


def ranking(scores):
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


def section_number(title):
    match = SECTION_NUMBER.match(title)
    return match.group(1) if match else None


def build_tree(document_id, book_title, leaves):
    """Book root, chapters inferred from numbering, original leaves with full content.

    A leaf whose number prefixes other leaves (1.3 and 1.3.1) becomes their parent and
    keeps its own content. Missing ancestors become empty structural nodes.
    """
    nodes, by_number = [], {}

    def add(parent, title, content, locator):
        identity = str(uuid5(NAMESPACE_URL, f"{document_id}:{len(nodes)}"))
        path = (parent.path if parent else []) + [title]
        node = Node(
            identity, parent.id if parent else None, title, content, path, len(nodes), locator
        )
        nodes.append(node)
        return node

    root = add(None, book_title, "", {"kind": "book"})
    numbers = [section_number(leaf["title"]) for leaf in leaves]
    present = {n for n in numbers if n}
    for leaf_index, (leaf, number) in enumerate(zip(leaves, numbers, strict=True)):
        parent = root
        if number:
            parts = number.split(".")
            for depth in range(1, len(parts)):
                prefix = ".".join(parts[:depth])
                if prefix not in by_number:
                    if prefix in present:
                        break  # the real section will be created in corpus order
                    by_number[prefix] = add(parent, f"Chapter {prefix}", "", {"kind": "chapter"})
                parent = by_number[prefix]
        node = add(parent, leaf["title"], leaf["content"], {"kind": "leaf", "leaf": leaf_index})
        if number:
            by_number[number] = node
    return nodes


def arborvault_rankings(book_title, leaves, queries, mode, k=10):
    """Run the unchanged engine path: MemoryStore, retrieve(), TitleSelector."""
    store = MemoryStore()
    document_id = "searchtome-" + hashlib.sha256(book_title.encode()).hexdigest()[:16]
    nodes = build_tree(document_id, book_title, leaves)
    leaf_of = {n.id: n.locator["leaf"] for n in nodes if n.locator.get("kind") == "leaf"}
    store.upsert("eval", "book", document_id, book_title, None, "v1", lambda *_: nodes)
    results = []
    for query in queries:
        hits, trace, fallback, reason = retrieve(
            store, "eval", "book", query["query"], k, TitleSelector(), mode=mode
        )
        ranked = list(dict.fromkeys(leaf_of[n.id] for _, n, _, _ in hits if n.id in leaf_of))
        results.append(
            {"ranking": ranked, "fallback": fallback, "reason": reason, "levels": len(trace)}
        )
    return results


def normalize_title(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(text.replace("’", "'").replace("‘", "'").split()).strip(" .")


def toc_text(titles):
    # STAIR renders "section_num title"; SearchTome titles already carry the number.
    return "\n".join(titles)


def stair_messages(book_title, titles, question):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": USER_PROMPT.format(
                title=book_title, toc=toc_text(titles), question=question
            ),
        },
    ]


def parse_generation(raw, titles):
    """Return lenient ranking, STAIR-strict ranking and the hallucination count."""
    strict_index = {t: i for i, t in enumerate(titles)}
    normalized = {normalize_title(t): i for i, t in enumerate(titles)}
    by_number = defaultdict(list)
    for i, t in enumerate(titles):
        if section_number(t):
            by_number[section_number(t)].append(i)
    try:
        entries = ast.literal_eval(raw.strip())
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return {"ranking": [], "strict": [], "hallucinations": 1, "parsed": False}
    if not isinstance(entries, list):
        return {"ranking": [], "strict": [], "hallucinations": 1, "parsed": False}
    lenient, strict, hallucinations = [], [], 0
    for entry in entries:
        if not isinstance(entry, str):
            hallucinations += 1
            continue
        if entry in strict_index:
            strict.append(strict_index[entry])
        match = normalized.get(normalize_title(entry))
        if match is None:
            number = section_number(entry.strip() + " ")
            candidates = by_number.get(number, []) if number else []
            match = candidates[0] if len(candidates) == 1 else None
        if match is None:
            hallucinations += 1
        else:
            lenient.append(match)
    return {
        "ranking": list(dict.fromkeys(lenient)),
        "strict": list(dict.fromkeys(strict)),
        "hallucinations": hallucinations,
        "parsed": True,
    }


def query_metrics(ranked, gold):
    ranked = list(dict.fromkeys(ranked))
    position = ranked.index(gold) + 1 if gold in ranked else None
    values = {f"recall@{k}": float(position is not None and position <= k) for k in KS}
    values["ndcg@3"] = 1 / math.log2(position + 1) if position and position <= 3 else 0.0
    values["mrr@10"] = 1 / position if position and position <= 10 else 0.0
    return values


def aggregate(rows):
    """Macro (book-weighted) and micro (query-weighted) means of every metric."""
    by_domain = defaultdict(list)
    for row in rows:
        by_domain[row["domain"]].append(row["metrics"])
    names = sorted(rows[0]["metrics"])
    per_book = {
        d: {m: sum(v[m] for v in values) / len(values) for m in names} | {"queries": len(values)}
        for d, values in sorted(by_domain.items())
    }
    macro = {m: sum(b[m] for b in per_book.values()) / len(per_book) for m in names}
    micro = {m: sum(r["metrics"][m] for r in rows) / len(rows) for m in names}
    return {"macro": macro, "micro": micro, "per_book": per_book, "queries": len(rows)}


def paired_bootstrap(rows_a, rows_b, metric, replicates=5000, seed=42):
    """Macro difference A - B, resampling gold sections within each book."""
    b_by_id = {r["id"]: r for r in rows_b}
    clusters = defaultdict(lambda: defaultdict(list))
    for row in rows_a:
        other = b_by_id[row["id"]]
        delta = row["metrics"][metric] - other["metrics"][metric]
        clusters[row["domain"]][row["gold"]].append(delta)
    books = {d: list(c.values()) for d, c in sorted(clusters.items())}

    def macro(sample):
        means = []
        for groups in sample.values():
            values = [v for g in groups for v in g]
            means.append(sum(values) / len(values))
        return sum(means) / len(means)

    observed = macro(books)
    rng = random.Random(seed)
    draws = sorted(
        macro({d: [rng.choice(groups) for _ in groups] for d, groups in books.items()})
        for _ in range(replicates)
    )
    low, high = draws[int(0.025 * replicates)], draws[int(0.975 * replicates) - 1]
    return {"difference": observed, "interval95": [low, high], "replicates": replicates}
