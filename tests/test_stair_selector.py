import json

import pytest
from fastapi.testclient import TestClient

from arborvault.api import create_app
from arborvault.ranker_api import create_ranker_app
from arborvault.ranker_client import HttpRanker
from arborvault.ranking import Pipeline
from arborvault.retrieval import tokens
from arborvault.searchtome import read_json
from arborvault.stair_prepare import fetch_document, prepare_document, written_questions
from arborvault.stair_selector import STAIR, StairProposer, toc_lines
from arborvault.storage import MemoryStore

KEY_A = "synthetic-test-credential-a-000000"
KEY_B = "synthetic-test-credential-b-000000"
TOKEN = "synthetic-ranker-credential-000000"
KEYS = [
    {"key": KEY_A, "tenant": "a", "namespaces": ["demo"], "permissions": ["read", "write"]},
    {"key": KEY_B, "tenant": "b", "namespaces": ["demo"], "permissions": ["read", "write"]},
]
TEXT = (
    b"# Guide\n## Backups\nBackups are kept for thirty days.\n"
    b"## Access\nAccess tokens expire after one day.\n"
    b"## Billing\nInvoices are sent every month."
)


class WordEmbedder:
    def encode_documents(self, passages):
        return [set(tokens(title + " " + chunk)) for title, chunk in passages]

    def scores(self, handle, query):
        words = set(tokens(query))
        return [len(words & passage) for passage in handle]


class Writer:
    """A stand-in for the model that writes questions: three per chunk."""

    def __init__(self, loaded, pairs=3):
        self.loaded, self.pairs = loaded, pairs

    def generate_batch(self, conversations, max_new_tokens):
        outputs = []
        for messages in conversations:
            section = messages[1]["content"].split("Section: ")[1].split("\n")[0]
            entries = [
                {"question": f"Question {n} about {section}?", "answer": "x"}
                for n in range(self.pairs)
            ]
            outputs.append(json.dumps(entries))
        return outputs


class Scorer:
    """A stand-in for the trained selector: it always names the Billing section."""

    model, revision = STAIR["model"], STAIR["revision"]

    def __init__(self):
        self.adapters = []

    def rank(self, adapter, meta, query):
        self.adapters.append(adapter.name)
        billing = next(i for i, line in enumerate(meta["toc"]) if "Billing" in line)
        return [billing] + [i for i in range(len(meta["toc"])) if i != billing]


def fakes(pairs=3):
    loaded, trained = [], []

    def load(model, revision):
        loaded.append((model, revision))
        return Writer(loaded, pairs)

    def train(chat, title, lines, queries, adapter, validation, output, log, **options):
        trained.append({"title": title, "lines": lines, "queries": queries, "options": options})
        (output / "adapter_config.json").write_text("{}", encoding="utf-8")
        return {"best_validation_accuracy": 0.5}

    return load, train, loaded, trained


def test_the_defaults_are_the_recipe_selected_on_searchtome():
    config = read_json("configs/searchtome-v1.json")
    recipe = config["systems"]["stair_lora"]
    adapter = {k: v for k, v in recipe["adapters"]["a3"].items() if k != "note"}
    assert STAIR["adapter"] == adapter
    assert STAIR["revision"] == config["systems"]["llm_models"][STAIR["model"]]["revision"]
    assert STAIR["validation"] == {k: recipe["validation"][k] for k in ("fraction", "seed")}
    declared = recipe["question_sets"]["qa1"]
    for name in ("chunk_words", "pairs_per_chunk", "max_new_tokens"):
        assert STAIR["questions"][name] == declared[name]


def test_table_of_contents_lines_are_single_lines_and_distinct():
    assert toc_lines(["1.1 Soil", "1.2 Water"]) == ["1.1 Soil", "1.2 Water"]
    assert toc_lines(["Notes", "Notes\n", "Notes (2)", " "]) == [
        "Notes",
        "Notes (2)",
        "Notes (2) (2)",
        "Untitled",
    ]


def test_questions_are_recovered_from_outputs_that_are_not_one_list():
    one = '[{"question": "What is  loam?", "answer": "A soil."}]'
    assert written_questions(one) == ["What is loam?"]
    several = one + '\n\n[{"question": "Why \\"loam\\"?", "answer": "x"}]\n[{"question": "Cut o'
    assert written_questions(several) == ["What is loam?", 'Why "loam"?']
    assert written_questions("I cannot write questions.") == []


def document(key="c" * 64):
    return {
        "index": key,
        "title": "Guide",
        "sections": [
            {"id": "s1", "title": "Guide > Backups", "content": "Backups are kept."},
            {"id": "s2", "title": "Guide > Access", "content": "Tokens expire."},
            {"id": "s3", "title": "Guide > Billing", "content": "Invoices are sent."},
        ],
    }


def test_preparing_a_document_writes_questions_then_a_finished_folder(tmp_path):
    load, train, loaded, trained = fakes()
    meta = prepare_document(document(), tmp_path, load, train, log=lambda line: None, budget=7)
    folder = tmp_path / ("c" * 64)
    assert sorted(p.name for p in folder.iterdir()) == [
        "adapter_config.json",
        "meta.json",
        "questions.json",
    ]
    assert json.loads((folder / "meta.json").read_text(encoding="utf-8")) == meta
    assert meta["toc"] == ["Guide > Backups", "Guide > Access", "Guide > Billing"]
    assert meta["questions"] == 9 and meta["sections_with_questions"] == 3
    assert loaded == [(STAIR["model"], STAIR["revision"])]  # one model writes and learns
    run = trained[0]
    assert run["lines"] == meta["toc"] and run["options"] == {"budget": 7}
    assert {"query": "Question 0 about Guide > Access?", "gold": 1} in run["queries"]
    with pytest.raises(FileExistsError):
        prepare_document(document(), tmp_path, load, train, log=lambda line: None)


def test_a_failed_run_keeps_its_questions_and_leaves_no_selector(tmp_path):
    load, train, loaded, trained = fakes()

    def broken(*arguments, **options):
        raise RuntimeError("out of memory")

    with pytest.raises(RuntimeError):
        prepare_document(document(), tmp_path, load, broken, log=lambda line: None)
    assert not (tmp_path / ("c" * 64)).exists()
    other = STAIR | {"questions": STAIR["questions"] | {"model": "writer", "revision": "1"}}
    prepare_document(document(), tmp_path, load, train, settings=other, log=lambda line: None)
    # The second run reads the stored questions: no writer is loaded again.
    assert loaded == [(STAIR["model"], STAIR["revision"])] * 2 and len(trained) == 1
    load, train, loaded, trained = fakes(pairs=1)
    with pytest.raises(ValueError, match="Too few"):
        prepare_document(document("d" * 64), tmp_path, load, train, log=lambda line: None)
    with pytest.raises(ValueError, match="two sections"):
        prepare_document(
            document("e" * 64) | {"sections": document()["sections"][:1]}, tmp_path, load, train
        )


def test_a_prepared_document_gets_stair_proposals_and_other_documents_do_not(tmp_path):
    scorer = Scorer()
    pipeline = Pipeline(WordEmbedder(), proposers=[StairProposer(tmp_path, scorer)], pool=1)
    with (
        TestClient(create_ranker_app(pipeline, token=TOKEN)) as service,
        TestClient(
            create_app(MemoryStore(), KEYS, ranker=HttpRanker("http://x", TOKEN, client=service))
        ) as client,
    ):
        client.headers["Authorization"] = "Bearer " + KEY_A
        upload = {"filename": "guide.md", "source_key": "guide", "title": "Guide"}
        uploaded = client.post("/v1/namespaces/demo/documents", content=TEXT, params=upload)
        identity = uploaded.json()["document"]["id"]
        address = f"/v1/namespaces/demo/documents/{identity}/query"
        question = {"query": "how long are backups kept", "k": 3}

        before = client.post(address, json=question).json()
        assert before["trace"][0]["sources"] == ["dense", "bm25"]
        assert [hit["title"] for hit in before["hits"]] == ["Backups"]

        fetched = fetch_document(client, "demo", identity, KEY_A)
        assert [s["title"] for s in fetched["sections"]] == [
            "Guide > Guide > Backups",
            "Guide > Guide > Access",
            "Guide > Guide > Billing",
        ]
        load, train, _, _ = fakes()
        prepare_document(fetched, tmp_path, load, train, log=lambda line: None)

        after = client.post(address, json=question).json()
        assert after["trace"][0]["sources"] == ["dense", "stair", "bm25"]
        assert [hit["title"] for hit in after["hits"]] == ["Backups", "Billing"]
        assert scorer.adapters == [fetched["index"]]

        # A new version of the document is another index: its selector does not apply.
        client.post(
            "/v1/namespaces/demo/documents",
            content=TEXT.replace(b"one day", b"two hours"),
            params=upload,
        )
        assert client.post(address, json=question).json()["trace"][0]["sources"] == [
            "dense",
            "bm25",
        ]
        assert fetch_document(client, "demo", identity, KEY_A)["index"] != fetched["index"]
        # Another tenant cannot read the sections of a document it cannot read.
        other = client.get(
            f"/v1/namespaces/demo/documents/{identity}/sections",
            headers={"Authorization": "Bearer " + KEY_B},
        )
        assert other.status_code == 404


def test_a_selector_for_another_table_of_contents_or_model_is_ignored(tmp_path):
    load, train, _, _ = fakes()
    prepare_document(document(), tmp_path, load, train, log=lambda line: None)
    scorer = Scorer()
    pipeline = Pipeline(WordEmbedder(), proposers=[StairProposer(tmp_path, scorer)])
    index = pipeline.index(document()["sections"], "c" * 64)
    assert list(pipeline.proposals(index, "backups")) == ["dense", "stair", "bm25"]
    renamed = [s | {"title": s["title"].upper()} for s in document()["sections"]]
    assert "stair" not in pipeline.proposals(pipeline.index(renamed, "c" * 64), "backups")
    assert "stair" not in pipeline.proposals(pipeline.index(document()["sections"]), "backups")
    scorer.revision = "another"
    assert "stair" not in pipeline.proposals(index, "backups")
