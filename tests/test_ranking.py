import httpx
import pytest
from fastapi.testclient import TestClient

from arborvault.api import create_app
from arborvault.ranker_api import create_ranker_app
from arborvault.ranker_client import HttpRanker
from arborvault.ranking import Pipeline
from arborvault.retrieval import tokens
from arborvault.storage import MemoryStore

KEY_A = "synthetic-test-credential-a-000000"
KEY_B = "synthetic-test-credential-b-000000"
KEYS = [
    {"key": KEY_A, "tenant": "a", "namespaces": ["demo"], "permissions": ["read", "write"]},
    {"key": KEY_B, "tenant": "b", "namespaces": ["demo"], "permissions": ["read", "write"]},
]
TEXT = (
    b"# Guide\n## Backups\nBackups are kept for thirty days.\n"
    b"## Access\nAccess tokens expire after one day.\n"
    b"## Billing\nInvoices are sent every month."
)
INDEX = "a" * 64
TOKEN = "synthetic-ranker-credential-000000"


class WordEmbedder:
    """A stand-in for a dense model: shared words between question and passage."""

    def encode_documents(self, passages):
        return [set(tokens(title + " " + chunk)) for title, chunk in passages]

    def scores(self, handle, query):
        words = set(tokens(query))
        return [len(words & passage) for passage in handle]


class KeywordReader:
    """A stand-in for a reader model: it likes passages that contain one keyword."""

    def __init__(self, keyword):
        self.keyword, self.seen = keyword, []

    def score(self, pairs):
        self.seen.extend(pairs)
        return [5.0 if self.keyword in text.casefold() else -1.0 for _, text in pairs]


SECTIONS = [
    {"id": "s1", "title": "Backups", "content": "Backups are kept for thirty days."},
    {"id": "s2", "title": "Access", "content": "Access tokens expire after one day."},
    {"id": "s3", "title": "Billing", "content": "Invoices are sent every month."},
]


def test_the_reader_orders_what_the_first_stage_proposes():
    reader = KeywordReader("invoices")
    pipeline = Pipeline(WordEmbedder(), reader)
    index = pipeline.index(SECTIONS)
    ranked = pipeline.rank(index, "how long are backups kept", 3)
    assert [identity for identity, _ in ranked] == ["s3", "s1", "s2"]
    assert ranked[0][1] == 5.0
    assert {text for _, text in reader.seen} == {
        "Backups\nBackups are kept for thirty days.",
        "Access\nAccess tokens expire after one day.",
        "Billing\nInvoices are sent every month.",
    }


def test_without_a_reader_the_proposals_are_fused_and_extra_proposers_count():
    pipeline = Pipeline(WordEmbedder())
    index = pipeline.index(SECTIONS)
    assert pipeline.rank(index, "how long are backups kept", 1)[0][0] == "s1"
    selector = Pipeline(
        WordEmbedder(), KeywordReader("month"), proposers=[lambda index, query: [2]], pool=1
    )
    ranked = selector.rank(selector.index(SECTIONS), "backups", 2)
    assert [identity for identity, _ in ranked] == ["s3", "s1"]
    with pytest.raises(ValueError):
        pipeline.index([])


def test_the_ranker_service_indexes_ranks_evicts_and_checks_its_token():
    app = create_ranker_app(Pipeline(WordEmbedder()), token=TOKEN, capacity=1)
    with TestClient(app) as client:
        assert client.put(f"/v1/indexes/{INDEX}", json={"sections": SECTIONS}).status_code == 401
        client.headers["Authorization"] = "Bearer " + TOKEN
        body = {"query": "access tokens", "k": 2}
        assert client.post(f"/v1/indexes/{INDEX}/rank", json=body).status_code == 404
        assert client.put(f"/v1/indexes/{INDEX}", json={"sections": SECTIONS}).status_code == 204
        results = client.post(f"/v1/indexes/{INDEX}/rank", json=body).json()["results"]
        assert results[0]["id"] == "s2" and len(results) == 2
        other = "b" * 64
        assert client.put(f"/v1/indexes/{other}", json={"sections": SECTIONS}).status_code == 204
        assert client.post(f"/v1/indexes/{INDEX}/rank", json=body).status_code == 404
        assert client.put("/v1/indexes/short", json={"sections": SECTIONS}).status_code == 422
        assert client.get("/healthz").json() == {"status": "ok", "indexes": 1}


def test_neither_side_starts_without_the_shared_token(monkeypatch):
    for token in ("", "secret"):
        with pytest.raises(RuntimeError, match="RANKER_TOKEN"):
            with TestClient(create_ranker_app(Pipeline(WordEmbedder()), token=token)):
                pass
    monkeypatch.setenv("RANKER_URL", "http://ranker:8002")
    monkeypatch.delenv("RANKER_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="RANKER_TOKEN"):
        with TestClient(create_app(MemoryStore(), KEYS)):
            pass
    monkeypatch.setenv("RANKER_TOKEN", TOKEN)
    with TestClient(create_app(MemoryStore(), KEYS)) as client:
        assert client.app.state.ranker.token == TOKEN


@pytest.fixture
def service():
    with TestClient(create_ranker_app(Pipeline(WordEmbedder()), token=TOKEN)) as client:
        yield client


def engine(ranker):
    client = TestClient(create_app(MemoryStore(), KEYS, ranker=ranker))
    client.headers["Authorization"] = "Bearer " + KEY_A
    return client


def upload(client):
    response = client.post(
        "/v1/namespaces/demo/documents",
        content=TEXT,
        params={"filename": "guide.md", "source_key": "guide", "title": "Guide"},
    )
    return response.json()["document"]["id"]


def test_the_engine_ranks_the_sections_of_one_document_through_the_service(service):
    with engine(HttpRanker("http://testserver", TOKEN, client=service)) as client:
        document = upload(client)
        address = f"/v1/namespaces/demo/documents/{document}/query"
        result = client.post(address, json={"query": "when do access tokens expire", "k": 2})
        body = result.json()
        assert result.status_code == 200 and len(body["hits"]) == 2
        first = body["hits"][0]
        assert first["text"] == "Access tokens expire after one day."
        assert first["method"] == "ranker" and first["document_id"] == document
        assert first["citation"]["source_key"] == "guide"
        assert body["fallback_used"] is False and body["trace"][0]["ranker"] is True
        assert body["trace"][0]["sources"] == ["dense", "bm25"]
        assert service.get("/healthz").json()["indexes"] == 1
        # A new revision is a new index: the old one is never asked again.
        client.post(
            "/v1/namespaces/demo/documents",
            content=TEXT.replace(b"one day", b"two hours"),
            params={"filename": "guide.md", "source_key": "guide", "title": "Guide"},
        )
        again = client.post(address, json={"query": "access tokens", "k": 1}).json()
        assert "two hours" in again["hits"][0]["text"]
        assert service.get("/healthz").json()["indexes"] == 2
        missing = "00000000-0000-0000-0000-000000000000"
        url = f"/v1/namespaces/demo/documents/{missing}/query"
        assert client.post(url, json={"query": "x"}).status_code == 404
        assert client.post(address, json={"query": "x", "mode": "auto"}).status_code == 422
        # Another tenant cannot rank a document it cannot read.
        client.headers["Authorization"] = "Bearer " + KEY_B
        assert client.post(address, json={"query": "access"}).status_code == 404


def test_without_a_ranker_the_endpoint_says_so_and_a_failing_ranker_falls_back():
    with engine(None) as client:
        document = upload(client)
        address = f"/v1/namespaces/demo/documents/{document}/query"
        assert client.post(address, json={"query": "backups"}).status_code == 501

    class Down:
        def rank(self, key, query, k, sections):
            raise httpx.ConnectError("ranker unreachable")

    with engine(Down()) as client:
        document = upload(client)
        address = f"/v1/namespaces/demo/documents/{document}/query"
        body = client.post(address, json={"query": "monthly invoices", "k": 3}).json()
        assert body["fallback_used"] is True and body["fallback_reason"] == "ranker_error"
        assert body["hits"][0]["text"] == "Invoices are sent every month."
        assert {hit["method"] for hit in body["hits"]} == {"lexical"}

    class Confused:
        def rank(self, key, query, k, sections):
            return [("not-a-node-of-this-document", 1.0)], ["dense"]

    with engine(Confused()) as client:
        document = upload(client)
        address = f"/v1/namespaces/demo/documents/{document}/query"
        body = client.post(address, json={"query": "backups kept"}).json()
        assert body["fallback_reason"] == "ranker_error" and body["hits"]
