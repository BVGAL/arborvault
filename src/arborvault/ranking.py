"""Rank the sections of one document for a question.

The engine asks a ranker "which sections answer this?" and does not know how it works
inside. This module is the pipeline behind that question, with no model dependency:

1. dense retrieval and BM25 each propose their best sections;
2. optional extra proposers (a per-document STAIR selector) add theirs;
3. a reader model scores the question against the text of every proposed section and
   orders them. Without a reader, the proposals are fused by reciprocal rank.

Models are passed in as small objects, so tests use fakes and the real ones live in
``ranker_models``.
"""

from dataclasses import dataclass, field

from .searchtome import BM25, ranking
from .searchtome_fusion import reciprocal_rank_fusion
from .searchtome_stage2 import chunk_passages, rerank_order, union


@dataclass(frozen=True)
class Section:
    id: str
    title: str
    content: str


@dataclass
class Index:
    """What is computed once per document version and reused for every question."""

    sections: list
    passages: list  # (title, chunk) pairs
    owner: list  # position of the section each passage belongs to
    dense: object  # whatever the embedder returned for the passages
    bm25: BM25
    by_section: dict = field(default_factory=dict)
    key: str = ""  # names the document version; proposers find their own data by it


class Pipeline:
    """Dense retrieval plus BM25, then a reader over the proposed sections.

    ``embedder`` has ``encode_documents(passages)`` and ``scores(handle, query)`` (one
    score per passage). ``reader`` has ``score(pairs)`` for (question, text) pairs, or
    is None. ``proposers`` are callables ``(index, query) -> section positions`` with
    an optional ``name``; one that has nothing to say about a document returns no
    positions.
    """

    def __init__(
        self, embedder, reader=None, proposers=(), chunk_words=256, stride_words=200, pool=10
    ):
        self.embedder, self.reader, self.proposers = embedder, reader, tuple(proposers)
        self.chunk_words, self.stride_words, self.pool = chunk_words, stride_words, pool

    def index(self, sections, key=""):
        sections = [s if isinstance(s, Section) else Section(**s) for s in sections]
        if not sections:
            raise ValueError("A document needs at least one section with text")
        leaves = [{"title": s.title, "content": s.content} for s in sections]
        passages, owner = chunk_passages(leaves, self.chunk_words, self.stride_words)
        by_section = {}
        for (title, chunk), position in zip(passages, owner, strict=True):
            by_section.setdefault(position, []).append(title + "\n" + chunk)
        return Index(
            sections=sections,
            passages=passages,
            owner=owner,
            dense=self.embedder.encode_documents(passages),
            bm25=BM25([s.title + "\n" + s.content for s in sections]),
            by_section=by_section,
            key=key,
        )

    def proposals(self, index, query):
        """Ranked section positions of every first-stage source that has some, by name."""
        best = [float("-inf")] * len(index.sections)
        for position, score in zip(
            index.owner, self.embedder.scores(index.dense, query), strict=True
        ):
            best[position] = max(best[position], score)
        lists = {"dense": ranking(best)}
        for propose in self.proposers:
            lists[getattr(propose, "name", "extra")] = list(propose(index, query))
        lists["bm25"] = ranking(index.bm25.scores(query))
        return {name: ranked[: self.pool] for name, ranked in lists.items() if ranked}

    def rank(self, index, query, k):
        """The k best sections as (section id, score), best first."""
        return self.rank_detail(index, query, k)[0]

    def rank_detail(self, index, query, k):
        """``rank`` plus the names of the sources that proposed sections."""
        named = self.proposals(index, query)
        lists = list(named.values())
        if self.reader is None:
            order = reciprocal_rank_fusion(lists, 1)
            scores = {position: 1.0 / (1 + place) for place, position in enumerate(order)}
        else:
            pool = union(lists)
            pairs = [(query, text) for position in pool for text in index.by_section[position]]
            values = iter(self.reader.score(pairs))
            scores = {
                position: max(next(values) for _ in index.by_section[position]) for position in pool
            }
            order = rerank_order(pool, scores)
        results = [(index.sections[position].id, float(scores[position])) for position in order[:k]]
        return results, list(named)
