"""The models behind the section ranker. Imports torch and transformers lazily.

Defaults are the models selected on SearchTome v1 development questions: a dense
retriever and a reader, both pinned by revision. Environment variables replace them.
"""

import os

from .ranking import Pipeline

DENSE = {
    "model": "Qwen/Qwen3-Embedding-0.6B",
    "revision": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
    "pooling": "last",
    "padding_side": "left",
    "query_prefix": (
        "Instruct: Given a web search query, retrieve relevant passages that answer the query\n"
        "Query:"
    ),
    "document_template": "{title}\n{chunk}",
    "max_length": 1024,
}
READER = {
    "model": "Alibaba-NLP/gte-reranker-modernbert-base",
    "revision": "f7481e6055501a30fb19d090657df9ec1f79ab2c",
    "kind": "pair",
    "max_length": 1024,
    "batch": 16,
}


class DenseEmbedder:
    def __init__(self, settings, device):
        from .searchtome_stage2 import Encoder

        self.settings, self.encoder = settings, Encoder(settings, device)

    def encode_documents(self, passages):
        template = self.settings["document_template"]
        return self.encoder.embed([template.format(title=t, chunk=c) for t, c in passages])

    def scores(self, handle, query):
        vector = self.encoder.embed([self.settings["query_prefix"] + query])
        return (vector @ handle.T)[0].tolist()


class PairReader:
    def __init__(self, settings, device):
        from .searchtome_stage2 import Reranker

        self.settings, self.reranker = settings, Reranker(settings, device)

    def score(self, pairs):
        return self.reranker.score(pairs, self.settings["batch"])


def default_pipeline():
    """The pipeline of the ranker service, from its environment."""
    import torch

    device = os.getenv("RANKER_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    dense = DENSE | {
        key: os.environ[name]
        for key, name in (("model", "RANKER_DENSE_MODEL"), ("revision", "RANKER_DENSE_REVISION"))
        if os.getenv(name)
    }
    reader = READER | {
        key: os.environ[name]
        for key, name in (("model", "RANKER_READER_MODEL"), ("revision", "RANKER_READER_REVISION"))
        if os.getenv(name)
    }
    use_reader = os.getenv("RANKER_READER", "on") != "off"
    proposers = []
    if os.getenv("RANKER_ADAPTERS"):  # documents prepared with arborvault-prepare
        from .stair_selector import ChatScorer, StairProposer

        proposers.append(StairProposer(os.environ["RANKER_ADAPTERS"], ChatScorer(device=device)))
    return Pipeline(
        DenseEmbedder(dense, device), PairReader(reader, device) if use_reader else None, proposers
    )
