"""A per-document STAIR selector as one more source of proposals for the ranker.

STAIR fine-tunes a small language model on one document, so that it reads a question
and the table of contents and names the section that answers it. Here that model is
optional equipment: a document version that was prepared (``stair_prepare``) has a
folder named after its index key, holding a LoRA adapter and ``meta.json``. For such
a document the selector proposes sections next to dense retrieval and BM25; for any
other document it proposes nothing. Imports torch lazily.
"""

import json
import re
from pathlib import Path

KEY = re.compile(r"[a-f0-9]{64}")

# The base model and training recipe selected on SearchTome v1 (adapter ``a3`` of
# configs/searchtome-v1.json). Questions are written from the document itself, with
# STAIR's question-generation prompt.
STAIR = {
    "model": "Qwen/Qwen3-1.7B",
    "revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
    "adapter": {
        "selection": "validation_accuracy",
        "rank": 32,
        "alpha": 64,
        "dropout": 0.1,
        "target_modules": [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "down_proj",
            "up_proj",
        ],
        "learning_rate": 0.0002,
        "lr_schedule": "constant_with_warmup",
        "warmup_steps": 20,
        "weight_decay": 0.05,
        "betas": [0.9, 0.95],
        "eps": 1e-10,
        "max_grad_norm": 1.0,
        "epochs": 10,
        "examples_per_step": 16,
        "eval_interval": 30,
        "early_stopping_patience": 5,
        "max_seq_length": 2048,
        "seed": 42,
    },
    "validation": {"fraction": 0.1, "seed": 42},
    "questions": {
        "model": "Qwen/Qwen3-1.7B",
        "revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        "chunk_words": 200,
        "pairs_per_chunk": 6,
        "max_new_tokens": 700,
        "batch": 8,
    },
}


def toc_lines(titles):
    """One distinct single-line entry per section: the table of contents the model reads.

    The model answers with one of these lines, so two sections cannot share one. A
    repeated title gets its occurrence number.
    """
    lines, used = [], set()
    for title in titles:
        base = " ".join(title.split()) or "Untitled"
        line, count = base, 1
        while line in used:
            count += 1
            line = f"{base} ({count})"
        used.add(line)
        lines.append(line)
    return lines


class ChatScorer:
    """The base model with one document's adapter at a time."""

    def __init__(self, settings=STAIR, device="cuda", batch=8):
        self.model, self.revision = settings["model"], settings["revision"]
        self.device, self.batch, self.chat, self.loaded = device, batch, None, None

    def rank(self, adapter, meta, query):
        """Every section position, most likely first, for one question."""
        from .searchtome_models import ChatModel, stair_lora_constrained_rankings

        if self.chat is None:
            self.chat = ChatModel(self.model, self.revision, self.device)
        if self.loaded != str(adapter):
            self.chat.use_adapter(adapter)
            self.loaded = str(adapter)
        rows = stair_lora_constrained_rankings(
            self.chat, meta["title"], meta["toc"], [{"query": query}], self.batch
        )
        return rows[0]["ranking"]


class StairProposer:
    """Proposals of the prepared selector of a document version, if there is one."""

    name = "stair"

    def __init__(self, folder, scorer):
        self.folder, self.scorer, self.last = Path(folder), scorer, (None, None)

    def meta(self, index):
        """What ``stair_prepare`` recorded for this index, or None if it does not apply."""
        if not KEY.fullmatch(index.key):
            return None
        if self.last[0] != index.key:
            path = self.folder / index.key / "meta.json"
            if not path.is_file():
                return None  # not cached: the document may be prepared later
            self.last = (index.key, json.loads(path.read_text(encoding="utf-8")))
        meta = self.last[1]
        same_model = (meta.get("model"), meta.get("revision")) == (
            self.scorer.model,
            self.scorer.revision,
        )
        same_toc = meta.get("toc") == toc_lines([s.title for s in index.sections])
        return meta if same_model and same_toc else None

    def __call__(self, index, query):
        meta = self.meta(index)
        if meta is None:
            return []
        return self.scorer.rank(self.folder / index.key, meta, query)
