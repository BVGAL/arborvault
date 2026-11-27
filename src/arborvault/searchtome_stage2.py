"""SearchTome v1 phase 4 (development): other dense retrievers and a second stage.

See docs/searchtome-v1-phase4-development.md. Dense models are run on the same
passages as ``e5_content``; a reranker reads the question with each passage of a
pool of candidate leaves. Imports torch/transformers lazily.
"""


def chunk_passages(leaves, size, stride):
    """(title, chunk) passages of every leaf and the leaf each belongs to.

    The chunking of ``e5_content``: windows of ``size`` words every ``stride`` words,
    plus a last window aligned to the end of the leaf.
    """
    passages, owner = [], []
    for index, leaf in enumerate(leaves):
        words = leaf["content"].split()
        starts = range(0, max(len(words) - size, 0) + 1, stride) if words else [0]
        last = None
        for start in list(starts) + [max(len(words) - size, 0)]:
            if start == last:
                continue
            last = start
            passages.append((leaf["title"], " ".join(words[start : start + size])))
            owner.append(index)
    return passages, owner


def union(lists):
    """Leaves of several ranked lists, each once, in order of first appearance."""
    return list(dict.fromkeys(leaf for ranked in lists for leaf in ranked))


def rerank_order(pool, scores):
    """Pool leaves by reranker score; equal scores keep the order of the pool."""
    return sorted(pool, key=lambda leaf: (-scores[leaf], pool.index(leaf)))


class Encoder:
    """One embedding model, in float32, with the pooling and prompts of its card."""

    def __init__(self, settings, device="cuda"):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch, self.settings, self.device = torch, settings, device
        self.tokenizer = AutoTokenizer.from_pretrained(
            settings["model"],
            revision=settings["revision"],
            padding_side=settings.get("padding_side", "right"),
            trust_remote_code=False,
        )
        self.model = AutoModel.from_pretrained(
            settings["model"],
            revision=settings["revision"],
            dtype=torch.float32,
            trust_remote_code=False,
        )
        self.model = self.model.to(device).eval()
        self.truncated = 0

    def embed(self, texts, batch=16):
        torch, settings = self.torch, self.settings
        order = sorted(range(len(texts)), key=lambda i: (-len(texts[i]), i))
        vectors = [None] * len(texts)
        with torch.inference_mode():
            for offset in range(0, len(order), batch):
                group = order[offset : offset + batch]
                inputs = self.tokenizer(
                    [texts[i] for i in group],
                    padding=True,
                    truncation=True,
                    max_length=settings["max_length"],
                    return_tensors="pt",
                ).to(self.device)
                mask = inputs["attention_mask"]
                self.truncated += int((mask.sum(1) == settings["max_length"]).sum())
                hidden = self.model(**inputs).last_hidden_state
                if settings["pooling"] == "cls":
                    pooled = hidden[:, 0]
                elif settings["pooling"] == "mean":
                    pooled = hidden.masked_fill(~mask[..., None].bool(), 0).sum(1)
                    pooled = pooled / mask.sum(1)[..., None]
                elif self.tokenizer.padding_side == "left":
                    pooled = hidden[:, -1]
                else:
                    rows = torch.arange(hidden.shape[0], device=hidden.device)
                    pooled = hidden[rows, mask.sum(1) - 1]
                pooled = torch.nn.functional.normalize(pooled.float(), dim=1).cpu()
                for row, index in enumerate(group):
                    vectors[index] = pooled[row]
        return torch.stack(vectors)


def dense_rankings(encoder, leaves, queries, chunk_words, stride_words):
    """Full ranking of the leaves per query: maximum cosine over the chunks of a leaf."""
    torch, settings = encoder.torch, encoder.settings
    passages, owner = chunk_passages(leaves, chunk_words, stride_words)
    documents = [
        settings["document_template"].format(title=title, chunk=chunk) for title, chunk in passages
    ]
    passage_vectors = encoder.embed(documents)
    query_vectors = encoder.embed([settings["query_prefix"] + q["query"] for q in queries])
    similarity = query_vectors @ passage_vectors.T
    owner_tensor = torch.tensor(owner)
    rankings = []
    for row in similarity:
        best = torch.full((len(leaves),), -2.0)
        best.scatter_reduce_(0, owner_tensor, row, reduce="amax")
        scores = best.tolist()
        rankings.append(sorted(range(len(leaves)), key=lambda i: (-scores[i], i)))
    return rankings, len(passages)


class Reranker:
    """A pointwise scorer of (question, passage) pairs; higher means more relevant."""

    def __init__(self, settings, device="cuda"):
        import torch
        from transformers import (
            AutoModelForCausalLM,
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )

        self.torch, self.settings, self.device = torch, settings, device
        self.yes_no = settings["kind"] == "yes_no"
        self.tokenizer = AutoTokenizer.from_pretrained(
            settings["model"],
            revision=settings["revision"],
            padding_side="left" if self.yes_no else "right",
            trust_remote_code=False,
        )
        loader = AutoModelForCausalLM if self.yes_no else AutoModelForSequenceClassification
        self.model = loader.from_pretrained(
            settings["model"],
            revision=settings["revision"],
            dtype=getattr(torch, settings.get("dtype", "float32")),
            trust_remote_code=False,
        )
        self.model = self.model.to(device).eval()
        if self.yes_no:
            encode = self.tokenizer.encode
            self.prefix = encode(settings["prefix"], add_special_tokens=False)
            self.suffix = encode(settings["suffix"], add_special_tokens=False)
            self.yes = self.tokenizer.convert_tokens_to_ids("yes")
            self.no = self.tokenizer.convert_tokens_to_ids("no")

    def inputs(self, pairs):
        settings = self.settings
        if not self.yes_no:
            return self.tokenizer(
                [question for question, _ in pairs],
                [passage for _, passage in pairs],
                padding=True,
                truncation="only_second",
                max_length=settings["max_length"],
                return_tensors="pt",
            )
        room = settings["max_length"] - len(self.prefix) - len(self.suffix)
        rows = []
        for question, passage in pairs:
            body = settings["body"].format(
                instruction=settings["instruction"], question=question, passage=passage
            )
            ids = self.tokenizer.encode(body, add_special_tokens=False)[:room]
            rows.append({"input_ids": self.prefix + ids + self.suffix})
        return self.tokenizer.pad(rows, padding=True, return_tensors="pt")

    def score(self, pairs, batch):
        torch = self.torch
        order = sorted(range(len(pairs)), key=lambda i: (-len(pairs[i][1]), i))
        scores = [0.0] * len(pairs)
        with torch.inference_mode():
            for offset in range(0, len(order), batch):
                group = order[offset : offset + batch]
                inputs = self.inputs([pairs[i] for i in group]).to(self.device)
                if self.yes_no:
                    logits = self.model(**inputs, logits_to_keep=1, use_cache=False).logits[:, -1]
                    values = (logits[:, self.yes] - logits[:, self.no]).float()
                else:
                    values = self.model(**inputs).logits.view(-1).float()
                for row, index in enumerate(group):
                    scores[index] = float(values[row])
        return scores


def rerank_pool_scores(reranker, leaves, queries, pools, chunk_words, stride_words, batch):
    """Score of every pool leaf per query: maximum over the passages of the leaf.

    Returns one {leaf: score} dict per query, in the order of ``queries``.
    """
    passages, owner = chunk_passages(leaves, chunk_words, stride_words)
    by_leaf = {}
    for (title, chunk), leaf in zip(passages, owner, strict=True):
        by_leaf.setdefault(leaf, []).append(title + "\n" + chunk)
    pairs, keys = [], []
    for position, (query, pool) in enumerate(zip(queries, pools, strict=True)):
        for leaf in pool:
            for text in by_leaf[leaf]:
                pairs.append((query["query"], text))
                keys.append((position, leaf))
    values = reranker.score(pairs, batch)
    results = [{} for _ in queries]
    for (position, leaf), value in zip(keys, values, strict=True):
        results[position][leaf] = max(value, results[position].get(leaf, float("-inf")))
    return results, len(pairs)
