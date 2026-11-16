"""Model-based SearchTome systems: pinned E5 retrieval and STAIR-prompt LLM selection.

Imports torch/transformers lazily so the lexical systems stay dependency-free.
"""

import copy
import gc

from .searchtome import parse_generation, stair_messages
from .searchtome_train import completion_candidates, completion_text, encode_completion


def e5_rankings(settings, leaves, queries, device="cuda"):
    import torch
    from transformers import AutoModel, AutoTokenizer

    name, revision = settings["model"], settings["revision"]
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision, trust_remote_code=False)
    model = AutoModel.from_pretrained(name, revision=revision, trust_remote_code=False)
    model = model.to(device).eval()
    size, stride = settings["chunk_words"], settings["stride_words"]
    passages, owner = [], []
    for index, leaf in enumerate(leaves):
        words = leaf["content"].split()
        starts = range(0, max(len(words) - size, 0) + 1, stride) if words else [0]
        last = None
        for start in list(starts) + [max(len(words) - size, 0)]:
            if start == last:
                continue
            last = start
            passages.append(
                "passage: " + leaf["title"] + "\n" + " ".join(words[start : start + size])
            )
            owner.append(index)

    def embed(texts):
        values = []
        with torch.inference_mode():
            for offset in range(0, len(texts), 32):
                inputs = tokenizer(
                    texts[offset : offset + 32],
                    padding=True,
                    truncation=True,
                    max_length=settings["max_length"],
                    return_tensors="pt",
                ).to(device)
                hidden = model(**inputs).last_hidden_state.masked_fill(
                    ~inputs["attention_mask"][..., None].bool(), 0
                )
                pooled = hidden.sum(1) / inputs["attention_mask"].sum(1)[..., None]
                values.append(torch.nn.functional.normalize(pooled, dim=1).float().cpu())
        return torch.cat(values)

    passage_vectors = embed(passages)
    query_vectors = embed(["query: " + q["query"] for q in queries])
    similarity = query_vectors @ passage_vectors.T
    owner_tensor = torch.tensor(owner)
    rankings = []
    for row in similarity:
        best = torch.full((len(leaves),), -2.0)
        best.scatter_reduce_(0, owner_tensor, row, reduce="amax")
        scores = best.tolist()
        rankings.append(sorted(range(len(leaves)), key=lambda i: (-scores[i], i)))
    return rankings, {"passages": len(passages)}


class ChatModel:
    def __init__(self, name, revision, device="cuda"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
        self.model = AutoModelForCausalLM.from_pretrained(
            name, revision=revision, dtype=torch.bfloat16, trust_remote_code=False
        )
        self.model = self.model.to(device).eval()
        self.device = device
        self.pad = (
            self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None
            else self.tokenizer.eos_token_id
        )

    def use_adapter(self, path):
        """Swap in one book's LoRA adapter, unmerged so bfloat16 keeps the update."""
        from peft import PeftModel

        if isinstance(self.model, PeftModel):
            self.model = self.model.unload()
        self.model = PeftModel.from_pretrained(self.model, str(path)).eval()

    def prompt_text(self, messages):
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )

    def prompt_ids(self, messages):
        ids = self.tokenizer(self.prompt_text(messages), add_special_tokens=False)["input_ids"]
        return self.torch.tensor([ids], device=self.device)

    def generate(self, messages, max_new_tokens=128):
        ids = self.prompt_ids(messages)
        with self.torch.inference_mode():
            output = self.model.generate(
                input_ids=ids,
                attention_mask=self.torch.ones_like(ids),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=self.pad,
            )
        return self.tokenizer.decode(output[0][ids.shape[1] :], skip_special_tokens=True)

    def generate_batch(self, conversations, max_new_tokens):
        """Greedy generation for several conversations at once (left-padded).

        A batch that does not fit in GPU memory is split in two and retried.
        """
        try:
            return self._generate_batch(conversations, max_new_tokens)
        except self.torch.OutOfMemoryError:
            if len(conversations) == 1:
                raise
        # Retry outside the handler: inside it, the traceback keeps the failed tensors alive.
        gc.collect()
        self.torch.cuda.empty_cache()
        half = len(conversations) // 2
        return self.generate_batch(conversations[:half], max_new_tokens) + self.generate_batch(
            conversations[half:], max_new_tokens
        )

    def _generate_batch(self, conversations, max_new_tokens):
        texts = [self.prompt_text(messages) for messages in conversations]
        self.tokenizer.padding_side = "left"
        inputs = self.tokenizer(
            texts, return_tensors="pt", padding=True, add_special_tokens=False
        ).to(self.device)
        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=self.pad,
            )
        return self.tokenizer.batch_decode(
            output[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )

    def score(self, messages, candidates, batch=8):
        """Sum log-probability of each candidate continuation after one shared prefix."""
        encoded = [self.tokenizer(c, add_special_tokens=False)["input_ids"] for c in candidates]
        return self.score_ids(self.prompt_ids(messages), encoded, batch)

    def score_ids(self, ids, encoded, batch=8):
        """Sum log-probability of each token list after the prefix ``ids`` (1 x length)."""
        torch = self.torch
        with torch.inference_mode():
            prefix = self.model(input_ids=ids, use_cache=True, logits_to_keep=1)
            first = torch.log_softmax(prefix.logits[0, -1].float(), dim=-1)
            length = ids.shape[1]
            width = min(batch, len(encoded))
            cache = copy.deepcopy(prefix.past_key_values)
            cache.batch_repeat_interleave(width)
            scores = []
            for offset in range(0, len(encoded), width):
                group = encoded[offset : offset + width]
                real = len(group)
                group = group + [group[-1]] * (width - real)
                longest = max(len(g) for g in group)
                tokens = torch.full((width, longest), self.pad, device=self.device)
                mask = torch.zeros((width, length + longest), dtype=torch.long, device=self.device)
                mask[:, :length] = 1
                for row, values in enumerate(group):
                    tokens[row, : len(values)] = torch.tensor(values, device=self.device)
                    mask[row, length : length + len(values)] = 1
                logits = self.model(
                    input_ids=tokens, past_key_values=cache, attention_mask=mask, use_cache=True
                ).logits
                cache.crop(-longest)  # drop this group's tokens; keep the shared prefix
                logp = torch.log_softmax(logits.float(), dim=-1)
                for row, values in enumerate(group[:real]):
                    total = first[values[0]].item()
                    for position in range(1, len(values)):
                        total += logp[row, position - 1, values[position]].item()
                    scores.append(total)
        return scores


def stair_generate_rankings(chat, book_title, titles, queries, max_new_tokens=128):
    results = []
    for query in queries:
        raw = chat.generate(stair_messages(book_title, titles, query["query"]), max_new_tokens)
        parsed = parse_generation(raw, titles)
        results.append(parsed | {"raw": raw})
    return results


def stair_constrained_rankings(chat, book_title, titles, queries, batch=8):
    candidates = ['["' + title + '"]' for title in titles]
    results = []
    for query in queries:
        scores = chat.score(stair_messages(book_title, titles, query["query"]), candidates, batch)
        order = sorted(range(len(titles)), key=lambda i: (-scores[i], i))
        results.append({"ranking": order, "top_logprob": scores[order[0]]})
    return results


def stair_lora_constrained_rankings(chat, book_title, titles, queries, batch=8):
    """Rank leaves by the log-probability of their training-format completion."""
    tails = None
    results = []
    for query in queries:
        prompt = chat.prompt_text(stair_messages(book_title, titles, query["query"]))
        if tails is None:  # the tails do not depend on the query
            _, tails = completion_candidates(chat.tokenizer, prompt, titles)
        ids, start = encode_completion(chat.tokenizer, prompt, completion_text(titles[0]))
        if ids[start:] != tails[0]:
            raise ValueError("Completion tokens changed with the query")
        prefix = chat.torch.tensor([ids[:start]], device=chat.device)
        scores = chat.score_ids(prefix, tails, batch)
        order = sorted(range(len(titles)), key=lambda i: (-scores[i], i))
        results.append({"ranking": order, "top_logprob": scores[order[0]]})
    return results
