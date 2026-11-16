"""Per-book STAIR LoRA training (SearchTome v1, phase 2).

Follows the released stair-clean recipe (prompt, completion text, LoRA and optimizer
settings, completion-only loss). Every example of a book starts with the same system
prompt and table of contents, so each optimizer step runs that shared prefix once and
only the short query-plus-answer suffixes per example. The gradient is the one of
full-sequence training; it is what makes the recipe fit an 8 GB GPU. Imports torch
lazily.
"""

import math
import random
import time
from pathlib import Path

from .searchtome import stair_messages, write_json


def completion_text(title):
    """STAIR io_functions: a newline, then a Python list holding the quoted ToC line."""
    return '\n["' + title + '"]'


def split_validation(queries, fraction, seed):
    """Hold out a deterministic share of one book's training queries."""
    order = list(range(len(queries)))
    random.Random(seed).shuffle(order)
    held = set(order[: max(1, round(fraction * len(queries)))])
    train = [q for i, q in enumerate(queries) if i not in held]
    validation = [q for i, q in enumerate(queries) if i in held]
    return train, validation


def encode_completion(tokenizer, prompt_text, completion):
    """Tokenize prompt and completion jointly, as TRL does; the loss starts at ``start``.

    The boundary may merge (Qwen joins the prompt's last newline with the completion's
    first), so the prompt ids are not always a prefix of the joint ids.
    """
    start = len(tokenizer(prompt_text, add_special_tokens=False)["input_ids"])
    text = prompt_text + completion + tokenizer.eos_token
    return tokenizer(text, add_special_tokens=False)["input_ids"], start


def completion_candidates(tokenizer, prompt_text, titles):
    """Shared scoring prefix and one training-format token tail per leaf title."""
    encoded = [encode_completion(tokenizer, prompt_text, completion_text(t)) for t in titles]
    start = encoded[0][1]
    prefix = encoded[0][0][:start]
    if any(ids[:start] != prefix for ids, _ in encoded):
        raise ValueError("Leaf completions do not share one tokenized prefix")
    return prefix, [ids[start:] for ids, _ in encoded]


def learning_rate_factor(step, warmup):
    """transformers' constant_with_warmup: linear from zero, then one."""
    return min(1.0, step / max(1, warmup))


def shared_prefix_length(examples):
    """Longest common token prefix ending before the last prompt token of every example."""
    first = examples[0][0]
    length = min(start for _, start in examples) - 1
    for ids, _ in examples:
        common = 0
        while common < length and ids[common] == first[common]:
            common += 1
        length = common
    return length


def suffix_batches(examples, token_budget, length):
    """Consecutive padded suffix batches that fit ``token_budget`` next to the prefix.

    The budget counts the prefix once, every suffix token, and a sixth of the prefix
    per row: each row attends to its own expanded copy of the prefix keys and values.
    """
    available = max(1, token_budget - length)
    batches, current = [], []
    for example in examples:
        longest = max(len(ids) - length for ids, _ in current + [example])
        if current and (longest + length / 6) * (len(current) + 1) > available:
            batches.append(current)
            current = []
        current.append(example)
    return batches + ([current] if current else [])


def prefix_states(causal, prefix_ids):
    """Key and value states of every layer for the shared prefix (batch of one)."""
    import torch

    tokens = torch.tensor([prefix_ids], device=causal.device)
    cache = causal.base_model(input_ids=tokens, use_cache=True).past_key_values
    return [(layer.keys, layer.values) for layer in cache.layers]


def suffix_loss(causal, states, length, batch):
    """Sum over examples of the mean completion-token cross-entropy after the prefix.

    ``batch`` holds full (ids, start) pairs sharing ``length`` leading tokens. The LM
    head runs only on completion positions.
    """
    import torch
    from transformers import DynamicCache

    rows = len(batch)
    width = max(len(ids) for ids, _ in batch) - length
    tokens = torch.zeros((rows, width), dtype=torch.long, device=causal.device)
    attention = torch.zeros((rows, length + width), dtype=torch.long, device=causal.device)
    attention[:, :length] = 1
    for row, (ids, _) in enumerate(batch):
        tokens[row, : len(ids) - length] = torch.tensor(ids[length:], device=causal.device)
        attention[row, length : len(ids)] = 1
    cache = DynamicCache(
        ddp_cache_data=[(k.expand(rows, -1, -1, -1), v.expand(rows, -1, -1, -1)) for k, v in states]
    )
    hidden = causal.base_model(
        input_ids=tokens, attention_mask=attention, past_key_values=cache, use_cache=True
    ).last_hidden_state
    total, exact = 0.0, 0
    for row, (ids, start) in enumerate(batch):
        logits = causal.lm_head(hidden[row, start - 1 - length : len(ids) - 1 - length])
        target = tokens[row, start - length : len(ids) - length]
        total = total + torch.nn.functional.cross_entropy(logits.float(), target)
        # Greedy decoding reproduces the answer exactly when every forced step agrees.
        exact += int((logits.argmax(dim=-1) == target).all())
    return total, exact


def better(selection, candidate, best):
    """Whether a validation result beats the best so far under the selection rule.

    ``validation_loss`` is STAIR's released rule. ``validation_accuracy`` prefers more
    held-out answers reproduced exactly and breaks ties by loss.
    """
    if selection == "validation_loss":
        return candidate["loss"] < best["loss"]
    if selection == "validation_accuracy":
        return (candidate["accuracy"], -candidate["loss"]) > (best["accuracy"], -best["loss"])
    raise ValueError(f"Unknown selection rule: {selection}")


def accumulate_gradients(causal, prefix_ids, examples, token_budget):
    """Backpropagate the mean per-example loss of ``examples``; return its value.

    The prefix runs once. Each suffix batch backpropagates into detached copies of the
    prefix states, and the summed gradients then flow through the prefix graph once.
    """
    import torch

    length = len(prefix_ids)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        states = prefix_states(causal, prefix_ids)
    proxies = [(k.detach().requires_grad_(), v.detach().requires_grad_()) for k, v in states]
    value = 0.0
    for batch in suffix_batches(examples, token_budget, length):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = suffix_loss(causal, proxies, length, batch)[0] / len(examples)
        loss.backward()
        value += loss.item()
    torch.autograd.backward(
        [state for pair in states for state in pair],
        grad_tensors=[proxy.grad for pair in proxies for proxy in pair],
    )
    return value


def train_adapter(
    chat,
    book_title,
    titles,
    queries,
    settings,
    validation,
    output,
    log=print,
    token_budget=2200,
    extra=(),
):
    """Train one book's adapter on ``chat`` (a ChatModel), save it and restore the base.

    ``extra`` holds synthetic training queries; validation is always held out of
    ``queries``, the benchmark's own train split. ``token_budget`` only sizes the
    forward passes for the available memory; every optimizer step still averages the
    per-example loss over ``examples_per_step``.
    """
    import torch
    from peft import LoraConfig, get_peft_model

    seed = settings["seed"]
    torch.manual_seed(seed)
    train_queries, held_queries = split_validation(queries, validation["fraction"], seed)

    def encode(rows):
        examples = []
        for row in rows:
            prompt = chat.prompt_text(stair_messages(book_title, titles, row["query"]))
            ids, start = encode_completion(
                chat.tokenizer, prompt, completion_text(titles[row["gold"]])
            )
            if len(ids) > settings["max_seq_length"]:
                raise ValueError("Example exceeds max_seq_length; truncation is not allowed")
            examples.append((ids, start))
        return examples

    train, held = encode(train_queries + list(extra)), encode(held_queries)
    length = shared_prefix_length(train + held)
    if length < 1:
        raise ValueError("Examples of one book must share a prompt prefix")
    prefix_ids = train[0][0][:length]
    model = get_peft_model(
        chat.model,
        LoraConfig(
            r=settings["rank"],
            lora_alpha=settings["alpha"],
            lora_dropout=settings["dropout"],
            target_modules=list(settings["target_modules"]),
            task_type="CAUSAL_LM",
        ),
    )
    causal = model.get_base_model()
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        parameters,
        lr=settings["learning_rate"],
        weight_decay=settings["weight_decay"],
        betas=tuple(settings["betas"]),
        eps=settings["eps"],
    )
    group = settings["examples_per_step"]
    total = math.ceil(len(train) / group) * settings["epochs"]
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    def evaluate():
        model.eval()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            states = prefix_states(causal, prefix_ids)
            value, exact = 0.0, 0
            for batch in suffix_batches(held, token_budget, length):
                loss, matches = suffix_loss(causal, states, length, batch)
                value, exact = value + loss.item(), exact + matches
        model.train()
        return {"loss": value / len(held), "accuracy": exact / len(held)}

    def snapshot():
        return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}

    selection = settings.get("selection", "validation_loss")
    model.train()
    started = time.monotonic()
    best, best_step, best_state, stale = evaluate(), 0, snapshot(), 0
    history = [
        {"step": 0, "validation_loss": best["loss"], "validation_accuracy": best["accuracy"]}
    ]
    log(
        f"  step 0/{total} validation {best['loss']:.4f} exact {best['accuracy']:.3f}, "
        f"shared prefix {length} tokens"
    )
    rng = random.Random(seed)
    step, stopped = 0, False
    for _ in range(settings["epochs"]):
        order = list(range(len(train)))
        rng.shuffle(order)
        for offset in range(0, len(order), group):
            rate = settings["learning_rate"] * learning_rate_factor(step, settings["warmup_steps"])
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = rate
            chunk = [train[i] for i in order[offset : offset + group]]
            running = accumulate_gradients(causal, prefix_ids, chunk, token_budget)
            torch.nn.utils.clip_grad_norm_(parameters, settings["max_grad_norm"])
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            entry = {"step": step, "train_loss": running}
            if step % settings["eval_interval"] == 0 or step == total:
                result = evaluate()
                entry["validation_loss"] = result["loss"]
                entry["validation_accuracy"] = result["accuracy"]
                log(
                    f"  step {step}/{total} train {running:.4f} "
                    f"validation {result['loss']:.4f} exact {result['accuracy']:.3f} "
                    f"({time.monotonic() - started:.0f}s)"
                )
                if better(selection, result, best):
                    best, best_step, best_state, stale = result, step, snapshot(), 0
                else:
                    stale += 1
                    stopped = stale >= settings["early_stopping_patience"]
            history.append(entry)
            if stopped:
                break
        if stopped:
            break
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name in best_state:
                parameter.copy_(best_state[name].to(parameter.device))
    output = Path(output)
    model.save_pretrained(str(output))
    report = {
        "train_examples": len(train),
        "extra_examples": len(extra),
        "validation_examples": len(held),
        "shared_prefix_tokens": length,
        "trainable_parameters": sum(p.numel() for p in parameters),
        "steps_run": step,
        "steps_planned": total,
        "stopped_early": stopped,
        "selection": selection,
        "best_step": best_step,
        "best_validation_loss": best["loss"],
        "best_validation_accuracy": best["accuracy"],
        "seconds": time.monotonic() - started,
        "token_budget": token_budget,
        "peak_gpu_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
        "history": history,
    }
    write_json(output / "train_log.json", report)
    chat.model = model.unload().eval()
    return report
