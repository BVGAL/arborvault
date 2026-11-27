"""One STAIR adapter trained on several books (SearchTome v1, development only).

The per-book recipe of ``searchtome_train`` with one change: an optimizer step holds
examples of a single book, so the shared-prefix forward pass still applies, and the
steps of all the books are shuffled together. Used to ask whether a selector trained
on some books works on a book it has never seen. Imports torch lazily.
"""

import math
import random
import time
from pathlib import Path

from .searchtome import stair_messages, write_json
from .searchtome_train import (
    accumulate_gradients,
    better,
    completion_text,
    encode_completion,
    learning_rate_factor,
    prefix_states,
    shared_prefix_length,
    split_validation,
    suffix_batches,
    suffix_loss,
)


def train_shared_adapter(chat, books, settings, validation, output, log=print, token_budget=2200):
    """Train one adapter on ``books``: (book title, leaf titles, training queries) each."""
    import torch
    from peft import LoraConfig, get_peft_model

    seed = settings["seed"]
    torch.manual_seed(seed)
    encoded = []
    for book_title, titles, queries in books:
        train_queries, held_queries = split_validation(queries, validation["fraction"], seed)

        def encode(rows, book_title=book_title, titles=titles):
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

        train, held = encode(train_queries), encode(held_queries)
        length = shared_prefix_length(train + held)
        encoded.append({"train": train, "held": held, "prefix": train[0][0][:length]})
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
    per_epoch = sum(math.ceil(len(book["train"]) / group) for book in encoded)
    total = per_epoch * settings["epochs"]
    held_count = sum(len(book["held"]) for book in encoded)

    def evaluate():
        model.eval()
        value, exact = 0.0, 0
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for book in encoded:
                length = len(book["prefix"])
                states = prefix_states(causal, book["prefix"])
                for batch in suffix_batches(book["held"], token_budget, length):
                    loss, matches = suffix_loss(causal, states, length, batch)
                    value, exact = value + loss.item(), exact + matches
        model.train()
        return {"loss": value / held_count, "accuracy": exact / held_count}

    def snapshot():
        return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}

    selection = settings.get("selection", "validation_loss")
    model.train()
    started = time.monotonic()
    best, best_step, best_state, stale = evaluate(), 0, snapshot(), 0
    log(f"  step 0/{total} validation {best['loss']:.4f} exact {best['accuracy']:.3f}")
    history = [
        {"step": 0, "validation_loss": best["loss"], "validation_accuracy": best["accuracy"]}
    ]
    rng = random.Random(seed)
    step, stopped = 0, False
    for _ in range(settings["epochs"]):
        steps = []
        for index, book in enumerate(encoded):
            order = list(range(len(book["train"])))
            rng.shuffle(order)
            steps += [(index, order[o : o + group]) for o in range(0, len(order), group)]
        rng.shuffle(steps)
        for index, chosen in steps:
            rate = settings["learning_rate"] * learning_rate_factor(step, settings["warmup_steps"])
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = rate
            book = encoded[index]
            chunk = [book["train"][i] for i in chosen]
            running = accumulate_gradients(causal, book["prefix"], chunk, token_budget)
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
                    f"  step {step}/{total} train {running:.4f} validation {result['loss']:.4f} "
                    f"exact {result['accuracy']:.3f} ({time.monotonic() - started:.0f}s)"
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
        "books": [title for title, _, _ in books],
        "train_examples": sum(len(book["train"]) for book in encoded),
        "validation_examples": held_count,
        "steps_run": step,
        "steps_planned": total,
        "stopped_early": stopped,
        "selection": selection,
        "best_step": best_step,
        "best_validation_loss": best["loss"],
        "best_validation_accuracy": best["accuracy"],
        "seconds": time.monotonic() - started,
        "history": history,
    }
    write_json(output / "train_log.json", report)
    chat.model = model.unload().eval()
    return report
