import ast
import importlib.util
import json
import re
from pathlib import Path

import pytest

from arborvault.searchtome_train import (
    better,
    completion_candidates,
    completion_text,
    encode_completion,
    learning_rate_factor,
    shared_prefix_length,
    split_validation,
    suffix_batches,
)


class MergingTokenizer:
    """Splits into words and symbols; like Qwen, two newlines become one token."""

    eos_token = "<eos>"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": re.findall(r"<eos>|\n\n|\n|\w+|[^\w\s]| ", text)}


def test_completion_is_the_stair_list_literal():
    title = "1.3 America’s Uniquely Democratic Patent System"
    assert completion_text(title) == '\n["' + title + '"]'
    assert ast.literal_eval(completion_text(title).strip()) == [title]


def test_validation_split_is_deterministic_disjoint_and_never_empty():
    queries = [{"id": i} for i in range(47)]
    train, held = split_validation(queries, 0.1, 42)
    assert (train, held) == split_validation(queries, 0.1, 42)
    assert len(held) == 5 and len(train) == 42
    assert {q["id"] for q in train}.isdisjoint(q["id"] for q in held)
    assert len(split_validation(queries[:3], 0.1, 42)[1]) == 1


def test_loss_starts_at_the_prompt_length_of_the_joint_tokenization():
    prompt = "Query: soil?\nassistant\n"
    ids, start = encode_completion(MergingTokenizer(), prompt, completion_text("1.1 Soil"))
    assert start == len(MergingTokenizer()(prompt)["input_ids"])
    assert ids[start - 1] == "\n\n"  # merged boundary: prompt ids are not a prefix
    assert ids[start:] == ["[", '"', "1", ".", "1", " ", "Soil", '"', "]", "<eos>"]


def test_candidates_share_one_prefix_and_end_with_eos():
    prefix, tails = completion_candidates(
        MergingTokenizer(), "Query: x\nassistant\n", ["1.1 Soil", "2.1 Water"]
    )
    assert prefix[-2:] == ["assistant", "\n\n"]
    assert [tail[-1] for tail in tails] == ["<eos>", "<eos>"]
    assert tails[1][2] == "2"


def test_shared_prefix_stops_before_the_last_prompt_token():
    examples = [([1, 2, 3, 7, 8, 9], 5), ([1, 2, 3, 4, 8, 9, 9], 5), ([1, 2, 3, 7, 5], 4)]
    assert shared_prefix_length(examples) == 3
    # identical prompts: position start - 1 must stay in the suffix, where logits are read
    assert shared_prefix_length([([1, 2, 3, 4], 3), ([1, 2, 3, 5], 3)]) == 2


def test_suffix_batches_keep_order_and_respect_the_budget():
    examples = [(list(range(100 + extra)), 100) for extra in (10, 12, 8, 30, 9)]
    batches = suffix_batches(examples, token_budget=160, length=90)
    assert [example for batch in batches for example in batch] == examples
    for batch in batches:
        longest = max(len(ids) - 90 for ids, _ in batch)
        assert len(batch) == 1 or (longest + 90 / 6) * len(batch) <= 160 - 90
    assert len(batches) > 1
    assert suffix_batches(examples[:1], token_budget=1, length=90) == [examples[:1]]


def test_warmup_starts_at_zero_and_then_stays_constant():
    assert learning_rate_factor(0, 20) == 0.0
    assert learning_rate_factor(10, 20) == 0.5
    assert learning_rate_factor(20, 20) == learning_rate_factor(500, 20) == 1.0


def test_adapter_a0_matches_the_released_stair_defaults():
    config = json.loads(Path("configs/searchtome-v1.json").read_text(encoding="utf-8"))
    lora = config["systems"]["stair_lora"]
    adapter = lora["adapters"]["a0"]
    assert (adapter["rank"], adapter["alpha"], adapter["dropout"]) == (16, 32, 0.1)
    assert adapter["target_modules"] == [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "down_proj",
        "up_proj",
    ]
    assert adapter["learning_rate"] == pytest.approx(1e-4)
    assert (adapter["weight_decay"], adapter["betas"], adapter["eps"]) == (0.05, [0.9, 0.95], 1e-10)
    assert (adapter["epochs"], adapter["warmup_steps"], adapter["examples_per_step"]) == (3, 20, 16)
    assert (adapter["eval_interval"], adapter["early_stopping_patience"]) == (30, 5)
    assert lora["validation"] == {
        "fraction": 0.1,
        "seed": 42,
        "source": "held out from the train split of the book",
    }


def test_runner_names_lora_runs_and_refuses_undeclared_adapters():
    spec = importlib.util.spec_from_file_location("runner", "scripts/run_searchtome_v1.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    name = runner.run_name("stair_lora_generate", "Qwen/Qwen2.5-0.5B-Instruct", "a0")
    assert name == "stair_lora_generate__Qwen--Qwen2.5-0.5B-Instruct__a0"
    assert runner.run_name("bm25_content", None) == "bm25_content"
    config = {"systems": {"stair_lora": {"adapters": {"a0": {}}}}}
    args = type("Args", (), {"adapter": "tuned-on-test"})()
    with pytest.raises(SystemExit):
        runner.declared_adapter(args, config)


def test_checkpoint_selection_rules():
    low_loss = {"loss": 0.15, "accuracy": 0.40}
    accurate = {"loss": 0.30, "accuracy": 0.75}
    assert better("validation_loss", low_loss, accurate)
    assert not better("validation_loss", accurate, low_loss)
    assert better("validation_accuracy", accurate, low_loss)
    assert not better("validation_accuracy", low_loss, accurate)
    tie = {"loss": 0.20, "accuracy": 0.75}
    assert better("validation_accuracy", tie, accurate)
    assert not better("validation_accuracy", accurate, accurate)
    with pytest.raises(ValueError):
        better("dev_accuracy", accurate, low_loss)


def test_adapter_a3_differs_from_a1_only_in_the_selection_rule():
    config = json.loads(Path("configs/searchtome-v1.json").read_text(encoding="utf-8"))
    adapters = config["systems"]["stair_lora"]["adapters"]
    assert adapters["a3"]["selection"] == "validation_accuracy"
    assert "selection" not in adapters["a1"]
    same = {k: v for k, v in adapters["a3"].items() if k not in ("note", "selection")}
    assert same == {k: v for k, v in adapters["a1"].items() if k != "note"}
