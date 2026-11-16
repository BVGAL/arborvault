import json
from pathlib import Path

import pytest

from arborvault.searchtome_questions import (
    QA_SYSTEM_PROMPT,
    generation_jobs,
    load_questions,
    parse_questions,
    question_messages,
    section_chunks,
)


def test_chunks_cover_the_section_and_merge_a_short_tail():
    text = " ".join(str(i) for i in range(23))
    chunks = section_chunks(text, 10)
    assert [len(c.split()) for c in chunks] == [10, 13]
    assert " ".join(chunks) == text
    assert [len(c.split()) for c in section_chunks(" ".join(["w"] * 25), 10)] == [10, 10, 5]
    assert section_chunks("short section", 200) == ["short section"]
    assert section_chunks("", 200) == []


def test_prompt_is_the_stair_prompt_with_only_title_section_and_chunk():
    messages = question_messages("Soil", "1.1 Soil texture", "Sand, silt and clay.", 6)
    assert messages[0]["content"] == QA_SYSTEM_PROMPT.format(number_of_pairs=6)
    assert "question/answer pairs: 6." in messages[0]["content"]
    assert messages[1]["content"].endswith(
        "Book: Soil\nSection: 1.1 Soil texture\nContext:\nSand, silt and clay.\n"
    )


def test_parsing_accepts_python_and_json_lists_and_rejects_the_rest():
    python_list = "[{'question': 'What is  silt?', 'answer': 'A particle.'}, {'answer': 'x'}]"
    assert parse_questions(python_list) == ["What is silt?"]
    json_list = '```json\n[{"question": "Is clay fine?", "answer": true}]\n```'
    assert parse_questions(json_list) == ["Is clay fine?"]
    repeated = '[{"question": "Q?", "answer": "a"}, {"question": "Q?", "answer": "b"}]'
    assert parse_questions(repeated) == ["Q?"]
    assert parse_questions("Here are the questions: 1. What?") == []
    assert parse_questions('{"question": "not a list"}') == []


def test_jobs_follow_leaves_and_chunks(tmp_path):
    leaves = [
        {"title": "1.1 A", "content": " ".join(["a"] * 25)},
        {"title": "1.2 B", "content": "b b"},
    ]
    jobs = generation_jobs("Book", leaves, 10, 3)
    assert [(leaf, chunk) for leaf, chunk, _ in jobs] == [(0, 0), (0, 1), (0, 2), (1, 0)]
    assert "Section: 1.2 B" in jobs[-1][2][1]["content"]
    path = tmp_path / "book.jsonl"
    path.write_text(json.dumps({"leaf": 1, "chunk": 0, "query": "What is b?"}) + "\n")
    assert load_questions(path, 2) == [{"query": "What is b?", "gold": 1}]
    with pytest.raises(ValueError):
        load_questions(path, 1)


def test_question_set_pins_its_generator_and_inputs():
    config = json.loads(Path("configs/searchtome-v1.json").read_text(encoding="utf-8"))
    declared = config["systems"]["stair_lora"]["question_sets"]["qa1"]
    assert len(declared["revision"]) == 40
    assert (declared["chunk_words"], declared["pairs_per_chunk"]) == (200, 6)
    assert "no train, dev or test query" in declared["inputs"]
