"""Synthetic training questions for STAIR, written from section content only.

STAIR's data preparation asks an LLM for question/answer pairs per chunk of a section.
The generator sees the book title, the section title and the chunk text; it never sees
a development or test query.
"""

import ast
import json

# Verbatim from stair-clean src/stair/core/data/qa_generation.py (STAIR authors).
QA_SYSTEM_PROMPT = """
You are an AI assistant tasked with generating question and answer pairs for the given context.
Return only a Python list of dicts, no other text. Each dict has a "question" key and an "answer" key.
You should create the following number of question/answer pairs: {number_of_pairs}.

Guidelines:
- Answers should be accurate, clear, and directly based on the context.
- Do not repeat or rephrase the same question in multiple ways.
- Questions must be self-contained and understandable without external context.
"""
QA_USER_PROMPT = """
Format:
[{{"question": "...", "answer": "..."}}]

Book: {book_title}
Section: {section_title}
Context:
{context}
"""


def section_chunks(content, words):
    """Consecutive chunks of ``words`` words; a short tail joins the previous chunk."""
    tokens = content.split()
    chunks = [tokens[i : i + words] for i in range(0, len(tokens), words)]
    if len(chunks) > 1 and len(chunks[-1]) < words / 3:
        chunks[-2].extend(chunks.pop())
    return [" ".join(chunk) for chunk in chunks]


def question_messages(book_title, section_title, context, pairs):
    return [
        {"role": "system", "content": QA_SYSTEM_PROMPT.format(number_of_pairs=pairs)},
        {
            "role": "user",
            "content": QA_USER_PROMPT.format(
                book_title=book_title, section_title=section_title, context=context
            ),
        },
    ]


def parse_questions(raw):
    """Questions from a Python or JSON list of dicts; an unusable output yields none."""
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("python").removeprefix("json").strip()
    for parse in (ast.literal_eval, json.loads):
        try:
            entries = parse(text)
            break
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            continue
    else:
        return []
    if not isinstance(entries, list):
        return []
    questions = []
    for entry in entries:
        question = entry.get("question") if isinstance(entry, dict) else None
        if isinstance(question, str) and question.strip():
            questions.append(" ".join(question.split()))
    return list(dict.fromkeys(questions))


def generation_jobs(book_title, leaves, words, pairs):
    """One (leaf index, chunk index, messages) job per chunk of every leaf."""
    jobs = []
    for leaf_index, leaf in enumerate(leaves):
        for chunk_index, chunk in enumerate(section_chunks(leaf["content"], words)):
            messages = question_messages(book_title, leaf["title"], chunk, pairs)
            jobs.append((leaf_index, chunk_index, messages))
    return jobs


def load_questions(path, leaf_count):
    """Generated rows as training queries: {"query", "gold"} with gold a leaf index."""
    queries = []
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if not 0 <= row["leaf"] < leaf_count:
                raise ValueError("Generated question points outside the book")
            queries.append({"query": row["query"], "gold": row["leaf"]})
    return queries
