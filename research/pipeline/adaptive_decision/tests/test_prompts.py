"""Prompt files are pinned: every LLM cache key is a hash of the exact prompt text. Change a pin only with its prompt
(the cached replies of the old text no longer match)."""

from research.pipeline.adaptive_decision import prompts
from research.pipeline.common.files import sha256_text

REFERENCE_SHA256 = {
    "ANSWER_PROMPT": "1c20e04b8728fced5ab6f9ad7faa3c8f1b30ab30e4e19ca41070928c4724998c",  # parts+quote, 2026-12-09
    "JUDGE_PROMPT": "ef7a30a6850df3425f94fce27bedc22982d1b40f5e9fb8da3b67486ce5a316e7",  # reported run
}


def test_prompt_texts_are_unchanged():
    for name, digest in REFERENCE_SHA256.items():
        assert sha256_text(getattr(prompts, name)) == digest, f"{name} changed: cached replies no longer match"


def test_answer_prompt_fills_each_field_once():
    documents = [("vidore_physics::file_ab#page=0", "doc one {query}"), ("ohrbench::file_cd#page=9", "doc two")]
    prompt = prompts.answer_prompt("Q {documents}?", documents)
    assert "[1] file_ab, page 1\ndoc one {query}\n\n[2] file_cd, page 10\ndoc two" in prompt
    assert "\nQ {documents}?\n" in prompt
    assert (
        '{"parts": [{"part": "...", "quote": "...", "answer": "...", "pages": [1]}], "answer": "...", "related": [2]}'
        in prompt
    )


def test_page_label():
    assert prompts.page_label("vidore_industrial::file_693c#page=93") == "file_693c, page 94"
    assert prompts.page_label("plain") == "plain"


def test_format_gold():
    assert prompts.format_gold("- a\n- b\n- a") == "Any one of the following is fully correct: a | b"
    assert prompts.format_gold(["only"]) == "only"
    assert prompts.format_gold([]) == ""
