"""Vision reader: page images, the image prompt and the window of pages without text."""

import json

import fitz

from research.pipeline.adaptive_decision import decision, llm, prompts
from research.pipeline.adaptive_decision.config import READER, VISION_READER
from research.pipeline.common.files import sha256_text
from research.pipeline.adaptive_decision.page_images import PageImages, split_page_id
from research.pipeline.data import Inputs, Question


def make_benchmark(folder):
    pdf = fitz.open()
    for _ in range(2):
        pdf.new_page(width=600, height=800)
    (folder / "data").mkdir()
    pdf.save(str(folder / "data/src__file_a.pdf"))
    row = {"doc_id": "src::file_a", "path": "data/src__file_a.pdf"}
    (folder / "documents.jsonl").write_text(json.dumps(row) + "\n")


def test_page_images(tmp_path):
    make_benchmark(tmp_path)
    images = PageImages(tmp_path, folder=tmp_path / "images", long_side=200)
    path = images.path("src::file_a#page=1")
    assert path == tmp_path / "images/200/src__file_a/1.jpg"
    pixmap = fitz.Pixmap(str(path))
    assert max(pixmap.width, pixmap.height) == 200
    assert images.path("src::file_a#page=1") == path  # cached
    assert images.path("src::other#page=0") is None
    assert split_page_id("a::b#page=12") == ("a::b", 12)


def test_answer_content(tmp_path):
    one, two = tmp_path / "1.jpg", tmp_path / "2.jpg"
    one.write_bytes(b"one")
    two.write_bytes(b"two")
    content, key = prompts.answer_content("Q {documents}?", [("s::file_a#page=0", one), ("s::file_b#page=4", two)])
    assert [part["type"] for part in content] == ["text", "text", "image_url", "text", "image_url", "text"]
    assert content[1]["text"] == "[1] file_a, page 1" and content[4]["image_url"]["url"].endswith("dHdv")
    assert "\nQ {documents}?\n" in content[-1]["text"]
    assert "[1] file_a, page 1\n<image sha256=" in key and "\n\n[2] file_b, page 5\n<image sha256=" in key
    assert "Q {documents}?" in key and "{query}" not in key


class FakeImages:
    def __init__(self, folder):
        self.folder = folder

    def path(self, page):
        return self.folder / f"{page}.jpg"


def test_vision_window_reads_pages_without_text(tmp_path):
    light = {"p0": "", "p1": "text"}
    question = Question("q", "Q?", ["a"], 2, ["p0", "p1"])
    inputs = Inputs({"q": question}, light, {}, {"q": {"p0": 2}}, images=FakeImages(tmp_path))
    assert decision.fill(inputs, ["p0", "p1"]) == ["p0", "p1"]
    assert [(d.page, d.source, d.text) for d in inputs.documents(["p0", "p1"])] == [
        ("p0", "image", ""),
        ("p1", "image", ""),
    ]
    text_only = Inputs({"q": question}, light, {}, {"q": {"p0": 2}})
    assert decision.fill(text_only, ["p0", "p1"]) == ["p1"]


def test_reader_keys_and_call_settings(monkeypatch):
    s = READER
    assert llm._reasoning_key(READER, "p") == sha256_text(  # text reader keys unchanged by JSON mode
        f"{s['model']}|{s['provider']}|{s['reasoning']}|{s['max_tokens']}\np"
    )
    v = VISION_READER
    assert llm._reasoning_key(VISION_READER, "p") == sha256_text(
        f"{v['model']}|{v['provider']}|{v['reasoning']}|{v['max_tokens']}|json\np"
    )
    seen = []
    monkeypatch.setattr(llm, "call", lambda *args, **kwargs: seen.append(kwargs) or {})
    llm._reasoning_call(READER, "p")
    llm._reasoning_call(VISION_READER, "p")
    assert seen == [
        {"json_mode": False, "timeout": llm.LLM_TIMEOUT_S},
        {"json_mode": True, "timeout": VISION_READER["timeout_s"]},
    ]
