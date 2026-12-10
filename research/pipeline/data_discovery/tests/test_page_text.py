"""Page text: which pages need OCR, and how the PP-OCRv5 text is added to the pdf-inspector text."""

import json
import zipfile

from research.pipeline.common import benchmark
from research.pipeline.data_discovery.light_preparation import page_text


def test_ocr_selection():
    long_text = "word " * 60
    assert page_text.wants_ocr({"text": "", "needs_ocr": False})
    assert page_text.wants_ocr({"text": "[Image: 1] [Image: 2]", "needs_ocr": False})
    assert page_text.wants_ocr({"text": "[Image: 1] short caption", "needs_ocr": False})
    assert page_text.wants_ocr({"text": long_text, "needs_ocr": True})
    assert not page_text.wants_ocr({"text": long_text, "needs_ocr": False})
    assert not page_text.wants_ocr({"text": "[Image: 1] " + long_text, "needs_ocr": False})


def test_merge_ocr(tmp_path, monkeypatch):
    bench = tmp_path / "bench"
    bench.mkdir()
    for name in ("documents.jsonl", "queries.jsonl", "qrels.jsonl"):
        (bench / name).write_text("{}\n")
    monkeypatch.setattr(benchmark, "WORK_ROOT", tmp_path / "work")
    prep = benchmark.work_dir(bench, "light_prep")
    doc = {"doc_id": "s::d", "source": "s", "path": "d.pdf", "metadata": {}}
    rows = [
        page_text.page_row(doc, 0, "[Image: 1] native caption"),  # needs OCR, keeps its real text
        page_text.page_row(doc, 1, ""),  # needs OCR, no text
        page_text.page_row(doc, 2, "native only " * 30),  # no OCR: its PP-OCRv5 result is ignored
        page_text.page_row(doc, 3, "[Image: 2]"),  # needs OCR, no PP-OCRv5 result: unchanged
    ]
    (prep / page_text.INSPECTOR_FILE).write_text("".join(json.dumps(r) + "\n" for r in rows))
    results = tmp_path / "results.zip"
    with zipfile.ZipFile(results, "w") as zf:
        texts = [
            {"unit": "s::d#page=0", "text": "new ocr", "seconds": 1.0},
            {"unit": "s::d#page=1", "text": "new ocr 2", "seconds": 2.0},
            {"unit": "s::d#page=2", "text": "ignored", "seconds": 3.0},
        ]
        zf.writestr("light_ocr_ppocrv5_doc.jsonl", "".join(json.dumps(t) + "\n" for t in texts))
        zf.writestr("light_ocr_boxes_ppocrv5_doc.jsonl", json.dumps({"unit": "s::d#page=0", "lines": [{"score": 0.5}]}))

    merged = [json.loads(line) for line in page_text.merge_ocr(bench, results).read_text().splitlines()]
    assert [r["text"] for r in merged] == ["native caption\nnew ocr", "new ocr 2", rows[2]["text"], "[Image: 2]"]
    assert [r["text_source"] for r in merged] == ["pdf_inspector+ppocrv5_doc", "ppocrv5_doc", "pdf_inspector", "empty"]
    assert [r["ocr_applied"] for r in merged] == [True, True, False, False]
    assert merged[0]["ocr_mean_confidence"] == 50.0


def test_weak_text():
    long_text = "word " * 60
    ocred = {"text": long_text, "ocr_applied": True, "ocr_word_count": 60}
    assert not page_text.weak_text({**ocred, "ocr_mean_confidence": 95.0}, 80)  # good OCR: light text
    assert page_text.weak_text({**ocred, "ocr_mean_confidence": 70.0}, 80)  # low confidence: KDL
    assert page_text.weak_text({**ocred, "ocr_word_count": 0, "ocr_mean_confidence": 95.0}, 80)  # no OCR word
    assert page_text.weak_text({**ocred, "ocr_mean_confidence": 0.0}, 80)  # no line scores: counted as weak
    assert not page_text.weak_text({"text": long_text, "ocr_applied": False, "needs_ocr": False}, 80)
    assert page_text.weak_text({"text": "[Image: 1] caption", "needs_ocr": False}, 80)  # needed OCR, got none
    assert page_text.weak_text({"text": ""}, 80)  # page text without the OCR fields
    assert not page_text.weak_text({"text": long_text}, 80)
