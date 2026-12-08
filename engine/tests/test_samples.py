"""Regression check for the four bundled samples.

The point is drift detection, not vanity. These summaries are the promise the
README makes: what each sample is classified as, which text is read, what the
table contains, and which relationships the engine is willing to assert. If an
OCR bump, a threshold change or a refactor quietly changes one of those, this
test fails and someone has to look.

Expected files are keyed by file name in `samples/expected/`. To review and
freeze a deliberate change:

    LVB_UPDATE_EXPECTED=1 .venv/bin/python -m pytest tests/test_samples.py

Then read the diff before committing it.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from lvb.config import EngineConfig
from lvb.pipeline.runner import Pipeline

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "samples" / "input"
EXPECTED = ROOT / "samples" / "expected"
UPDATE = os.environ.get("LVB_UPDATE_EXPECTED") == "1"
SAMPLES = sorted(p.name for p in INPUT.glob("*.png"))

# These samples pin text and geometry, so the page reader is off: it is a model
# call, and a regression check should not depend on a model being installed.
CFG = EngineConfig(enable_vlm=False)


def summarise(doc) -> dict:
    """Only the parts a reader would notice; no timings, ids or probabilities."""
    labels = {r.id: r.label or r.text or r.id for r in doc.regions}
    text = [r.text for r in doc.regions if r.kind == "text" and (r.text or "").strip()]
    relationships = [
        [labels.get(r.source, r.source), r.relation, labels.get(r.target, r.target), r.status]
        for r in doc.relationships
    ]
    summary = {
        "types": doc.image_types,
        "text": text,
        "tables": [t.grid() for t in doc.tables],
        "relationships": relationships,
        "uncertainties": len(doc.uncertainties),
    }
    if doc.chart:
        summary["chart"] = {
            "type": doc.chart.chart_type,
            "title": doc.chart.title,
            "x": [doc.chart.x_axis.label, doc.chart.x_axis.ticks],
            "y": [doc.chart.y_axis.label, doc.chart.y_axis.ticks],
            "series": [s.name for s in doc.chart.series],
        }
    return summary


@pytest.mark.parametrize("name", SAMPLES)
def test_sample_matches_expected(name):
    if not SAMPLES:
        pytest.skip("no sample images")
    expected_path = EXPECTED / f"{Path(name).stem}.json"
    actual = summarise(Pipeline(CFG).analyze(path=INPUT / name).document)

    if UPDATE:
        EXPECTED.mkdir(parents=True, exist_ok=True)
        expected_path.write_text(json.dumps(actual, indent=2) + "\n", encoding="utf-8")

    assert expected_path.exists(), (
        f"missing {expected_path}; run LVB_UPDATE_EXPECTED=1 pytest tests/test_samples.py"
    )
    expected = json.loads(expected_path.read_text(encoding="utf-8"))
    assert actual == expected
