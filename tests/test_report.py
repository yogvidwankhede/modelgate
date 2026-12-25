import json

from studies.figure import OUT, draw
from studies.report import DOCS, ROOT, SECTIONS, render


def test_documented_tables_match_committed_results():
    for path in DOCS:
        text = path.read_text()
        assert render(text) == text, f"{path.name}: run python -m studies.report"
    everything = "".join(path.read_text() for path in DOCS)
    assert [name for name in SECTIONS if f"<!-- results:{name} -->" not in everything] == []


def test_readme_figure_matches_committed_results():
    results = json.loads((ROOT / "results" / "gate_study.json").read_text())
    assert OUT.read_text() == draw(results), "run: python -m studies.figure"
