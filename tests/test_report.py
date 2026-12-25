from studies.report import ROOT, render


def test_readme_tables_match_committed_results():
    readme = (ROOT / "README.md").read_text()
    assert render(readme) == readme, "run: python -m studies.report"
