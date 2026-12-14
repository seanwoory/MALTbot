import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from update_readme_results import load_results, render_table, upsert_section, update_file

FIXTURES = [
    ("2026-12-14", "zeroshot_none_fold0_n1000", "success", 4.7558),
    ("2026-12-14", "zeroshot_atomref_fold0_n1000", "success", 0.0361),
    ("2026-12-14", "align_atomref_fold0_n1000", "success", 0.0319),
    ("2026-12-14", "align_atomref_fold0_n5000", "success", 0.0262),
    ("2026-12-14", "perf_broken", "error", None),
]


def make_root(tmp):
    root = Path(tmp)
    for date, exp, status, mae in FIXTURES:
        d = root / "results" / "daily" / date / "reference_frame" / exp
        d.mkdir(parents=True)
        (d / "results.json").write_text(json.dumps(
            {"experiment": exp, "status": status, "metric_value": mae, "note": "t"}))
    # broken json must be skipped, not crash
    d = root / "results" / "daily" / "2026-12-14" / "x" / "broken"
    d.mkdir(parents=True)
    (d / "results.json").write_text("")
    return root


def test_table_from_fixtures():
    with tempfile.TemporaryDirectory() as tmp:
        rows = load_results(make_root(tmp))
        assert [r["experiment"] for r in rows] == [
            "align_atomref_fold0_n5000", "align_atomref_fold0_n1000",
            "zeroshot_atomref_fold0_n1000", "zeroshot_none_fold0_n1000"]
        table = render_table(rows)
        for v in ("0.0262", "0.0319", "0.0361", "4.7558"):
            assert v in table
        assert "perf_broken" not in table


def test_idempotent_upsert():
    with tempfile.TemporaryDirectory() as tmp:
        root = make_root(tmp)
        table = render_table(load_results(root))
        readme = root / "README.md"
        readme.write_text("# MALTbot\n\nold content\n")
        assert update_file(readme, table)
        first = readme.read_text()
        assert "old content" in first and "0.0262" in first
        assert not update_file(readme, table)  # second run: no change
        assert readme.read_text() == first
        # existing markers are replaced, not duplicated
        assert upsert_section(first, table).count("RESULTS:START") == 1


if __name__ == "__main__":
    test_table_from_fixtures()
    test_idempotent_upsert()
    print("PASS test_update_readme_results")
