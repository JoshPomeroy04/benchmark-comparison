"""Behavioral checks for model matching and the proposal's analysis workflow."""

import csv
from dataclasses import replace
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import match_benchmarks as matching


DATES = ["2026-11-01", "2026-11-15", "2026-12-01"]
BENCHMARK = matching.SeriesKey("Benchmark", "accuracy")
ARENA = matching.SeriesKey("Arena", "rating")


def observations(model="model-v1", effort="high", scores=(10, 20, 30), **metadata):
    return [matching.Observation(day, model, model, effort, score, index + 2, **metadata)
            for index, (day, score) in enumerate(zip(DATES, scores))]


def compare(benchmark, arena):
    return matching.compare_series(BENCHMARK, benchmark, ARENA,
                                   matching.group_models(arena), DATES, snapshots=3)


class MatchingTests(unittest.TestCase):
    def test_available_snapshot_counts_are_used_by_default(self):
        for count in (1, 2, 3):
            with self.subTest(count=count):
                matches, review = matching.compare_series(
                    BENCHMARK, observations()[:count], ARENA,
                    matching.group_models(observations()), DATES,
                )
                self.assertEqual(len(matches), 1)
                self.assertEqual(matches[0]["benchmark_snapshot_count"], count)
                self.assertEqual(matches[0]["arena_snapshot_count"], 3)
                self.assertEqual(review, [])

    def test_three_snapshot_mean_and_exact_aliases(self):
        benchmark = [replace(obs, raw_model_name="Different display name") for obs in observations()]
        matches, review = compare(benchmark, observations(scores=(100, 200, 300)))
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0]["benchmark_mean_score"], 20)
        self.assertEqual(matches[0]["arena_mean_score"], 200)
        self.assertEqual(matches[0]["benchmark_snapshot_count"], 3)
        self.assertEqual(review, [])

    def test_similar_name_different_version_is_excluded(self):
        matches, review = compare(observations(), observations(model="model-v2"))
        self.assertEqual(matches, [])
        self.assertTrue(any(row["reason"] == "absent_from_arena" for row in review))

    def test_unverified_id_is_excluded(self):
        rows = [replace(obs, model_id="") for obs in observations()]
        matches, review = compare(rows, observations())
        self.assertEqual(matches, [])
        self.assertEqual(sum(row["reason"] == "unverified_model_id" for row in review), 3)

    def test_missing_score_or_date_is_excluded(self):
        for rows in (observations(scores=(10, None, 30)), observations()[:2]):
            with self.subTest(rows=rows):
                matches, review = compare(rows, observations())
                self.assertEqual(matches, [])
                self.assertTrue(review)

    def test_effort_levels_are_never_averaged(self):
        rows = observations() + observations(effort="low", scores=(1, 2, 3))
        matches, review = compare(rows, rows)
        self.assertEqual(matches, [])
        self.assertEqual({row["reason"] for row in review}, {"ambiguous_evaluation_settings"})

    def test_one_shared_effort_is_selected(self):
        rows = observations() + observations(effort="low", scores=(1, 2, 3))
        matches, review = compare(rows, observations())
        self.assertEqual(matches[0]["benchmark_mean_score"], 20)
        self.assertEqual(matches[0]["benchmark_efforts"], "high")
        self.assertEqual(len(review), 3)

    def test_unknown_effort_is_labeled_and_incompatible_efforts_excluded(self):
        matches, _ = compare(observations(effort="unknown"), observations())
        self.assertEqual(matches[0]["match_type"], "effort_unknown")
        matches, review = compare(observations(effort="low"), observations())
        self.assertEqual(matches, [])
        self.assertEqual({row["reason"] for row in review}, {"no_shared_effort"})

    def test_setting_change_between_dates_prevents_average(self):
        rows = observations(tools="none")
        rows[-1] = replace(rows[-1], tools="browser")
        matches, review = compare(rows, observations())
        self.assertEqual(matches, [])
        self.assertIn("benchmark_incomplete_scores_or_settings", review[0]["reason"])

    def test_cross_source_settings_are_recorded(self):
        matches, _ = compare(observations(tools="browser", source_url="https://example.com/scores"),
                             observations(tools="none"))
        self.assertIn("different: tools", matches[0]["settings_comparison"])
        self.assertEqual(matches[0]["benchmark_source_urls"], "https://example.com/scores")

    def test_average_tied_ranks_and_lower_is_better(self):
        self.assertEqual(matching.average_ranks([10, 20, 20, 30]), [4, 2.5, 2.5, 1])
        self.assertEqual(matching.average_ranks([10, 20, 20, 30], higher=False), [1, 2.5, 2.5, 4])

    def test_duplicate_setting_and_invalid_metadata_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.csv"
            base = dict(source="Arena", metric="rating", snapshot_date=DATES[0],
                        raw_model_name="Model", model_id="model-v1", effort="high", score=1)
            for extra, duplicate in (({}, True), ({"evaluation_date": "2026-02-30"}, False),
                                     ({"reported_rank": "nan"}, False),
                                     ({"score_direction": "invalid"}, False)):
                with self.subTest(extra=extra, duplicate=duplicate):
                    rows = [{**base, **extra}] * (2 if duplicate else 1)
                    matching.write_csv(path, (*matching.INPUT_FIELDS, *extra), rows)
                    with self.assertRaises(ValueError):
                        matching.read_scores(path)


HAS_ANALYSIS = all(importlib.util.find_spec(name) for name in ("pandas", "scipy", "matplotlib"))


@unittest.skipUnless(HAS_ANALYSIS, "Analysis dependencies are not installed")
class AnalysisTests(unittest.TestCase):
    def test_end_to_end_correlations_coverage_ranks_and_plots(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path, output = root / "input.csv", root / "results"
            rows = []
            # B has inverse scores; C has a lower-is-better metric. A has one extra model.
            for source, count in (("Arena", 6), ("A", 6), ("B", 5), ("C", 5)):
                for model in range(count):
                    for day in DATES:
                        rows.append(dict(source=source, metric="score", snapshot_date=day,
                                         raw_model_name=f"Model {model}", model_id=f"m{model}",
                                         effort="none", score=model if source in {"Arena", "A"} else -model,
                                         score_direction="lower" if source == "C" else "higher"))
            matching.write_csv(input_path, (*matching.INPUT_FIELDS, "score_direction"), rows)
            result = subprocess.run([sys.executable, str(Path(matching.__file__)), str(input_path),
                                     "--output-dir", str(output)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            with (output / "correlations.csv").open() as file:
                correlations = list(csv.DictReader(file))
            for row in correlations:
                self.assertEqual(row["status"], "ok")
                self.assertAlmostEqual(float(row["spearman_rho"]), -1 if row["benchmark_source"] == "B" else 1)
                expected = 6 if row["benchmark_source"] == "A" and row["subset"] == "pairwise" else 5
                self.assertEqual(int(row["matched_models"]), expected)
            with (output / "matched_scores.csv").open() as file:
                matched = list(csv.DictReader(file))
            self.assertEqual(len(matched), 16)
            self.assertEqual({row["matched_benchmark_count"] for row in matched if row["model_id"] == "m5"}, {"1"})
            self.assertEqual(len(list(output.glob("*.png"))), 4)
            with (output / "comparison_summary.csv").open() as file:
                summaries = list(csv.DictReader(file))
            self.assertEqual(len(summaries), 3)
            for row in summaries:
                self.assertEqual(row["correlation_status"], "ok")
                self.assertAlmostEqual(float(row["spearman_rho"]), -1 if row["benchmark_source"] == "B" else 1)
                self.assertNotEqual(row["p_value"], "")
            self.assertIn("Spearman rho=", result.stdout)

    def test_empty_small_and_constant_comparisons(self):
        dependencies = matching.load_analysis_dependencies()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for scores, expected in (([], "insufficient_models"), ([1, 2], "insufficient_models"),
                                     ([1, 1, 1, 1, 1], "constant_scores")):
                with self.subTest(scores=scores):
                    rows = []
                    for index, score in enumerate(scores):
                        matches, _ = compare(observations(model=f"m{index}", scores=(score,) * 3),
                                             observations(model=f"m{index}", scores=(index,) * 3))
                        rows.extend(matches)
                    matching.add_ranks(rows)
                    for row in rows:
                        row["matched_benchmark_count"] = 1
                    matching.analyze(rows, [BENCHMARK], root, 5, dependencies)
                    with (root / "correlations.csv").open() as file:
                        result = list(csv.DictReader(file))
                    self.assertEqual(result[0]["status"], expected)
                    self.assertEqual(result[0]["spearman_rho"], "")
                    self.assertEqual(result[1]["status"], "insufficient_models")


if __name__ == "__main__":
    unittest.main()
