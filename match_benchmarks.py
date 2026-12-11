#!/usr/bin/env python3
"""Match verified model versions and prepare rank comparisons with Arena.

Use the available snapshots per source/metric, with one row per model,
effort, evaluation setting and date. Assign identical model_id values only to
manually verified versions. Blank IDs are excluded and sent to review.

Required CSV columns: source, metric, snapshot_date, raw_model_name, model_id,
effort, score. Optional: source_url, evaluation_date, reported_rank, tools,
agent_framework, evaluation_setup, score_direction (higher or lower).
Use evaluation_setup to distinguish benchmark versions, subsets, or harnesses.
Blank effort or setting metadata means unknown; none means explicitly none.

Average scores across dates within one stable setting. Multiple compatible
settings for a model require manual selection; they are never averaged together.
Every run calculates Spearman correlations, a multiple-benchmark sensitivity
check, and plots. Requires pandas, scipy, and matplotlib.
"""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from datetime import date
import math
from pathlib import Path
from statistics import fmean
import sys
from typing import NamedTuple


INPUT_FIELDS = (
    "source", "metric", "snapshot_date", "raw_model_name",
    "model_id", "effort", "score",
)
OPTIONAL_FIELDS = (
    "source_url", "evaluation_date", "reported_rank", "tools",
    "agent_framework", "evaluation_setup", "score_direction",
)
SETTING_FIELDS = ("effort", "tools", "agent_framework", "evaluation_setup")
BENCHMARK_FIELDS = ("benchmark_source", "benchmark_metric")
SIDE_FIELDS = (
    "raw_model_names", "efforts", "tools", "agent_framework", "evaluation_setup",
    "source_urls", "evaluation_dates", "reported_ranks", "score_direction",
    "snapshot_count", "snapshot_dates", "snapshot_scores", "mean_score",
)
MATCH_FIELDS = (
    *BENCHMARK_FIELDS, "arena_source", "arena_metric", "model_id", "match_type",
    "settings_comparison", "matched_benchmark_count",
    *(f"{prefix}_{field}" for prefix in ("benchmark", "arena") for field in SIDE_FIELDS),
    "benchmark_rank", "arena_rank", "rank_difference",
)
REVIEW_FIELDS = (*BENCHMARK_FIELDS, "reason", "input_line", *INPUT_FIELDS, *OPTIONAL_FIELDS)
SUMMARY_FIELDS = (
    *BENCHMARK_FIELDS, "benchmark_verified_models", "arena_verified_models",
    "shared_verified_models", "matched_models", "multiple_benchmark_models",
    "review_rows", "status", "spearman_rho", "p_value", "correlation_status",
)
CORRELATION_FIELDS = (
    *BENCHMARK_FIELDS, "subset", "matched_models", "spearman_rho", "p_value", "status",
)


class SeriesKey(NamedTuple):
    source: str
    metric: str


@dataclass(frozen=True)
class Observation:
    snapshot_date: str
    raw_model_name: str
    model_id: str
    effort: str
    score: float | None
    line: int
    source_url: str = ""
    evaluation_date: str = ""
    reported_rank: str = ""
    tools: str = "unknown"
    agent_framework: str = "unknown"
    evaluation_setup: str = "unknown"
    score_direction: str = "higher"

    @property
    def setting(self):
        return tuple(getattr(self, field) for field in SETTING_FIELDS)


def read_scores(path):
    series = defaultdict(list)
    seen = {}
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        missing = set(INPUT_FIELDS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")

        for row in reader:
            line = reader.line_num
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Line {line}: wrong number of CSV fields.")
            values = {field: row.get(field, "").strip() for field in (*INPUT_FIELDS, *OPTIONAL_FIELDS)}
            if not any(values.values()):
                continue
            for field in ("source", "metric", "snapshot_date", "raw_model_name"):
                if not values[field]:
                    raise ValueError(f"Line {line}: {field} is required.")

            try:
                snapshot_date = date.fromisoformat(values["snapshot_date"]).isoformat()
                if snapshot_date != values["snapshot_date"]:
                    raise ValueError
            except ValueError:
                raise ValueError(f"Line {line}: use YYYY-MM-DD for snapshot_date.") from None

            try:
                score = float(values["score"]) if values["score"] else None
                if score is not None and not math.isfinite(score):
                    raise ValueError
            except ValueError:
                raise ValueError(f"Line {line}: use a finite numeric score or leave it blank.") from None

            if values["evaluation_date"]:
                try:
                    if date.fromisoformat(values["evaluation_date"]).isoformat() != values["evaluation_date"]:
                        raise ValueError
                except ValueError:
                    raise ValueError(f"Line {line}: use YYYY-MM-DD for evaluation_date.") from None
            if values["reported_rank"]:
                try:
                    rank = float(values["reported_rank"])
                    if not math.isfinite(rank) or rank <= 0:
                        raise ValueError
                except ValueError:
                    raise ValueError(f"Line {line}: reported_rank must be positive or blank.") from None
            direction = values["score_direction"].lower() or "higher"
            if direction not in {"higher", "lower"}:
                raise ValueError(f"Line {line}: score_direction must be higher or lower.")
            key = SeriesKey(values["source"], values["metric"])
            obs = Observation(
                snapshot_date, values["raw_model_name"], values["model_id"],
                values["effort"].lower() or "unknown", score, line,
                source_url=values["source_url"], evaluation_date=values["evaluation_date"],
                reported_rank=values["reported_rank"], tools=values["tools"] or "unknown",
                agent_framework=values["agent_framework"] or "unknown",
                evaluation_setup=values["evaluation_setup"] or "unknown", score_direction=direction,
            )
            if obs.model_id:
                unique_key = (key, obs.model_id, obs.setting, obs.snapshot_date)
                if unique_key in seen:
                    raise ValueError(
                        f"Lines {seen[unique_key]} and {line}: duplicate model, evaluation setting, and "
                        f"snapshot for {key.source} / {key.metric}. "
                        "Keep one observation for that setting and date."
                    )
                seen[unique_key] = line
            series[key].append(obs)
    for key, observations in series.items():
        if len({obs.score_direction for obs in observations}) != 1:
            raise ValueError(f"{key}: score_direction must be consistent within a series.")
    return series


def group_models(observations):
    models = defaultdict(list)
    for obs in observations:
        models[obs.model_id].append(obs)
    return models


def complete_settings(observations, dates):
    by_setting = defaultdict(dict)
    for obs in observations:
        if obs.score is not None:
            by_setting[obs.setting][obs.snapshot_date] = obs
    return {
        setting: tuple(by_date[day] for day in dates)
        for setting, by_date in by_setting.items()
        if all(day in by_date for day in dates)
    }


def select_settings(benchmark, arena):
    pairs = [(b, a) for b in benchmark for a in arena if b[0] == a[0] != "unknown"]
    status = "matched_effort"
    if not pairs:
        pairs = [(b, a) for b in benchmark for a in arena if "unknown" in (b[0], a[0])]
        status = "effort_unknown"
    if not pairs:
        return None, "no_shared_effort"
    if len(pairs) > 1:
        return None, "ambiguous_evaluation_settings"
    return pairs[0], status


def selected_scores(prefix, observations):
    def joined(field):
        return " | ".join(sorted({str(getattr(obs, field)) for obs in observations if getattr(obs, field)}))

    return {
        f"{prefix}_raw_model_names": joined("raw_model_name"),
        f"{prefix}_efforts": observations[0].effort,
        **{f"{prefix}_{field}": getattr(observations[0], field) for field in SETTING_FIELDS[1:]},
        f"{prefix}_source_urls": joined("source_url"),
        f"{prefix}_evaluation_dates": " | ".join(obs.evaluation_date for obs in observations),
        f"{prefix}_reported_ranks": " | ".join(obs.reported_rank for obs in observations),
        f"{prefix}_score_direction": observations[0].score_direction,
        f"{prefix}_snapshot_count": len(observations),
        f"{prefix}_snapshot_dates": " | ".join(obs.snapshot_date for obs in observations),
        f"{prefix}_snapshot_scores": " | ".join(str(obs.score) for obs in observations),
        f"{prefix}_mean_score": fmean(obs.score for obs in observations),
    }


def label_fields(prefix, key):
    return {f"{prefix}_{name}": value for name, value in zip(SeriesKey._fields, key)}


def review_rows(benchmark_key, source_key, observations, reason):
    return [
        {
            **label_fields("benchmark", benchmark_key),
            **source_key._asdict(),
            "reason": reason,
            "input_line": obs.line,
            **{field: getattr(obs, field) for field in (*INPUT_FIELDS, *OPTIONAL_FIELDS)
               if field not in {"source", "metric"}},
        }
        for obs in observations
    ]


def compare_series(benchmark_key, observations, arena_key, arena_models, arena_dates, snapshots=None):
    matches, review = [], []
    dates = sorted({obs.snapshot_date for obs in observations})
    if snapshots is not None and len(dates) != snapshots:
        return matches, review_rows(
            benchmark_key, benchmark_key, observations, f"benchmark_requires_{snapshots}_snapshots_found_{len(dates)}",
        )

    benchmark_models = group_models(observations)
    for key, models in ((benchmark_key, benchmark_models), (arena_key, arena_models)):
        review.extend(review_rows(benchmark_key, key, models.get("", []), "unverified_model_id"))

    model_ids = sorted((benchmark_models.keys() | arena_models.keys()) - {""})
    for model_id in model_ids:
        benchmark_rows = benchmark_models.get(model_id, [])
        arena_rows = arena_models.get(model_id, [])
        benchmark = complete_settings(benchmark_rows, dates)
        arena = complete_settings(arena_rows, arena_dates)
        if not benchmark or not arena:
            problems = []
            if not benchmark:
                problems.append("benchmark_incomplete_scores_or_settings" if benchmark_rows else "absent_from_benchmark")
            if not arena:
                problems.append("arena_incomplete_scores_or_settings" if arena_rows else "absent_from_arena")
            reason = " | ".join(problems)
            review.extend(review_rows(benchmark_key, benchmark_key, benchmark_rows, reason))
            review.extend(review_rows(benchmark_key, arena_key, arena_rows, reason))
            continue

        pair, status = select_settings(benchmark, arena)
        if pair is None:
            review.extend(review_rows(benchmark_key, benchmark_key, benchmark_rows, status))
            review.extend(review_rows(benchmark_key, arena_key, arena_rows, status))
            continue
        b_setting, a_setting = pair
        differences = [field for field, b, a in zip(SETTING_FIELDS, b_setting, a_setting)
                       if b != a and "unknown" not in (b, a)]
        notes = ["different: " + ", ".join(differences)] if differences else []
        if "unknown" in (*b_setting, *a_setting):
            notes.append("unknown setting metadata")
        matches.append({
            **label_fields("benchmark", benchmark_key),
            **label_fields("arena", arena_key), "model_id": model_id, "match_type": status,
            "settings_comparison": " | ".join(notes) or "same recorded settings",
            **selected_scores("benchmark", benchmark[b_setting]),
            **selected_scores("arena", arena[a_setting]),
        })
        for key, rows, completed, used in (
            (benchmark_key, benchmark_rows, benchmark, b_setting),
            (arena_key, arena_rows, arena, a_setting),
        ):
            for obs in rows:
                if obs.setting != used:
                    reason = "incomplete_setting_snapshots" if obs.setting not in completed else "setting_not_used_in_match"
                    review.extend(review_rows(benchmark_key, key, [obs], reason))
    return matches, review


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def average_ranks(values, higher=True):
    """Rank best as 1, assigning tied scores their average rank."""
    counts = Counter(values)
    ranks, offset = {}, 0
    for value in sorted(counts, reverse=higher):
        count = counts[value]
        ranks[value] = offset + (count + 1) / 2
        offset += count
    return [ranks[value] for value in values]


def add_ranks(rows):
    for prefix in ("benchmark", "arena"):
        ranks = average_ranks(
            [row[f"{prefix}_mean_score"] for row in rows],
            higher=rows[0][f"{prefix}_score_direction"] == "higher",
        ) if rows else []
        for row, rank in zip(rows, ranks):
            row[f"{prefix}_rank"] = rank
    for row in rows:
        row["rank_difference"] = row["benchmark_rank"] - row["arena_rank"]


def load_analysis_dependencies():
    try:
        import pandas as pd
        from scipy.stats import spearmanr
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise ValueError(
            "Rank correlation analysis requires pandas, scipy, and matplotlib. Install with "
            "python -m pip install -r requirements-match-benchmarks.txt"
        ) from error
    return pd, spearmanr, plt


def analyze(matches, keys, output_dir, min_models, dependencies):
    pd, spearmanr, plt = dependencies
    frame = pd.DataFrame(matches, columns=MATCH_FIELDS)
    results = []
    for index, key in enumerate(keys, 1):
        group = frame[(frame.benchmark_source == key.source) & (frame.benchmark_metric == key.metric)]
        for subset in ("pairwise", "multiple_benchmarks"):
            selected = group if subset == "pairwise" else group[group.matched_benchmark_count >= 2]
            n = len(selected)
            result = {**label_fields("benchmark", key), "subset": subset,
                      "matched_models": n, "spearman_rho": "", "p_value": ""}
            if n < min_models:
                result["status"] = "insufficient_models"
            elif selected.benchmark_mean_score.nunique() < 2 or selected.arena_mean_score.nunique() < 2:
                result["status"] = "constant_scores"
            else:
                # Rank within each subset; do not pool raw scores across benchmarks.
                b = selected.benchmark_mean_score.rank(ascending=selected.iloc[0].benchmark_score_direction == "lower")
                a = selected.arena_mean_score.rank(ascending=selected.iloc[0].arena_score_direction == "lower")
                rho, p_value = spearmanr(b, a)
                result.update(spearman_rho=float(rho), p_value=float(p_value), status="ok")
            results.append(result)
        if not group.empty:
            fig, ax = plt.subplots(figsize=(7, 6))
            ax.scatter(group.benchmark_rank, group.arena_rank)
            for row in group.itertuples():
                ax.annotate(row.model_id, (row.benchmark_rank, row.arena_rank), fontsize=7)
            ax.plot([1, len(group)], [1, len(group)], linestyle="--", color="gray")
            ax.set(xlabel="Benchmark rank (1 = best)", ylabel="Arena rank (1 = best)",
                   title=f"{key.source} / {key.metric} (n={len(group)})")
            fig.tight_layout()
            fig.savefig(output_dir / f"rank_comparison_{index:02d}.png", dpi=160)
            plt.close(fig)
    write_csv(output_dir / "correlations.csv", CORRELATION_FIELDS, results)
    successful = [row for row in results if row["subset"] == "pairwise" and row["status"] == "ok"]
    if successful:
        fig, ax = plt.subplots(figsize=(8, max(3, len(successful) * 0.5)))
        ax.barh([f"{r['benchmark_source']} / {r['benchmark_metric']}" for r in successful],
                [r["spearman_rho"] for r in successful])
        ax.set(xlim=(-1, 1), xlabel="Spearman rank correlation with Arena")
        ax.axvline(0, color="gray", linewidth=1)
        fig.tight_layout()
        fig.savefig(output_dir / "correlations.png", dpi=160)
        plt.close(fig)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv_file", type=Path, help="Completed input CSV")
    parser.add_argument("--arena-source", default="Arena", help="Reference source name (default: Arena)")
    parser.add_argument("--output-dir", type=Path, default=Path("matching_results"))
    parser.add_argument("--snapshots", type=int, help="Optionally require this many dates per series (default: use all available dates)")
    # Retain compatibility with older invocations; analysis now always runs.
    parser.add_argument("--analyze", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--min-models", type=int, default=4, help="Minimum overlap to calculate a correlation (default: 4)")
    args = parser.parse_args()
    try:
        if (args.snapshots is not None and args.snapshots < 1) or args.min_models < 3:
            raise ValueError("--snapshots must be positive and --min-models must be at least 3.")
        dependencies = load_analysis_dependencies()
        series = read_scores(args.csv_file)
        arena_keys = [key for key in series if key.source.casefold() == args.arena_source.casefold()]
        if len(arena_keys) != 1:
            raise ValueError("Provide exactly one Arena reference series (one source and metric).")
        arena_key = arena_keys[0]
        arena_observations = series.pop(arena_key)
        arena_dates = sorted({obs.snapshot_date for obs in arena_observations})
        if args.snapshots is not None and len(arena_dates) != args.snapshots:
            raise ValueError(f"Arena requires {args.snapshots} snapshot dates; found {len(arena_dates)}.")
        if not series:
            raise ValueError("Include at least one benchmark series alongside Arena.")
        arena_models = group_models(arena_observations)
        keys = sorted(series)
        matches, review, summaries = [], [], []
        for key in keys:
            observations = series[key]
            series_matches, series_review = compare_series(
                key, observations, arena_key, arena_models, arena_dates, args.snapshots,
            )
            add_ranks(series_matches)
            matches.extend(series_matches)
            review.extend(series_review)
            benchmark_ids = {obs.model_id for obs in observations} - {""}
            arena_ids = set(arena_models) - {""}
            summaries.append({
                **label_fields("benchmark", key), "benchmark_verified_models": len(benchmark_ids),
                "arena_verified_models": len(arena_ids), "shared_verified_models": len(benchmark_ids & arena_ids),
                "matched_models": len(series_matches), "review_rows": len(series_review),
                "status": ("invalid_snapshot_count" if args.snapshots is not None and len({obs.snapshot_date for obs in observations}) != args.snapshots
                           else "insufficient_models" if len(series_matches) < args.min_models else "ok"),
            })
        # Count distinct benchmark sources, not metrics from the same benchmark.
        coverage = defaultdict(set)
        for row in matches:
            coverage[row["model_id"]].add(row["benchmark_source"])
        for row in matches:
            row["matched_benchmark_count"] = len(coverage[row["model_id"]])
        for summary in summaries:
            summary["multiple_benchmark_models"] = sum(
                row["matched_benchmark_count"] >= 2 for row in matches
                if (row["benchmark_source"], row["benchmark_metric"]) ==
                   (summary["benchmark_source"], summary["benchmark_metric"])
            )
        output_names = ["matched_scores.csv", "review_rows.csv", "comparison_summary.csv"]
        output_names += ["correlations.csv", "correlations.png"]
        output_names += [f"rank_comparison_{i:02d}.png" for i in range(1, len(keys) + 1)]
        if args.csv_file.resolve() in {(args.output_dir / name).resolve() for name in output_names}:
            raise ValueError("Choose an output directory that will not overwrite the input CSV.")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        write_csv(args.output_dir / "matched_scores.csv", MATCH_FIELDS, matches)
        write_csv(args.output_dir / "review_rows.csv", REVIEW_FIELDS, review)
        correlations = analyze(matches, keys, args.output_dir, args.min_models, dependencies)
        pairwise = {
            (row["benchmark_source"], row["benchmark_metric"]): row
            for row in correlations if row["subset"] == "pairwise"
        }
        for summary in summaries:
            result = pairwise[summary["benchmark_source"], summary["benchmark_metric"]]
            summary.update(spearman_rho=result["spearman_rho"], p_value=result["p_value"],
                           correlation_status=result["status"])
        write_csv(args.output_dir / "comparison_summary.csv", SUMMARY_FIELDS, summaries)
    except (OSError, ValueError) as error:
        parser.exit(2, f"Error: {error}\n")
    print(f"{len(matches)} matched model rows; {len(review)} review rows → {args.output_dir}")
    for summary in summaries:
        correlation = (f"Spearman rho={summary['spearman_rho']:.4f}, p={summary['p_value']:.4g}"
                       if summary["correlation_status"] == "ok"
                       else f"correlation unavailable: {summary['correlation_status']}")
        print(f"{summary['benchmark_source']} / {summary['benchmark_metric']}: "
              f"{summary['matched_models']} matched models; {correlation}")
    if not matches:
        print("No model versions matched. Check review_rows.csv.", file=sys.stderr)


if __name__ == "__main__":
    main()
