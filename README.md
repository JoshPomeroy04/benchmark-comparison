# Benchmark matching and analysis

`match_benchmarks.py` implements the collection and comparison workflow.

From this directory, run:

```bash
python -m pip install -r requirements-match-benchmarks.txt
python match_benchmarks.py input.csv --output-dir proposal_results
```

By default, the script uses **all available collection dates** for each
source/metric, including Arena. Each model needs a numeric score at every date
in its series in one stable setting. It averages those scores, then ranks the averaged scores within each benchmark's
matched model set. Ties receive average ranks; 1 is best. Dates need not coincide
across sources, and series may have different numbers of dates. Use comparable
collection windows and evaluation versions. To enforce the proposal's three-date
plan explicitly, pass `--snapshots 3`.

The existing `benchmark_data - benchmark_data.csv` has two dates and works
with the default settings:

```bash
python match_benchmarks.py 'benchmark_data - benchmark_data (1).csv' \
  --output-dir preliminary_results
```

## Input and matching

The original seven columns remain required:
`source,metric,snapshot_date,raw_model_name,model_id,effort,score`.

Optional columns preserve collection provenance and settings:

| Column | Meaning |
| --- | --- |
| `source_url` | Original leaderboard or archived snapshot URL |
| `evaluation_date` | Published evaluation date, when known; distinct from collection date |
| `reported_rank` | Published positive rank, when available |
| `tools` | Tool configuration; use `none` only when explicitly absent |
| `agent_framework` | Framework or harness; `none` only when explicitly absent |
| `evaluation_setup` | Benchmark version, subset, or other configuration |
| `score_direction` | `higher` (default) or `lower`; consistent within a source/metric |

Dates use `YYYY-MM-DD`. Blank scores are missing, never zero. Blank effort and
setting fields mean `unknown`. Model IDs are exact, case-sensitive, manually
verified version identifiers. Blank IDs are excluded. Similar names do not match.
Keep different evaluation versions/subsets in separate source/metric series.

The matcher first looks for complete settings sharing a known effort. If none
exist, it permits a setting pair with unknown effort and labels that uncertainty.
Two incompatible known efforts do not match. If several setting pairs qualify,
the model goes to review as `ambiguous_evaluation_settings`; select one setting
using a documented rule in a separate input CSV. Different efforts or frameworks
are never averaged together. Cross-source tool/framework differences are recorded
in `settings_comparison`, as the proposal anticipates, but do not change model ID
equivalence or silently cause exclusion.

## Outputs

- `matched_scores.csv`: one model per benchmark series, with means, original
  snapshot scores/dates, provenance, settings, matched-source coverage and ranks.
- `review_rows.csv`: excluded or unused observations with input line and reason.
  Arena observations may recur because each benchmark is compared separately.
- `comparison_summary.csv`: verified and shared ID counts, usable matched counts,
  multiple-benchmark counts, and insufficient-overlap or invalid-date status.
  Also includes pairwise `spearman_rho`, `p_value`, and `correlation_status`
  (`ok`, `insufficient_models`, or `constant_scores`).
- `correlations.csv`: Spearman rho and two-sided SciPy p-values
  for each pairwise comparison and a sensitivity subset restricted to models
  matched on at least two distinct benchmark sources. Ranks are recomputed within
  each subset. Multiple metrics from one source count as one benchmark.
- `rank_comparison_XX.png` for nonempty comparisons and
  `correlations.png` when any pairwise correlation can be calculated.

Correlation analysis and plots run by default; no `--analyze` flag is needed.
The old flag remains accepted for compatibility. The terminal also reports each
pairwise correlation or the reason it could not be calculated. Matching model IDs
is the pairing step: each correlation compares benchmark and Arena ranks for the
same model versions, rather than pairing unrelated models by leaderboard position.

`rank_difference` is benchmark rank minus Arena rank within the matched set;
large absolute differences identify discrepancies. Published ranks are preserved
as metadata; the analysis ranks mean scores over the same shared models instead
of comparing positions from leaderboards with different model populations.

Correlations require at least four models by default (`--min-models`, minimum 3).
This is a configurable reporting guard, not a threshold specified in the proposal
or evidence of statistical power. Constant-score comparisons receive no
correlation. P-values are asymptotic, unadjusted for multiple comparisons, and
should be treated as exploratory, especially with small samples. The script does
not infer causality, evaluate benchmark validity, or enforce a fixed list of seven
benchmark names.

Existing named outputs are overwritten. Use a fresh output directory for each
run so plots from earlier runs cannot be mistaken for current results. Snapshot
columns now use date/score lists instead of the old fixed two-date columns.

Run the checks with:

```bash
python -m unittest discover -s . -p 'test_match_benchmarks.py' -v
```

Analysis tests skip when the required analysis dependencies are unavailable.
