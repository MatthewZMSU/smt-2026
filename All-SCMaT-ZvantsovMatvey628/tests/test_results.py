"""Проверки обработки экспериментов; Matplotlib и запуск решателей не нужны."""

import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest

from analyze_results import Case, aggregate, analyze, audit_logs, load_runs, percentile, read_run
from plot_results import load_analysis


class ResultsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.input = self.root/"input"
        self.output = self.root/"output"
        self.input.mkdir()
        # Медиана сумм равна 10, сумма медиан слоёв равна 3.
        durations = ((1., 8., 1.), (8., 1., 1.), (1., 1., 8.))
        for dims in (0, 1):
            for n in (4, 8):
                for version, threads in (("sequential", 1), ("openmp", 1), ("openmp", 2)):
                    case = Case(dims, n, version, threads, 1)
                    for repeat, times in enumerate(durations, 1):
                        layers = []
                        for step, duration in enumerate(times):
                            error = (step+1)/n**2
                            layers.append(dict(step=step, time=duration/threads,
                                               max_error=error, mae=.3*error, rmse=.5*error))
                        (self.input/case.filename(repeat)).write_text(json.dumps(layers), encoding="utf-8")

    def run_analysis(self, **overrides):
        options = dict(steps=2, repeats=3, sizes=(4, 8), threads=(1, 2))
        options.update(overrides)
        return analyze(self.input, self.output, **options)

    def target_path(self):
        return self.input/Case(0, 4, "openmp", 2, 1).filename(1)

    def test_median_of_complete_runs_and_quartiles(self):
        summary, layers, _ = aggregate(load_runs(self.input, 2))
        seq = next(row for row in summary if row["n"] == 4 and row["dims_pi"] == 0 and row["version"] == "sequential")
        self.assertEqual(seq["time_median_s"], 10.)
        layer_medians = [row["time"] for row in layers if row["n"] == 4 and row["dims_pi"] == 0 and row["version"] == "sequential"]
        self.assertEqual(sum(layer_medians), 3.)
        self.assertEqual(seq["time_q25_s"], 10.)
        self.assertEqual(seq["time_q75_s"], 10.)

    def test_speedup_bases_and_efficiency(self):
        summary, _, details = aggregate(load_runs(self.input, 2))
        self.assertFalse(details)
        for row in summary:
            if row["version"] == "openmp":
                self.assertEqual(row["seq_speedup"], row["threads"])
                self.assertEqual(row["omp_speedup"], row["threads"])
                self.assertEqual(row["efficiency"], 1.)
                self.assertEqual(row["comparison_status"], "ok")

    def test_detects_individual_layer_metric_mismatch(self):
        path = self.target_path()
        layers = json.loads(path.read_text())
        layers[1]["mae"] *= 2
        path.write_text(json.dumps(layers))
        _, _, details = aggregate(load_runs(self.input, 2))
        self.assertEqual(len(details), 1)
        self.assertEqual((details[0]["metric"], details[0]["step"], details[0]["run"]), ("mae", 1, 1))
        report = self.run_analysis()
        self.assertEqual(report["metric_mismatches"], 1)
        self.assertIn("mae", (self.output/"mismatches.csv").read_text())

    def test_error_is_maximum_across_layers_and_repeats(self):
        path = self.target_path()
        layers = json.loads(path.read_text())
        layers[0]["max_error"] = 2.
        path.write_text(json.dumps(layers))
        summary, _, _ = aggregate(load_runs(self.input, 2))
        row = next(row for row in summary if row["dims_pi"] == 0 and row["n"] == 4 and row["threads"] == 2)
        self.assertEqual(row["max_error"], 2.)
        self.assertEqual(row["final_max_error"], 3/16)

    def test_missing_baselines_do_not_create_speedups(self):
        runs = [run for run in load_runs(self.input, 2) if run.case.version != "sequential"]
        summary, _, details = aggregate(runs)
        self.assertFalse(details)
        self.assertTrue(all(row["seq_speedup"] is None for row in summary))
        self.assertTrue(all(row["comparison_status"] == "missing_baseline" for row in summary))
        runs = [run for run in load_runs(self.input, 2) if not (run.case.version == "openmp" and run.case.threads == 1)]
        summary, _, _ = aggregate(runs)
        self.assertTrue(all(row["omp_speedup"] is None for row in summary if row["version"] == "openmp"))

    def test_invalid_numeric_fields(self):
        path = self.target_path()
        original = json.loads(path.read_text())
        for key in ("time", "max_error", "mae", "rmse"):
            for value in (True, "0.1", "NaN", float("nan"), float("inf"), -1, None):
                with self.subTest(key=key, value=value):
                    layers = copy.deepcopy(original)
                    layers[1][key] = value
                    path.write_text(json.dumps(layers))
                    with self.assertRaises(ValueError):
                        read_run(path, 2)

    def test_invalid_steps_and_duplicate_json_keys(self):
        path = self.target_path()
        original = json.loads(path.read_text())
        invalid = [original[:-1], original[::-1], [], {}, "truncated"]
        for value in (True, 1.0, "1"):
            layers = copy.deepcopy(original)
            layers[1]["step"] = value
            invalid.append(layers)
        for layers in invalid:
            with self.subTest(layers=layers):
                path.write_text(json.dumps(layers))
                with self.assertRaises(ValueError):
                    read_run(path, 2)
        path.write_text('[{"step":0,"step":0}]')
        with self.assertRaisesRegex(ValueError, "повторяющийся"):
            read_run(path, 0)

    def test_duplicate_runs_in_subdirectories(self):
        duplicate = self.input/"copy"
        duplicate.mkdir()
        (duplicate/self.target_path().name).write_text(self.target_path().read_text())
        with self.assertRaisesRegex(ValueError, "дублирующийся"):
            load_runs(self.input, 2)

    def test_strict_coverage_fails_before_writing_outputs(self):
        self.target_path().unlink()
        with self.assertRaisesRegex(ValueError, "неполная серия"):
            self.run_analysis(strict=True)
        self.assertFalse(self.output.exists())

    def test_end_to_end_exports_and_plot_input(self):
        report = self.run_analysis(strict=True)
        self.assertEqual(report["expected_files"], 36)
        self.assertEqual(report["actual_files"], 36)
        self.assertFalse(report["missing_files"])
        summary, layers, metadata = load_analysis(self.output)
        self.assertEqual(len(summary), 12)
        self.assertEqual(len(layers), 36)
        self.assertEqual(metadata["tau"], .001)
        self.assertEqual(layers[2]["physical_time_s"], .002)
        with (self.output/"runs.csv").open() as source:
            self.assertEqual(len(list(csv.DictReader(source))), 36)
        for name in ("sequential-unit", "sequential-pi", "openmp-unit", "openmp-pi"):
            table = (self.output/"tables"/f"{name}.tex").read_text()
            self.assertIn(r"\begin{longtable}", table)
            self.assertIn(r"\end{longtable}", table)
            self.assertNotIn(r"\textemdash", table)

    def test_partial_analysis_preserves_empty_baseline_in_csv(self):
        for path in self.input.glob("*sequential*.json"):
            path.unlink()
        report = self.run_analysis()
        self.assertEqual(len(report["missing_files"]), 12)
        summary, _, _ = load_analysis(self.output)
        self.assertTrue(all(row["seq_speedup"] is None for row in summary))

    def test_single_repeat_has_finite_statistics(self):
        runs = [run for run in load_runs(self.input, 2) if run.repeat == 1]
        summary, _, _ = aggregate(runs)
        for row in summary:
            self.assertEqual(row["repeats"], 1)
            self.assertEqual(row["time_stdev_s"], 0.)
            self.assertEqual(row["time_q25_s"], row["time_q75_s"])

    def test_quartiles_interpolate_between_observations(self):
        self.assertEqual(percentile([16, 2, 8, 4], .25), 3.5)
        self.assertEqual(percentile([16, 2, 8, 4], .75), 10.)

    def test_outputs_cannot_contaminate_input_directory(self):
        self.output = self.input/"analysis"
        with self.assertRaisesRegex(ValueError, "за пределами"):
            self.run_analysis()

    def test_missing_cases_replace_previously_generated_tables(self):
        self.run_analysis()
        table = self.output/"tables"/"sequential-unit.tex"
        self.assertNotIn("Нет данных", table.read_text())
        for path in self.input.glob("*sequential-dims_pi0-*.json"):
            path.unlink()
        self.run_analysis()
        self.assertIn("Нет данных", table.read_text())

    def test_overview_and_variability_use_all_repeats(self):
        path = self.target_path()
        layers = json.loads(path.read_text())
        for layer in layers:
            layer["time"] *= 10
        path.write_text(json.dumps(layers))
        report = self.run_analysis()
        self.assertEqual(report["variable_configurations"], 1)
        with (self.output/"variability.csv").open() as source:
            row, = list(csv.DictReader(source))
        self.assertEqual(float(row["time_max_min_ratio"]), 10.)
        self.assertIn("summary.csv", (self.output/"index.html").read_text())
        with (self.output/"best.csv").open() as source:
            self.assertEqual(len(list(csv.DictReader(source))), 4)
        self.assertTrue((self.output/"tables"/"best.tex").is_file())

    def test_log_audit_detects_settings_and_stderr(self):
        logs = self.input/"logs"
        logs.mkdir()
        (logs/"job.out").write_text("Successfully completed.\n--steps 2 --tau 0.001\n")
        result = audit_logs(self.input, 2, .001)
        self.assertEqual(result["successful_jobs"], 1)
        self.assertFalse(result["settings_mismatches"])
        (logs/"job.err").write_text("example diagnostic")
        result = audit_logs(self.input, 20, .01)
        self.assertEqual(result["settings_mismatches"], ["job.out"])
        self.assertEqual(result["nonempty_stderr"], ["job.err"])


if __name__ == "__main__":
    unittest.main()
