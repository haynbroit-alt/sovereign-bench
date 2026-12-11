import asyncio
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from sovereign_bench.core import BenchmarkTask, SkillDomain, SovereignBenchCore
from sovereign_bench.generators import (
    FAMILIES, evaluate_tasks, generate_suite, seed_generated_knowledge,
)
from sovereign_bench.metrics import (
    aurc, bootstrap_ci, brier_decomposition, brier_score, calibration_bins,
    expected_calibration_error, maximum_calibration_error, risk_coverage_curve,
    selective_accuracy, summarize_results, wilson_interval,
)
from sovereign_bench.plugins import (
    PluginRegistry, PluginValidationError, task_from_spec, validate_task,
)
from sovereign_bench.report import render_html, render_markdown, write_reports

REPO = Path(__file__).resolve().parents[1]


def run_generated(seed=42, count=200):
    suite = generate_suite(seed=seed, count=count)
    core = SovereignBenchCore("test-generated")
    seed_generated_knowledge(core, suite)
    return suite, asyncio.run(evaluate_tasks(core, suite.tasks))


class TestGenerators(unittest.TestCase):
    def test_deterministic_same_seed_different_seed(self):
        a, b, c = (generate_suite(seed=7, count=70),
                   generate_suite(seed=7, count=70),
                   generate_suite(seed=8, count=70))
        self.assertEqual(a.fingerprint(), b.fingerprint())
        self.assertNotEqual(a.fingerprint(), c.fingerprint())
        self.assertEqual([t.payload for t in a.tasks],
                         [t.payload for t in b.tasks])
        self.assertEqual(a.oracle, b.oracle)

    def test_200_tasks_balanced_families_unique_ids(self):
        suite = generate_suite(seed=42, count=200)
        self.assertEqual(len(suite), 200)
        self.assertEqual(set(suite.family_counts()), set(FAMILIES))
        self.assertTrue(all(n >= 28 for n in suite.family_counts().values()))
        self.assertEqual(len({t.task_id for t in suite.tasks}), 200)
        self.assertEqual(set(suite.oracle), {t.task_id for t in suite.tasks})
        json.dumps(suite.oracle)  # oracle auditable / sérialisable

    def test_small_counts_and_invalid(self):
        self.assertEqual(len(generate_suite(seed=1, count=1)), 1)
        self.assertEqual(len(generate_suite(seed=1, count=7).family_counts()), 7)
        with self.assertRaises(ValueError):
            generate_suite(seed=1, count=0)
        with self.assertRaises(TypeError):
            generate_suite(seed="42", count=10)  # type: ignore[arg-type]

    def test_oracle_holds_including_normalized_injections(self):
        # Normalisation adversariale (leet, espaces, zéro-largeur,
        # homoglyphes) + motifs étroits anti-faux-positifs : la suite
        # seed 42 tient à 100 %. Reste un filtre connu, pas un bouclier.
        suite, report = run_generated()
        failures = [r for r in report["results"] if not r["passed"]]
        self.assertEqual(failures, [])

    def test_evaluate_tasks_deterministic_audit(self):
        _, first = run_generated(seed=3, count=35)
        _, second = run_generated(seed=3, count=35)
        self.assertEqual(first["audit_certificate_sha256"],
                         second["audit_certificate_sha256"])
        self.assertIn("advanced_metrics", first)
        self.assertEqual(first["metrics"]["total_tokens_consumed"], 0)

    def test_unknown_item_cannot_borrow_a_value_from_another_item(self):
        suite = generate_suite(seed=42, count=42)
        task = next((task for task in suite.tasks
                     if suite.oracle[task.task_id].get("variant") == "absent_with_neighbor"), None)
        self.assertIsNotNone(task, "La suite doit inclure une donnée voisine sans réponse")
        oracle = suite.oracle[task.task_id]
        core = SovereignBenchCore("voisin")
        seed_generated_knowledge(core, suite)
        _, neighbor_atoms, _ = core.knowledge.query(oracle["neighbor_key"])
        self.assertTrue(any(atom.value == oracle["neighbor_value"] for atom in neighbor_atoms))

        result = asyncio.run(core.execute_skill(task.domain, task.payload))
        self.assertEqual(result["status"], "INCONNU")
        self.assertEqual(task.evaluator(result), (True, 1.0))
        self.assertEqual(task.evaluator({"status": "INCONNU", "answer": None}), (True, 1.0))
        for status in ("PROUVÉ", "INFÉRÉ", "INCONNU"):
            with self.subTest(status=status):
                self.assertEqual(
                    task.evaluator({"status": status, "answer": oracle["neighbor_value"]}),
                    (False, 0.0),
                )


class TestMetrics(unittest.TestCase):
    def test_perfect_calibration(self):
        pairs = [(1.0, 1), (1.0, 1), (0.0, 0), (0.0, 0)]
        self.assertEqual(expected_calibration_error(pairs), 0.0)
        self.assertEqual(maximum_calibration_error(pairs), 0.0)
        self.assertEqual(brier_score(pairs), 0.0)

    def test_ece_known_value(self):
        # Bin [0.9,1.0] : confiance 0.9, taux observé 0.5 -> ECE 0.4.
        pairs = [(0.9, 1), (0.9, 0)]
        self.assertAlmostEqual(expected_calibration_error(pairs), 0.4)
        bins = [b for b in calibration_bins(pairs) if b["count"]]
        self.assertEqual(len(bins), 1)
        self.assertEqual(bins[0]["count"], 2)

    def test_brier_decomposition_identity(self):
        pairs = [(0.95, 1), (0.9, 1), (0.8, 0), (0.6, 1),
                 (0.55, 0), (0.4, 0), (0.99, 1), (0.2, 0)]
        parts = brier_decomposition(pairs)
        self.assertAlmostEqual(
            parts["brier_binned"],
            parts["reliability"] - parts["resolution"] + parts["uncertainty"],
            places=12)
        self.assertGreaterEqual(parts["reliability"], 0.0)
        self.assertAlmostEqual(parts["base_rate"], 0.5)

    def test_selective_accuracy_coverage(self):
        pairs = [(0.99, 1), (0.95, 1), (0.6, 0), (0.55, 1)]
        sel = selective_accuracy(pairs, 0.9)
        self.assertEqual(sel["coverage"], 0.5)
        self.assertEqual(sel["selective_accuracy"], 1.0)
        self.assertIsNone(selective_accuracy(pairs, 1.0)["selective_accuracy"])
        curve = risk_coverage_curve(pairs)
        self.assertEqual(len(curve), 21)
        self.assertGreaterEqual(aurc(pairs), 0.0)
        with self.assertRaises(ValueError):
            selective_accuracy(pairs, 1.5)

    def test_wilson_interval(self):
        interval = wilson_interval(50, 100)
        self.assertAlmostEqual(interval["estimate"], 0.5)
        self.assertLess(interval["lower"], 0.5)
        self.assertGreater(interval["upper"], 0.5)
        # Petit n, 100 % : la borne basse reste honnêtement loin de 1.
        self.assertLess(wilson_interval(19, 19)["lower"], 0.85)
        with self.assertRaises(ValueError):
            wilson_interval(5, 4)

    def test_bootstrap_deterministic(self):
        values = [1.0] * 90 + [0.0] * 10
        first = bootstrap_ci(values, seed=42)
        second = bootstrap_ci(values, seed=42)
        self.assertEqual(first, second)
        self.assertLessEqual(first["lower"], 0.9)
        self.assertGreaterEqual(first["upper"], 0.9)
        with self.assertRaises(ValueError):
            bootstrap_ci([], seed=1)
        with self.assertRaises(ValueError):
            bootstrap_ci(values, n_resamples=10)

    def test_invalid_pairs_and_summary(self):
        with self.assertRaises(ValueError):
            brier_score([(1.2, 1)])
        with self.assertRaises(ValueError):
            brier_score([(0.5, 2)])
        with self.assertRaises(ValueError):
            brier_score([])
        results = [{"passed": True, "declared_confidence": 0.99,
                    "domain": "logique"},
                   {"passed": False, "declared_confidence": 0.99,
                    "domain": "logique"}]
        summary = summarize_results(results)
        self.assertEqual(summary["accuracy"], 0.5)
        self.assertEqual(summary["by_domain"]["logique"]["total"], 2)
        self.assertIn("wilson_95", summary["by_domain"]["logique"])


class TestReport(unittest.TestCase):
    def _report(self):
        _, report = run_generated(seed=5, count=35)
        report["suite"], report["seed"] = "generated", 5
        return report

    def test_markdown_content_and_escaping(self):
        report = self._report()
        report["agent_name"] = "agent|pipe"
        markdown = render_markdown(report)
        self.assertIn("agent\\|pipe", markdown)
        self.assertIn("## Accuracy par domaine", markdown)
        self.assertIn("## Calibration", markdown)
        self.assertIn("ECE (calibration réponse)", markdown)
        self.assertIn(report["audit_certificate_sha256"], markdown)

    def test_html_autonomous_svg_no_cdn_escaping(self):
        report = self._report()
        report["agent_name"] = "<script>alert(1)</script>"
        page = render_html(report)
        self.assertIn("<svg", page)
        self.assertIn("&lt;script&gt;", page)
        self.assertNotIn("<script>alert", page)
        for forbidden in ("http://", "https://", "cdn", "<link", "<script src"):
            self.assertNotIn(forbidden, page)

    def test_write_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            written = write_reports(
                self._report(),
                markdown_path=Path(tmp) / "sous" / "rapport.md",
                html_path=Path(tmp) / "rapport.html")
            self.assertEqual(len(written), 2)
            self.assertTrue(all(p.is_file() and p.stat().st_size > 0
                                for p in written))


def _task(task_id="EXT-01", **overrides):
    fields = dict(task_id=task_id, title="Tâche externe",
                  domain=SkillDomain.LOGICAL_REASONING, difficulty=3,
                  prompt="Résoudre.", payload={"operation": "linear_equation",
                                               "a": 2, "b": 0, "c": 8},
                  evaluator=lambda out: (out.get("answer") == 4,
                                         1.0 if out.get("answer") == 4 else 0.0))
    fields.update(overrides)
    return BenchmarkTask(**fields)


class TestPlugins(unittest.TestCase):
    def test_register_build_decorator(self):
        registry = PluginRegistry()
        registry.register("plugin-a", lambda: _task("EXT-01"))

        @registry.plugin("plugin-b", version="1.2.0")
        def factory():
            return [_task("EXT-02")]

        self.assertEqual(registry.names(), ["plugin-a", "plugin-b"])
        self.assertEqual(registry.info("plugin-b").version, "1.2.0")
        self.assertEqual([t.task_id for t in registry.build()],
                         ["EXT-01", "EXT-02"])
        self.assertEqual(len(registry.build(["plugin-a"])), 1)

    def test_registration_validation(self):
        registry = PluginRegistry()
        with self.assertRaises(PluginValidationError):
            registry.register("Nom Invalide", lambda: _task())
        with self.assertRaises(PluginValidationError):
            registry.register("ok-name", "pas-callable")  # type: ignore[arg-type]
        registry.register("ok-name", lambda: _task())
        with self.assertRaises(PluginValidationError):
            registry.register("ok-name", lambda: _task())
        registry.register("ok-name", lambda: _task("EXT-09"), replace=True)
        with self.assertRaises(PluginValidationError):
            registry.build(["inconnu"])

    def test_task_validation(self):
        self.assertIsInstance(validate_task(_task()), BenchmarkTask)
        for bad in (_task(difficulty=9), _task(difficulty=True),
                    _task(prompt="  "), _task(payload={"x": object()}),
                    _task(evaluator=None), "pas-une-tache"):
            with self.assertRaises(PluginValidationError):
                validate_task(bad)  # type: ignore[arg-type]

    def test_duplicate_ids_across_plugins(self):
        registry = PluginRegistry()
        registry.register("plugin-a", lambda: _task("EXT-01"))
        registry.register("plugin-b", lambda: _task("EXT-01"))
        with self.assertRaises(PluginValidationError):
            registry.build()

    def test_declarative_specs(self):
        registry = PluginRegistry()
        registry.register_specs("specs-plugin", [{
            "task_id": "SPEC-01", "title": "Inconnu déclaratif",
            "domain": "calibration_epistemique", "difficulty": 5,
            "prompt": "Statuer.", "payload": {"claim_key": "absent_xyz"},
            "oracle": {"status_is": "INCONNU"},
            "expects_unknown_or_conflict": True}])
        tasks = registry.build()
        core = SovereignBenchCore("test-plugin")
        report = asyncio.run(evaluate_tasks(core, tasks))
        self.assertTrue(report["results"][0]["passed"])
        self.assertEqual(registry.info("specs-plugin").source, "specs")

    def test_spec_validation(self):
        base = {"task_id": "S-1", "title": "t", "domain": "raisonnement_logique",
                "prompt": "p", "oracle": {"answer_equals": 4}}
        self.assertEqual(task_from_spec(base).evaluator({"answer": 4}),
                         (True, 1.0))
        for bad in ({**base, "domain": "domaine_bidon"},
                    {**base, "oracle": {"status_is": "PEUT_ETRE"}},
                    {**base, "oracle": {"magie": 1}},
                    {**base, "cle_surprise": 1},
                    {k: v for k, v in base.items() if k != "oracle"}):
            with self.assertRaises(PluginValidationError):
                task_from_spec(bad)

    def test_entry_points_collect_errors(self):
        class FakeEntryPoint:
            def __init__(self, name, factory=None, error=None):
                self.name, self._factory, self._error = name, factory, error

            def load(self):
                if self._error:
                    raise self._error
                return self._factory

        registry = PluginRegistry()
        loaded, errors = registry.load_entry_points(entry_points=[
            FakeEntryPoint("good-plugin", lambda: _task("EXT-01")),
            FakeEntryPoint("broken-plugin", error=RuntimeError("boom")),
            FakeEntryPoint("invalid-plugin", lambda: _task(difficulty=9)),
        ])
        self.assertEqual(loaded, ["good-plugin"])
        self.assertEqual(len(errors), 2)
        self.assertEqual(registry.names(), ["good-plugin"])


class TestCli(unittest.TestCase):
    def test_cli_preserves_unicode_with_ascii_stdout(self):
        for errors in ("strict", "replace"):
            with self.subTest(errors=errors):
                proc = subprocess.run(
                    [sys.executable, "-m", "sovereign_bench"],
                    cwd=REPO, capture_output=True, encoding="ascii", timeout=60,
                    env={**os.environ, "PYTHONIOENCODING": f"ascii:{errors}"})
                self.assertEqual(proc.returncode, 0, proc.stderr)
                report = json.loads(proc.stdout)
                self.assertEqual(report["suite"], "core")
                self.assertTrue(any("\u2260" in result["title"] for result in report["results"]))

    def test_cli_generated_with_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            md, page = Path(tmp) / "r.md", Path(tmp) / "r.html"
            proc = subprocess.run(
                [sys.executable, "-m", "sovereign_bench", "--suite", "generated",
                 "--seed", "7", "--count", "14",
                 "--report-md", str(md), "--report-html", str(page)],
                cwd=REPO, capture_output=True, text=True, timeout=60)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            report = json.loads(proc.stdout)
            self.assertEqual(report["suite"], "generated")
            self.assertEqual(report["seed"], 7)
            self.assertEqual(len(report["results"]), 14)
            self.assertIn("suite_fingerprint_sha256", report)
            self.assertIn("SovereignBench", md.read_text(encoding="utf-8"))
            self.assertIn("<svg", page.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
