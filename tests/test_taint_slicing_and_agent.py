"""Unit tests for read-only repo tools, agentic triage, SARIF/PR reporting, and end-to-end dry run."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agentic_sast.cli import run_pipeline
from agentic_sast.config import PipelineConfig
from agentic_sast.github_reporter import (
    SUMMARY_MARKER,
    build_sarif_log,
    format_inline_review_comment,
    format_pr_summary_markdown,
)
from agentic_sast.llm_agent import RepoReadOnlyTools

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
SAMPLE_REPO = FIXTURES_DIR / "sample_repo"
SAMPLE_DIFF = FIXTURES_DIR / "sample_pr.diff"
SAMPLE_CPGS = FIXTURES_DIR / "sample_cpgs"


class TestTaintSlicingAndAgent(unittest.TestCase):
    def test_repo_read_only_tools_and_path_traversal_guard(self) -> None:
        tools = RepoReadOnlyTools(SAMPLE_REPO)

        header_text = tools.read_file_lines("src/packet_parser.h", 1, 10)
        self.assertIn("MAX_HEADER_LEN 64", header_text)

        # Path traversal outside repo must be blocked
        blocked = tools.read_file_lines("../../../../etc/passwd", 1, 5)
        self.assertIn("Error:", blocked)

        # Symbol search finds macro & function definitions
        hits = tools.search_symbol("MAX_HEADER_LEN")
        self.assertIn("packet_parser.h", hits)
        self.assertIn("packet_parser.c", hits)

    def test_end_to_end_dry_run_on_fixtures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            sarif_path = Path(tmp_dir) / "results.sarif"
            json_path = Path(tmp_dir) / "report.json"

            cfg = PipelineConfig(
                repo_path=SAMPLE_REPO,
                diff_file=SAMPLE_DIFF,
                cpg_input_dir=SAMPLE_CPGS,
                # Use a nonexistent checkpoint path so the dry-run test stays
                # deterministic even when models/best_model.pt is mounted in Docker.
                model_path=Path(tmp_dir) / "no_ckpt.pt",
                gnn_threshold=0.50,
                dry_run=True,
                mock_llm=True,
                sarif_out=sarif_path,
                json_out=json_path,
                fail_on_vuln=True,
                fail_min_confidence="MEDIUM",
            )
            cfg.validate()

            report, exit_code = run_pipeline(cfg)

            self.assertEqual(report.files_scanned, 1)
            self.assertEqual(report.functions_analyzed, 2)
            self.assertGreaterEqual(len(report.confirmed_vulnerabilities), 1)
            self.assertEqual(exit_code, 1)

            # Verify CWE-787 buffer overflow finding and inline suggestion formatting
            cwes = {f.verdict.cwe_id for f in report.confirmed_vulnerabilities}
            self.assertIn("CWE-787", cwes)

            summary_md = format_pr_summary_markdown(report)
            self.assertIn(SUMMARY_MARKER, summary_md)
            self.assertIn("CWE-787", summary_md)

            inline = format_inline_review_comment(report.confirmed_vulnerabilities[0])
            self.assertEqual(inline["path"], "src/packet_parser.c")
            self.assertIn("```suggestion", inline["body"])

            # Verify SARIF 2.1.0 output
            self.assertTrue(sarif_path.is_file())
            sarif = json.loads(sarif_path.read_text(encoding="utf-8"))
            self.assertEqual(sarif["version"], "2.1.0")
            self.assertEqual(len(sarif["runs"][0]["results"]), len(report.confirmed_vulnerabilities))

            # Verify JSON report output
            self.assertTrue(json_path.is_file())
            report_json = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(report_json["confirmed_count"], len(report.confirmed_vulnerabilities))

            # Verify build_sarif_log structure
            sarif_direct = build_sarif_log(report)
            self.assertEqual(sarif_direct["runs"][0]["tool"]["driver"]["rules"][0]["id"], "CWE-787")


    def test_retry_on_503_and_graceful_fallback(self) -> None:
        from unittest.mock import patch
        from agentic_sast.gnn_model import GNNScoringResult
        from agentic_sast.joern_runner import ExportedFunctionCPG
        from agentic_sast.llm_agent import GeminiTriageAgent, _retry_with_backoff

        attempts = {"n": 0}

        def flaky_then_ok() -> str:
            attempts["n"] += 1
            if attempts["n"] < 2:
                raise RuntimeError("503 UNAVAILABLE. This model is currently experiencing high demand.")
            return "ok"

        with patch("agentic_sast.llm_agent.time.sleep", return_value=None):
            self.assertEqual(_retry_with_backoff(flaky_then_ok, max_retries=2, base_delay=0.01), "ok")
        self.assertEqual(attempts["n"], 2)

        # If all retries fail with 503, triage_function returns a safe LLM-UNAVAILABLE verdict
        class Always503Models:
            def generate_content(self, **kwargs: object) -> object:
                raise RuntimeError("503 UNAVAILABLE. Spikes in demand are usually temporary.")

        class FakeClient:
            models = Always503Models()

        import sys
        import types as py_types

        # Inject minimal stub google.genai.types when google-genai is absent in local unit test env
        fake_types = py_types.SimpleNamespace(
            Content=lambda **kw: kw,
            Part=py_types.SimpleNamespace(from_text=lambda **kw: kw, from_function_response=lambda **kw: kw),
            FunctionDeclaration=lambda **kw: kw,
            Schema=lambda **kw: kw,
            Type=py_types.SimpleNamespace(OBJECT="OBJECT", STRING="STRING", INTEGER="INTEGER"),
            Tool=lambda **kw: kw,
            GenerateContentConfig=lambda **kw: kw,
            ThinkingConfig=lambda **kw: kw,
        )
        fake_genai = py_types.ModuleType("google.genai")
        fake_genai.types = fake_types  # type: ignore[attr-defined]
        fake_google = py_types.ModuleType("google")
        fake_google.genai = fake_genai  # type: ignore[attr-defined]

        cfg = PipelineConfig(repo_path=SAMPLE_REPO, mock_llm=False, gemini_api_key="dummy")
        fn = ExportedFunctionCPG(
            file_path="src/packet_parser.c",
            function_name="parse_header",
            full_name="parse_header",
            start_line=8,
            end_line=16,
            total_method_nodes=8,
            exported_nodes=8,
            was_sliced=False,
            slice_mode="auto",
            cpg_json={"nodes": [], "edges": []},
        )
        gnn_res = GNNScoringResult(func=fn, vuln_prob=0.80, num_nodes=8, num_edges=10, was_truncated=False)

        with patch.dict(sys.modules, {"google": fake_google, "google.genai": fake_genai, "google.genai.types": fake_types}):
            with patch("agentic_sast.llm_agent.time.sleep", return_value=None):
                agent = GeminiTriageAgent(cfg, client=FakeClient())
                finding = agent.triage_function(gnn_res)

        self.assertFalse(finding.verdict.is_vulnerable)
        self.assertEqual(finding.verdict.cwe_id, "LLM-UNAVAILABLE")

    def test_cli_no_args_and_non_git_repo_graceful(self) -> None:
        import os
        from unittest.mock import patch
        from agentic_sast.cli import main

        with patch.dict(os.environ, {"BASE_SHA": "", "DIFF_FILE": ""}, clear=False):
            self.assertEqual(main([]), 0)

        with tempfile.TemporaryDirectory() as non_git_dir:
            rc = main(["--repo-path", non_git_dir, "--base-sha", "HEAD~1"])
            self.assertEqual(rc, 1)



    def test_multiline_patch_preservation_and_indentation(self) -> None:
        from agentic_sast.gnn_model import GNNScoringResult
        from agentic_sast.joern_runner import ExportedFunctionCPG
        from agentic_sast.llm_agent import VulnerabilityVerdict, sanitize_suggested_patch

        fn_source = "\n".join([
            "  20 | int resize_buf(sess_t *sess, size_t cap) {",
            "  21 |     uint8_t *old_buf = sess->scratch_buf;",
            "  22 |     uint8_t *new_buf = malloc(cap);",
            "  23 |     if (new_buf == NULL) {",
            "  24 |         free(old_buf);",
            "  25 |         goto rollback;",
            "  26 |     }",
            "  27 |     if (cap > 4096) {",
            "  28 |         free(new_buf);",
            "  29 |         goto rollback;",
            "  30 |     }",
            "  31 |     sess->scratch_buf = new_buf;",
            "  32 |     return 0;",
            "  33 | rollback:",
            "  34 |     free(sess->scratch_buf);",
            "  35 |     return -1;",
            "  36 | }",
        ])
        fn = ExportedFunctionCPG(
            file_path="src/session_store.c",
            function_name="resize_buf",
            full_name="resize_buf",
            start_line=20,
            end_line=36,
            total_method_nodes=20,
            exported_nodes=20,
            was_sliced=False,
            slice_mode="auto",
            cpg_json={"nodes": [], "edges": []},
            source_code=fn_source,
            modified_lines=set(range(20, 37)),
        )

        # 10-line multi-line fix replacing lines 23-30 should NOT be suppressed, and should inherit 4-space indent
        multiline_fix = "\n".join([
            "if (new_buf == NULL) {",
            "    free(old_buf);",
            "    sess->scratch_buf = NULL;",
            "    sess->scratch_cap = 0;",
            "    goto rollback;",
            "}",
            "if (cap > 4096) {",
            "    free(new_buf);",
            "    free(old_buf);",
            "    sess->scratch_buf = NULL;",
            "    goto rollback;",
            "}",
        ])
        verdict = VulnerabilityVerdict(
            is_vulnerable=True,
            confidence="HIGH",
            cwe_id="CWE-416",
            title="UAF in rollback",
            affected_lines=[24, 34],
            patch_start_line=23,
            patch_end_line=30,
            explanation="Dangling pointer in rollback.",
            suggested_patch=multiline_fix,
        )
        sanitized = sanitize_suggested_patch(verdict, fn)
        self.assertTrue(sanitized.suggested_patch)
        self.assertTrue(sanitized.suggested_patch.startswith("    if (new_buf == NULL) {"))
        self.assertEqual(len(sanitized.suggested_patch.splitlines()), 12)

        # Whole-function dump starting with signature must still be blocked/extracted
        whole_fn_verdict = VulnerabilityVerdict(
            is_vulnerable=True,
            confidence="HIGH",
            cwe_id="CWE-416",
            title="UAF",
            affected_lines=[24],
            patch_start_line=24,
            patch_end_line=24,
            explanation="Whole function dump.",
            suggested_patch="int resize_buf(sess_t *sess, size_t cap) {\n    return -1;\n}",
        )
        whole_sanitized = sanitize_suggested_patch(whole_fn_verdict, fn)
        self.assertEqual(whole_sanitized.suggested_patch, "")

        # GitHub reporter emits start_line / start_side for multi-line range inside modified_lines
        gnn_res = GNNScoringResult(func=fn, vuln_prob=0.85, num_nodes=20, num_edges=25, was_truncated=False)
        comment = format_inline_review_comment(
            __import__("agentic_sast.llm_agent", fromlist=["TriagedFinding"]).TriagedFinding(
                gnn_result=gnn_res, verdict=sanitized
            )
        )
        self.assertEqual(comment["start_line"], 23)
        self.assertEqual(comment["start_side"], "RIGHT")
        self.assertEqual(comment["line"], 30)
        self.assertEqual(comment["side"], "RIGHT")
        self.assertIn("```suggestion\n    if (new_buf == NULL) {", comment["body"])

        # Range spanning an unmodified line falls back to fenced C block instead of 422-prone suggestion
        fn.modified_lines = {23, 24, 25, 29, 30}
        fallback_comment = format_inline_review_comment(
            __import__("agentic_sast.llm_agent", fromlist=["TriagedFinding"]).TriagedFinding(
                gnn_result=gnn_res, verdict=sanitized
            )
        )
        self.assertNotIn("start_line", fallback_comment)
        self.assertIn("**Suggested Fix (lines 23-30):**", fallback_comment["body"])
        self.assertNotIn("```suggestion", fallback_comment["body"])


if __name__ == "__main__":
    unittest.main()
