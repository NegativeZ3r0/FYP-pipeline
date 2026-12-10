"""End-to-end CLI orchestrator for the Agentic SAST pipeline."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import List, Optional, Sequence

from agentic_sast.config import PipelineConfig
from agentic_sast.diff_parser import extract_modified_cpp_lines
from agentic_sast.github_reporter import (
    GitHubReporter,
    PipelineReport,
    export_sarif,
    format_inline_review_comment,
    format_pr_summary_markdown,
)
from agentic_sast.gnn_model import FastVulnGNNRunner
from agentic_sast.joern_runner import extract_pr_function_cpgs
from agentic_sast.llm_agent import GeminiTriageAgent, TriagedFinding

logger = logging.getLogger("agentic_sast")

CONFIDENCE_RANK = {"LOW": 1, "MEDIUM": 2, "HIGH": 3}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentic-sast",
        description="CPU-only Agentic SAST pipeline for C/C++ PRs (Joern + FastVulnGNN + Gemini 3.8 Flash).",
    )
    parser.add_argument("--repo-path", type=Path, help="Path to target C/C++ git repository.")
    parser.add_argument("--base-sha", type=str, help="PR base commit SHA.")
    parser.add_argument("--head-sha", type=str, help="PR head commit SHA (default: HEAD).")
    parser.add_argument("--diff-file", type=Path, help="Optional unified diff file (skips calling git diff).")
    parser.add_argument(
        "--cpg-input-dir",
        type=Path,
        help="Optional directory of pre-exported MegaVul function CPG JSONs (skips running Joern).",
    )
    parser.add_argument("--model-path", type=Path, help="Path to FastVulnGNN best_model.pt checkpoint.")
    parser.add_argument("--gnn-threshold", type=float, help="GNN probability threshold (default: 0.60).")
    parser.add_argument(
        "--slice-mode",
        choices=["auto", "always", "never"],
        help="Joern taint slicing mode (default: auto).",
    )
    parser.add_argument("--slice-node-threshold", type=int, help="Node threshold for auto slicing (default: 800).")
    parser.add_argument("--max-llm-findings", type=int, help="Max GNN-flagged functions sent to Gemini (default: 15).")
    parser.add_argument(
        "--thinking-level",
        choices=["LOW", "MEDIUM", "HIGH"],
        help="Gemini 3.8 Flash thinking_level (default: MEDIUM).",
    )
    parser.add_argument("--sarif-out", type=Path, help="Optional output path for SARIF 2.1.0 results.")
    parser.add_argument("--json-out", type=Path, help="Optional output path for full JSON report.")
    parser.add_argument("--fail-on-vuln", action="store_true", help="Exit with code 1 if vulnerabilities are confirmed.")
    parser.add_argument(
        "--fail-min-confidence",
        choices=["LOW", "MEDIUM", "HIGH"],
        help="Minimum confidence required to fail the CI gate (default: MEDIUM).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run pipeline locally and print JSON + Markdown PR review without posting to GitHub.",
    )
    parser.add_argument(
        "--mock-llm",
        action="store_true",
        help="Use deterministic offline mock triage instead of live Gemini LLM API calls.",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    return parser


def config_from_args(args: argparse.Namespace) -> PipelineConfig:
    cfg = PipelineConfig()
    if args.repo_path is not None:
        cfg.repo_path = args.repo_path.resolve()
    if args.base_sha is not None:
        cfg.base_sha = args.base_sha
    if args.head_sha is not None:
        cfg.head_sha = args.head_sha
    if args.diff_file is not None:
        cfg.diff_file = args.diff_file.resolve()
    if args.cpg_input_dir is not None:
        cfg.cpg_input_dir = args.cpg_input_dir.resolve()
    if args.model_path is not None:
        cfg.model_path = args.model_path
    if args.gnn_threshold is not None:
        cfg.gnn_threshold = args.gnn_threshold
    if args.slice_mode is not None:
        cfg.slice_mode = args.slice_mode
    if args.slice_node_threshold is not None:
        cfg.slice_node_threshold = args.slice_node_threshold
    if args.max_llm_findings is not None:
        cfg.max_llm_findings = args.max_llm_findings
    if args.thinking_level is not None:
        cfg.thinking_level = args.thinking_level
    if args.sarif_out is not None:
        cfg.sarif_out = args.sarif_out
    if args.json_out is not None:
        cfg.json_out = args.json_out
    if args.fail_on_vuln:
        cfg.fail_on_vuln = True
    if args.fail_min_confidence is not None:
        cfg.fail_min_confidence = args.fail_min_confidence
    if args.dry_run:
        cfg.dry_run = True
    if args.mock_llm:
        cfg.mock_llm = True

    cfg.validate()
    return cfg


def run_pipeline(config: PipelineConfig) -> tuple[PipelineReport, int]:
    """Execute all 5 pipeline stages and return `(PipelineReport, exit_code)`."""
    t0 = time.perf_counter()

    # Stage 1: PR Diff Discovery
    diff_text: Optional[str] = None
    if config.diff_file is not None:
        diff_text = config.diff_file.read_text(encoding="utf-8", errors="replace")

    file_diffs = extract_modified_cpp_lines(
        repo_path=config.repo_path,
        base_sha=config.base_sha,
        head_sha=config.head_sha,
        diff_text=diff_text,
    )

    if not file_diffs:
        logger.info("No modified C/C++ files detected in PR diff. Exiting cleanly.")
        empty_report = PipelineReport(
            files_scanned=0,
            functions_analyzed=0,
            gnn_flagged_count=0,
            elapsed_seconds=time.perf_counter() - t0,
            gnn_threshold=config.gnn_threshold,
            slice_mode=config.slice_mode,
            gemini_model=config.gemini_model,
        )
        return empty_report, 0

    logger.info("Stage 1: Found %d modified C/C++ file(s).", len(file_diffs))

    # Stage 2: Diff-Scoped Joern CPG Extraction & Taint Slicing
    exported_funcs = extract_pr_function_cpgs(config, file_diffs)
    logger.info("Stage 2: Extracted %d modified function CPG(s).", len(exported_funcs))

    # Stage 3: FastVulnGNN Inference & Attention Extraction
    gnn_runner = FastVulnGNNRunner(config)
    scored = gnn_runner.score_functions(exported_funcs)
    for r in scored:
        rdef_count = sum(
            1 for e in (r.func.cpg_json.get("edges") or []) if e.get("etype") == "REACHING_DEF"
        )
        status = "FLAGGED" if r.vuln_prob >= config.gnn_threshold else "BELOW_THRESHOLD"
        logger.info(
            "  [GNN %s] %s::%s prob=%.4f nodes=%d edges=%d reaching_def=%d sliced=%s",
            status,
            r.func.file_path,
            r.func.function_name,
            r.vuln_prob,
            r.num_nodes,
            r.num_edges,
            rdef_count,
            r.func.was_sliced,
        )
    flagged = [r for r in scored if r.vuln_prob >= config.gnn_threshold]
    candidates = flagged[: config.max_llm_findings]
    logger.info(
        "Stage 3: FastVulnGNN scored %d function(s); %d flagged (>= %.2f); %d forwarded to LLM.",
        len(scored),
        len(flagged),
        config.gnn_threshold,
        len(candidates),
    )

    # Stage 4: Agentic LLM Triage & Patch Suggestion (Gemini 3.8 Flash, default)
    triaged: List[TriagedFinding] = []
    if candidates:
        agent = GeminiTriageAgent(config)
        for cand in candidates:
            logger.info(
                "Stage 4: Triaging %s::%s (GNN=%.4f)...",
                cand.func.file_path,
                cand.func.function_name,
                cand.vuln_prob,
            )
            triaged.append(agent.triage_function(cand))

    elapsed = time.perf_counter() - t0
    report = PipelineReport(
        files_scanned=len(file_diffs),
        functions_analyzed=len(scored),
        gnn_flagged_count=len(flagged),
        triaged_findings=triaged,
        elapsed_seconds=elapsed,
        gnn_threshold=config.gnn_threshold,
        slice_mode=config.slice_mode,
        gemini_model=config.gemini_model,
    )

    # Stage 5: Reporting, SARIF & CI Gate
    if config.sarif_out is not None:
        export_sarif(report, config.sarif_out)
    if config.json_out is not None:
        config.json_out.parent.mkdir(parents=True, exist_ok=True)
        config.json_out.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")

    if config.dry_run:
        print("=== AGENTIC SAST JSON REPORT ===")
        print(json.dumps(report.to_dict(), indent=2))
        print("\n=== PR SUMMARY MARKDOWN ===")
        print(format_pr_summary_markdown(report))
        if report.confirmed_vulnerabilities:
            print("\n=== INLINE PR REVIEW COMMENTS ===")
            for f in report.confirmed_vulnerabilities:
                comment = format_inline_review_comment(f)
                print(f"\n--- {comment['path']}:{comment['line']} ---")
                print(comment["body"])
    else:
        reporter = GitHubReporter(config)
        reporter.publish(report)

    exit_code = 0
    if config.fail_on_vuln:
        min_rank = CONFIDENCE_RANK[config.fail_min_confidence]
        blocking = [
            f
            for f in report.confirmed_vulnerabilities
            if CONFIDENCE_RANK.get(f.verdict.confidence, 0) >= min_rank
        ]
        if blocking:
            logger.error(
                "CI Gate failed: %d confirmed vulnerability(ies) at >= %s confidence.",
                len(blocking),
                config.fail_min_confidence,
            )
            exit_code = 1

    return report, exit_code


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(raw_argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    try:
        config = config_from_args(args)
        # If invoked with no CLI arguments and no diff/SHA environment variables,
        # print usage help cleanly instead of failing inside `git diff`.
        if not raw_argv and not config.base_sha and config.diff_file is None:
            parser.print_help()
            print(
                "\nNo CLI arguments or BASE_SHA/DIFF_FILE environment variables provided. "
                "Pass --repo-path + --base-sha (or --diff-file) to scan a PR.",
                file=sys.stderr,
            )
            return 0
        _, exit_code = run_pipeline(config)
        return exit_code
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        logger.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
