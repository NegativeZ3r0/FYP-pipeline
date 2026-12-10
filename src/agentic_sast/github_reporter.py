"""GitHub PR review reporting (inline suggestions, idempotent summary) and SARIF 2.1.0 export."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from agentic_sast import __version__
from agentic_sast.config import PipelineConfig
from agentic_sast.llm_agent import TriagedFinding

logger = logging.getLogger(__name__)

SUMMARY_MARKER = "<!-- agentic-sast-report -->"

CONFIDENCE_BADGE = {
    "HIGH": "🔴 **HIGH**",
    "MEDIUM": "🟠 **MEDIUM**",
    "LOW": "🟡 **LOW**",
}

CONFIDENCE_TO_SARIF_LEVEL = {
    "HIGH": "error",
    "MEDIUM": "warning",
    "LOW": "note",
}


@dataclass
class PipelineReport:
    """Aggregated telemetry and findings from an Agentic SAST run."""

    files_scanned: int
    functions_analyzed: int
    gnn_flagged_count: int
    triaged_findings: List[TriagedFinding] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    gnn_threshold: float = 0.60
    slice_mode: str = "auto"
    gemini_model: str = "gemini-3.8-flash"

    @property
    def confirmed_vulnerabilities(self) -> List[TriagedFinding]:
        return [f for f in self.triaged_findings if f.verdict.is_vulnerable]

    @property
    def suppressed_false_positives(self) -> List[TriagedFinding]:
        return [f for f in self.triaged_findings if not f.verdict.is_vulnerable]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "files_scanned": self.files_scanned,
            "functions_analyzed": self.functions_analyzed,
            "gnn_flagged_count": self.gnn_flagged_count,
            "confirmed_count": len(self.confirmed_vulnerabilities),
            "suppressed_false_positives": len(self.suppressed_false_positives),
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "gnn_threshold": self.gnn_threshold,
            "slice_mode": self.slice_mode,
            "findings": [
                {
                    "file_path": f.gnn_result.func.file_path,
                    "function_name": f.gnn_result.func.function_name,
                    "start_line": f.gnn_result.func.start_line,
                    "end_line": f.gnn_result.func.end_line,
                    "gnn_vuln_prob": round(f.gnn_result.vuln_prob, 4),
                    "tool_calls_used": f.tool_calls_used,
                    "verdict": f.verdict.dict() if hasattr(f.verdict, "dict") else f.verdict.model_dump(),
                }
                for f in self.triaged_findings
            ],
        }


def _select_anchor_line(finding: TriagedFinding) -> int:
    """Choose the best 1-based line in the PR diff to anchor an inline review comment."""
    mod_lines = finding.gnn_result.func.modified_lines
    affected = finding.verdict.affected_lines
    for ln in affected:
        if ln in mod_lines:
            return ln
    if mod_lines:
        # Closest modified line inside the function
        fn_start = finding.gnn_result.func.start_line
        fn_end = finding.gnn_result.func.end_line
        in_fn = sorted(ln for ln in mod_lines if fn_start <= ln <= fn_end)
        if in_fn:
            return in_fn[0]
        return sorted(mod_lines)[0]
    return affected[0] if affected else finding.gnn_result.func.start_line


def _select_patch_range(finding: TriagedFinding) -> tuple[int, int]:
    """Return inclusive `(start_line, end_line)` for a finding's suggested patch."""
    anchor = _select_anchor_line(finding)
    v = finding.verdict
    start_line = v.patch_start_line if getattr(v, "patch_start_line", None) is not None else anchor
    end_line = v.patch_end_line if getattr(v, "patch_end_line", None) is not None else start_line
    if end_line < start_line:
        start_line, end_line = end_line, start_line
    return start_line, end_line


def format_inline_review_comment(finding: TriagedFinding) -> Dict[str, Any]:
    """Build a GitHub PR review comment payload with single- or multi-line ```suggestion block."""
    v = finding.verdict
    fn = finding.gnn_result.func
    anchor_line = _select_anchor_line(finding)
    start_line, end_line = _select_patch_range(finding)
    badge = CONFIDENCE_BADGE.get(v.confidence, v.confidence)

    parts = [
        f"### {badge} | `{v.cwe_id}` — {v.title}",
        "",
        f"**Function:** `{fn.function_name}` | **FastVulnGNN Score:** `{finding.gnn_result.vuln_prob:.2%}`",
        "",
        v.explanation.strip(),
    ]

    patch = (v.suggested_patch or "").strip("\r\n")
    range_in_diff = bool(patch) and all(ln in fn.modified_lines for ln in range(start_line, end_line + 1))

    if patch and range_in_diff:
        parts.extend(
            [
                "",
                "```suggestion",
                patch,
                "```",
            ]
        )
        payload: Dict[str, Any] = {
            "path": fn.file_path,
            "line": end_line,
            "side": "RIGHT",
            "body": "\n".join(parts),
        }
        if start_line < end_line:
            payload["start_line"] = start_line
            payload["start_side"] = "RIGHT"
        return payload

    if patch:
        loc_label = f"lines {start_line}-{end_line}" if start_line < end_line else f"line {start_line}"
        parts.extend(
            [
                "",
                f"**Suggested Fix ({loc_label}):**",
                "```c",
                patch,
                "```",
            ]
        )

    return {
        "path": fn.file_path,
        "line": anchor_line,
        "side": "RIGHT",
        "body": "\n".join(parts),
    }


def format_pr_summary_markdown(report: PipelineReport) -> str:
    """Build the idempotent PR summary Markdown comment."""
    confirmed = report.confirmed_vulnerabilities
    suppressed = report.suppressed_false_positives
    status_icon = "⚠️" if confirmed else "✅"

    lines = [
        SUMMARY_MARKER,
        f"## {status_icon} Agentic SAST Security Review",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| C/C++ Files Scanned | {report.files_scanned} |",
        f"| Modified Functions Analyzed | {report.functions_analyzed} |",
        f"| FastVulnGNN Flagged (`>= {report.gnn_threshold:.2f}`) | {report.gnn_flagged_count} |",
        f"| {report.gemini_model} Confirmed Vulnerabilities | **{len(confirmed)}** |",
        f"| Suppressed False Positives | {len(suppressed)} |",
        f"| Execution Time | {report.elapsed_seconds:.2f}s |",
        "",
    ]

    if confirmed:
        lines.extend(
            [
                "### Confirmed Findings",
                "",
                "| File | Function | CWE | Confidence | GNN Score | Summary |",
                "| :--- | :--- | :--- | :--- | ---: | :--- |",
            ]
        )
        for f in confirmed:
            v = f.verdict
            fn = f.gnn_result.func
            ln = _select_anchor_line(f)
            lines.append(
                f"| `{fn.file_path}:{ln}` | `{fn.function_name}` | `{v.cwe_id}` | "
                f"{CONFIDENCE_BADGE.get(v.confidence, v.confidence)} | "
                f"{f.gnn_result.vuln_prob:.2%} | {v.title} |"
            )
    else:
        lines.append("No confirmed C/C++ vulnerabilities detected in the modified functions.")

    lines.append("")
    lines.append(
        f"<sub>Pipeline: Diff-Scoped Joern CPG (`slice_mode={report.slice_mode}`) → FastVulnGNN → {report.gemini_model}</sub>"
    )
    return "\n".join(lines)


def build_sarif_log(report: PipelineReport) -> Dict[str, Any]:
    """Generate a SARIF 2.1.0 dictionary for GitHub Code Scanning."""
    rules_map: Dict[str, Dict[str, Any]] = {}
    results: List[Dict[str, Any]] = []

    for f in report.confirmed_vulnerabilities:
        v = f.verdict
        fn = f.gnn_result.func
        rule_id = v.cwe_id or "CWE-UNKNOWN"
        if rule_id not in rules_map:
            rules_map[rule_id] = {
                "id": rule_id,
                "name": v.title,
                "shortDescription": {"text": v.title},
                "helpUri": (
                    f"https://cwe.mitre.org/data/definitions/{rule_id.split('-')[-1]}.html"
                    if rule_id.startswith("CWE-") and rule_id.split("-")[-1].isdigit()
                    else "https://cwe.mitre.org/"
                ),
            }

        anchor_line = _select_anchor_line(f)
        results.append(
            {
                "ruleId": rule_id,
                "level": CONFIDENCE_TO_SARIF_LEVEL.get(v.confidence, "warning"),
                "message": {
                    "text": f"{v.title} (FastVulnGNN={f.gnn_result.vuln_prob:.2%}, confidence={v.confidence}): {v.explanation}"
                },
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": fn.file_path},
                            "region": {"startLine": anchor_line},
                        }
                    }
                ],
            }
        )

    return {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "Agentic-SAST (Joern + FastVulnGNN + Gemini LLM)",
                        "version": __version__,
                        "rules": list(rules_map.values()),
                    }
                },
                "results": results,
            }
        ],
    }


def export_sarif(report: PipelineReport, out_path: Path) -> None:
    """Write SARIF 2.1.0 report to disk."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sarif = build_sarif_log(report)
    out_path.write_text(json.dumps(sarif, indent=2), encoding="utf-8")
    logger.info("Wrote SARIF 2.1.0 report to %s", out_path)


class GitHubReporter:
    """Posts inline PR review comments and idempotent PR summary comments via GitHub REST API."""

    def __init__(self, config: PipelineConfig, session: Optional[requests.Session] = None) -> None:
        self.config = config
        self.session = session or requests.Session()
        self.headers = {
            "Authorization": f"Bearer {config.github_token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }

    def _validate_github_env(self) -> None:
        if not self.config.github_token:
            raise RuntimeError("GITHUB_TOKEN is required to post PR comments.")
        if not self.config.github_repository or "/" not in self.config.github_repository:
            raise RuntimeError("GITHUB_REPOSITORY (owner/repo) is required to post PR comments.")
        if not self.config.pr_number:
            raise RuntimeError("PR_NUMBER is required to post PR comments.")

    def upsert_summary_comment(self, report: PipelineReport) -> None:
        """Regenerate the PR summary comment so the latest run always appears at the end of the discussion."""
        self._validate_github_env()
        base = f"{self.config.github_api_url}/repos/{self.config.github_repository}"
        comments_url = f"{base}/issues/{self.config.pr_number}/comments"
        body = format_pr_summary_markdown(report)

        existing_ids: List[int] = []
        page = 1
        while True:
            resp = self.session.get(
                comments_url,
                headers=self.headers,
                params={"per_page": 100, "page": page},
                timeout=20,
            )
            resp.raise_for_status()
            batch = resp.json()
            if not batch:
                break
            for comment in batch:
                if SUMMARY_MARKER in (comment.get("body") or ""):
                    existing_ids.append(int(comment["id"]))
            if len(batch) < 100:
                break
            page += 1

        # Delete stale summary comment(s) so a fresh summary is posted alongside the new review.
        # Fall back to in-place PATCH if the token cannot delete comments.
        delete_failed_id: Optional[int] = None
        for cid in existing_ids:
            del_url = f"{base}/issues/comments/{cid}"
            del_resp = self.session.delete(del_url, headers=self.headers, timeout=20)
            if del_resp.status_code in (200, 204, 404):
                logger.info("Deleted previous PR summary comment #%d", cid)
            else:
                logger.warning(
                    "Could not delete previous PR summary comment #%d (HTTP %d); falling back to PATCH.",
                    cid,
                    del_resp.status_code,
                )
                delete_failed_id = cid
                break

        if delete_failed_id is not None:
            patch_url = f"{base}/issues/comments/{delete_failed_id}"
            r = self.session.patch(patch_url, headers=self.headers, json={"body": body}, timeout=20)
            r.raise_for_status()
            logger.info("Updated existing PR summary comment #%d", delete_failed_id)
            return

        r = self.session.post(comments_url, headers=self.headers, json={"body": body}, timeout=20)
        r.raise_for_status()
        logger.info("Posted fresh PR summary comment on PR #%d", self.config.pr_number)

    def post_inline_review(self, report: PipelineReport) -> None:
        """Post a GitHub PR review containing inline suggestions for confirmed vulnerabilities."""
        confirmed = report.confirmed_vulnerabilities
        if not confirmed:
            return
        self._validate_github_env()
        base = f"{self.config.github_api_url}/repos/{self.config.github_repository}"
        review_url = f"{base}/pulls/{self.config.pr_number}/reviews"

        comments = [format_inline_review_comment(f) for f in confirmed]
        payload: Dict[str, Any] = {
            "event": "COMMENT",
            "body": f"Agentic SAST detected **{len(confirmed)}** potential C/C++ vulnerability(ies).",
            "comments": comments,
        }
        if self.config.head_sha and self.config.head_sha != "HEAD":
            payload["commit_id"] = self.config.head_sha

        r = self.session.post(review_url, headers=self.headers, json=payload, timeout=25)
        if r.status_code >= 400:
            logger.warning(
                "Batch inline PR review returned %d (%s); summary comment still holds all findings.",
                r.status_code,
                r.text[:300],
            )
            return
        logger.info("Posted inline PR review with %d comment(s).", len(comments))

    def publish(self, report: PipelineReport) -> None:
        self.upsert_summary_comment(report)
        self.post_inline_review(report)
