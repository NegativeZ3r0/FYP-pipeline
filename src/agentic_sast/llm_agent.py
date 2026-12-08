"""Agentic LLM triage and patching powered by Google Gemini 3.8 Flash."""

from __future__ import annotations

import json
import logging
import random
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from agentic_sast.config import CPP_EXTENSIONS, PipelineConfig
from agentic_sast.gnn_model import GNNScoringResult

logger = logging.getLogger(__name__)


class VulnerabilityVerdict(BaseModel):
    """Structured triage verdict returned by Gemini 3.8 Flash."""

    is_vulnerable: bool = Field(
        ...,
        description="True if a real, exploitable or safety-critical C/C++ vulnerability exists; False for false positives.",
    )
    confidence: Literal["HIGH", "MEDIUM", "LOW"] = Field(
        ...,
        description="Confidence level of the security verdict.",
    )
    cwe_id: str = Field(
        ...,
        description="CWE identifier (e.g., CWE-125, CWE-476, CWE-787, CWE-416, CWE-190) or 'NONE' if safe.",
    )
    title: str = Field(
        ...,
        description="Short vulnerability title suitable for a PR review comment header.",
    )
    affected_lines: List[int] = Field(
        default_factory=list,
        description="1-based line numbers in the target file directly involved in the vulnerability.",
    )
    explanation: str = Field(
        ...,
        description="Concise root-cause explanation citing exact line numbers and data/control-flow path.",
    )
    suggested_patch: str = Field(
        default="",
        description="Minimal replacement code block (without markdown fences) for the affected diff lines, or empty string if safe.",
    )


@dataclass
class TriagedFinding:
    """Combined GNN score and LLM agent verdict for a flagged function."""

    gnn_result: GNNScoringResult
    verdict: VulnerabilityVerdict
    tool_calls_used: int = 0


class RepoReadOnlyTools:
    """Read-only repository inspection tools exposed to Gemini 3.8 Flash."""

    def __init__(self, repo_path: Path, max_lines_per_read: int = 120, max_search_hits: int = 25) -> None:
        self.repo_path = repo_path.resolve()
        self.max_lines_per_read = max_lines_per_read
        self.max_search_hits = max_search_hits

    def _safe_resolve(self, rel_path: str) -> Optional[Path]:
        cleaned = rel_path.lstrip("/")
        candidate = (self.repo_path / cleaned).resolve()
        try:
            candidate.relative_to(self.repo_path)
        except ValueError:
            return None
        return candidate

    def read_file_lines(self, path: str, start_line: int, end_line: int) -> str:
        """Read 1-based inclusive line range `[start_line, end_line]` from a repository file."""
        target = self._safe_resolve(path)
        if target is None or not target.is_file():
            return f"Error: file '{path}' not found inside repository."

        s = max(1, int(start_line))
        e = min(s + self.max_lines_per_read - 1, max(s, int(end_line)))
        try:
            lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError as exc:
            return f"Error reading '{path}': {exc}"

        if s > len(lines):
            return f"Error: start_line {s} exceeds file length ({len(lines)} lines)."

        slice_end = min(len(lines), e)
        out = [f"{i + 1:4d} | {lines[i]}" for i in range(s - 1, slice_end)]
        return f"File: {path} (lines {s}-{slice_end} of {len(lines)})\n" + "\n".join(out)

    def search_symbol(self, symbol_name: str) -> str:
        """Search for callers, callee definitions, macros, or bounds constants across the repo."""
        sym = symbol_name.strip()
        if not sym or len(sym) > 128 or not re.match(r"^[A-Za-z0-9_~:<>\.\-]+$", sym):
            return "Error: invalid symbol_name."

        if shutil.which("rg") is not None:
            cmd = [
                "rg",
                "--line-number",
                "--no-heading",
                "--fixed-strings",
                "--max-count",
                "5",
                "--glob",
                "*.{c,cc,cpp,cxx,h,hpp,hh}",
                sym,
                str(self.repo_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
            lines = [ln for ln in proc.stdout.splitlines() if ln.strip()][: self.max_search_hits]
            if not lines:
                return f"No matches found for symbol '{sym}'."
            rel_lines = [ln.replace(str(self.repo_path) + "/", "", 1) for ln in lines]
            return "\n".join(rel_lines)

        # Pure-Python fallback when ripgrep is not installed
        hits: List[str] = []
        for file_path in sorted(self.repo_path.rglob("*")):
            if not file_path.is_file() or file_path.suffix.lower() not in CPP_EXTENSIONS:
                continue
            if ".git" in file_path.parts:
                continue
            try:
                content = file_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            rel = str(file_path.relative_to(self.repo_path))
            per_file = 0
            for idx, line in enumerate(content.splitlines(), start=1):
                if sym in line:
                    hits.append(f"{rel}:{idx}:{line.strip()}")
                    per_file += 1
                    if per_file >= 5 or len(hits) >= self.max_search_hits:
                        break
            if len(hits) >= self.max_search_hits:
                break

        return "\n".join(hits) if hits else f"No matches found for symbol '{sym}'."


SYSTEM_INSTRUCTION = """You are a Senior C/C++ Application Security Engineer triaging Pull Request findings flagged by a static Code Property Graph GNN (FastVulnGNN).

Your job:
1. Analyze the modified C/C++ function, PR diff hunk, FastVulnGNN attention-weighted nodes, and Joern taint paths.
2. Use `read_file_lines` and `search_symbol` to verify cross-file context (callers, struct definitions, buffer sizes, bounds checks, macros, callee contracts) BEFORE making a verdict.
3. Suppress false positives (`is_vulnerable=false`) if callers enforce bounds/null checks or the sink is provably safe.
4. For confirmed vulnerabilities (`is_vulnerable=true`), identify the exact CWE, cite exact line numbers and data/control-flow in `explanation`, and provide a minimal, syntactically valid replacement code block in `suggested_patch` targeting the affected lines.
"""


def build_triage_prompt(gnn_result: GNNScoringResult) -> str:
    """Format function source, diff hunk, GNN attention nodes, and taint paths for the LLM."""
    fn = gnn_result.func

    att_lines = []
    for node in gnn_result.top_attention_nodes:
        ln_str = f"L{node.line_number}" if node.line_number is not None else "L?"
        att_lines.append(
            f"  - {ln_str} [{node.label}] weight={node.weight:.4f} code=`{node.code}`"
        )
    att_block = "\n".join(att_lines) if att_lines else "  (none)"

    taint_lines = []
    for idx, path in enumerate(fn.taint_paths[:6], start=1):
        chain = " -> ".join(
            f"L{step.get('lineNumber', '?')}[{step.get('_label', '?')}]:`{step.get('code', '')}`"
            for step in path
        )
        taint_lines.append(f"  {idx}. {chain}")
    taint_block = "\n".join(taint_lines) if taint_lines else "  (no direct intra-procedural taint paths recorded)"

    mod_lines_str = ", ".join(str(x) for x in sorted(fn.modified_lines)) or "(none)"

    return f"""Analyze this PR-modified C/C++ function flagged by FastVulnGNN.

### Target Metadata
- File: `{fn.file_path}`
- Function: `{fn.function_name}` (lines {fn.start_line}–{fn.end_line})
- PR Modified Lines: {mod_lines_str}
- FastVulnGNN Vulnerability Probability: {gnn_result.vuln_prob:.4f}
- CPG Slice Metadata: exported_nodes={gnn_result.num_nodes}, total_method_nodes={fn.total_method_nodes}, was_sliced={fn.was_sliced}, slice_mode={fn.slice_mode}

### PR Diff Hunk(s)
```diff
{fn.diff_snippet or '(diff snippet unavailable)'}
```

### Full Function Source (Numbered)
```c
{fn.source_code or '(source unavailable)'}
```

### Top FastVulnGNN Attention-Weighted CPG Nodes
{att_block}

### Extracted Joern Taint Paths (Modified Lines <-> Sinks)
{taint_block}

If cross-file context (callers, struct fields, buffer size constants, helper checks) could affect whether this is a true positive or false positive, call `read_file_lines` or `search_symbol` first.
"""


TRANSIENT_API_TOKENS = (
    "429",
    "resource_exhausted",
    "rate limit",
    "quota",
    "too many requests",
    "503",
    "unavailable",
    "high demand",
    "overloaded",
    "502",
    "504",
    "500",
    "internal",
    "timed out",
    "timeout",
    "connection reset",
)


def _is_transient_gemini_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(token in msg for token in TRANSIENT_API_TOKENS)


def _retry_with_backoff(fn: Callable[[], Any], max_retries: int = 4, base_delay: float = 2.0) -> Any:
    """Exponential backoff with jitter for HTTP 429, 503 UNAVAILABLE, and transient Gemini errors."""
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            if not _is_transient_gemini_error(exc) or attempt == max_retries:
                raise
            delay = base_delay * (2 ** attempt) + random.uniform(0.2, 1.0)
            logger.warning(
                "Transient Gemini API error (%s) on attempt %d/%d; retrying in %.2fs...",
                type(exc).__name__,
                attempt + 1,
                max_retries,
                delay,
            )
            time.sleep(delay)
    raise RuntimeError("Unreachable retry loop exit")


class GeminiTriageAgent:
    """Agentic triage loop using `google-genai` and `gemini-3.8-flash`."""

    def __init__(self, config: PipelineConfig, client: Any = None) -> None:
        self.config = config
        self.tools = RepoReadOnlyTools(config.repo_path)
        self._client = client

        if self._client is None and not config.mock_llm:
            if not config.gemini_api_key:
                raise RuntimeError(
                    "GEMINI_API_KEY is required for live Gemini 3.8 Flash triage "
                    "(or pass `--mock-llm` for offline dry-run testing)."
                )
            from google import genai
            from google.genai import types

            timeout_ms = max(5, config.gemini_timeout_sec) * 1000
            self._client = genai.Client(
                api_key=config.gemini_api_key,
                http_options=types.HttpOptions(timeout=timeout_ms),
            )

    def _build_tool_declarations(self) -> List[Any]:
        from google.genai import types

        read_decl = types.FunctionDeclaration(
            name="read_file_lines",
            description="Read 1-based inclusive line range [start_line, end_line] from a file in the repository.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "path": types.Schema(type=types.Type.STRING, description="Repo-relative file path"),
                    "start_line": types.Schema(type=types.Type.INTEGER, description="1-based start line"),
                    "end_line": types.Schema(type=types.Type.INTEGER, description="1-based end line"),
                },
                required=["path", "start_line", "end_line"],
            ),
        )
        search_decl = types.FunctionDeclaration(
            name="search_symbol",
            description="Search C/C++ files in the repository for callers, definitions, macros, or bounds constants.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "symbol_name": types.Schema(type=types.Type.STRING, description="Exact C/C++ symbol or macro name"),
                },
                required=["symbol_name"],
            ),
        )
        return [types.Tool(function_declarations=[read_decl, search_decl])]

    def _execute_tool(self, name: str, args: Dict[str, Any]) -> str:
        if name == "read_file_lines":
            return self.tools.read_file_lines(
                path=str(args.get("path", "")),
                start_line=int(args.get("start_line", 1)),
                end_line=int(args.get("end_line", 40)),
            )
        if name == "search_symbol":
            return self.tools.search_symbol(symbol_name=str(args.get("symbol_name", "")))
        return f"Error: unknown tool '{name}'."

    def _mock_triage(self, gnn_result: GNNScoringResult) -> TriagedFinding:
        """Deterministic offline triage used when `--mock-llm` is enabled."""
        fn = gnn_result.func
        src = fn.source_code
        mod_sorted = sorted(fn.modified_lines)
        affected = [ln for ln in mod_sorted if fn.start_line <= ln <= fn.end_line] or [fn.start_line]

        if "strcpy(" in src:
            # Verify destination size via read-only repo tool to exercise the tool path
            _ = self.tools.search_symbol(fn.function_name)
            verdict = VulnerabilityVerdict(
                is_vulnerable=True,
                confidence="HIGH",
                cwe_id="CWE-787",
                title="Stack Buffer Overflow via Unbounded strcpy",
                affected_lines=affected,
                explanation=(
                    f"In `{fn.function_name}` ({fn.file_path}), unbounded `strcpy` copies caller-controlled "
                    f"input into a fixed-size stack buffer without length validation around line(s) {affected}."
                ),
                suggested_patch="snprintf(buf, sizeof(buf), \"%s\", input);",
            )
            return TriagedFinding(gnn_result=gnn_result, verdict=verdict, tool_calls_used=1)

        if "->" in src and "NULL" not in src and "if (!" not in src:
            _ = self.tools.search_symbol(fn.function_name)
            verdict = VulnerabilityVerdict(
                is_vulnerable=True,
                confidence="MEDIUM",
                cwe_id="CWE-476",
                title="Potential NULL Pointer Dereference",
                affected_lines=affected,
                explanation=(
                    f"In `{fn.function_name}` ({fn.file_path}), a pointer parameter or allocation result is "
                    f"dereferenced around line(s) {affected} without a preceding NULL check."
                ),
                suggested_patch="if (ctx == NULL) {\n    return -1;\n}",
            )
            return TriagedFinding(gnn_result=gnn_result, verdict=verdict, tool_calls_used=1)

        verdict = VulnerabilityVerdict(
            is_vulnerable=False,
            confidence="MEDIUM",
            cwe_id="NONE",
            title="No Confirmed Vulnerability (Suppressed False Positive)",
            affected_lines=[],
            explanation=(
                f"Reviewed `{fn.function_name}` ({fn.file_path}); bounds and pointer invariants appear safe."
            ),
            suggested_patch="",
        )
        return TriagedFinding(gnn_result=gnn_result, verdict=verdict, tool_calls_used=0)

    def triage_function(self, gnn_result: GNNScoringResult) -> TriagedFinding:
        """Run up to `max_tool_turns` of read-only tool inspection, then emit structured verdict."""
        if self.config.mock_llm:
            return self._mock_triage(gnn_result)

        from google.genai import types

        prompt = build_triage_prompt(gnn_result)
        contents: List[Any] = [
            types.Content(role="user", parts=[types.Part.from_text(text=prompt)])
        ]
        tool_defs = self._build_tool_declarations()
        tool_calls_used = 0

        # Strictly follow Gemini 3.8 Flash rules: thinking_level only; NO temperature/top_p/top_k/etc.
        tool_phase_config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            tools=tool_defs,
            thinking_config=types.ThinkingConfig(thinking_level=self.config.thinking_level),
        )

        try:
            for turn in range(1, self.config.max_tool_turns + 1):
                logger.info(
                    "  [LLM turn %d/%d] model=%s thinking=%s timeout=%ds",
                    turn,
                    self.config.max_tool_turns,
                    self.config.gemini_model,
                    self.config.thinking_level,
                    self.config.gemini_timeout_sec,
                )
                response = _retry_with_backoff(
                    lambda: self._client.models.generate_content(
                        model=self.config.gemini_model,
                        contents=contents,
                        config=tool_phase_config,
                    )
                )
                candidate_content = response.candidates[0].content
                contents.append(candidate_content)

                fn_calls = getattr(response, "function_calls", None) or []
                if not fn_calls:
                    break

                response_parts: List[Any] = []
                for call in fn_calls:
                    tool_calls_used += 1
                    args_dict = dict(call.args or {})
                    logger.info("  [LLM tool] %s(%s)", call.name, args_dict)
                    tool_output = self._execute_tool(call.name, args_dict)
                    response_parts.append(
                        types.Part.from_function_response(
                            name=call.name,
                            response={"result": tool_output},
                        )
                    )
                contents.append(types.Content(role="user", parts=response_parts))

            # Final turn: enforce structured JSON verdict via Pydantic response_schema
            contents.append(
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(
                            text=(
                                "Provide your final security verdict now as a JSON object strictly "
                                "matching the VulnerabilityVerdict schema."
                            )
                        )
                    ],
                )
            )
            verdict_config = types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                thinking_config=types.ThinkingConfig(thinking_level=self.config.thinking_level),
                response_mime_type="application/json",
                response_schema=VulnerabilityVerdict,
            )
            logger.info("  [LLM final] requesting structured VulnerabilityVerdict...")
            final_resp = _retry_with_backoff(
                lambda: self._client.models.generate_content(
                    model=self.config.gemini_model,
                    contents=contents,
                    config=verdict_config,
                )
            )

            parsed = getattr(final_resp, "parsed", None)
            if isinstance(parsed, VulnerabilityVerdict):
                verdict = parsed
            else:
                raw_json = json.loads(final_resp.text)
                verdict = VulnerabilityVerdict(**raw_json)
        except Exception as exc:
            if not _is_transient_gemini_error(exc):
                raise
            logger.error(
                "Gemini API unavailable after retries for %s::%s (%s); skipping LLM verdict.",
                gnn_result.func.file_path,
                gnn_result.func.function_name,
                exc,
            )
            verdict = VulnerabilityVerdict(
                is_vulnerable=False,
                confidence="LOW",
                cwe_id="LLM-UNAVAILABLE",
                title="LLM Triage Skipped (Transient API Unavailable)",
                affected_lines=[],
                explanation=(
                    f"FastVulnGNN flagged `{gnn_result.func.function_name}` (score={gnn_result.vuln_prob:.4f}), "
                    f"but `{self.config.gemini_model}` was temporarily unavailable after retries: {exc}"
                ),
                suggested_patch="",
            )

        return TriagedFinding(
            gnn_result=gnn_result,
            verdict=verdict,
            tool_calls_used=tool_calls_used,
        )
