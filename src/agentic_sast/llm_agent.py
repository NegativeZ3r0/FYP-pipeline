"""Agentic LLM triage and patching powered by Google Gemini API."""

from __future__ import annotations

import difflib
import json
import logging
import random
import re
import shutil
import subprocess
import textwrap
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from agentic_sast.config import CPP_EXTENSIONS, PipelineConfig
from agentic_sast.gnn_model import GNNScoringResult
from agentic_sast.joern_runner import ExportedFunctionCPG

logger = logging.getLogger(__name__)

# Maximum non-empty lines allowed in a GitHub inline ```suggestion block.
MAX_SUGGESTION_LINES = 30

_FENCE_OPEN_RE = re.compile(r"^\s*```[A-Za-z0-9_+-]*\s*$")
_FENCE_CLOSE_RE = re.compile(r"^\s*```\s*$")
_NUMBERED_LINE_RE = re.compile(r"^\s*(\d+)\s*\|\s?(.*)$")


class VulnerabilityVerdict(BaseModel):
    """Structured triage verdict returned by Gemini API"""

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
        description=(
            "1-based line numbers in the target file directly involved in the vulnerability. "
            "Put the primary vulnerable PR-modified line FIRST."
        ),
    )
    patch_start_line: Optional[int] = Field(
        default=None,
        description=(
            "1-based start line (inclusive) of the contiguous line range replaced by `suggested_patch`. "
            "For a GitHub inline suggestion, all lines in [patch_start_line, patch_end_line] must appear "
            "in PR Modified Lines. Set equal to `patch_end_line` for a 1-line replacement."
        ),
    )
    patch_end_line: Optional[int] = Field(
        default=None,
        description=(
            "1-based end line (inclusive) of the contiguous line range replaced by `suggested_patch`. "
            "Must be >= patch_start_line."
        ),
    )
    explanation: str = Field(
        ...,
        description="Concise root-cause explanation citing exact line numbers and data/control-flow path.",
    )
    suggested_patch: str = Field(
        default="",
        description=(
            "Drop-in replacement code for the contiguous line range [patch_start_line, patch_end_line]. "
            "May be multi-line (e.g., overflow/bounds/NULL checks, error returns, safe string formatting, "
            "or replacing a multi-line block). NEVER include the entire function, function signature, "
            "unrelated lines outside [patch_start_line, patch_end_line], markdown fences, or line-number "
            "prefixes. Return '' if safe."
        ),
    )


@dataclass
class TriagedFinding:
    """Combined GNN score and LLM agent verdict for a flagged function."""

    gnn_result: GNNScoringResult
    verdict: VulnerabilityVerdict
    tool_calls_used: int = 0


class RepoReadOnlyTools:
    """Read-only repository inspection tools exposed to Gemini API"""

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
4. For confirmed vulnerabilities (`is_vulnerable=true`):
   - Identify the exact CWE and cite all vulnerable line numbers and data/control-flow in `explanation`.
   - Place the primary vulnerable PR-modified line FIRST in `affected_lines`.
   - Set `patch_start_line` and `patch_end_line` to the exact contiguous 1-based line range in `PR Modified Lines` that `suggested_patch` replaces (use `patch_start_line == patch_end_line` to replace one line with one or more lines, or `patch_start_line < patch_end_line` to replace a contiguous multi-line block).
   - Write `suggested_patch` as a clean, syntactically valid drop-in replacement for `[patch_start_line, patch_end_line]`. Multi-line fixes (bounds/overflow/NULL checks, early error returns, `snprintf`, safe cleanup) are encouraged—do NOT cram multiple statements onto one line with commas or semicolons.
   - Do NOT rename local variables declared inside `[patch_start_line, patch_end_line]` that are still referenced after `patch_end_line` (keep existing variable names so the surrounding function still compiles).
   - NEVER output the entire function, function signature/header, unrelated surrounding lines outside `[patch_start_line, patch_end_line]`, diff `+`/`-` markers, line-number prefixes (e.g., `86 |`), or markdown code fences in `suggested_patch`.
   - If the function has additional vulnerabilities on separate, non-contiguous lines outside `[patch_start_line, patch_end_line]`, provide the exact fix for those lines in `explanation`.
"""


def _select_anchor_line_for_verdict(fn: ExportedFunctionCPG, affected_lines: List[int]) -> int:
    """Mirror `github_reporter._select_anchor_line` to identify the primary anchor line."""
    mod_lines = fn.modified_lines
    for ln in affected_lines:
        if ln in mod_lines:
            return ln
    if mod_lines:
        in_fn = sorted(ln for ln in mod_lines if fn.start_line <= ln <= fn.end_line)
        if in_fn:
            return in_fn[0]
        return sorted(mod_lines)[0]
    return affected_lines[0] if affected_lines else fn.start_line


def _resolve_patch_range(verdict: VulnerabilityVerdict, fn: ExportedFunctionCPG) -> tuple[int, int]:
    """Resolve inclusive `[patch_start_line, patch_end_line]` with safe fallback to anchor line."""
    anchor = _select_anchor_line_for_verdict(fn, verdict.affected_lines)
    start_line = verdict.patch_start_line if verdict.patch_start_line is not None else anchor
    end_line = verdict.patch_end_line if verdict.patch_end_line is not None else start_line
    if end_line < start_line:
        start_line, end_line = end_line, start_line
    return start_line, end_line


def _parse_numbered_source(source_code: str, start_line: int) -> Dict[int, str]:
    """Parse numbered function source (`  86 | code`) into `{line_number: raw_code}`."""
    if not source_code:
        return {}
    lines = source_code.splitlines()
    mapping: Dict[int, str] = {}
    numbered_hits = 0
    for idx, line in enumerate(lines):
        m = _NUMBERED_LINE_RE.match(line)
        if m:
            mapping[int(m.group(1))] = m.group(2)
            numbered_hits += 1
        else:
            mapping[start_line + idx] = line
    # If none matched numbered format, re-index cleanly from start_line
    if numbered_hits == 0:
        return {start_line + idx: line for idx, line in enumerate(lines)}
    return mapping


def _strip_fences_and_line_numbers(patch: str) -> List[str]:
    """Remove accidental markdown code fences and `86 | ` line-number prefixes from a patch."""
    lines = patch.strip("\r\n").splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    if lines and _FENCE_OPEN_RE.match(lines[0]):
        lines = lines[1:]
    if lines and _FENCE_CLOSE_RE.match(lines[-1]):
        lines = lines[:-1]

    # Strip `  86 | ` prefixes only if every non-empty line carries one (or a single line does)
    non_empty = [ln for ln in lines if ln.strip()]
    if non_empty and all(_NUMBERED_LINE_RE.match(ln) for ln in non_empty):
        cleaned: List[str] = []
        for ln in lines:
            m = _NUMBERED_LINE_RE.match(ln)
            cleaned.append(m.group(2) if m else ln)
        lines = cleaned

    return lines


def _reindent_patch(
    patch_lines: List[str],
    orig_lines_map: Dict[int, str],
    start_line: int,
) -> str:
    """Normalize relative indentation and align with `start_line`'s original indentation."""
    dedented = textwrap.dedent("\n".join(patch_lines)).strip("\r\n")
    if not dedented.strip():
        return ""
    orig_first = orig_lines_map.get(start_line, "")
    base_indent = orig_first[: len(orig_first) - len(orig_first.lstrip(" \t"))]
    if not base_indent:
        return dedented
    return "\n".join(
        f"{base_indent}{ln}" if ln.strip() else ""
        for ln in dedented.splitlines()
    )


def _looks_like_function_header(line: str, function_name: str) -> bool:
    """Return True if `line` appears to be the definition header of `function_name`."""
    stripped = line.strip()
    if not stripped or not function_name:
        return False
    # Exclude call statements ending with ';'
    if stripped.endswith(";"):
        return False
    return bool(re.search(rf"\b{re.escape(function_name)}\s*\(", stripped))


def _looks_like_whole_function_patch(
    patch_lines: List[str],
    fn: ExportedFunctionCPG,
    start_line: int,
    end_line: int,
    orig_lines_map: Dict[int, str],
) -> bool:
    """Detect when an LLM dumped an entire function instead of a scoped hunk replacement."""
    non_empty = [ln.strip() for ln in patch_lines if ln.strip()]
    if not non_empty:
        return False

    # 1. Starts with the function's own definition signature while anchored inside the body
    if start_line > fn.start_line and _looks_like_function_header(non_empty[0], fn.function_name):
        return True

    # 2. Starts with the exact first line of the function while anchored deeper in the function
    first_orig = orig_lines_map.get(fn.start_line, "").strip()
    if start_line > fn.start_line and len(first_orig) > 8 and non_empty[0] == first_orig:
        return True

    # 3. Exceeds the suggestion hunk size cap
    if len(non_empty) > MAX_SUGGESTION_LINES:
        return True

    # 4. Large patch that mostly repeats unchanged lines from outside [start_line, end_line]
    fn_meaningful_count = sum(
        1 for code in orig_lines_map.values() if code.strip() not in {"", "{", "}"}
    )
    if len(non_empty) >= 12 and fn_meaningful_count > 0:
        outside_orig_lines = {
            code.strip()
            for ln_no, code in orig_lines_map.items()
            if not (start_line <= ln_no <= end_line) and code.strip() not in {"", "{", "}"}
        }
        meaningful = [ln for ln in non_empty if ln not in {"{", "}"}]
        if meaningful and outside_orig_lines:
            overlap = sum(1 for ln in meaningful if ln in outside_orig_lines)
            if len(meaningful) >= int(0.70 * fn_meaningful_count) and (overlap / len(meaningful)) >= 0.60:
                return True

    return False


def _extract_hunk_replacement(
    patch_lines: List[str],
    fn: ExportedFunctionCPG,
    start_line: int,
    end_line: int,
    orig_lines_map: Dict[int, str],
) -> List[str]:
    """Attempt to recover the scoped replacement for `[start_line, end_line]` from a whole-function rewrite."""
    if start_line not in orig_lines_map:
        return []

    orig_nums = sorted(orig_lines_map)
    start_idx = orig_nums.index(start_line)
    end_idx = orig_nums.index(end_line) if end_line in orig_lines_map else start_idx
    orig_stripped = [orig_lines_map[n].strip() for n in orig_nums]
    patch_stripped = [ln.strip() for ln in patch_lines]

    opcodes = difflib.SequenceMatcher(None, orig_stripped, patch_stripped, autojunk=False).get_opcodes()

    extracted_slice: Optional[List[str]] = None
    for idx, (tag, i1, i2, j1, j2) in enumerate(opcodes):
        # Case A: Replacement overlapping [start_idx, end_idx]
        if tag == "replace" and i1 <= start_idx and i2 >= end_idx + 1 and (i2 - i1) <= MAX_SUGGESTION_LINES:
            extracted_slice = patch_lines[j1:j2]
            break

        # Case B: Guard inserted immediately before start_idx, followed by unchanged or replaced range
        if tag == "insert" and i1 == start_idx and i2 == start_idx and idx + 1 < len(opcodes):
            next_tag, ni1, ni2, nj1, nj2 = opcodes[idx + 1]
            if next_tag == "equal" and ni1 == start_idx < ni2:
                take = min(end_idx - start_idx + 1, ni2 - ni1)
                extracted_slice = patch_lines[j1:j2] + patch_lines[nj1 : nj1 + take]
                break
            if next_tag == "replace" and ni1 == start_idx and ni2 <= end_idx + 1:
                extracted_slice = patch_lines[j1:nj2]
                break

    if not extracted_slice:
        return []

    non_empty = [ln for ln in extracted_slice if ln.strip()]
    if not non_empty or len(non_empty) > MAX_SUGGESTION_LINES:
        return []

    if start_line > fn.start_line and _looks_like_function_header(non_empty[0], fn.function_name):
        return []

    return extracted_slice


def sanitize_suggested_patch(verdict: VulnerabilityVerdict, fn: ExportedFunctionCPG) -> VulnerabilityVerdict:
    """Ensure `verdict.suggested_patch` is a clean, properly indented replacement for `[patch_start_line, patch_end_line]`."""
    start_line, end_line = _resolve_patch_range(verdict, fn)

    if not verdict.is_vulnerable or not (verdict.suggested_patch or "").strip():
        clean_patch = ""
    else:
        orig_lines_map = _parse_numbered_source(fn.source_code, fn.start_line)
        patch_lines = _strip_fences_and_line_numbers(verdict.suggested_patch)

        if _looks_like_whole_function_patch(patch_lines, fn, start_line, end_line, orig_lines_map):
            recovered = _extract_hunk_replacement(patch_lines, fn, start_line, end_line, orig_lines_map)
            if recovered:
                logger.info(
                    "Extracted scoped replacement for %s:%d-%d from oversized LLM suggestion (%d -> %d line(s)).",
                    fn.file_path,
                    start_line,
                    end_line,
                    len(patch_lines),
                    len(recovered),
                )
                clean_patch = _reindent_patch(recovered, orig_lines_map, start_line)
            else:
                logger.warning(
                    "Suppressed oversized/whole-function suggested_patch for %s:%d-%d (%d lines) "
                    "because it could not be safely isolated to the target hunk.",
                    fn.file_path,
                    start_line,
                    end_line,
                    len(patch_lines),
                )
                clean_patch = ""
        else:
            clean_patch = _reindent_patch(patch_lines, orig_lines_map, start_line)

        # Drop no-op suggestions identical to the existing target lines
        if clean_patch and orig_lines_map:
            orig_block = "\n".join(
                orig_lines_map.get(ln, "").strip()
                for ln in range(start_line, end_line + 1)
                if ln in orig_lines_map
            )
            patch_block = "\n".join(ln.strip() for ln in clean_patch.splitlines())
            if orig_block and patch_block == orig_block:
                clean_patch = ""

    updates: Dict[str, Any] = {}
    if clean_patch != verdict.suggested_patch:
        updates["suggested_patch"] = clean_patch
    if verdict.is_vulnerable and clean_patch:
        if verdict.patch_start_line != start_line:
            updates["patch_start_line"] = start_line
        if verdict.patch_end_line != end_line:
            updates["patch_end_line"] = end_line

    if not updates:
        return verdict
    if hasattr(verdict, "model_copy"):
        return verdict.model_copy(update=updates)
    return verdict.copy(update=updates)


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

### Inline Suggestion Constraint
GitHub renders `suggested_patch` as an inline ```suggestion block replacing the contiguous inclusive line range `[patch_start_line, patch_end_line]` in `PR Modified Lines` ({mod_lines_str}).
- Set `patch_start_line == patch_end_line` for a 1-line replacement (can expand into multiple lines of code), or `patch_start_line < patch_end_line` to replace a multi-line block.
- Emit ONLY the replacement code for `[patch_start_line, patch_end_line]` — NEVER the entire function, function signature, unrelated lines, line-number prefixes, or markdown fences.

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
    """Agentic triage loop using `google-genai` and `gemini llm api`."""

    def __init__(self, config: PipelineConfig, client: Any = None) -> None:
        self.config = config
        self.tools = RepoReadOnlyTools(config.repo_path)
        self._client = client

        if self._client is None and not config.mock_llm:
            if not config.gemini_api_key:
                raise RuntimeError(
                    "GEMINI_API_KEY is required for live Gemini LLM triage "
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
                                "matching the VulnerabilityVerdict schema. Put the primary vulnerable "
                                "PR-modified line first in `affected_lines`, set `patch_start_line` and "
                                "`patch_end_line` to the contiguous PR-modified line range being replaced, "
                                "and write `suggested_patch` as a clean drop-in replacement for ONLY that "
                                "range (multi-line fixes are welcome; never include the whole function, "
                                "function signature, unrelated lines, line numbers, or markdown fences)."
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

            verdict = sanitize_suggested_patch(verdict, gnn_result.func)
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
