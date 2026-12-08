"""Git diff parser for C/C++ Pull Requests."""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set

from agentic_sast.config import CPP_EXTENSIONS

HUNK_HEADER_RE = re.compile(
    r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@(.*)$"
)


@dataclass
class DiffHunk:
    """Represents a single unified diff hunk in a modified file."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    header_context: str = ""
    added_lines: Set[int] = field(default_factory=set)
    deleted_lines: Set[int] = field(default_factory=set)
    raw_lines: List[str] = field(default_factory=list)


@dataclass
class FileDiff:
    """Represents all PR modifications for a single C/C++ file."""

    file_path: str
    hunks: List[DiffHunk] = field(default_factory=list)

    @property
    def modified_lines(self) -> Set[int]:
        """Return all 1-based line numbers added or modified in the new file."""
        lines: Set[int] = set()
        for hunk in self.hunks:
            lines.update(hunk.added_lines)
        return lines

    def format_diff_for_range(self, start_line: int, end_line: int) -> str:
        """Return unified diff lines overlapping [start_line, end_line] for LLM prompts."""
        snippets: List[str] = []
        for hunk in self.hunks:
            hunk_end = hunk.new_start + max(hunk.new_count - 1, 0)
            if hunk_end >= start_line and hunk.new_start <= end_line:
                snippets.append(
                    f"@@ -{hunk.old_start},{hunk.old_count} "
                    f"+{hunk.new_start},{hunk.new_count} @@{hunk.header_context}"
                )
                snippets.extend(hunk.raw_lines)
        return "\n".join(snippets)


def is_cpp_file(path: str) -> bool:
    """Return True if path has a supported C/C++ source or header extension."""
    return Path(path).suffix.lower() in CPP_EXTENSIONS


def parse_unified_diff(diff_text: str) -> Dict[str, FileDiff]:
    """Parse `git diff --unified=0` output into a map of C/C++ FileDiff objects.

    Deleted files (`+++ /dev/null`) and non-C/C++ files are ignored.
    Pure deletion hunks (`+N,0`) anchor line `max(1, N)` so enclosing modified
    functions are still analyzed when a security check or bounds guard is deleted.
    """
    results: Dict[str, FileDiff] = {}
    current_file: Optional[FileDiff] = None
    current_hunk: Optional[DiffHunk] = None
    current_new_line: int = 0
    current_old_line: int = 0
    skip_current_file: bool = True

    for raw_line in diff_text.splitlines():
        if raw_line.startswith("diff --git "):
            current_file = None
            current_hunk = None
            skip_current_file = True
            continue

        if raw_line.startswith("+++ "):
            target = raw_line[4:].strip()
            if target == "/dev/null":
                skip_current_file = True
                current_file = None
                continue
            if target.startswith("b/"):
                target = target[2:]
            # Handle quoted git paths if present
            if target.startswith('"') and target.endswith('"'):
                target = target[1:-1]
            if is_cpp_file(target):
                skip_current_file = False
                current_file = results.setdefault(target, FileDiff(file_path=target))
            else:
                skip_current_file = True
                current_file = None
            continue

        if skip_current_file or current_file is None:
            continue

        hunk_match = HUNK_HEADER_RE.match(raw_line)
        if hunk_match:
            old_start = int(hunk_match.group(1))
            old_count = int(hunk_match.group(2)) if hunk_match.group(2) is not None else 1
            new_start = int(hunk_match.group(3))
            new_count = int(hunk_match.group(4)) if hunk_match.group(4) is not None else 1
            header_ctx = hunk_match.group(5) or ""

            current_hunk = DiffHunk(
                old_start=old_start,
                old_count=old_count,
                new_start=new_start,
                new_count=new_count,
                header_context=header_ctx,
            )
            # If lines were deleted with zero additions (e.g., a removed bounds check),
            # anchor the adjacent line in the new file so the enclosing function is scanned.
            if new_count == 0 and old_count > 0:
                current_hunk.added_lines.add(max(1, new_start))

            current_file.hunks.append(current_hunk)
            current_old_line = old_start
            current_new_line = new_start
            continue

        if current_hunk is None:
            continue

        if raw_line.startswith("+") and not raw_line.startswith("+++"):
            current_hunk.added_lines.add(current_new_line)
            current_hunk.raw_lines.append(raw_line)
            current_new_line += 1
        elif raw_line.startswith("-") and not raw_line.startswith("---"):
            current_hunk.deleted_lines.add(current_old_line)
            current_hunk.raw_lines.append(raw_line)
            current_old_line += 1
        elif raw_line.startswith(" "):
            current_hunk.raw_lines.append(raw_line)
            current_old_line += 1
            current_new_line += 1
        elif raw_line.startswith("\\ No newline"):
            current_hunk.raw_lines.append(raw_line)

    # Remove any file entries that ended up with no modified lines
    return {path: fd for path, fd in results.items() if fd.modified_lines}


def is_git_repository(repo_path: Path) -> bool:
    """Return True if `repo_path` is inside a Git work tree."""
    if not repo_path.exists():
        return False
    proc = subprocess.run(
        ["git", "-C", str(repo_path), "rev-parse", "--is-inside-work-tree"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0 and proc.stdout.strip().lower() == "true"


def get_git_diff(repo_path: Path, base_sha: str, head_sha: str = "HEAD") -> str:
    """Run `git diff --unified=0 <base_sha>...<head_sha>` in repo_path."""
    if not base_sha:
        raise ValueError(
            "BASE_SHA is required to compute a PR diff. "
            "Pass --base-sha <sha> (or set BASE_SHA) or provide --diff-file."
        )
    if not is_git_repository(repo_path):
        raise ValueError(
            f"'{repo_path}' is not a Git repository. "
            "Pass --repo-path pointing to a Git repository or provide --diff-file."
        )
    cmd = [
        "git",
        "-C",
        str(repo_path),
        "diff",
        "--unified=0",
        "--no-color",
        f"{base_sha}...{head_sha}",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        # Fallback to two-dot diff if merge-base is unavailable (e.g. shallow clone)
        fallback_cmd = [
            "git",
            "-C",
            str(repo_path),
            "diff",
            "--unified=0",
            "--no-color",
            base_sha,
            head_sha,
        ]
        fallback = subprocess.run(fallback_cmd, capture_output=True, text=True, check=False)
        if fallback.returncode != 0:
            raise RuntimeError(
                f"git diff failed (rc={proc.returncode}): {proc.stderr.strip() or fallback.stderr.strip()}"
            )
        return fallback.stdout
    return proc.stdout


def extract_modified_cpp_lines(
    repo_path: Path,
    base_sha: str = "",
    head_sha: str = "HEAD",
    diff_text: Optional[str] = None,
) -> Dict[str, FileDiff]:
    """Return {file_path: FileDiff} for all modified C/C++ files in the PR."""
    raw_diff = diff_text if diff_text is not None else get_git_diff(repo_path, base_sha, head_sha)
    return parse_unified_diff(raw_diff)


def to_modified_lines_map(file_diffs: Dict[str, FileDiff]) -> Dict[str, Set[int]]:
    """Convert FileDiff dictionary to `{file_path: set_of_modified_line_numbers}`."""
    return {path: fd.modified_lines for path, fd in file_diffs.items()}
