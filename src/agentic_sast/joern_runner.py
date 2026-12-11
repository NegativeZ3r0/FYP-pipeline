"""Stage modified C/C++ files, run Joern 2.0.x CPG extraction, and load exported JSONs."""

from __future__ import annotations

import json
import logging
import posixpath
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from agentic_sast.config import PipelineConfig
from agentic_sast.diff_parser import FileDiff, is_git_repository

logger = logging.getLogger(__name__)

LOCAL_INCLUDE_RE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.MULTILINE)


@dataclass
class ExportedFunctionCPG:
    """Represents a single modified C/C++ function exported from Joern."""

    file_path: str
    function_name: str
    full_name: str
    start_line: int
    end_line: int
    total_method_nodes: int
    exported_nodes: int
    was_sliced: bool
    slice_mode: str
    cpg_json: Dict[str, Any]
    taint_paths: List[List[Dict[str, Any]]] = field(default_factory=list)
    source_code: str = ""
    modified_lines: Set[int] = field(default_factory=set)
    diff_snippet: str = ""


def _normalize_repo_rel_path(rel_path: str) -> Optional[str]:
    """Normalize a repository-relative POSIX path and reject parent traversal."""
    norm = posixpath.normpath(rel_path.replace("\\", "/")).lstrip("/")
    if not norm or norm == "." or norm == ".." or norm.startswith("../"):
        return None
    return norm


def _git_read_file_bytes(repo_path: Path, ref: str, rel_path: str) -> Optional[bytes]:
    """Read raw file bytes from a specific Git ref without modifying the working tree."""
    norm = _normalize_repo_rel_path(rel_path)
    if norm is None:
        return None
    proc = subprocess.run(
        ["git", "-C", str(repo_path), "show", f"{ref}:{norm}"],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout


def _read_repo_file_bytes(
    repo_root: Path,
    rel_path: str,
    head_sha: Optional[str] = None,
    use_git: bool = False,
) -> Optional[bytes]:
    """Read a file from `head_sha` in Git when available, else from the working tree."""
    norm = _normalize_repo_rel_path(rel_path)
    if norm is None:
        return None

    if use_git and head_sha:
        return _git_read_file_bytes(repo_root, head_sha, norm)

    abs_file = (repo_root / norm).resolve()
    try:
        abs_file.relative_to(repo_root)
    except ValueError:
        return None
    if not abs_file.is_file():
        return None
    try:
        return abs_file.read_bytes()
    except OSError:
        return None


def _discover_local_headers(
    repo_root: Path,
    rel_file_path: str,
    source_text: str,
    head_sha: Optional[str] = None,
    use_git: bool = False,
) -> List[Tuple[str, bytes]]:
    """Depth-1 resolution of local `#include "..."` headers for a C/C++ source file."""
    headers: List[Tuple[str, bytes]] = []
    seen: Set[str] = set()
    parent_dir = posixpath.dirname(rel_file_path.replace("\\", "/"))

    for match in LOCAL_INCLUDE_RE.finditer(source_text):
        inc_rel = match.group(1).replace("\\", "/")
        raw_candidates = [
            posixpath.join(parent_dir, inc_rel) if parent_dir else inc_rel,
            inc_rel,
            posixpath.join("include", inc_rel),
            posixpath.join("src", inc_rel),
        ]
        for raw_cand in raw_candidates:
            cand_norm = _normalize_repo_rel_path(raw_cand)
            if cand_norm is None or cand_norm in seen:
                continue
            content = _read_repo_file_bytes(
                repo_root, cand_norm, head_sha=head_sha, use_git=use_git
            )
            if content is not None:
                seen.add(cand_norm)
                headers.append((cand_norm, content))
                break
    return headers


def stage_modified_files(
    repo_path: Path,
    file_diffs: Dict[str, FileDiff],
    stage_dir: Path,
    head_sha: Optional[str] = None,
) -> Dict[str, List[int]]:
    """Stage modified C/C++ files and depth-1 local headers into `stage_dir`.

    When `head_sha` is provided and `repo_path` is a Git repository, file contents
    are extracted directly from `head_sha` via `git show` so read-only mounts and
    non-checked-out target branches are analyzed accurately.

    Returns the manifest mapping `{rel_path: sorted_modified_lines}`.
    """
    repo_root = repo_path.resolve()
    use_git = bool(head_sha) and is_git_repository(repo_root)
    if use_git:
        logger.info("Staging modified C/C++ files from Git ref '%s'.", head_sha)
    else:
        logger.info("Staging modified C/C++ files from working tree '%s'.", repo_root)

    manifest: Dict[str, List[int]] = {}
    staged_rel_paths: Set[str] = set()

    for rel_path, fd in file_diffs.items():
        norm_rel = _normalize_repo_rel_path(rel_path)
        if norm_rel is None:
            logger.warning("Skipping invalid relative path: %s", rel_path)
            continue

        content = _read_repo_file_bytes(
            repo_root, norm_rel, head_sha=head_sha, use_git=use_git
        )
        if content is None:
            logger.warning(
                "Skipping missing modified file '%s' (ref=%s).",
                rel_path,
                head_sha if use_git else "working-tree",
            )
            continue

        dest = stage_dir / norm_rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
        staged_rel_paths.add(norm_rel)
        manifest[rel_path] = sorted(fd.modified_lines)

        # Depth-1 local headers so Joern c2cpg resolves local types/macros
        source_text = content.decode("utf-8", errors="replace")
        for hdr_rel, hdr_bytes in _discover_local_headers(
            repo_root, norm_rel, source_text, head_sha=head_sha, use_git=use_git
        ):
            if hdr_rel not in staged_rel_paths:
                hdr_dest = stage_dir / hdr_rel
                hdr_dest.parent.mkdir(parents=True, exist_ok=True)
                hdr_dest.write_bytes(hdr_bytes)
                staged_rel_paths.add(hdr_rel)

    return manifest


def _read_function_source(
    repo_path: Path,
    file_path: str,
    start_line: int,
    end_line: int,
    head_sha: Optional[str] = None,
) -> str:
    """Read numbered source lines [start_line, end_line] from `head_sha` or disk."""
    repo_root = repo_path.resolve()
    use_git = bool(head_sha) and is_git_repository(repo_root)
    content = _read_repo_file_bytes(
        repo_root, file_path, head_sha=head_sha, use_git=use_git
    )
    if content is None:
        return ""
    lines = content.decode("utf-8", errors="replace").splitlines()
    s_idx = max(0, start_line - 1)
    e_idx = min(len(lines), max(end_line, start_line))
    return "\n".join(f"{i + 1:4d} | {lines[i]}" for i in range(s_idx, e_idx))


def load_exported_cpgs(
    cpg_dir: Path,
    repo_path: Path,
    file_diffs: Dict[str, FileDiff],
    head_sha: Optional[str] = None,
) -> List[ExportedFunctionCPG]:
    """Load exported MegaVul-compatible function CPG JSON files from `cpg_dir`."""
    exported: List[ExportedFunctionCPG] = []
    for json_path in sorted(cpg_dir.glob("*.json")):
        if json_path.name == "manifest.json":
            continue
        data = json.loads(json_path.read_text(encoding="utf-8"))
        meta = data.get("metadata") or {}
        file_path = str(meta.get("file_path") or "")
        start_line = int(meta.get("start_line") or 1)
        end_line = int(meta.get("end_line") or start_line)

        fd = file_diffs.get(file_path)
        mod_lines = fd.modified_lines if fd else set()
        diff_snippet = fd.format_diff_for_range(start_line, end_line) if fd else ""
        source_code = _read_function_source(
            repo_path, file_path, start_line, end_line, head_sha=head_sha
        )

        exported.append(
            ExportedFunctionCPG(
                file_path=file_path,
                function_name=str(meta.get("function_name") or json_path.stem),
                full_name=str(meta.get("full_name") or meta.get("function_name") or json_path.stem),
                start_line=start_line,
                end_line=end_line,
                total_method_nodes=int(meta.get("total_method_nodes") or len(data.get("nodes") or [])),
                exported_nodes=int(meta.get("exported_nodes") or len(data.get("nodes") or [])),
                was_sliced=bool(meta.get("was_sliced", False)),
                slice_mode=str(meta.get("slice_mode") or "auto"),
                cpg_json=data,
                taint_paths=data.get("taint_paths") or [],
                source_code=source_code,
                modified_lines=mod_lines,
                diff_snippet=diff_snippet,
            )
        )
    return exported


def extract_pr_function_cpgs(
    config: PipelineConfig,
    file_diffs: Dict[str, FileDiff],
) -> List[ExportedFunctionCPG]:
    """Run Joern on staged PR files (or load pre-exported CPGs when `cpg_input_dir` is set)."""
    head_ref = config.head_sha if config.diff_file is None else None

    if config.cpg_input_dir is not None:
        logger.info("Loading pre-exported CPG JSONs from %s", config.cpg_input_dir)
        return load_exported_cpgs(
            config.cpg_input_dir, config.repo_path, file_diffs, head_sha=head_ref
        )

    if not file_diffs:
        return []

    if shutil.which(config.joern_parse_bin) is None or shutil.which(config.joern_bin) is None:
        raise RuntimeError(
            f"Joern binaries not found (`{config.joern_parse_bin}` / `{config.joern_bin}`). "
            "Run inside the Agentic SAST Docker image or pass `--cpg-input-dir` for offline dry runs."
        )

    with tempfile.TemporaryDirectory(prefix="agentic_sast_joern_") as tmp_str:
        tmp_dir = Path(tmp_str)
        stage_dir = tmp_dir / "staged_src"
        out_dir = tmp_dir / "cpg_out"
        stage_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        manifest = stage_modified_files(
            config.repo_path, file_diffs, stage_dir, head_sha=head_ref
        )
        if not manifest:
            return []

        manifest_path = tmp_dir / "manifest.json"
        manifest_path.write_text(json.dumps({"files": manifest}, indent=2), encoding="utf-8")

        cpg_bin = tmp_dir / "cpg.bin"

        # Step 1: Parse staged C/C++ files with Joern c2cpg + default overlays
        parse_cmd = [
            config.joern_parse_bin,
            str(stage_dir),
            "--language",
            "c",
            "--output",
            str(cpg_bin),
        ]
        logger.info("Running Joern parse: %s", " ".join(parse_cmd))
        parse_proc = subprocess.run(
            parse_cmd,
            capture_output=True,
            text=True,
            timeout=config.joern_timeout_sec,
            check=False,
        )
        if parse_proc.returncode != 0 or not cpg_bin.is_file():
            raise RuntimeError(
                f"joern-parse failed (rc={parse_proc.returncode}): {parse_proc.stderr.strip()}"
            )

        # Step 2: Export diff-scoped function CPGs & taint slices
        export_cmd = [
            config.joern_bin,
            "--script",
            str(config.joern_script_path),
            "--param",
            f"cpgFile={cpg_bin}",
            "--param",
            f"manifestFile={manifest_path}",
            "--param",
            f"outDir={out_dir}",
            "--param",
            f"sliceMode={config.slice_mode}",
            "--param",
            f"sliceNodeThreshold={config.slice_node_threshold}",
            "--param",
            f"maxNodes={config.max_nodes}",
        ]
        logger.info("Running Joern export script: %s", " ".join(export_cmd))
        export_proc = subprocess.run(
            export_cmd,
            capture_output=True,
            text=True,
            timeout=config.joern_timeout_sec,
            check=False,
        )
        if export_proc.returncode != 0:
            raise RuntimeError(
                f"joern export script failed (rc={export_proc.returncode}):\nSTDOUT:\n{export_proc.stdout.strip()}\nSTDERR:\n{export_proc.stderr.strip()}"
            )

        # Read source snippets directly from `stage_dir` so they match `head_ref`
        return load_exported_cpgs(out_dir, stage_dir, file_diffs)