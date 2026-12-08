"""Configuration and exact FastVulnGNN / MegaVul CPG vocabularies."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set

# ---------------------------------------------------------------------------
# Exact MegaVul / FastVulnGNN CPG Vocabularies (DO NOT REORDER)
# ---------------------------------------------------------------------------

NODE_TYPES: List[str] = [
    "METHOD",
    "IDENTIFIER",
    "CALL",
    "CONTROL_STRUCTURE",
    "LITERAL",
    "LOCAL",
    "RETURN",
    "BLOCK",
    "FIELD_IDENTIFIER",
    "METHOD_PARAMETER_IN",
    "METHOD_PARAMETER_OUT",
    "METHOD_RETURN",
    "TYPE_REF",
    "TYPE",
    "TYPE_DECL",
    "TYPE_ARGUMENT",
    "TYPE_PARAMETER",
    "BINDING",
    "COMMENT",
    "FILE",
    "JUMP_TARGET",
    "META_DATA",
    "NAMESPACE",
    "NAMESPACE_BLOCK",
    "MEMBER",
    "MODIFIER",
    "METHOD_REF",
    "CLOSURE_BINDING",
    "ANNOTATION",
    "ANNOTATION_LITERAL",
    "ANNOTATION_PARAMETER",
    "ANNOTATION_PARAMETER_ASSIGN",
    "UNKNOWN",
]

NUM_NODE_TYPES: int = len(NODE_TYPES)  # 33
UNKNOWN_NODE_TYPE_IDX: int = NODE_TYPES.index("UNKNOWN")  # 32
NODE_TYPE_TO_IDX: Dict[str, int] = {t: i for i, t in enumerate(NODE_TYPES)}
NODE_FEAT_DIM: int = NUM_NODE_TYPES + 5  # 38

EDGE_TYPES: List[str] = [
    "AST",
    "CFG",
    "REACHING_DEF",
    "CALL",
    "DOMINATE",
    "POST_DOMINATE",
    "CONTAINS",
    "REF",
    "EVAL_TYPE",
    "ARGUMENT",
    "PARAMETER_LINK",
    "SOURCE_FILE",
    "BINDS",
    "RECEIVER",
    "CONDITION",
    "BINDS_TO",
    "INHERITS_FROM",
    "ALIAS_OF",
    "TAGGED_BY",
    "CAPTURE",
    "CDG",
]

NUM_EDGE_TYPES: int = len(EDGE_TYPES)  # 21
EDGE_TYPE_TO_IDX: Dict[str, int] = {t: i for i, t in enumerate(EDGE_TYPES)}
EDGE_FEAT_DIM: int = NUM_EDGE_TYPES  # 21

SYMMETRIC_EDGE_TYPES: Set[str] = {
    "ALIAS_OF",
    "PARAMETER_LINK",
    "REF",
    "BINDS",
    "BINDS_TO",
}

CPP_EXTENSIONS: Set[str] = {".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".hh"}

MIN_GRAPH_NODES: int = 3
MAX_GRAPH_NODES: int = 2000

VALID_SLICE_MODES: Set[str] = {"auto", "always", "never"}
VALID_THINKING_LEVELS: Set[str] = {"LOW", "MEDIUM", "HIGH"}
VALID_CONFIDENCES: Set[str] = {"HIGH", "MEDIUM", "LOW"}


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return float(raw.strip())


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


@dataclass
class PipelineConfig:
    """Runtime configuration for the Agentic SAST pipeline."""

    # Repository & Git diff context
    repo_path: Path = field(default_factory=lambda: Path(os.getenv("REPO_PATH", ".")).resolve())
    base_sha: str = field(default_factory=lambda: os.getenv("BASE_SHA", ""))
    head_sha: str = field(default_factory=lambda: os.getenv("HEAD_SHA", "HEAD"))
    diff_file: Optional[Path] = None

    # Joern & CPG slicing settings
    joern_bin: str = field(default_factory=lambda: os.getenv("JOERN_BIN", "joern"))
    joern_parse_bin: str = field(default_factory=lambda: os.getenv("JOERN_PARSE_BIN", "joern-parse"))
    joern_script_path: Path = field(
        default_factory=lambda: Path(
            os.getenv(
                "JOERN_SCRIPT_PATH",
                str(Path(__file__).resolve().parents[2] / "joern" / "export_pr_cpgs.sc"),
            )
        )
    )
    joern_timeout_sec: int = field(default_factory=lambda: _env_int("JOERN_TIMEOUT_SEC", 300))
    slice_mode: str = field(default_factory=lambda: os.getenv("SLICE_MODE", "auto").strip().lower())
    slice_node_threshold: int = field(default_factory=lambda: _env_int("SLICE_NODE_THRESHOLD", 800))
    max_nodes: int = MAX_GRAPH_NODES
    cpg_input_dir: Optional[Path] = None

    # FastVulnGNN settings
    model_path: Path = field(
        default_factory=lambda: Path(os.getenv("MODEL_PATH", "models/best_model.pt"))
    )
    gnn_threshold: float = field(default_factory=lambda: _env_float("GNN_THRESHOLD", 0.60))
    gnn_batch_size: int = field(default_factory=lambda: _env_int("GNN_BATCH_SIZE", 16))
    top_k_attention: int = field(default_factory=lambda: _env_int("TOP_K_ATTENTION", 10))
    max_llm_findings: int = field(default_factory=lambda: _env_int("MAX_LLM_FINDINGS", 15))

    # Gemini 3.8 Flash settings
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    gemini_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
    )
    thinking_level: str = field(
        default_factory=lambda: os.getenv("GEMINI_THINKING_LEVEL", "MEDIUM").strip().upper()
    )
    max_tool_turns: int = field(default_factory=lambda: _env_int("MAX_TOOL_TURNS", 4))
    gemini_timeout_sec: int = field(default_factory=lambda: _env_int("GEMINI_TIMEOUT_SEC", 60))
    mock_llm: bool = field(default_factory=lambda: _env_bool("MOCK_LLM", False))

    # GitHub PR reporting & CI gate settings
    github_token: str = field(default_factory=lambda: os.getenv("GITHUB_TOKEN", ""))
    github_repository: str = field(default_factory=lambda: os.getenv("GITHUB_REPOSITORY", ""))
    github_api_url: str = field(
        default_factory=lambda: os.getenv("GITHUB_API_URL", "https://api.github.com")
    )
    pr_number: Optional[int] = field(
        default_factory=lambda: int(os.getenv("PR_NUMBER")) if os.getenv("PR_NUMBER") else None
    )
    sarif_out: Optional[Path] = field(
        default_factory=lambda: Path(os.getenv("SARIF_OUT")) if os.getenv("SARIF_OUT") else None
    )
    json_out: Optional[Path] = None
    fail_on_vuln: bool = field(default_factory=lambda: _env_bool("FAIL_ON_VULN", False))
    fail_min_confidence: str = field(
        default_factory=lambda: os.getenv("FAIL_MIN_CONFIDENCE", "MEDIUM").strip().upper()
    )
    dry_run: bool = field(default_factory=lambda: _env_bool("DRY_RUN", False))

    def validate(self) -> None:
        if self.slice_mode not in VALID_SLICE_MODES:
            raise ValueError(
                f"Invalid SLICE_MODE '{self.slice_mode}'. Expected one of {sorted(VALID_SLICE_MODES)}."
            )
        if self.thinking_level not in VALID_THINKING_LEVELS:
            raise ValueError(
                f"Invalid thinking_level '{self.thinking_level}'. "
                f"Expected one of {sorted(VALID_THINKING_LEVELS)}."
            )
        if self.fail_min_confidence not in VALID_CONFIDENCES:
            raise ValueError(
                f"Invalid FAIL_MIN_CONFIDENCE '{self.fail_min_confidence}'. "
                f"Expected one of {sorted(VALID_CONFIDENCES)}."
            )
        if not (0.0 <= self.gnn_threshold <= 1.0):
            raise ValueError(f"GNN_THRESHOLD must be in [0.0, 1.0], got {self.gnn_threshold}.")
        if self.slice_node_threshold < MIN_GRAPH_NODES or self.slice_node_threshold > MAX_GRAPH_NODES:
            raise ValueError(
                f"SLICE_NODE_THRESHOLD must be in [{MIN_GRAPH_NODES}, {MAX_GRAPH_NODES}], "
                f"got {self.slice_node_threshold}."
            )
