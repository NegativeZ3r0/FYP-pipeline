"""Exact 38-dim node and 21-dim edge feature extraction matching FastVulnGNN / MegaVul."""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from agentic_sast.config import (
    EDGE_FEAT_DIM,
    EDGE_TYPE_TO_IDX,
    MAX_GRAPH_NODES,
    MIN_GRAPH_NODES,
    NODE_FEAT_DIM,
    NODE_TYPE_TO_IDX,
    SYMMETRIC_EDGE_TYPES,
    UNKNOWN_NODE_TYPE_IDX,
)

WHITESPACE_RE = re.compile(r"\s+")


@dataclass
class GraphTensors:
    """NumPy representation of a MegaVul/FastVulnGNN function graph.

    Can be converted directly to a `torch_geometric.data.Data` object via
    `to_pyg_data()` when PyTorch / PyG are available.
    """

    x: np.ndarray  # float32 [N, 38]
    edge_index: np.ndarray  # int64 [2, E]
    edge_attr: np.ndarray  # float32 [E, 21]
    node_meta: List[Dict[str, Any]]  # aligned with rows of x (length N)
    was_truncated: bool = False

    @property
    def num_nodes(self) -> int:
        return int(self.x.shape[0])

    @property
    def num_edges(self) -> int:
        return int(self.edge_index.shape[1])

    def to_pyg_data(self) -> Any:
        """Convert to `torch_geometric.data.Data` for FastVulnGNN inference."""
        import torch
        from torch_geometric.data import Data

        return Data(
            x=torch.from_numpy(self.x),
            edge_index=torch.from_numpy(self.edge_index),
            edge_attr=torch.from_numpy(self.edge_attr),
        )


def _safe_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _normalize_code_len(code: Any) -> float:
    if code is None:
        return 0.0
    norm = WHITESPACE_RE.sub(" ", str(code)).strip()
    return min(len(norm), 500) / 500.0


def extract_node_feature_vector(
    node: Dict[str, Any],
    line_offset: int = 0,
) -> np.ndarray:
    """Build the exact 38-dimensional float32 feature vector for a single CPG node."""
    vec = np.zeros(NODE_FEAT_DIM, dtype=np.float32)

    # [0:33]: One-hot encoding of node["_label"] (fallback to UNKNOWN at index 32)
    label = str(node.get("_label") or "UNKNOWN")
    label_idx = NODE_TYPE_TO_IDX.get(label, UNKNOWN_NODE_TYPE_IDX)
    vec[label_idx] = 1.0

    # [33] code_len
    vec[33] = _normalize_code_len(node.get("code"))

    # [34] line_num (function-relative when line_offset > 0 to match MegaVul standalone files)
    line_val = _safe_float(node.get("lineNumber"), 0.0)
    if line_offset > 0 and line_val >= line_offset:
        line_val = line_val - line_offset + 1.0
    vec[34] = min(max(line_val, 0.0), 5000.0) / 5000.0

    # [35] is_ptr
    type_full = str(node.get("typeFullName") or "")
    vec[35] = 1.0 if "*" in type_full else 0.0

    # [36] is_ext
    vec[36] = 1.0 if bool(node.get("isExternal", False)) else 0.0

    # [37] arg_idx
    arg_val = _safe_float(node.get("argumentIndex"), 0.0)
    vec[37] = min(max(arg_val, 0.0), 10.0) / 10.0

    return vec


def slice_oversized_graph(
    nodes: Sequence[Dict[str, Any]],
    edges: Sequence[Dict[str, Any]],
    max_nodes: int = MAX_GRAPH_NODES,
    modified_lines: Optional[Set[int]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Safety fallback: slice any graph exceeding `max_nodes` down to `<= max_nodes`.

    Prioritizes METHOD/parameter/return nodes and nodes closest in hop distance
    to PR-modified lines so FastVulnGNN never drops a function graph.
    """
    if len(nodes) <= max_nodes:
        return list(nodes), list(edges)

    node_by_id: Dict[Any, Dict[str, Any]] = {}
    for n in nodes:
        if "id" in n:
            node_by_id[n["id"]] = n

    adj: Dict[Any, List[Any]] = {nid: [] for nid in node_by_id}
    for e in edges:
        src = e.get("inNode") if "inNode" in e else e.get("innode")
        dst = e.get("outNode") if "outNode" in e else e.get("outnode")
        if src in adj and dst in adj:
            adj[src].append(dst)
            adj[dst].append(src)

    # Seed with structural root nodes and nodes on modified lines
    seeds: List[Any] = []
    structural_labels = {"METHOD", "METHOD_PARAMETER_IN", "METHOD_RETURN"}
    mod_lines = modified_lines or set()

    for n in nodes:
        nid = n.get("id")
        if nid is None:
            continue
        lbl = n.get("_label", "")
        ln = n.get("lineNumber")
        if lbl in structural_labels or (isinstance(ln, int) and ln in mod_lines):
            seeds.append(nid)

    if not seeds and nodes:
        seeds.append(nodes[0]["id"])

    selected: List[Any] = []
    seen: Set[Any] = set()
    queue: deque[Any] = deque()

    for s in seeds:
        if s not in seen and s in node_by_id:
            seen.add(s)
            queue.append(s)

    while queue and len(selected) < max_nodes:
        curr = queue.popleft()
        selected.append(curr)
        for nxt in adj.get(curr, ()):
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)

    # Fill remaining quota in original order if graph is disconnected
    if len(selected) < max_nodes:
        for n in nodes:
            nid = n.get("id")
            if nid in node_by_id and nid not in seen:
                seen.add(nid)
                selected.append(nid)
                if len(selected) >= max_nodes:
                    break

    kept_ids = set(selected)
    kept_nodes = [node_by_id[nid] for nid in selected]
    kept_edges = [
        e for e in edges if (e.get("inNode") if "inNode" in e else e.get("innode")) in kept_ids and (e.get("outNode") if "outNode" in e else e.get("outnode")) in kept_ids
    ]
    return kept_nodes, kept_edges


def build_graph_tensors(
    cpg_json: Dict[str, Any],
    add_reverse_edges: bool = True,
    max_nodes: int = MAX_GRAPH_NODES,
    modified_lines: Optional[Set[int]] = None,
) -> Optional[GraphTensors]:
    """Convert a MegaVul-format function CPG JSON into exact FastVulnGNN tensors.

    Returns `None` if the function graph has fewer than 3 nodes (matching training).
    Graphs with > `max_nodes` (2000) nodes are automatically sliced down to `<= max_nodes`.
    """
    raw_nodes = cpg_json.get("nodes") or []
    raw_edges = cpg_json.get("edges") or []

    if len(raw_nodes) < MIN_GRAPH_NODES:
        return None

    was_truncated = False
    if len(raw_nodes) > max_nodes:
        raw_nodes, raw_edges = slice_oversized_graph(
            raw_nodes, raw_edges, max_nodes=max_nodes, modified_lines=modified_lines
        )
        was_truncated = True

    if len(raw_nodes) < MIN_GRAPH_NODES:
        return None

    meta_dict = cpg_json.get("metadata") or {}
    raw_start = meta_dict.get("start_line")
    line_offset = int(raw_start) if isinstance(raw_start, int) and raw_start > 1 else 0

    # Map original Joern node IDs -> contiguous [0..N-1] indices
    id_to_idx: Dict[Any, int] = {}
    node_feats: List[np.ndarray] = []
    node_meta: List[Dict[str, Any]] = []

    for node in raw_nodes:
        nid = node.get("id")
        if nid is None or nid in id_to_idx:
            continue
        idx = len(node_feats)
        id_to_idx[nid] = idx
        node_feats.append(extract_node_feature_vector(node, line_offset=line_offset))
        node_meta.append(
            {
                "id": nid,
                "_label": str(node.get("_label") or "UNKNOWN"),
                "code": str(node.get("code") or ""),
                "lineNumber": node.get("lineNumber"),
                "typeFullName": str(node.get("typeFullName") or ""),
            }
        )

    if len(node_feats) < MIN_GRAPH_NODES:
        return None

    x = np.stack(node_feats, axis=0).astype(np.float32, copy=False)

    src_list: List[int] = []
    dst_list: List[int] = []
    etype_indices: List[int] = []

    for edge in raw_edges:
        etype = edge.get("etype")
        if etype not in EDGE_TYPE_TO_IDX:
            continue
        src_id = edge.get("inNode") if "inNode" in edge else edge.get("innode")
        dst_id = edge.get("outNode") if "outNode" in edge else edge.get("outnode")
        if src_id not in id_to_idx or dst_id not in id_to_idx:
            continue
        src_idx = id_to_idx[src_id]
        dst_idx = id_to_idx[dst_id]
        e_idx = EDGE_TYPE_TO_IDX[etype]

        src_list.append(src_idx)
        dst_list.append(dst_idx)
        etype_indices.append(e_idx)

        if add_reverse_edges and src_idx != dst_idx and etype in SYMMETRIC_EDGE_TYPES:
            src_list.append(dst_idx)
            dst_list.append(src_idx)
            etype_indices.append(e_idx)

    num_edges = len(src_list)
    if num_edges > 0:
        edge_index = np.array([src_list, dst_list], dtype=np.int64)
        edge_attr = np.zeros((num_edges, EDGE_FEAT_DIM), dtype=np.float32)
        edge_attr[np.arange(num_edges), etype_indices] = 1.0
    else:
        edge_index = np.zeros((2, 0), dtype=np.int64)
        edge_attr = np.zeros((0, EDGE_FEAT_DIM), dtype=np.float32)

    return GraphTensors(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        node_meta=node_meta,
        was_truncated=was_truncated,
    )
