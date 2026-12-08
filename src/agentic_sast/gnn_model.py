"""FastVulnGNN (CPU-only Edge-Conditioned GNN) and attention weight extraction."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from agentic_sast.config import EDGE_FEAT_DIM, NODE_FEAT_DIM, PipelineConfig
from agentic_sast.graph_features import GraphTensors, build_graph_tensors
from agentic_sast.joern_runner import ExportedFunctionCPG

logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch_geometric.data import Batch
    from torch_geometric.nn import global_max_pool, global_mean_pool
    from torch_geometric.utils import softmax as pyg_softmax

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - handled gracefully when torch is not installed
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    Batch = None  # type: ignore[assignment]
    global_max_pool = None  # type: ignore[assignment]
    global_mean_pool = None  # type: ignore[assignment]
    pyg_softmax = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False


def expected_fastvulngnn_param_count(
    node_feat: int = NODE_FEAT_DIM,
    edge_feat: int = EDGE_FEAT_DIM,
    hidden: int = 64,
    layers: int = 3,
    num_classes: int = 2,
) -> int:
    """Compute exact trainable parameter count of the FastVulnGNN layer spec."""
    input_proj = node_feat * hidden + hidden
    per_conv = (
        (2 * hidden + edge_feat) * hidden
        + hidden
        + hidden * hidden
        + hidden
        + hidden * hidden
        + hidden
        + 2 * hidden  # BatchNorm1d weight + bias
    )
    att_gate = hidden * 1 + 1
    classifier = (
        (3 * hidden) * hidden
        + hidden
        + 2 * hidden  # BatchNorm1d weight + bias
        + hidden * num_classes
        + num_classes
    )
    return input_proj + layers * per_conv + att_gate + classifier


if TORCH_AVAILABLE:

    class EdgeConditionedConv(nn.Module):
        """Edge-conditioned message passing layer using native `index_add_` (no torch-scatter)."""

        def __init__(self, in_dim: int = 64, out_dim: int = 64, edge_dim: int = 21) -> None:
            super().__init__()
            self.msg_mlp = nn.Sequential(
                nn.Linear(2 * in_dim + edge_dim, out_dim),
                nn.ReLU(),
                nn.Linear(out_dim, out_dim),
            )
            self.node_mlp = nn.Linear(in_dim, out_dim)
            self.bn = nn.BatchNorm1d(out_dim)

        def forward(
            self,
            x: torch.Tensor,
            edge_index: torch.Tensor,
            edge_attr: torch.Tensor,
        ) -> torch.Tensor:
            num_nodes = x.size(0)
            agg = torch.zeros(num_nodes, x.size(1), dtype=x.dtype, device=x.device)
            if edge_index.numel() > 0:
                src, dst = edge_index[0], edge_index[1]
                msg_in = torch.cat([x[src], x[dst], edge_attr], dim=-1)
                msgs = self.msg_mlp(msg_in)
                agg.index_add_(0, dst, msgs)
            out = self.bn(F.relu(self.node_mlp(x) + agg))
            return out + x

    class FastVulnGNN(nn.Module):
        """Lightweight Edge-Conditioned GNN with multi-scale (mean + max + attention) readout."""

        def __init__(
            self,
            node_feat: int = NODE_FEAT_DIM,
            edge_feat: int = EDGE_FEAT_DIM,
            hidden: int = 64,
            layers: int = 3,
            dropout: float = 0.3,
        ) -> None:
            super().__init__()
            self.node_feat = node_feat
            self.edge_feat = edge_feat
            self.hidden = hidden
            self.layers = layers
            self.dropout = dropout

            self.input_proj = nn.Linear(node_feat, hidden)
            self.convs = nn.ModuleList(
                [
                    EdgeConditionedConv(in_dim=hidden, out_dim=hidden, edge_dim=edge_feat)
                    for _ in range(layers)
                ]
            )
            self.att_gate = nn.Linear(hidden, 1)
            self.classifier = nn.Sequential(
                nn.Linear(3 * hidden, hidden),
                nn.BatchNorm1d(hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, 2),
            )

        def forward(
            self,
            x: torch.Tensor,
            edge_index: torch.Tensor,
            edge_attr: torch.Tensor,
            batch: Optional[torch.Tensor] = None,
            return_attention: bool = False,
        ) -> Any:
            if batch is None:
                batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

            h = self.input_proj(x)
            for conv in self.convs:
                h = conv(h, edge_index, edge_attr)

            # Multi-scale readout: mean + max + learned attention pooling
            mean_pool = global_mean_pool(h, batch)
            max_pool = global_max_pool(h, batch)

            att_logits = self.att_gate(h)
            att_weights = pyg_softmax(att_logits, batch, dim=0)  # [N, 1]

            num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 0
            att_pool = torch.zeros(num_graphs, h.size(1), dtype=h.dtype, device=h.device)
            att_pool.index_add_(0, batch, h * att_weights)

            graph_emb = torch.cat([mean_pool, max_pool, att_pool], dim=-1)  # [B, 192]
            logits = self.classifier(graph_emb)  # [B, 2]

            if return_attention:
                return logits, att_weights.squeeze(-1)
            return logits


@dataclass
class AttentionNode:
    """Explainability hint from FastVulnGNN's attention pooling layer."""

    node_id: Any
    label: str
    line_number: Optional[int]
    code: str
    weight: float


@dataclass
class GNNScoringResult:
    """Inference output for a single modified C/C++ function."""

    func: ExportedFunctionCPG
    vuln_prob: float
    num_nodes: int
    num_edges: int
    was_truncated: bool
    top_attention_nodes: List[AttentionNode] = field(default_factory=list)
    is_mock_score: bool = False


def extract_top_attention_nodes(
    weights: Sequence[float],
    node_meta: Sequence[Dict[str, Any]],
    top_k: int = 10,
) -> List[AttentionNode]:
    """Return top-K highest-attention CPG nodes deduplicated by `lineNumber`."""
    indexed = sorted(
        zip(weights, node_meta),
        key=lambda item: float(item[0]),
        reverse=True,
    )
    results: List[AttentionNode] = []
    seen_lines: set[int] = set()

    for weight, meta in indexed:
        ln = meta.get("lineNumber")
        if isinstance(ln, int):
            if ln in seen_lines:
                continue
            seen_lines.add(ln)
        results.append(
            AttentionNode(
                node_id=meta.get("id"),
                label=str(meta.get("_label") or "UNKNOWN"),
                line_number=ln if isinstance(ln, int) else None,
                code=str(meta.get("code") or ""),
                weight=float(weight),
            )
        )
        if len(results) >= top_k:
            break
    return results


def load_fastvulngnn_checkpoint(
    model_path: Path,
) -> Tuple[Any, bool]:
    """Load `best_model.pt` on CPU and return `(model, add_reverse_edges)`."""
    if not TORCH_AVAILABLE:
        raise RuntimeError(
            "PyTorch and torch-geometric are required for FastVulnGNN inference."
        )
    if not model_path.is_file():
        raise FileNotFoundError(
            f"FastVulnGNN checkpoint not found at '{model_path}'. "
            "Place `best_model.pt` in `models/` or set `MODEL_PATH`."
        )

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    ckpt = torch.load(str(model_path), map_location="cpu", weights_only=False)
    model_kwargs = ckpt.get("model_kwargs") or {
        "node_feat": NODE_FEAT_DIM,
        "edge_feat": EDGE_FEAT_DIM,
        "hidden": 64,
        "layers": 3,
        "dropout": 0.3,
    }
    add_reverse_edges = bool(ckpt.get("add_reverse_edges", True))

    model = FastVulnGNN(**model_kwargs)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, add_reverse_edges


def _heuristic_dry_run_score(
    func: ExportedFunctionCPG,
    tensors: GraphTensors,
    top_k: int = 10,
) -> GNNScoringResult:
    """Deterministic fallback scorer used ONLY in `--dry-run` when checkpoint/torch is absent."""
    risky_tokens = (
        "strcpy",
        "strcat",
        "sprintf",
        "gets",
        "memcpy",
        "memmove",
        "scanf",
        "system",
        "popen",
        "printf",
        "malloc",
        "free",
        "->",
    )
    weights: List[float] = []
    hits = 0
    for meta in tensors.node_meta:
        code = str(meta.get("code") or "")
        ln = meta.get("lineNumber")
        w = 0.05
        if any(tok in code for tok in risky_tokens):
            w += 0.55
            hits += 1
        if isinstance(ln, int) and ln in func.modified_lines:
            w += 0.25
        weights.append(w)

    total_w = sum(weights) or 1.0
    norm_weights = [w / total_w for w in weights]
    prob = min(0.95, 0.35 + 0.18 * hits + (0.15 if func.taint_paths else 0.0))

    return GNNScoringResult(
        func=func,
        vuln_prob=round(prob, 4),
        num_nodes=tensors.num_nodes,
        num_edges=tensors.num_edges,
        was_truncated=tensors.was_truncated,
        top_attention_nodes=extract_top_attention_nodes(norm_weights, tensors.node_meta, top_k=top_k),
        is_mock_score=True,
    )


class FastVulnGNNRunner:
    """Batched CPU inference engine for FastVulnGNN."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.model: Any = None
        self.add_reverse_edges: bool = True
        self.use_dry_run_fallback: bool = False

        if TORCH_AVAILABLE and config.model_path.is_file():
            self.model, self.add_reverse_edges = load_fastvulngnn_checkpoint(config.model_path)
        elif config.dry_run:
            logger.warning(
                "Running in --dry-run mode without PyTorch/checkpoint at '%s'; "
                "using deterministic dry-run heuristic scorer.",
                config.model_path,
            )
            self.use_dry_run_fallback = True
        else:
            # Raise clear actionable error in production mode
            load_fastvulngnn_checkpoint(config.model_path)

    def score_functions(
        self,
        functions: Sequence[ExportedFunctionCPG],
    ) -> List[GNNScoringResult]:
        """Score all modified functions and return results sorted by `vuln_prob` descending."""
        prepared: List[Tuple[ExportedFunctionCPG, GraphTensors]] = []
        for fn in functions:
            tensors = build_graph_tensors(
                fn.cpg_json,
                add_reverse_edges=self.add_reverse_edges,
                max_nodes=self.config.max_nodes,
                modified_lines=fn.modified_lines,
            )
            if tensors is None:
                logger.info(
                    "Skipping function '%s' (%s): fewer than 3 CPG nodes.",
                    fn.function_name,
                    fn.file_path,
                )
                continue
            prepared.append((fn, tensors))

        if not prepared:
            return []

        results: List[GNNScoringResult] = []
        if self.use_dry_run_fallback:
            for fn, tensors in prepared:
                results.append(
                    _heuristic_dry_run_score(fn, tensors, top_k=self.config.top_k_attention)
                )
        else:
            batch_size = max(1, self.config.gnn_batch_size)
            with torch.no_grad():
                for start in range(0, len(prepared), batch_size):
                    chunk = prepared[start : start + batch_size]
                    data_list = [tensors.to_pyg_data() for _, tensors in chunk]
                    batch = Batch.from_data_list(data_list)
                    logits, att_weights = self.model(
                        batch.x,
                        batch.edge_index,
                        batch.edge_attr,
                        batch.batch,
                        return_attention=True,
                    )
                    probs = F.softmax(logits, dim=-1)[:, 1].cpu().tolist()
                    att_np = att_weights.cpu().numpy()

                    offset = 0
                    for idx, (fn, tensors) in enumerate(chunk):
                        n_nodes = tensors.num_nodes
                        fn_att = att_np[offset : offset + n_nodes].tolist()
                        offset += n_nodes
                        results.append(
                            GNNScoringResult(
                                func=fn,
                                vuln_prob=float(probs[idx]),
                                num_nodes=n_nodes,
                                num_edges=tensors.num_edges,
                                was_truncated=tensors.was_truncated,
                                top_attention_nodes=extract_top_attention_nodes(
                                    fn_att,
                                    tensors.node_meta,
                                    top_k=self.config.top_k_attention,
                                ),
                                is_mock_score=False,
                            )
                        )

        results.sort(key=lambda r: r.vuln_prob, reverse=True)
        return results
