"""Unit tests for exact 38-dim node features, 21-dim edge features, symmetric edges, and FastVulnGNN."""

from __future__ import annotations

import unittest

import numpy as np

from agentic_sast.config import (
    EDGE_FEAT_DIM,
    EDGE_TYPES,
    MAX_GRAPH_NODES,
    NODE_FEAT_DIM,
    NODE_TYPES,
    NUM_EDGE_TYPES,
    NUM_NODE_TYPES,
    SYMMETRIC_EDGE_TYPES,
    UNKNOWN_NODE_TYPE_IDX,
)
from agentic_sast.gnn_model import (
    TORCH_AVAILABLE,
    expected_fastvulngnn_param_count,
    extract_top_attention_nodes,
)
from agentic_sast.graph_features import build_graph_tensors, extract_node_feature_vector


class TestGraphFeaturesAndGNN(unittest.TestCase):
    def test_vocabularies_exact_sizes_and_unknown_index(self) -> None:
        self.assertEqual(NUM_NODE_TYPES, 33)
        self.assertEqual(len(NODE_TYPES), 33)
        self.assertEqual(NODE_TYPES[32], "UNKNOWN")
        self.assertEqual(UNKNOWN_NODE_TYPE_IDX, 32)
        self.assertEqual(NODE_FEAT_DIM, 38)

        self.assertEqual(NUM_EDGE_TYPES, 21)
        self.assertEqual(len(EDGE_TYPES), 21)
        self.assertEqual(EDGE_FEAT_DIM, 21)
        self.assertEqual(
            SYMMETRIC_EDGE_TYPES,
            {"ALIAS_OF", "PARAMETER_LINK", "REF", "BINDS", "BINDS_TO"},
        )

    def test_exact_38_dim_node_features(self) -> None:
        node = {
            "id": 1,
            "_label": "CALL",
            "code": "strcpy(  buf,\n\t input  )",
            "lineNumber": 250,
            "typeFullName": "char*",
            "isExternal": True,
            "argumentIndex": 2,
        }
        vec = extract_node_feature_vector(node)
        self.assertEqual(vec.shape, (38,))
        self.assertEqual(vec.dtype, np.float32)

        # One-hot for CALL (index 2)
        self.assertEqual(vec[2], 1.0)
        self.assertAlmostEqual(float(vec[:33].sum()), 1.0)

        # Whitespace collapsed: "strcpy( buf, input )" -> len 20 / 500
        self.assertAlmostEqual(float(vec[33]), len("strcpy( buf, input )") / 500.0, places=6)
        self.assertAlmostEqual(float(vec[34]), 250.0 / 5000.0, places=6)
        self.assertEqual(float(vec[35]), 1.0)  # pointer
        self.assertEqual(float(vec[36]), 1.0)  # external
        self.assertAlmostEqual(float(vec[37]), 2.0 / 10.0, places=6)

        # Unseen node label maps to UNKNOWN (index 32) and clamping works
        unseen = {
            "id": 2,
            "_label": "FUTURE_CPG_NODE",
            "code": "x" * 900,
            "lineNumber": 99999,
            "typeFullName": "int",
            "isExternal": False,
            "argumentIndex": 42,
        }
        vec2 = extract_node_feature_vector(unseen)
        self.assertEqual(vec2[32], 1.0)
        self.assertEqual(float(vec2[33]), 1.0)  # clamped at 500/500
        self.assertEqual(float(vec2[34]), 1.0)  # clamped at 5000/5000
        self.assertEqual(float(vec2[35]), 0.0)
        self.assertEqual(float(vec2[36]), 0.0)
        self.assertEqual(float(vec2[37]), 1.0)  # clamped at 10/10

    def test_21_dim_edges_and_symmetric_reverse_edges(self) -> None:
        cpg = {
            "nodes": [
                {"id": 10, "_label": "METHOD", "code": "f", "lineNumber": 1},
                {"id": 11, "_label": "IDENTIFIER", "code": "a", "lineNumber": 2},
                {"id": 12, "_label": "LOCAL", "code": "int a", "lineNumber": 2},
            ],
            "edges": [
                {"inNode": 10, "outNode": 11, "etype": "AST"},
                {"inNode": 11, "outNode": 12, "etype": "REF"},  # symmetric -> adds reverse
                {"inNode": 11, "outNode": 11, "etype": "REF"},  # self-loop -> no duplicate reverse
                {"inNode": 10, "outNode": 12, "etype": "UNKNOWN_EDGE_TYPE"},  # ignored
            ],
        }
        tensors = build_graph_tensors(cpg, add_reverse_edges=True)
        self.assertIsNotNone(tensors)
        assert tensors is not None
        self.assertEqual(tensors.x.shape, (3, 38))
        # Expected edges: AST(0->1), REF(1->2), REF_rev(2->1), REF_self(1->1) => 4 edges
        self.assertEqual(tensors.edge_index.shape, (2, 4))
        self.assertEqual(tensors.edge_attr.shape, (4, 21))
        self.assertTrue(np.allclose(tensors.edge_attr.sum(axis=1), 1.0))

        # Check reverse edge exists for REF (1 -> 2 and 2 -> 1)
        pairs = list(zip(tensors.edge_index[0].tolist(), tensors.edge_index[1].tolist()))
        self.assertIn((1, 2), pairs)
        self.assertIn((2, 1), pairs)

    def test_node_count_bounds_skip_small_and_slice_oversized(self) -> None:
        tiny = {"nodes": [{"id": 1, "_label": "METHOD"}, {"id": 2, "_label": "BLOCK"}], "edges": []}
        self.assertIsNone(build_graph_tensors(tiny))

        # Oversized graph (> 2000 nodes) must be sliced to <= 2000 nodes
        nodes = [
            {"id": i, "_label": "IDENTIFIER", "code": f"v{i}", "lineNumber": (i % 50) + 1}
            for i in range(2150)
        ]
        nodes[0]["_label"] = "METHOD"
        edges = [{"inNode": i, "outNode": i + 1, "etype": "CFG"} for i in range(2149)]
        tensors = build_graph_tensors({"nodes": nodes, "edges": edges}, modified_lines={12})
        self.assertIsNotNone(tensors)
        assert tensors is not None
        self.assertTrue(tensors.was_truncated)
        self.assertLessEqual(tensors.num_nodes, MAX_GRAPH_NODES)

    def test_top_attention_deduplicates_by_line_number(self) -> None:
        meta = [
            {"id": 1, "_label": "CALL", "lineNumber": 13, "code": "strcpy(buf, input)"},
            {"id": 2, "_label": "IDENTIFIER", "lineNumber": 13, "code": "input"},
            {"id": 3, "_label": "LOCAL", "lineNumber": 9, "code": "char buf[64]"},
        ]
        top = extract_top_attention_nodes([0.6, 0.3, 0.1], meta, top_k=5)
        self.assertEqual(len(top), 2)
        self.assertEqual(top[0].line_number, 13)
        self.assertEqual(top[1].line_number, 9)

    def test_fastvulngnn_architecture_and_attention_forward(self) -> None:
        expected_params = expected_fastvulngnn_param_count(
            node_feat=38, edge_feat=21, hidden=64, layers=3, num_classes=2
        )
        # Exact sum of Section 1.3 layers:
        # input_proj(2,496) + 3*EdgeConditionedConv(54,144) + att_gate(65) + classifier(12,610) = 69,315
        self.assertEqual(expected_params, 69315)

        if not TORCH_AVAILABLE:
            self.skipTest("PyTorch / torch-geometric not installed in sandbox; verified inside Docker.")

        import torch
        from agentic_sast.gnn_model import FastVulnGNN

        model = FastVulnGNN(node_feat=38, edge_feat=21, hidden=64, layers=3, dropout=0.3)
        model.eval()
        actual_params = sum(p.numel() for p in model.parameters())
        self.assertEqual(actual_params, expected_params)

        x = torch.randn(5, 38)
        edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.long)
        edge_attr = torch.zeros(4, 21)
        edge_attr[:, 0] = 1.0
        batch = torch.zeros(5, dtype=torch.long)

        logits, att = model(x, edge_index, edge_attr, batch, return_attention=True)
        self.assertEqual(tuple(logits.shape), (1, 2))
        self.assertEqual(tuple(att.shape), (5,))
        self.assertAlmostEqual(float(att.sum().item()), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
