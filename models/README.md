# FastVulnGNN Pre-Trained Checkpoint (`best_model.pt`)

Place your trained `FastVulnGNN` checkpoint at:

```text
models/best_model.pt
```

Or mount it into the Docker container and override the path via `MODEL_PATH=/path/to/best_model.pt`.

> You can train your own from https://github.com/NegativeZ3r0/FYP-model or down pretrained model from hugging face (https://huggingface.co/PositiveZ3r0/FastVulnGNN)

## Expected Checkpoint Format

`src/agentic_sast/gnn_model.py` loads `best_model.pt` on CPU using the exact dictionary layout produced during MegaVul training:

```python
{
    "epoch": int,
    "seed": int,
    "val_f1": float,
    "model_kwargs": {
        "node_feat": 38,
        "edge_feat": 21,
        "hidden": 64,
        "layers": 3,
        "dropout": 0.3,
    },
    "add_reverse_edges": True,
    "edge_filter": "all",
    "model_state_dict": OrderedDict(...),
}
```

## Exact Feature Alignment
- **Node features (`[N, 38]`, `float32`)**: 33 one-hot CPG node types (`UNKNOWN` at index 32) + 5 normalized scalars (`code_len / 500`, `line_num / 5000`, `is_ptr`, `is_ext`, `arg_idx / 10`).
- **Edge features (`[E, 21]`, `float32`)**: 21 one-hot CPG edge types with symmetric reverse edges added for `ALIAS_OF`, `PARAMETER_LINK`, `REF`, `BINDS`, and `BINDS_TO`.
- **Node count bounds**: Graphs with `< 3` nodes are skipped; graphs with `> 2000` nodes are sliced down to `<= 2000` nodes before inference.
