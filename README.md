# Agentic SAST Pipeline for C/C++ Pull Requests

A production-grade, CPU-only **Agentic SAST** GitHub Action that analyzes PR-modified C/C++ code using three tightly integrated stages:

1. **Diff-Scoped Joern 2.0.x CPG Extraction & Taint Slicing** (`joern/export_pr_cpgs.sc`): Stages only modified C/C++ files (plus depth-1 local headers), parses them with `c2cpg`, selects only `METHOD` nodes overlapping PR diff hunks, and applies bidirectional taint slicing for large functions.
2. **FastVulnGNN Classifier on CPU** (`src/agentic_sast/gnn_model.py`): Scores each modified function in milliseconds using the exact 38-dim node / 21-dim edge MegaVul feature schema and extracts top-K attention-weighted CPG nodes for explainability.
3. **Agentic LLM Triage & Patching with Gemini LLM** (`src/agentic_sast/llm_agent.py`): Forwards only GNN-flagged functions (`vuln_prob >= GNN_THRESHOLD`) to `gemini-3.8-flash` (default) equipped with read-only repo tools (`read_file_lines`, `search_symbol`) to verify cross-file context, filter false positives, identify the CWE, and post inline GitHub PR ` ```suggestion ` fixes + SARIF 2.1.0 results.

---

## Quick Start

### 1. Place Your `FastVulnGNN` Checkpoint
Copy your trained MegaVul checkpoint into `models/best_model.pt` (see `models/README.md` for the exact dictionary schema).

### 2. Configure GitHub Secrets
In your target GitHub repository, navigate to **Settings → Secrets and variables → Actions** and add:
- `GEMINI_API_KEY`: Your Google AI Studio / Gemini API key (used for `gemini-3.8-flash`).

`GITHUB_TOKEN` is automatically provided by GitHub Actions with the least-privilege permissions defined in `.github/workflows/agentic-sast.yml` (`contents: read`, `pull-requests: write`, `security-events: write`).

### 3. Local Docker Testing
Build and run the CPU-only container against any local C/C++ repository in dry-run mode (prints JSON + Markdown PR review without calling GitHub):

```bash
docker build -t fyp-pipeline:local .

TARGET_REPO_PATH=/path/to/your/cpp-repo \
BASE_SHA=main \
HEAD_SHA=HEAD \
GEMINI_API_KEY=your_api_key \
docker compose up --abort-on-container-exit
```

### 4. Local Dry-Run on Built-In Fixtures (No GitHub or Joern Required)
You can run the end-to-end dry-run locally against the bundled vulnerable C fixture and pre-exported CPGs:

```bash
PYTHONPATH=src python3 -m agentic_sast.cli \
  --repo-path tests/fixtures/sample_repo \
  --diff-file tests/fixtures/sample_pr.diff \
  --cpg-input-dir tests/fixtures/sample_cpgs \
  --dry-run \
  --mock-llm \
  --sarif-out /tmp/agentic_sast_dry_run.sarif
```

---

## Tuning `GNN_THRESHOLD` vs. `SLICE_MODE`

Real C/C++ repositories have natural class imbalance (~1:16+ vulnerable to safe functions), whereas `FastVulnGNN` is trained on balanced 1:1 MegaVul splits.

| Environment Variable | Default | Guidance |
| :--- | :--- | :--- |
| `GNN_THRESHOLD` | `0.60` | Lower (`0.50`–`0.55`) for higher recall on security-critical repos; raise (`0.65`–`0.75`) to reduce Gemini API calls on noisy PRs. |
| `MAX_LLM_FINDINGS` | `15` | Caps the number of highest-probability GNN candidates sent to Gemini 3.8 Flash per PR to protect API quotas. |
| `SLICE_MODE` | `auto` | `auto` keeps full intra-procedural CPGs when `num_nodes <= SLICE_NODE_THRESHOLD` (preventing distribution shift from MegaVul training) and automatically applies bidirectional taint slicing above the threshold (hard cap `2000` nodes). Use `always` for maximum speed on huge files, or `never` to only slice above 2000 nodes. |
| `SLICE_NODE_THRESHOLD` | `800` | Node count above which `SLICE_MODE=auto` triggers taint slicing. |
| `GEMINI_THINKING_LEVEL` | `MEDIUM` | Reasoning depth for `gemini-3.8-flash` (`LOW`, `MEDIUM`, `HIGH`). |
| `FAIL_ON_VULN` | `false` | Set to `true` to fail the GitHub Action (exit code `1`) when confirmed vulnerabilities meet `FAIL_MIN_CONFIDENCE` (`LOW`, `MEDIUM`, or `HIGH`). |

---

## Running Tests

```bash
PYTHONPATH=src pytest -v
# Or without pytest installed:
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
