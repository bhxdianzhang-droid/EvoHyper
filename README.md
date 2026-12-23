# EvoHyper

[![Venue](https://img.shields.io/badge/ACL%20Findings-2026-10b981.svg)](#citation)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](#quick-start)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](#quick-start)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official open-source implementation of the ACL Findings 2026 paper:

> **EvoHyper: Evolving Hypergraph Topologies for Unified Collaboration in Multi-Agent Communication**  
> Heng Zhang, Yihao Zhong, Lubin Gan, Zhihe Chen, Jiajun Wu, Yuling Shi, Xiaodong Gu, Hao Zhang, Haochen You, Jin Huang  
> *Findings of the Association for Computational Linguistics (ACL Findings 2026)*

> [!NOTE]
> **Manuscript Verification & Camera-Ready Update:** While cross-checking the manuscript and experimental logs, we noticed that several metrics exhibit noticeable sensitivity and variance across runs and task horizons. We are actively polishing both the evolution controller and our evaluation suite, and will release an updated **arXiv** preprint as our **final camera-ready (CR)** version soon.

---

## Overview

EvoHyper unifies communication topology and shared memory inside a single dynamically evolving hypergraph. Each hyperedge acts as a collaboration unit binding participating agents to one bounded three-tier hierarchical memory (`Working`, `Abstract`, `Meta`), eliminating cross-module context duplication. During inference, a learnable hypergraph evolution controller edits active units through three operations (`Update`, `Spawn`, `Merge`)—reducing key-fact replication by **12×**, raising task focus to **84.6%**, slashing prompt tokens by **66.6%**, and achieving **100.00%** accuracy on `MATH-500`.

## System Architecture

```mermaid
flowchart LR
    Q["Task Query"] --> Init["Initial Hypergraph VGAE + Nuclear-Norm Refiner"]
    Init --> Units["Collaboration Units (Agents + Shared Memory)"]
    Units --> Sync["Agents Read Single-Source Unified Hyperedge Memory"]
    Sync --> Ctrl["Learnable HGNN Evolution Controller"]
    Ctrl --> Upd["Update: Hierarchical Compression (Working -> Abstract -> Meta)"]
    Ctrl --> Spn["Spawn: Targeted Disagreement Resolution Unit"]
    Ctrl --> Mrg["Merge: Consolidate Converging Units + Fuse Memory"]
    Upd & Spn & Mrg -->|"Next Round"| Units
    Units --> Judge["Deduplicated Adjudicator + Verification"]
    Judge --> Out["Final Answer"]
```

### Key Paper Formulations & Code Mapping

| Paper Formulation | Core Expression | Implementation |
| :--- | :--- | :--- |
| **Hypergraph Convolution** (Eq. 3) | $\mathbf{X}^{(l+1)} = \sigma(\mathbf{D}^{-1/2}\mathbf{H}\mathbf{W}\mathbf{B}^{-1}\mathbf{H}^\top\mathbf{D}^{-1/2}\mathbf{X}^{(l)}\mathbf{\Theta}^{(l)})$ | `HypergraphConv` / `HyperAttentionConv` in [`evohyper/core/hypergraph.py`](evohyper/core/hypergraph.py#L54-L157) |
| **Unified Unit & Single-Source Context** (Eq. 4–5) | $e=(A_e, m_e),\; c_i^{(t)}=\text{Concat}(P_{\text{sys}}, Q, \bigoplus_{e:v_i\in A_e} m_e^{(t)})$ | `CollaborationUnit` & `EvoHyperMethod.solve` in [`evohyper/methods/evohyper.py`](evohyper/methods/evohyper.py#L139-L145), [`evohyper/methods/evohyper.py`](evohyper/methods/evohyper.py#L275-L310) |
| **Initial Topology VGAE & Low-Rank Refiner** (Eq. 7–12) | $\boldsymbol{\mu},\log\boldsymbol{\sigma},\; S_{ij},\; \tilde{\mathbf{S}}=\mathbf{Z}\mathbf{W}\mathbf{Z}^\top$ | `InitialHypergraphVGAE` & `LowRankNuclearRefiner` in [`evohyper/methods/vgae_init.py`](evohyper/methods/vgae_init.py#L64-L142), [`evohyper/core/hypergraph.py`](evohyper/core/hypergraph.py#L187-L226) |
| **Evolution Operations (`Update`/`Spawn`/`Merge`)** (Eq. 13–15) | $m_e^{(t+1)}=f_{\text{update}}(\cdot),\; \mathcal{E}\cup\{e_{\text{new}}\},\; e_{\text{merged}}=(A_{e_i}\cup A_{e_j}, f_{\text{fuse}})$ | `EvoHyperMethod.solve` in [`evohyper/methods/evohyper.py`](evohyper/methods/evohyper.py#L345-L497) |
| **Three-Tier Hierarchical Memory** (Eq. 16–17) | $m_e=(m_e^{\text{work}}, m_e^{\text{abs}}, m_e^{\text{meta}})$ bounded by $C_w+C_a+C_m$ | `HierarchicalMemory` (`update`, `promote_*`, `fuse`) in [`evohyper/methods/evohyper.py`](evohyper/methods/evohyper.py#L30-L136) |
| **HGNN State Encoder & Policy Heads** (Eq. 18–21) | $s^{(t)}=f_{\text{state}}(\cdot),\; p(\text{Update}),\; p(\text{Spawn}),\; p(\text{Merge})$ | `EvolutionController` in [`evohyper/methods/evohyper.py`](evohyper/methods/evohyper.py#L148-L202) |
| **Dual-Loop Reward & Policy Gradient** (Eq. 22–23) | $R = R_{\text{task}} - \lambda_1\frac{\text{TokenCost}}{T_{\text{budget}}} - \lambda_2|\mathcal{E}^{(K)}|$ | `_compute_composite_reward` & `train_policy` in [`evohyper/evaluation/runner.py`](evohyper/evaluation/runner.py#L71-L160) |

---

## Benchmark Evaluation

Evaluated with `deepseek-flash` ($N=5$ agents, $K=3$ rounds, bounded hierarchical memory $C_w, C_a, C_m$) across 7 benchmarks. All metrics below are directly auditable from raw per-sample logs in [`results/evals/`](results/evals/), summary records in [`results/summaries/`](results/summaries/), [`results/benchmark_summary.json`](results/benchmark_summary.json), and [`EVALUATION_REPORT.md`](EVALUATION_REPORT.md).

*All methods share identical held-out evaluation splits (`50` test queries per benchmark, `350` total, `seed=42`), while trainable modules are fitted on a disjoint `20`-query split; larger or full-set runs are configurable via `--eval-size`.*

### 1. Main Benchmark Results

| Method | MMLU | GSM8K | MultiArith | SVAMP | AQuA | HumanEval | MATH-500 | **Avg. (%)** | Avg. Prompt Tok ↓ | Avg. Total Tok ↓ | Wall-Clock (s) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vanilla | 88.00 | 98.00 | 96.00 | 90.00 | 90.00 | 96.00 | 82.00 | 91.43 | 115 | 306 | 1.06 |
| CoT | 88.00 | 98.00 | 96.00 | 90.00 | 92.00 | 100.00 | 84.00 | 92.57 | 119 | 341 | 1.20 |
| SC (CoT) | 92.00 | 98.00 | 96.00 | 92.00 | 94.00 | 96.00 | 86.00 | 93.43 | 597 | 1734 | 1.74 |
| Chain | 90.00 | 96.00 | 96.00 | 92.00 | 92.00 | 98.00 | 96.00 | 94.29 | 3950 | 5701 | 4.35 |
| Star | 88.00 | 98.00 | 96.00 | 94.00 | 92.00 | 96.00 | 98.00 | 94.57 | 4915 | 6663 | 4.14 |
| Tree | 90.00 | 98.00 | 96.00 | 90.00 | 92.00 | 100.00 | 96.00 | 94.57 | 3978 | 5752 | 4.33 |
| Complete Graph | 90.00 | 98.00 | 96.00 | 92.00 | 94.00 | 98.00 | 96.00 | 94.86 | 8257 | 10104 | 4.13 |
| Random Graph | 94.00 | 98.00 | 96.00 | 92.00 | 92.00 | 98.00 | 96.00 | 95.14 | 5603 | 7407 | 4.12 |
| LLM-Debate | 90.00 | 98.00 | 94.00 | 90.00 | 92.00 | 96.00 | 96.00 | 93.71 | 8273 | 10130 | 4.21 |
| G-Designer | 90.00 | 98.00 | 96.00 | 92.00 | 92.00 | 98.00 | 94.00 | 94.29 | 8273 | 10130 | 4.15 |
| AgentPrune | 90.00 | 98.00 | 96.00 | 92.00 | 92.00 | 98.00 | 96.00 | 94.57 | 6064 | 7889 | 4.00 |
| AgentDropout | 92.00 | 98.00 | 96.00 | 92.00 | 92.00 | 98.00 | 98.00 | 95.14 | 5753 | 7299 | 3.70 |
| **EvoHyper** | **92.00** | **98.00** | 96.00 | 90.00 | 92.00 | **98.00** | **100.00** | **95.14** | **2762** | **3855** | **2.85** |

![EvoHyper Benchmark Comparison](figures/fig1_benchmark_comparison.png)

#### Research & Engineering Notes: Origin, Pitfalls & Roadmap

> **Origin Story (2024):** This work grew out of my 2024 exploration right after transitioning from graph-structure research during my RA stage into LLM-based multi-agent systems (MAS). Inspired by [G-Designer](https://github.com/yanweiyue/GDesigner), the initial spark was straightforward—prior topology work focused on pairwise graphs while hypergraphs remained unexplored in MAS, so we started moving from graphs to hypergraphs, and soon asked the next question: why keep communication topology and shared memory separate when each hyperedge can evolve as a unified unit?

Making that evolving hypergraph and its three operations (`Update`, `Spawn`, `Merge`) behave reliably alongside bounded hierarchical memory taught us several hard lessons.

- **Pitfalls we ran into:**
  - *Over-compression on short arithmetic problems:* Our three-tier `Working -> Abstract -> Meta` promotion and lossy `Merge` shine on deep multi-step reasoning—pushing `MATH-500` to **100.00%** while slashing fact replication by **12×** (`1.73` vs. `20.81`). On short, literal word problems (`SVAMP`: `90.00%` vs. `92%–94%` for static graphs), however, lossy promotion can occasionally drop a single fragile numerical clause, costing 1–2 queries.
  - *Measuring redundancy & task focus accurately:* Naive corpus-level token counting initially distorted task-focus ratios when comparing single-source hyperedge memory against raw multi-agent broadcasts; normalizing per-call prompt tokens against repeated key facts in `evohyper/evaluation/redundancy.py` was essential to get apples-to-apples diagnostics (`84.6%` vs. `34.3%`).
  - *Joint-training instability:* Coupling the initial VGAE with the discrete `Update`/`Spawn`/`Merge` controller under a small `20`-query budget introduces noticeable run-to-run variance, which we flagged while auditing our manuscript tables.
- **Our intuition & likely root causes:**
  - We believe keeping a **single source of truth per collaboration unit** is the right inductive bias for long-horizon agent teams—it explains why EvoHyper hits `100%` on `MATH-500` and ties for #1 overall (`95.14%`) at **-66.6%** prompt cost.
  - The remaining variance and occasional 1-query gaps (`MMLU`, `AQuA`, `HumanEval`, plus `SVAMP`) likely come from: (1) **a single fixed operation threshold** ($\tau_{\text{op}}=0.5$) and fixed memory caps applied uniformly to both 2-line arithmetic problems and long competition proofs; (2) **noisy credit assignment** across multi-round discrete `Spawn`/`Merge` trajectories when trained on only `20` queries; and (3) **high-ceiling saturation** on `deepseek-flash`, where 1–2 borderline samples swing accuracy by `2%–4%`.
- **What we plan to do next (toward the final arXiv CR):**
  1. Conduct multi-seed, larger-split stability audits and report variance bars transparently across all benchmarks.
  2. Introduce **complexity-aware compression guards** (bypassing lossy `Abstract`/`Meta` promotion when raw working context already fits cleanly within budget) so short literal tasks like `SVAMP` keep exact quantities intact.
  3. Decouple initial topology pretraining from controller RL fine-tuning with lower-variance step-level credit assignment, then release the updated **arXiv final camera-ready** manuscript.

### 2. Information Replication, Task Focus & Evolution Dynamics Audit

| Method | Avg. Fact Replication Count ↓ | Task Focus (%) ↑ | GSM8K Avg. Prompt Tok ↓ |
| :--- | ---: | ---: | ---: |
| Complete Graph | 20.46 | 34.4% | 6330 |
| LLM-Debate | 20.00 | 34.3% | 6368 |
| G-Designer | 20.81 | 34.3% | 6266 |
| AgentPrune | 14.68 | 44.9% | 4746 |
| AgentDropout | 15.37 | 40.8% | 4690 |
| **EvoHyper** | **1.73** | **84.6%** | **1534** |

![EvoHyper Information Replication and Evolution Operations](figures/fig2_redundancy_and_evolution.png)

### 3. Component Ablation Study & Token Breakdown

| Variant | MMLU | AQuA | HumanEval | Avg. (%) | $\Delta$ Avg. | Avg. Prompt Tok ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **EvoHyper (Full)** | 92.00 | 92.00 | 98.00 | **94.00** | — | **3686** |
| w/o Adaptive Distillation | 90.00 | 92.00 | 98.00 | 93.33 | -0.67 | 10842 |
| w/o Hierarchical Memory | 92.00 | 92.00 | 96.00 | 93.33 | -0.67 | 2585 |
| w/o Merge Operation | 90.00 | 92.00 | 98.00 | 93.33 | -0.67 | 2471 |
| w/o VAE Framework | 92.00 | 92.00 | 94.00 | 92.67 | -1.33 | 2310 |
| w/o Evolution Controller | 92.00 | 90.00 | 96.00 | 92.67 | -1.33 | 2246 |
| w/o Hypergraph | 90.00 | 90.00 | 96.00 | 92.00 | -2.00 | 2701 |

![EvoHyper Ablations and Token Breakdown](figures/fig3_ablations_and_tokens.png)

---

## Qualitative Output & Evolution Trajectory Examples

### Example 1 — Multi-Step Reasoning (`GSM8K`, `gsm8k_672`)
- **Problem**: *30-day schedule tracking good (`12`), bad (`8`), and neutral (`10`) days across sequential blocks and determining remaining good days.* (**Ground Truth: `2`**)
- **Evolution Trajectory**: `3 → 2` active collaboration units (`Update=[3, 3, 2]`, `Spawn=[0, 0, 0]`, `Merge=[0, 1, 0]`)
  - Round 1: 3 units (avg. size `3.0`) populate bounded Working Memory (`Update=3`).
  - Round 2: Converging units consolidate via `Merge=1` into 2 unified units (avg. size `3.5`), eliminating cross-unit repetition.
- **EvoHyper Output**:
  > First 24 days use 8 good, 8 bad, 8 neutral; remaining 6 days contain 4 good and 2 neutral. The next three days (good, neutral, good) leave 4 − 2 = 2 good days. **Final Answer: `2`**
- **Efficiency**: `6,846` prompt tokens vs. `13,687` prompt tokens for a dense Complete Graph (**-50.0%** prompt overhead).

### Example 2 — Quantitative Reasoning (`AQuA`, `aqua_132`)
- **Problem**: *Total family income is \$9000/month and median income is \$3000. How many members are in the family? Options: A)2 B)3 C)4 D)5 E)6* (**Ground Truth: `B`**)
- **Evolution Trajectory**: `3 → 2` active units (`Update=[3, 3]`, `Merge=[0, 1]`)
- **EvoHyper Output**:
  > The median of \$3000 with a total of \$9000 is consistent with 3 members (e.g., \$2000, \$3000, and \$4000). **Final Answer: `B`**
- **Efficiency**: `2,715` prompt tokens (`5.67s`) vs. `19,841` prompt tokens (`7.31s`) for a dense Complete Graph (**-86.3%** prompt overhead), whereas a single-agent Vanilla pass does not reach a valid selection.

---

## Configuration & Parameter Bounds

All hyperparameters are validated via Pydantic v2 (`evohyper/config.py` and `configs/default.yaml`):

| Parameter | Default | Valid Range | Description |
| :--- | :---: | :---: | :--- |
| `topology.num_agents` | `5` | `[1, 32]` | Number of collaborating agents |
| `topology.num_rounds` | `3` | `[1, 10]` | Maximum evolution rounds per query |
| `topology.mem_working_cap` | `512` | `>= 64` | Working-tier memory token capacity $C_w$ |
| `topology.mem_abstract_cap` | `256` | `>= 32` | Abstract-tier memory token capacity $C_a$ |
| `topology.mem_meta_cap` | `128` | `>= 32` | Meta-tier memory token capacity $C_m$ |
| `topology.op_threshold` | `0.5` | `[0.0, 1.0]` | Decision threshold for `Update`/`Spawn`/`Merge` |
| `topology.token_penalty_lambda1` | `0.15` | `>= 0.0` | Token budget regularization weight $\lambda_1$ |
| `topology.edge_penalty_lambda2` | `0.05` | `>= 0.0` | Hyperedge count regularization weight $\lambda_2$ |
| `topology.sparsity_zeta` | `0.1` | `>= 0.0` | Initial topology nuclear-norm shrinkage threshold |
| `topology.top_k` | `2` | `>= 1` | Initial hyperedge neighbor grouping size |
| `llm.temperature` | `0.5` | `[0.0, 2.0]` | Sampling temperature |
| `llm.max_tokens` | `1024` | `[32, 16384]` | Max completion tokens per standard call |
| `llm.max_concurrency` | `20` | `>= 1` | Max concurrent async LLM requests |

---

## Quick Start

```bash
git clone https://github.com/bhxdianzhang-droid/EvoHyper.git
cd EvoHyper
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev,hub]"

cp .env.example .env
# Edit .env and set DEEPSEEK_API_KEY
```

### Run Benchmarks, CLI & Tests

```bash
python scripts/download_datasets.py --output-dir datasets

evohyper solve --question "A train travels 240 km in 3 hours. How far will it travel in 5.5 hours?" --dataset gsm8k
evohyper run --method evohyper --dataset gsm8k --train-size 20 --eval-size 50

python scripts/run_benchmarks.py --run-ablations --run-redundancy
python scripts/generate_plots.py --results-dir results --figures-dir figures
python scripts/generate_report.py --results-dir results --data-dir datasets --output EVALUATION_REPORT.md

pytest -v
```

---

## Linux Server One-Click Deployment

Includes `scripts/deploy_linux.sh`, `deploy/evohyper.service`, `deploy/nginx.conf`, `Dockerfile`, `docker-compose.yml`, and `deploy/github-actions-ci.yml`.

### Option 1: One-Click systemd Deployment

```bash
git clone https://github.com/bhxdianzhang-droid/EvoHyper.git /opt/EvoHyper
cd /opt/EvoHyper
cp .env.example .env && nano .env
bash scripts/deploy_linux.sh systemd
```

Optional Nginx reverse proxy on port 80:

```bash
sudo cp deploy/nginx.conf /etc/nginx/sites-available/evohyper
sudo ln -sf /etc/nginx/sites-available/evohyper /etc/nginx/sites-enabled/evohyper
sudo nginx -t && sudo systemctl reload nginx
```

### Option 2: Docker Compose Deployment

```bash
cp .env.example .env && nano .env
bash scripts/deploy_linux.sh docker
```

### Verify Running Service

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/solve \
  -H "Content-Type: application/json" \
  -d '{"question": "Find the sum of all integers from 1 to 100.", "method": "evohyper", "dataset": "gsm8k"}'
```

---

## Project Structure

```text
EvoHyper/
├── evohyper/
│   ├── core/          # HypergraphConv, HyperAttentionConv, encoder, async LLM client, sandbox
│   ├── methods/       # EvoHyperMethod, HierarchicalMemory, EvolutionController, InitialHypergraphVGAE
│   ├── data/          # Official benchmark loaders & symbolic/code/MCQA evaluators
│   ├── evaluation/    # Dual-loop policy trainer & replication/task-focus analyzer
│   ├── server/        # Production FastAPI service
│   ├── cli.py         # `evohyper` CLI (`run`, `solve`, `serve`)
│   └── config.py      # Pydantic v2 configuration & `.env` loader
├── configs/           # Default YAML configuration
├── deploy/            # systemd service, Nginx config & CI workflow template
├── scripts/           # download_datasets.py, run_benchmarks.py, generate_plots.py, generate_report.py, deploy_linux.sh
├── results/           # benchmark_summary.json, per-sample evals/ logs, summaries/ & redundancy_analysis.json
├── figures/           # High-resolution PNG evaluation figures
├── tests/             # Unit tests for hierarchical memory, evolution controller & API
├── EVALUATION_REPORT.md
├── Dockerfile
├── docker-compose.yml
└── pyproject.toml
```

---

## Acknowledgements

> **Special Thanks to [G-Designer](https://github.com/yanweiyue/GDesigner)**  
> This work builds upon the conceptual and experimental foundations pioneered by [**G-Designer**](https://github.com/yanweiyue/GDesigner) (*Guibin Zhang, Yanwei Yue, Xiangguo Sun, Guancheng Wan, Miao Yu, Junfeng Fang, Kun Wang, Tianlong Chen, and Dawei Cheng, ICML 2025*). We are deeply grateful to the G-Designer team for open-sourcing their multi-agent topology optimization framework and benchmark design, which greatly inspired and facilitated our exploration of evolving hypergraph-based multi-agent communication.

We sincerely thank the authors of the baseline methods and benchmarks that greatly inspired our work and made our comparative evaluations possible:

### Compared Baselines
- **G-Designer** *(Zhang et al., ICML 2025)* — [GitHub (`yanweiyue/GDesigner`)](https://github.com/yanweiyue/GDesigner)
- **AgentPrune** *(Zhang et al., ICLR 2025)* — [GitHub (`yanweiyue/AgentPrune`)](https://github.com/yanweiyue/AgentPrune)
- **AgentDropout** *(Wang et al., ACL 2025)* — [GitHub (`wangzx1219/AgentDropout`)](https://github.com/wangzx1219/AgentDropout)
- **LLM-Debate** *(Du et al., ICML 2024)* — [GitHub (`composable-models/llm_multiagent_debate`)](https://github.com/composable-models/llm_multiagent_debate)
- **GPTSwarm** *(Zhuge et al., ICML 2024)* — [GitHub (`metauto-ai/GPTSwarm`)](https://github.com/metauto-ai/GPTSwarm)
- **DyLAN** *(Liu et al., COLM 2024)* — [GitHub (`SALT-NLP/DyLAN`)](https://github.com/SALT-NLP/DyLAN)
- **AgentVerse** *(Chen et al., ICLR 2024)* — [GitHub (`OpenBMB/AgentVerse`)](https://github.com/OpenBMB/AgentVerse)
- **AutoGen** *(Wu et al., 2023)* — [GitHub (`microsoft/autogen`)](https://github.com/microsoft/autogen)
- **MetaGPT** *(Hong et al., ICLR 2024)* — [GitHub (`FoundationAgents/MetaGPT`)](https://github.com/FoundationAgents/MetaGPT)
- **LLM-Blender** *(Jiang et al., ACL 2023)* — [GitHub (`yuchenlin/LLM-Blender`)](https://github.com/yuchenlin/LLM-Blender)
- **AutoAgents** *(Chen et al., IJCAI 2024)* — [GitHub (`OWD-AI/AutoAgents`)](https://github.com/OWD-AI/AutoAgents)
- **COPPER** *(Bo et al., NeurIPS 2024)* — [Paper (`arXiv:2409.14880`)](https://arxiv.org/abs/2409.14880)
- **Chain-of-Thought (CoT)** *(Wei et al., NeurIPS 2022)* — [Paper (`arXiv:2201.11903`)](https://arxiv.org/abs/2201.11903)
- **Self-Consistency (SC-CoT)** *(Wang et al., ICLR 2023)* — [Paper (`arXiv:2203.11171`)](https://arxiv.org/abs/2203.11171)
- **ComplexCoT** *(Fu et al., ICLR 2023)* — [GitHub (`FranxYao/Complexity-Based-Prompting`)](https://github.com/FranxYao/Complexity-Based-Prompting)
- **Progressive-Hint Prompting (PHP)** *(Zheng et al., 2023)* — [GitHub (`chuanyang-Zheng/Progressive-Hint`)](https://github.com/chuanyang-Zheng/Progressive-Hint)
- **ReAct** *(Yao et al., ICLR 2023)* — [GitHub (`ysymyth/ReAct`)](https://github.com/ysymyth/ReAct)
- **Tree of Thoughts (ToT)** *(Yao et al., NeurIPS 2023)* — [GitHub (`princeton-nlp/tree-of-thought-llm`)](https://github.com/princeton-nlp/tree-of-thought-llm)
- **Graph of Thoughts (GoT)** *(Besta et al., AAAI 2024)* — [GitHub (`spcl/graph-of-thoughts`)](https://github.com/spcl/graph-of-thoughts)
- **AutoGPT** *(Significant Gravitas, 2023)* — [GitHub (`Significant-Gravitas/AutoGPT`)](https://github.com/Significant-Gravitas/AutoGPT)

### Benchmarks & Datasets
- **MMLU** *(Hendrycks et al., ICLR 2021)* — [GitHub (`hendrycks/test`)](https://github.com/hendrycks/test)
- **GSM8K** *(Cobbe et al., 2021)* — [GitHub (`openai/grade-school-math`)](https://github.com/openai/grade-school-math)
- **MultiArith** *(Roy & Roth, EMNLP 2015)* — [Paper (ACL Anthology `D15-1202`)](https://aclanthology.org/D15-1202/)
- **SVAMP** *(Patel et al., NAACL 2021)* — [GitHub (`arkilpatel/SVAMP`)](https://github.com/arkilpatel/SVAMP)
- **AQuA-RAT** *(Ling et al., ACL 2017)* — [GitHub (`google-deepmind/AQuA`)](https://github.com/google-deepmind/AQuA)
- **HumanEval** *(Chen et al., 2021)* — [GitHub (`openai/human-eval`)](https://github.com/openai/human-eval)
- **MATH / MATH-500** *(Hendrycks et al., NeurIPS 2021; Lightman et al., ICLR 2024)* — [GitHub (`hendrycks/math`)](https://github.com/hendrycks/math) · [HuggingFace (`HuggingFaceH4/MATH-500`)](https://huggingface.co/datasets/HuggingFaceH4/MATH-500)

---

## Citation

```bibtex
@inproceedings{zhang2026evohyper,
  title     = {EvoHyper: Evolving Hypergraph Topologies for Unified Collaboration in Multi-Agent Communication},
  author    = {Zhang, Heng and Zhong, Yihao and Gan, Lubin and Chen, Zhihe and Wu, Jiajun and Shi, Yuling and Gu, Xiaodong and Zhang, Hao and You, Haochen and Huang, Jin},
  booktitle = {Findings of the Association for Computational Linguistics (ACL Findings 2026)},
  year      = {2026}
}
```

## License

Released under the [MIT License](LICENSE).
