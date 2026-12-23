from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load_summaries(results_dir: Path) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    sdir = results_dir / "summaries"
    if not sdir.is_dir():
        return out
    for p in sorted(sdir.glob("*.json")):
        out[p.stem] = json.loads(p.read_text(encoding="utf-8"))
    return out


def plot_benchmark_comparison(summaries: Dict[str, dict], benchmarks: List[str], out_path: Path) -> None:
    methods = [
        ("vanilla", "Vanilla", "#94a3b8"),
        ("cot", "CoT", "#64748b"),
        ("complete", "Complete", "#f59e0b"),
        ("g_designer", "G-Designer", "#3b82f6"),
        ("agentprune", "AgentPrune", "#06b6d4"),
        ("agentdropout", "AgentDropout", "#8b5cf6"),
        ("evohyper", "EvoHyper", "#10b981"),
    ]
    present_b = [b for b in benchmarks if f"{b}_evohyper" in summaries]
    if not present_b:
        return

    labels = [b.upper() for b in present_b] + ["Avg."]
    x = np.arange(len(labels))
    width = 0.11

    fig, ax = plt.subplots(figsize=(13.5, 5.2), dpi=220)
    for idx, (m_key, m_label, color) in enumerate(methods):
        vals = [summaries.get(f"{b}_{m_key}", {}).get("accuracy_pct", np.nan) for b in present_b]
        valid = [v for v in vals if not np.isnan(v)]
        if not valid:
            continue
        vals.append(float(np.mean(valid)))
        offset = (idx - len(methods) / 2 + 0.5) * width
        bars = ax.bar(x + offset, vals, width, label=m_label, color=color, edgecolor="white", linewidth=0.5)
        if m_key == "evohyper":
            for b_rect, v in zip(bars, vals):
                if not np.isnan(v):
                    ax.text(
                        b_rect.get_x() + b_rect.get_width() / 2,
                        v + 0.8,
                        f"{v:.1f}",
                        ha="center",
                        va="bottom",
                        fontsize=7.5,
                        fontweight="bold",
                        color="#065f46",
                    )

    ax.set_ylabel("Accuracy / Pass@1 (%)", fontsize=11, fontweight="bold")
    ax.set_title("EvoHyper vs. Single-Agent, Static, and Adaptive Baselines (DeepSeek-V4.1-Flash)", fontsize=12.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10, fontweight="bold")
    ax.set_ylim(0, 108)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.11), frameon=False, fontsize=9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_redundancy_and_ops(results_dir: Path, summaries: Dict[str, dict], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=220)


    rep_path = results_dir / "redundancy_analysis.json"
    if rep_path.is_file():
        rep_data = json.loads(rep_path.read_text(encoding="utf-8"))
        names = [d["method"] for d in rep_data]
        reps = [d["avg_replication_count"] for d in rep_data]
        focus = [d["task_focus_pct"] for d in rep_data]
        x = np.arange(len(names))
        w = 0.36
        axes[0].bar(x - w / 2, reps, w, color="#3b82f6", label="Avg. Replication Count ↓")
        axes[0].set_ylabel("Avg. Key-Fact Replication Count ↓", fontsize=10, color="#1d4ed8", fontweight="bold")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(names, rotation=18, ha="right", fontsize=9)
        axes[0].set_title("(a) Information Replication & Task Focus", fontsize=11, fontweight="bold")
        axes[0].grid(axis="y", linestyle="--", alpha=0.3)

        ax2 = axes[0].twinx()
        ax2.bar(x + w / 2, focus, w, color="#10b981", alpha=0.85, label="Task Focus (%) ↑")
        ax2.set_ylabel("Task Focus (%) ↑", fontsize=10, color="#047857", fontweight="bold")
        ax2.set_ylim(0, 100)


    upd_list, spn_list, mrg_list = [], [], []
    for k, s in summaries.items():
        if s.get("method") == "evohyper" and s.get("ablation") is None:
            ops = s.get("evolution_ops_by_round") or {}
            if ops.get("update"):
                upd_list.append(ops["update"])
                spn_list.append(ops["spawn"])
                mrg_list.append(ops["merge"])
    if upd_list:
        n_rounds = min(len(u) for u in upd_list)
        rounds = [f"Round {i+1}" for i in range(n_rounds)]
        u_avg = [float(np.mean([u[i] for u in upd_list])) for i in range(n_rounds)]
        s_avg = [float(np.mean([u[i] for u in spn_list])) for i in range(n_rounds)]
        m_avg = [float(np.mean([u[i] for u in mrg_list])) for i in range(n_rounds)]
        x = np.arange(n_rounds)
        w = 0.25
        axes[1].bar(x - w, u_avg, w, label="Update", color="#3b82f6")
        axes[1].bar(x, s_avg, w, label="Spawn", color="#f59e0b")
        axes[1].bar(x + w, m_avg, w, label="Merge", color="#ef4444")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(rounds, fontsize=10, fontweight="bold")
        axes[1].set_ylabel("Avg. Operations per Problem", fontsize=10, fontweight="bold")
        axes[1].set_title("(b) Evolution Operation Distribution Across Rounds", fontsize=11, fontweight="bold")
        axes[1].grid(axis="y", linestyle="--", alpha=0.35)
        axes[1].legend(frameon=False)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_ablations_and_tokens(summaries: Dict[str, dict], benchmarks: List[str], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=220)


    abl_defs = [
        (None, "EvoHyper (Full)"),
        ("wo_distillation", "w/o Adaptive Distill."),
        ("wo_hierarchical_memory", "w/o Hier. Memory"),
        ("wo_vae", "w/o VAE"),
        ("wo_merge", "w/o Merge Op."),
        ("wo_hypergraph", "w/o Hypergraph"),
        ("wo_controller", "w/o Evol. Controller"),
    ]
    abl_ds = sorted({
        s["dataset"]
        for s in summaries.values()
        if s.get("method") == "evohyper" and s.get("ablation") == "wo_controller" and s.get("adversarial_agents", 0) == 0
    })
    labels, vals = [], []
    for abl_key, lbl in abl_defs:
        matched = []
        for ds in abl_ds:
            tag = f"{ds}_evohyper" if abl_key is None else f"{ds}_evohyper_{abl_key}"
            if tag in summaries:
                matched.append(summaries[tag]["accuracy_pct"])
        if matched:
            labels.append(lbl)
            vals.append(float(np.mean(matched)))
    if vals:
        colors = ["#10b981"] + ["#64748b"] * (len(vals) - 1)
        axes[0].barh(labels[::-1], vals[::-1], color=colors[::-1], edgecolor="white")
        for idx, v in enumerate(vals[::-1]):
            axes[0].text(v + 0.35, idx, f"{v:.1f}%", va="center", fontsize=8.5, fontweight="bold")
        axes[0].set_xlim(max(0, min(vals) - 8), min(105, max(vals) + 7))
        ds_str = "+".join(d.upper() for d in abl_ds)
        axes[0].set_title(f"(a) EvoHyper Ablation ({ds_str})", fontsize=11, fontweight="bold")
        axes[0].grid(axis="x", linestyle="--", alpha=0.35)


    m_list = [("complete", "Complete"), ("llm_debate", "LLM-Debate"), ("g_designer", "G-Designer"), ("agentprune", "AgentPrune"), ("agentdropout", "AgentDropout"), ("evohyper", "EvoHyper")]
    m_names, p_toks, c_toks = [], [], []
    for mk, ml in m_list:
        ps = [summaries[f"{b}_{mk}"]["avg_prompt_tokens"] for b in benchmarks if f"{b}_{mk}" in summaries]
        cs = [summaries[f"{b}_{mk}"]["avg_completion_tokens"] for b in benchmarks if f"{b}_{mk}" in summaries]
        if ps:
            m_names.append(ml)
            p_toks.append(float(np.mean(ps)))
            c_toks.append(float(np.mean(cs)))
    if m_names:
        x = np.arange(len(m_names))
        axes[1].bar(x, p_toks, width=0.52, label="Prompt Tokens", color="#3b82f6")
        axes[1].bar(x, c_toks, width=0.52, bottom=p_toks, label="Completion Tokens", color="#f59e0b")
        for i, (pt, ct) in enumerate(zip(p_toks, c_toks)):
            axes[1].text(i, pt + ct + 120, f"{pt+ct:.0f}", ha="center", fontsize=8.5, fontweight="bold")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(m_names, rotation=15, ha="right", fontsize=9)
        axes[1].set_ylabel("Avg. Tokens per Problem ↓", fontsize=10, fontweight="bold")
        axes[1].set_title("(b) Prompt + Completion Token Breakdown", fontsize=11, fontweight="bold")
        axes[1].grid(axis="y", linestyle="--", alpha=0.35)
        axes[1].legend(frameon=False)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", type=str, default="results")
    p.add_argument("--figures-dir", type=str, default="figures")
    p.add_argument("--benchmarks", nargs="+", default=["mmlu", "gsm8k", "multiarith", "svamp", "aqua", "humaneval"])
    args = p.parse_args()

    rdir = Path(args.results_dir)
    fdir = Path(args.figures_dir)
    fdir.mkdir(parents=True, exist_ok=True)
    summaries = _load_summaries(rdir)
    plot_benchmark_comparison(summaries, args.benchmarks, fdir / "fig1_benchmark_comparison.png")
    plot_redundancy_and_ops(rdir, summaries, fdir / "fig2_redundancy_and_evolution.png")
    plot_ablations_and_tokens(summaries, args.benchmarks, fdir / "fig3_ablations_and_tokens.png")
    print(f"[OK] Generated EvoHyper figures in {fdir}")


if __name__ == "__main__":
    main()
