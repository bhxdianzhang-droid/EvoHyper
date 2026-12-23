from __future__ import annotations

import argparse
import asyncio
import json
import shutil
from pathlib import Path
from typing import Optional

from evohyper.config import ExperimentConfig, load_env_files
from evohyper.core.encoder import NodeEncoder
from evohyper.core.llm import AsyncLLMClient
from evohyper.evaluation.redundancy import analyze_replication_and_focus
from evohyper.evaluation.runner import train_and_evaluate

DEFAULT_BENCHMARKS = ["mmlu", "gsm8k", "multiarith", "svamp", "aqua", "humaneval"]
DEFAULT_METHODS = [
    "vanilla",
    "cot",
    "sc_cot",
    "chain",
    "star",
    "tree",
    "complete",
    "random",
    "llm_debate",
    "g_designer",
    "agentprune",
    "agentdropout",
    "evohyper",
]
ABLATIONS = ["wo_hypergraph", "wo_merge", "wo_hierarchical_memory", "wo_controller", "wo_vae", "wo_distillation"]


def _run_tag(dataset: str, method: str, ablation: Optional[str] = None, adv: int = 0) -> str:
    parts = [dataset, method]
    if ablation:
        parts.append(ablation)
    if adv > 0:
        parts.append(f"adv{adv}")
    return "_".join(parts)


async def run_one(
    base_cfg: ExperimentConfig,
    llm: AsyncLLMClient,
    encoder: NodeEncoder,
    *,
    dataset: str,
    method: str,
    ablation: Optional[str] = None,
    adv: int = 0,
    concurrency: int = 8,
    skip_existing: bool = True,
    reuse_dir: Optional[Path] = None,
) -> tuple[dict, Optional[list]]:
    tag = _run_tag(dataset, method, ablation, adv)
    out_summary = Path(base_cfg.output_dir) / "summaries" / f"{tag}.json"
    out_records = Path(base_cfg.output_dir) / "records" / f"{tag}.jsonl"

    if skip_existing and out_summary.is_file():
        print(f"[SKIP] {tag}")
        return json.loads(out_summary.read_text(encoding="utf-8")), None

    if reuse_dir:
        src_s = reuse_dir / "summaries" / f"{tag}.json"
        src_r = reuse_dir / "records" / f"{tag}.jsonl"
        if src_s.is_file():
            out_summary.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_s, out_summary)
            if src_r.is_file():
                out_records.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_r, out_records)
            print(f"[REUSE] {tag} <- {reuse_dir}")
            return json.loads(out_summary.read_text(encoding="utf-8")), None

    cfg = base_cfg.model_copy(deep=True)
    cfg.dataset = dataset
    cfg.method = method
    cfg.topology.ablation = ablation
    cfg.adversarial_agents = adv
    if method not in {"evohyper", "g_designer", "agentprune", "agentdropout"}:
        cfg.train_size = 0

    print(f"[RUN] {tag} (train={cfg.train_size}, eval={cfg.eval_size})")
    summary, episodes = await train_and_evaluate(cfg, llm=llm, encoder=encoder, save_outputs=True, eval_concurrency=concurrency)
    res = summary.to_dict()
    print(f"  -> acc={res['accuracy_pct']:.2f}% | tokens={res['avg_total_tokens']:.0f} (prompt={res['avg_prompt_tokens']:.0f}) | time={res['avg_wall_clock_s']:.2f}s | ops={res.get('evolution_ops_by_round')}")
    return res, episodes


async def main_async(args: argparse.Namespace) -> None:
    load_env_files()
    cfg = ExperimentConfig.from_yaml(args.config) if args.config else ExperimentConfig()
    cfg.data_dir = args.data_dir
    cfg.output_dir = args.output_dir
    cfg.train_size = args.train_size
    cfg.eval_size = args.eval_size
    cfg.train_epochs = args.train_epochs
    cfg.seed = args.seed
    cfg.llm.thinking_mode = args.thinking
    cfg.llm.max_concurrency = max(cfg.llm.max_concurrency, args.concurrency * 4)

    llm = AsyncLLMClient(cfg.llm)
    encoder = NodeEncoder(model_path=cfg.node_encoder_path, device=cfg.device, use_modelscope=cfg.use_modelscope)
    reuse_dir = Path(args.reuse_baselines_dir) if args.reuse_baselines_dir else None

    try:

        for ds in args.benchmarks:
            for m in args.methods:
                await run_one(
                    cfg, llm, encoder,
                    dataset=ds, method=m,
                    concurrency=args.concurrency,
                    skip_existing=args.skip_existing,
                    reuse_dir=reuse_dir if m != "evohyper" else None,
                )


        if args.run_ablations:
            for ds in args.ablation_datasets:
                for abl in ABLATIONS:
                    await run_one(
                        cfg, llm, encoder,
                        dataset=ds, method="evohyper", ablation=abl,
                        concurrency=args.concurrency,
                        skip_existing=args.skip_existing,
                    )


        if args.run_redundancy:
            rep_results = []
            for m in ["complete", "llm_debate", "g_designer", "agentprune", "agentdropout", "evohyper"]:
                rec_path = Path(cfg.output_dir) / "records" / f"{args.redundancy_dataset}_{m}.jsonl"
                if not rec_path.is_file():
                    continue
                from evohyper.core.llm import TokenStats
                from evohyper.methods.base import EpisodeResult
                eps = []
                for line in rec_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    d = json.loads(line)
                    t = d.get("tokens", {})
                    eps.append(
                        EpisodeResult(
                            sample_id=d["sample_id"],
                            method=d["method"],
                            dataset=d["dataset"],
                            final_answer=d["final_answer"],
                            stats=TokenStats(
                                prompt_tokens=t.get("prompt_tokens", 0),
                                completion_tokens=t.get("completion_tokens", 0),
                            ),
                            round_traces=d.get("round_traces", []),
                            replication_stats=d.get("replication_stats", {}),
                        )
                    )
                rep_results.append(analyze_replication_and_focus(eps))
            out_rep = Path(cfg.output_dir) / "redundancy_analysis.json"
            out_rep.write_text(json.dumps(rep_results, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"[OK] Saved redundancy analysis -> {out_rep}")
    finally:
        await llm.aclose()


def main() -> None:
    p = argparse.ArgumentParser(description="Run EvoHyper (2026) experiments.")
    p.add_argument("--config", type=str, default="configs/default.yaml")
    p.add_argument("--data-dir", type=str, default="datasets")
    p.add_argument("--output-dir", type=str, default="results")
    p.add_argument("--benchmarks", nargs="+", default=DEFAULT_BENCHMARKS)
    p.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    p.add_argument("--train-size", type=int, default=24)
    p.add_argument("--eval-size", type=int, default=50)
    p.add_argument("--train-epochs", type=int, default=2)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--thinking", type=str, default="disabled")
    p.add_argument("--skip-existing", action="store_true", default=True)
    p.add_argument("--reuse-baselines-dir", type=str, default=None)
    p.add_argument("--run-ablations", action="store_true")
    p.add_argument("--ablation-datasets", nargs="+", default=["mmlu", "aqua", "humaneval"])
    p.add_argument("--run-redundancy", action="store_true")
    p.add_argument("--redundancy-dataset", type=str, default="gsm8k")
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
