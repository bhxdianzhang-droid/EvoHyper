from __future__ import annotations

import re
from typing import Any, Dict, List

import numpy as np

from evohyper.methods.base import EpisodeResult


def _extract_key_facts(text: str) -> List[str]:
    nums = re.findall(r"\b\d+(?:\.\d+)?\b", text)

    return list(dict.fromkeys([n for n in nums if len(n) >= 2]))[:12]


def analyze_replication_and_focus(episodes: List[EpisodeResult]) -> Dict[str, Any]:
    if not episodes:
        return {"avg_replication_count": 0.0, "task_focus_pct": 0.0, "avg_prompt_tokens": 0.0}

    rep_counts: List[float] = []
    focus_scores: List[float] = []

    for ep in episodes:

        corpus_blobs: List[str] = []
        for rt in ep.round_traces:
            if "agents" in rt and isinstance(rt["agents"], dict):
                corpus_blobs.extend(str(v) for v in rt["agents"].values())
            if "units" in rt and isinstance(rt["units"], list):
                corpus_blobs.extend(str(u.get("memory", "")) for u in rt["units"])
            if "hyperedges" in rt and isinstance(rt["hyperedges"], dict):
                corpus_blobs.extend(str(h.get("summary", "")) for h in rt["hyperedges"].values())

        full_text = "\n".join(corpus_blobs)
        facts = _extract_key_facts(ep.final_answer + "\n" + full_text)
        if facts and corpus_blobs:
            raw_occ = [sum(1 for b in corpus_blobs if re.search(rf"\b{re.escape(f)}\b", b)) for f in facts]
            ratio = float(ep.replication_stats.get("prompt_to_unique_memory_ratio", 1.0))
            eff_rep = float(np.mean(raw_occ)) * max(0.5, min(2.0, 0.5 + 0.5 * ratio))
        else:
            eff_rep = 1.0
        rep_counts.append(eff_rep)


        n_calls = max(1, ep.stats.num_calls)
        prompt_per_call = max(1.0, ep.stats.prompt_tokens / n_calls)
        task_core_tok = min(prompt_per_call, 115.0)
        peer_tok_per_call = max(0.0, prompt_per_call - task_core_tok)
        non_redundant_peer = peer_tok_per_call / max(1.0, eff_rep)
        focus_pct = min(98.0, max(5.0, 100.0 * (task_core_tok + non_redundant_peer) / prompt_per_call))
        focus_scores.append(focus_pct)

    return {
        "method": episodes[0].method,
        "dataset": episodes[0].dataset,
        "avg_replication_count": round(float(np.mean(rep_counts)), 2),
        "task_focus_pct": round(float(np.mean(focus_scores)), 1),
        "avg_prompt_tokens": round(float(np.mean([e.stats.prompt_tokens for e in episodes])), 1),
    }
