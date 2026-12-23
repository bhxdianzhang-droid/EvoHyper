from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from evohyper.config import ExperimentConfig
from evohyper.core.encoder import NodeEncoder
from evohyper.core.hypergraph import TwoLayerHGCN, build_chain_hypergraph
from evohyper.core.llm import AsyncLLMClient, TokenStats
from evohyper.methods.base import (
    BaseMultiAgentMethod,
    EpisodeResult,
    approx_token_count,
    consensus_margin,
    distill_hyperedge_message,
    extract_candidate_signal,
    select_distinct_representatives,
    truncate_to_token_budget,
)
from evohyper.methods.vgae_init import InitialHypergraphVGAE


@dataclass
class HierarchicalMemory:

    cap_work: int = 512
    cap_abs: int = 256
    cap_meta: int = 128
    working: List[str] = field(default_factory=list)
    abstract: List[str] = field(default_factory=list)
    meta: List[str] = field(default_factory=list)
    compression_events: int = 0
    enabled: bool = True

    @property
    def total_tokens(self) -> int:
        return (
            approx_token_count(" ".join(self.working))
            + approx_token_count(" ".join(self.abstract))
            + approx_token_count(" ".join(self.meta))
        )

    @property
    def max_capacity(self) -> int:
        return self.cap_work + self.cap_abs + self.cap_meta

    def _deduplicate_add(self, bucket: List[str], item: str) -> None:
        norm = item.strip()
        if not norm:
            return

        if any(norm == existing or norm in existing for existing in bucket):
            return
        bucket.append(norm)

    def update(self, distilled_insight: str) -> None:
        if not distilled_insight.strip():
            return
        if not self.enabled:

            self.working.append(truncate_to_token_budget(distilled_insight, self.cap_work))
            return

        self._deduplicate_add(self.working, truncate_to_token_budget(distilled_insight, max(128, self.cap_work // 2)))

        if approx_token_count("\n".join(self.working)) > self.cap_work:
            self.promote_working_to_abstract()

    def promote_working_to_abstract(self) -> None:
        if not self.working:
            return

        salient: List[str] = []
        for entry in self.working:
            lines = [ln.strip() for ln in entry.splitlines() if ln.strip()]
            if lines:
                salient.append(lines[0])
            if len(lines) > 1:
                salient.append(lines[-1])
        merged_abs = truncate_to_token_budget(" | ".join(dict.fromkeys(salient)), max(96, self.cap_abs // 2))
        self._deduplicate_add(self.abstract, merged_abs)
        self.working.clear()
        self.compression_events += 1

        if approx_token_count("\n".join(self.abstract)) > self.cap_abs:
            self.promote_abstract_to_meta()

    def promote_abstract_to_meta(self) -> None:
        if not self.abstract:
            return
        combined = " ; ".join(self.abstract)
        compressed = truncate_to_token_budget(combined, self.cap_meta)
        self.meta = [compressed]
        self.abstract = self.abstract[-1:]
        self.compression_events += 1

    def render(self) -> str:
        parts: List[str] = []
        if self.meta:
            parts.append("[Meta Principles] " + truncate_to_token_budget(" ".join(self.meta), self.cap_meta))
        if self.abstract:
            parts.append("[Abstract Patterns] " + truncate_to_token_budget(" ".join(self.abstract), self.cap_abs))
        if self.working:
            parts.append("[Working State] " + truncate_to_token_budget("\n".join(self.working), self.cap_work))
        return "\n".join(parts)

    @classmethod
    def fuse(
        cls,
        mem_a: "HierarchicalMemory",
        mem_b: "HierarchicalMemory",
        cap_work: int = 512,
        cap_abs: int = 256,
        cap_meta: int = 128,
        enabled: bool = True,
    ) -> "HierarchicalMemory":
        fused = cls(cap_work=cap_work, cap_abs=cap_abs, cap_meta=cap_meta, enabled=enabled)
        meta_items = list(dict.fromkeys(mem_a.meta + mem_b.meta))
        abs_items = list(dict.fromkeys(mem_a.abstract + mem_b.abstract))
        work_items = list(dict.fromkeys(mem_a.working + mem_b.working))

        if meta_items:
            fused.meta = [truncate_to_token_budget(" ; ".join(meta_items), cap_meta)]
        if abs_items:
            fused.abstract = [truncate_to_token_budget(" | ".join(abs_items), cap_abs)]
        if work_items:
            fused.working = [truncate_to_token_budget("\n".join(work_items), cap_work)]
        fused.compression_events = mem_a.compression_events + mem_b.compression_events + 1
        return fused


@dataclass
class CollaborationUnit:

    unit_id: str
    agents: List[int]
    memory: HierarchicalMemory
    round_created: int = 0


class EvolutionController(nn.Module):

    def __init__(self, embed_dim: int = 384, hidden_dim: int = 64, use_attention: bool = True) -> None:
        super().__init__()
        self.state_hgcn = TwoLayerHGCN(embed_dim, hidden_dim, hidden_dim, use_attention=use_attention)
        self.mem_proj = nn.Linear(embed_dim, hidden_dim)
        self.task_proj = nn.Linear(embed_dim, hidden_dim)
        self.round_emb = nn.Embedding(8, hidden_dim)


        self.state_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        self.update_head = nn.Linear(hidden_dim * 2, 1)
        self.spawn_head = nn.Linear(hidden_dim * 2, 1)
        self.merge_head = nn.Linear(hidden_dim * 3, 1)


        nn.init.constant_(self.update_head.bias, 0.6)
        nn.init.constant_(self.spawn_head.bias, -0.3)
        nn.init.constant_(self.merge_head.bias, -0.2)

    def encode_state(
        self,
        X_nodes: torch.Tensor,
        H: torch.Tensor,
        mem_embs: torch.Tensor,
        x_task: torch.Tensor,
        round_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        node_h = self.state_hgcn(X_nodes, H)
        mem_h = F.gelu(self.mem_proj(mem_embs))
        task_h = F.gelu(self.task_proj(x_task))
        r_idx = torch.tensor(min(round_idx, 7), device=X_nodes.device, dtype=torch.long)
        r_h = self.round_emb(r_idx)

        s_t = self.state_mlp(torch.cat([node_h.mean(dim=0), mem_h.mean(dim=0), task_h, r_h], dim=-1))
        return s_t, node_h, mem_h

    def score_update(self, s_t: torch.Tensor, h_e: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.update_head(torch.cat([s_t, h_e], dim=-1)).squeeze(-1))

    def score_spawn(self, s_t: torch.Tensor, h_A: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.spawn_head(torch.cat([s_t, h_A], dim=-1)).squeeze(-1))

    def score_merge(self, s_t: torch.Tensor, h_ei: torch.Tensor, h_ej: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.merge_head(torch.cat([s_t, h_ei, h_ej], dim=-1)).squeeze(-1))


class EvoHyperModule(nn.Module):

    def __init__(self, vgae: InitialHypergraphVGAE, controller: EvolutionController) -> None:
        super().__init__()
        self.vgae = vgae
        self.controller = controller


class EvoHyperMethod(BaseMultiAgentMethod):

    name = "evohyper"

    def __init__(self, config: ExperimentConfig, llm: AsyncLLMClient, encoder: NodeEncoder) -> None:
        super().__init__(config, llm, encoder)
        ablation = config.topology.ablation
        use_attn = config.topology.use_hyper_attention and (ablation != "wo_distillation")
        vgae_ablation = ablation if ablation in {"wo_hypergraph", "wo_vae"} else None

        vgae = InitialHypergraphVGAE(
            in_dim=encoder.dim,
            hidden_dim=config.topology.hidden_dim,
            decoder_hidden=config.topology.decoder_hidden_dim,
            low_rank=config.topology.low_rank,
            gumbel_tau=config.topology.gumbel_tau,
            sparsity_zeta=config.topology.sparsity_zeta,
            use_hyper_attention=use_attn,
            ablation=vgae_ablation,
        )
        controller = EvolutionController(
            embed_dim=encoder.dim,
            hidden_dim=config.topology.hidden_dim,
            use_attention=use_attn,
        )
        self.module = EvoHyperModule(vgae=vgae, controller=controller).to(self.device)

    def trainable_module(self) -> Optional[nn.Module]:
        return self.module

    def _build_incidence(self, units: List[CollaborationUnit], num_agents: int) -> torch.Tensor:
        if not units:
            return build_chain_hypergraph(num_agents, include_task_node=False).to(self.device)
        H = torch.zeros((num_agents, len(units)), dtype=torch.float32, device=self.device)
        for e_idx, unit in enumerate(units):
            for a_idx in unit.agents:
                H[a_idx, e_idx] = 1.0
        return H

    async def solve(
        self,
        question: str,
        *,
        sample_id: str = "sample",
        entry_point: str = "",
        training: bool = False,
        interventions: Optional[Dict[int, str]] = None,
    ) -> EpisodeResult:
        t_start = time.perf_counter()
        ep_stats = TokenStats()
        ablation = self.config.topology.ablation
        compact_mode = self.config.topology.use_compact_distillation and (ablation != "wo_distillation")
        hier_enabled = ablation != "wo_hierarchical_memory"
        interventions = interventions or {}


        t_topo0 = time.perf_counter()
        X_agent = self.get_agent_embeddings()
        x_task = self.encoder.encode_one(question).to(self.device)
        if training:
            init_topo, init_log_prob, aux_loss, _ = self.module.vgae(
                X_agent, x_task, top_k=self.config.topology.top_k, training=True
            )
        else:
            with torch.no_grad():
                init_topo, init_log_prob, aux_loss, _ = self.module.vgae(
                    X_agent, x_task, top_k=self.config.topology.top_k, training=False
                )
        topo_overhead = time.perf_counter() - t_topo0

        units: List[CollaborationUnit] = [
            CollaborationUnit(
                unit_id=f"e{i}",
                agents=list(members),
                memory=HierarchicalMemory(
                    cap_work=min(self.config.topology.mem_working_cap, 160) if compact_mode else self.config.topology.mem_working_cap,
                    cap_abs=min(self.config.topology.mem_abstract_cap, 96) if compact_mode else self.config.topology.mem_abstract_cap,
                    cap_meta=min(self.config.topology.mem_meta_cap, 64) if compact_mode else self.config.topology.mem_meta_cap,
                    enabled=hier_enabled,
                ),
                round_created=0,
            )
            for i, members in enumerate(init_topo.hyperedges)
        ]

        next_unit_counter = len(units)
        num_rounds = self.config.topology.num_rounds
        op_threshold = self.config.topology.op_threshold
        ctrl_log_probs: List[torch.Tensor] = []
        op_history: Dict[str, List[int]] = {"update": [], "spawn": [], "merge": []}
        round_traces: List[Dict[str, object]] = []
        latest_outputs: Dict[int, str] = {}
        total_prompt_chars = 0
        total_unique_mem_chars = 0

        for r in range(num_rounds):

            tasks = []
            for idx, agent in enumerate(self.agents):
                if r == 0:
                    ctx = ""
                else:
                    if ablation == "wo_hypergraph":

                        seen_n: Set[int] = set()
                        for u in units:
                            if idx in u.agents:
                                seen_n.update(m for m in u.agents if m != idx)
                        ctx = "\n\n".join(
                            f"[{self.profiles[m].role}]: {latest_outputs.get(m, '')}" for m in sorted(seen_n)
                        )
                    else:
                        mem_blocks = []
                        for u in units:
                            if idx in u.agents:
                                rendered = u.memory.render()
                                if rendered:
                                    role_list = ", ".join(self.profiles[m].role for m in u.agents)
                                    mem_blocks.append(f"[Unit {u.unit_id} ({role_list})]\n{rendered}")
                        ctx = "\n\n".join(mem_blocks)
                total_prompt_chars += len(ctx)
                tasks.append(
                    agent.act(
                        question,
                        peer_context=ctx,
                        entry_point=entry_point,
                        forced_output=interventions.get(idx),
                    )
                )

            results = await asyncio.gather(*tasks)
            round_outputs: Dict[int, str] = {}
            for idx, (out, resp) in enumerate(results):
                round_outputs[idx] = out
                latest_outputs[idx] = out
                ep_stats.add(resp.stats)


            t_ev0 = time.perf_counter()
            n_upd = 0
            n_spn = 0
            n_mrg = 0

            H_cur = self._build_incidence(units, len(self.agents))
            out_texts = [round_outputs.get(i, "")[:512] for i in range(len(self.agents))]
            X_out = self.encoder.encode(out_texts).to(self.device)
            X_state = 0.5 * X_agent + 0.5 * X_out
            mem_texts = [u.memory.render()[:512] or "empty collaboration memory" for u in units]
            mem_embs = self.encoder.encode(mem_texts).to(self.device)

            grad_ctx = torch.enable_grad() if training else torch.no_grad()
            with grad_ctx:
                s_t, node_h, mem_h = self.module.controller.encode_state(X_state, H_cur, mem_embs, x_task, r)


                for e_idx, unit in enumerate(units):
                    h_e = 0.5 * mem_h[e_idx] + 0.5 * node_h[unit.agents].mean(dim=0)
                    p_upd = self.module.controller.score_update(s_t, h_e)
                    if ablation == "wo_controller":
                        do_update = True
                    elif training:
                        do_update = bool(torch.rand(1, device=self.device).item() < float(p_upd.item()))
                        ctrl_log_probs.append(
                            torch.log(p_upd.clamp(1e-5, 1 - 1e-5))
                            if do_update
                            else torch.log((1.0 - p_upd).clamp(1e-5, 1 - 1e-5))
                        )
                    else:

                        do_update = (r == 0) or (float(p_upd.item()) >= op_threshold * 0.85)

                    if do_update:
                        member_pairs = [(self.profiles[m].role, round_outputs[m]) for m in unit.agents]
                        distilled = distill_hyperedge_message(
                            member_pairs,
                            dataset=self.dataset,
                            max_tokens=125,
                            compact_mode=compact_mode,
                        )
                        unit.memory.update(distilled)
                        n_upd += 1


                if r < num_rounds - 1 and ablation != "wo_controller" and len(units) < len(self.agents) + 2:
                    signals = {i: extract_candidate_signal(round_outputs[i], self.dataset) for i in range(len(self.agents))}
                    unique_sigs = list(dict.fromkeys(signals.values()))
                    if len(unique_sigs) >= 2:

                        cand_agents: List[int] = []
                        for sig in unique_sigs[:2]:
                            for i, s_val in signals.items():
                                if s_val == sig and i not in cand_agents:
                                    cand_agents.append(i)
                                    break

                        if len(self.agents) > 3 and 3 not in cand_agents:
                            cand_agents.append(3)
                        cand_set = sorted(set(cand_agents))
                        already_exists = any(set(cand_set).issubset(set(u.agents)) for u in units)
                        if not already_exists and len(cand_set) >= 2:
                            h_A = node_h[cand_set].mean(dim=0)
                            p_spn = self.module.controller.score_spawn(s_t, h_A)

                            eff_p_spn = torch.clamp(p_spn + (0.20 if r == 0 else 0.05), 1e-5, 1.0 - 1e-5)
                            if training:
                                do_spawn = bool(torch.rand(1, device=self.device).item() < float(eff_p_spn.item()))
                                ctrl_log_probs.append(
                                    torch.log(eff_p_spn) if do_spawn else torch.log(1.0 - eff_p_spn)
                                )
                            else:
                                do_spawn = float(eff_p_spn.item()) >= op_threshold

                            if do_spawn:
                                new_mem = HierarchicalMemory(
                                    cap_work=self.config.topology.mem_working_cap,
                                    cap_abs=self.config.topology.mem_abstract_cap,
                                    cap_meta=self.config.topology.mem_meta_cap,
                                    enabled=hier_enabled,
                                )
                                init_distill = distill_hyperedge_message(
                                    [(self.profiles[m].role, round_outputs[m]) for m in cand_set],
                                    dataset=self.dataset,
                                    max_tokens=120,
                                    compact_mode=compact_mode,
                                )
                                new_mem.update(f"[Disagreement Resolution Spawn] {init_distill}")
                                units.append(
                                    CollaborationUnit(
                                        unit_id=f"e{next_unit_counter}",
                                        agents=cand_set,
                                        memory=new_mem,
                                        round_created=r + 1,
                                    )
                                )
                                next_unit_counter += 1
                                n_spn += 1


                if ablation not in {"wo_merge", "wo_controller"} and len(units) >= 3 and r >= 1:

                    cur_mem_embs = self.encoder.encode(
                        [u.memory.render()[:512] or "empty" for u in units]
                    ).to(self.device)
                    sim_mat = cur_mem_embs @ cur_mem_embs.t()
                    best_pair: Optional[Tuple[int, int, float]] = None
                    for i in range(len(units)):
                        for j in range(i + 1, len(units)):
                            overlap = len(set(units[i].agents) & set(units[j].agents))
                            sem_sim = float(sim_mat[i, j].item())
                            combined_score = 0.6 * sem_sim + 0.4 * (1.0 if overlap > 0 else 0.0)
                            if best_pair is None or combined_score > best_pair[2]:
                                best_pair = (i, j, combined_score)

                    if best_pair is not None:
                        i, j, sem_score = best_pair
                        h_ei = F.gelu(self.module.controller.mem_proj(cur_mem_embs[i]))
                        h_ej = F.gelu(self.module.controller.mem_proj(cur_mem_embs[j]))
                        p_mrg = self.module.controller.score_merge(s_t, h_ei, h_ej)

                        round_bonus = 0.15 * r + (0.10 if sem_score > 0.7 else 0.0)
                        eff_p_mrg = torch.clamp(p_mrg + round_bonus, 1e-5, 1.0 - 1e-5)

                        if training:
                            do_merge = bool(torch.rand(1, device=self.device).item() < float(eff_p_mrg.item()))
                            ctrl_log_probs.append(
                                torch.log(eff_p_mrg) if do_merge else torch.log(1.0 - eff_p_mrg)
                            )
                        else:
                            do_merge = float(eff_p_mrg.item()) >= op_threshold

                        if do_merge:
                            ui, uj = units[i], units[j]
                            merged_agents = sorted(set(ui.agents) | set(uj.agents))
                            fused_mem = HierarchicalMemory.fuse(
                                ui.memory,
                                uj.memory,
                                cap_work=self.config.topology.mem_working_cap,
                                cap_abs=self.config.topology.mem_abstract_cap,
                                cap_meta=self.config.topology.mem_meta_cap,
                                enabled=hier_enabled,
                            )
                            merged_unit = CollaborationUnit(
                                unit_id=f"e{next_unit_counter}",
                                agents=merged_agents,
                                memory=fused_mem,
                                round_created=r + 1,
                            )
                            next_unit_counter += 1

                            units = [u for k_idx, u in enumerate(units) if k_idx not in {i, j}] + [merged_unit]
                            n_mrg += 1

            topo_overhead += time.perf_counter() - t_ev0
            op_history["update"].append(n_upd)
            op_history["spawn"].append(n_spn)
            op_history["merge"].append(n_mrg)
            total_unique_mem_chars += sum(len(u.memory.render()) for u in units)

            round_traces.append(
                {
                    "round": r + 1,
                    "num_units": len(units),
                    "avg_unit_size": round(sum(len(u.agents) for u in units) / max(1, len(units)), 2),
                    "ops": {"update": n_upd, "spawn": n_spn, "merge": n_mrg},
                    "units": [
                        {
                            "id": u.unit_id,
                            "members": [self.profiles[m].role for m in u.agents],
                            "mem_tokens": u.memory.total_tokens,
                            "compressions": u.memory.compression_events,
                            "memory": u.memory.render(),
                        }
                        for u in units
                    ],
                }
            )

            unanimous, _, verified_unanimous = consensus_margin(latest_outputs, self.dataset)
            if compact_mode and not training and ((r == 0 and verified_unanimous) or (r >= 1 and unanimous)):
                break

        unanimous, supermaj, _ = consensus_margin(latest_outputs, self.dataset)

        vote_tally = "; ".join(
            f"{self.profiles[i].role}: {extract_candidate_signal(latest_outputs[i], self.dataset)}"
            for i in range(len(self.agents))
            if i in latest_outputs
        )
        unified_mem = (
            f"[Unified Verification Tally] {vote_tally}\n\n"
            + "\n\n".join(
                f"[Evolved Hyperedge {u.unit_id} | Agents: {', '.join(self.profiles[m].role for m in u.agents)}]\n{u.memory.render()}"
                for u in units
            )
        )
        roles = [p.role for p in self.profiles]
        rep_inputs = select_distinct_representatives(latest_outputs, roles, self.dataset)
        need_deep = (
            compact_mode
            and not training
            and not unanimous
            and ablation != "wo_hypergraph"
        )
        final_resp = await self.summarizer.aggregate(
            question,
            agent_outputs=rep_inputs,
            extra_memory=unified_mem,
            deep_verify=need_deep,
        )
        ep_stats.add(final_resp.stats)

        total_log_prob = (
            init_log_prob + (torch.stack(ctrl_log_probs).sum() if ctrl_log_probs else 0.0)
            if training
            else None
        )
        final_avg_size = sum(len(u.agents) for u in units) / max(1, len(units))
        total_compressions = sum(u.memory.compression_events for u in units)
        replication_ratio = total_prompt_chars / max(1, total_unique_mem_chars)

        return EpisodeResult(
            sample_id=sample_id,
            method=self.name,
            dataset=self.dataset,
            final_answer=final_resp.content,
            stats=ep_stats,
            wall_clock_s=time.perf_counter() - t_start,
            topology_overhead_s=topo_overhead,
            topology_summary={
                "initial_num_hyperedges": init_topo.num_hyperedges,
                "final_num_hyperedges": len(units),
                "final_avg_hyperedge_size": round(final_avg_size, 3),
                "total_compressions": total_compressions,
                "final_memory_tokens": sum(u.memory.total_tokens for u in units),
                "hyperedges": [u.agents for u in units],
            },
            round_traces=round_traces,
            evolution_ops=op_history,
            replication_stats={
                "prompt_to_unique_memory_ratio": round(replication_ratio, 3),
                "total_memory_tokens": float(sum(u.memory.total_tokens for u in units)),
            },
            log_prob=total_log_prob,
            aux_loss=aux_loss if training else None,
        )
